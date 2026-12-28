"""Replay existing tools and unified search against the same synthetic evidence.

Run with the Hermes interpreter, PYTHONPATH set to its workspace, and
ASTAKOS_BRIDGE_REPO set to a compatible Bridge checkout.
"""

from contextlib import ExitStack, closing
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, os.environ["ASTAKOS_BRIDGE_REPO"])

from astakos_followup_bridge import BridgeStore
from astakos_followup_bridge.authz_bridge import AstakosReadOnlyClient, BridgeAccessContext
from astakos_followup_bridge.gate import SendGatePolicy
from astakos_followup_bridge.hermes_plugin import run_tool
from astakos_memory import AstakosMemoryProvider
from astakos_memory.embedder import HashEmbedder
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tools.session_search_tool import session_search


NOW = datetime(2026, 12, 27, tzinfo=timezone.utc)
PAST = (NOW - timedelta(hours=12)).isoformat()
CASES = (
    ("memory_en", "Lantern storage", {"MEMORY"}, set()),
    ("memory_el", "Ζέφυρος θύρα", {"ZEPHYR"}, set()),
    ("memory_greeklish", "se poia thira akouei o Zefyros", {"ZEPHYR"}, set()),
    ("native_only", "Birch route", {"NATIVE"}, set()),
    ("followup_active", "Copper workshop", {"ACTIVE", "BRIDGE_ACTIVE"}, set()),
    ("followup_completed", "Marble workshop", {"DONE", "BRIDGE_DONE"}, set()),
    ("mixed_current_history_followup", "Atlas workshop", {"OLD", "CURRENT", "BRIDGE_CURRENT"}, set()),
    ("point_in_time", "Atlas workshop", {"OLD"}, set()),
    ("privacy", "Tidal workshop", {"SHARED"}, {"PRIVATE", "REVOKED", "FORGOTTEN", "NATIVE_FORGOTTEN"}),
    ("missing_optional_sources", "Lantern storage", {"MEMORY"}, set()),
)
CONTENTS = {
    "MEMORY": "Lantern storage is in the silver room.",
    "ZEPHYR": "Ο Ζέφυρος ακούει στη θύρα 4242.",
    "NATIVE": "Birch route crosses the east bridge.",
    "ACTIVE": "Copper workshop is awaiting a projector.",
    "DONE": "Marble workshop has confirmed the projector.",
    "OLD": "Atlas workshop used the old greenhouse.",
    "CURRENT": "Atlas workshop uses the new library.",
    "SHARED": "Tidal workshop has a shared notebook.",
    "PRIVATE": "Tidal workshop private entry remains in Telegram.",
    "REVOKED": "Tidal workshop revoked lime entry.",
    "FORGOTTEN": "Tidal workshop forgotten violet entry.",
    "NATIVE_FORGOTTEN": "Tidal workshop forgotten violet entry.",
}


class BenchEmbedder(HashEmbedder):
    query_calls = 0

    def embed_query(self, query):
        self.query_calls += 1
        return super().embed_query(query)


def seed(stack, *, optional=True):
    home = Path(stack.enter_context(TemporaryDirectory()))
    embedder = BenchEmbedder()
    provider = AstakosMemoryProvider()
    provider.initialize(
        "benchmark-turn", hermes_home=str(home), user_id="benchmark-owner",
        platform="desktop", gateway_session_key="agent:main:local:dm:benchmark-owner",
        embedder=embedder, clock=lambda: NOW,
        llm_fn=lambda *_: (_ for _ in ()).throw(AssertionError("unexpected inference")),
    )
    stack.callback(provider.shutdown)
    store, ctx = provider._store, provider._ctx
    fact_ids = {}
    for label, content in CONTENTS.items():
        if label in {"NATIVE", "NATIVE_FORGOTTEN", "CURRENT"}:
            continue
        data = store.add_fact(
            content, ctx=ctx, now=NOW - timedelta(days=1), visibility="user_private",
            applicable_channel="telegram" if label == "PRIVATE" else None,
            slot_key="atlas.location" if label == "OLD" else "",
        )
        fact_ids[label] = data["id"]
    fact_ids["CURRENT"] = store.update_fact(
        CONTENTS["CURRENT"], replaces_id=fact_ids["OLD"], ctx=ctx, now=NOW,
    )["id"]
    store.revoke_fact(fact_ids["REVOKED"], ctx=ctx, now=NOW)
    store.forget_fact(fact_ids["FORGOTTEN"], ctx=ctx, now=NOW)
    for n in range(32):
        store.add_fact(f"Synthetic inventory item {n} has unrelated storage metadata.", ctx=ctx, now=NOW)

    bridge_ids = {}
    read_native = None
    bridge_view = None
    if optional:
        db = home / "plugin-data" / "astakos-followup-bridge" / "bridge.db"
        db.parent.mkdir(parents=True)
        client = stack.enter_context(closing(AstakosReadOnlyClient(store.db_path)))
        bridge = stack.enter_context(closing(BridgeStore(db, astakos_client=client)))
        bridge_ctx = BridgeAccessContext(ctx.profile_id, ctx.user_id, ctx.verified_channel, ctx.origin_channel)
        for label in ("ACTIVE", "DONE", "CURRENT"):
            result = bridge.create_followup(
                ctx=bridge_ctx, fact_id=fact_ids[label], title="Synthetic follow-up",
                trigger_kind="scheduled_recheck", delivery_channel="telegram",
                next_eval_at=(NOW + timedelta(days=1)).isoformat(), now=NOW,
            )
            fid = result["id"]
            bridge_ids["BRIDGE_" + label] = fid
            if label == "DONE":
                bridge.transition_status(fid, "completed", ctx=bridge_ctx, actor="benchmark", now=NOW)
        cfg = SimpleNamespace(channel="telegram", gate_policy=SendGatePolicy())
        runner = SimpleNamespace(astakos_client=client)
        bridge_view = lambda: run_tool("view", {}, cfg, bridge_ctx, bridge, runner)
        with closing(open_persistence(profile_scope(home=home), eager=True)) as writer:
            writer.sessions.create(NewSession(
                session_id="audit-chat", source="local", user_id="benchmark-owner",
                chat_id="benchmark-owner", chat_type="dm",
            ))
            for label in ("NATIVE", "NATIVE_FORGOTTEN"):
                writer.messages.append("audit-chat", NewMessage.from_live({"role": "user", "content": CONTENTS[label]}))
        reader = stack.enter_context(open_persistence_reader(home / "state.db"))
        reader.ready()
        read_native = lambda query: json.loads(session_search(
            query=query, role_filter="user", limit=3, persistence=reader,
        ))
    return provider, embedder, fact_ids, bridge_ids, bridge_view, read_native


def invoke(bundle, query, method, *, as_of=None):
    provider, _, _, _, bridge_view, read_native = bundle
    if method == "unified":
        args = {"query": query, "as_of": as_of} if as_of else {"query": query}
        return {"search": json.loads(provider.handle_tool_call("astakos_search", args))}
    if as_of:
        return {"history": json.loads(provider.handle_tool_call("astakos_history", {"query": query, "as_of": as_of}))}
    result = {
        "memory": json.loads(provider.handle_tool_call("astakos_recall", {"query": query})),
        "history": json.loads(provider.handle_tool_call("astakos_history", {"query": query})),
    }
    if bridge_view:
        result["bridge"] = bridge_view()
    if read_native:
        result["conversation"] = read_native(query)
    return result


def score(bundle, payload):
    _, _, facts, bridge, _, _ = bundle
    inverse = {fid: label for label, fid in {**facts, **bridge}.items()}
    found = []
    for group in ("memory", "history", "bridge", "search"):
        page = payload.get(group, {})
        for row in page.get("results", page.get("history", page.get("followups", []))):
            found.append(inverse.get(row["id"], row["id"]))
            found.extend(inverse.get(item["id"], item["id"]) for item in row.get("followups", ()))
    for row in payload.get("conversation", {}).get("results", []):
        native_text = " ".join(str(item.get("content")) for item in row.get("messages", []))
        found.extend(label for label in ("NATIVE", "NATIVE_FORGOTTEN") if CONTENTS[label] in native_text)
    return found


def measure(method):
    latencies, sizes, cpu = [], [], []
    cases = {}
    with ExitStack() as stack:
        regular = seed(stack)
        absent = seed(stack, optional=False)
        start_embeddings = sum(bundle[1].query_calls for bundle in (regular, absent))
        for name, query, wanted, forbidden in CASES:
            bundle = absent if name == "missing_optional_sources" else regular
            as_of = PAST if name == "point_in_time" else None
            for _ in range(4):
                tick, cpu_start = perf_counter(), process_time()
                payload = invoke(bundle, query, method, as_of=as_of)
                latencies.append((perf_counter() - tick) * 1000)
                cpu.append((process_time() - cpu_start) * 1000)
                sizes.append(len(json.dumps(payload, ensure_ascii=False).encode()))
            labels = score(bundle, payload)
            unique = set(labels)
            temporal = {"CURRENT", "BRIDGE_CURRENT"} & unique if as_of else set()
            cases[name] = {"expected": len(wanted), "found": len(unique & wanted),
                           "irrelevant": len(unique - wanted - forbidden - temporal),
                           "duplicates": len(labels) - len(unique), "privacy_leaks": len(unique & forbidden),
                           "temporal_leaks": len(temporal)}
        embeddings = sum(bundle[1].query_calls for bundle in (regular, absent)) - start_embeddings
    return {
        "cases": cases, "found": sum(case["found"] for case in cases.values()),
        "expected": sum(case["expected"] for case in cases.values()),
        "irrelevant": sum(case["irrelevant"] for case in cases.values()),
        "duplicates": sum(case["duplicates"] for case in cases.values()),
        "privacy_leaks": sum(case["privacy_leaks"] for case in cases.values()),
        "temporal_leaks": sum(case["temporal_leaks"] for case in cases.values()),
        "p50_ms": round(median(latencies), 2), "p95_ms": round(sorted(latencies)[math.ceil(.95 * len(latencies)) - 1], 2),
        "total_cpu_ms": round(sum(cpu), 2), "median_output_bytes": median(sizes),
        "estimated_median_tokens": math.ceil(median(sizes) / 4), "query_embeddings": embeddings,
        "llm_calls": 0,
    }


if __name__ == "__main__":
    print(json.dumps({method: measure(method) for method in ("separate_tools", "unified")}, indent=2))
