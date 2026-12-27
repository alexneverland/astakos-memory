"""Reproducible Phase 2.1 benchmark: recall relevance, deduplication, context efficiency & explainability.

Uses the cached offline multilingual MPNet ONNX model (768-dim) by default — zero network egress
and zero LLM calls. Token counts are explicitly labeled as character-based estimates (`chars / 4`),
not exact tokenizer counts.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import statistics
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT))

from astakos_memory import AstakosMemoryProvider  # noqa: E402
from astakos_memory.embedder import DEFAULT_MODEL, FastEmbedMultilingualEmbedder  # noqa: E402
from astakos_memory.recall_trace import set_recall_tracing_authorized  # noqa: E402


def _make_provider(home: Path, embedder: FastEmbedMultilingualEmbedder, *, platform: str = "desktop", user_id: str = "owner-bench") -> AstakosMemoryProvider:
    gsk = f"agent:main:{'local' if platform == 'desktop' else platform}:dm:{user_id}"
    p = AstakosMemoryProvider()
    p.initialize(
        f"bench-{platform}-{user_id}",
        hermes_home=str(home),
        user_id=user_id,
        platform=platform,
        gateway_session_key=gsk,
        embedder=embedder,
        llm_fn=lambda _s, _u: '{"ops":[]}',
        allow_fallback=False,
    )
    return p


def _run_case(
    embedder: FastEmbedMultilingualEmbedder,
    *,
    name: str,
    lang: str,
    category: str,
    query: str,
    setup_fn: Callable[[AstakosMemoryProvider, datetime], None],
    must_contain: List[str],
    must_not_contain: List[str],
    max_lines: int | None = None,
    count_duplicates_if_gt: int | None = None,
    count_bridge_markers: List[str] | None = None,
    max_expected_bridges: int | None = None,
    check_explanations: bool = True,
) -> Dict[str, Any]:
    t0_base = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    with tempfile.TemporaryDirectory(prefix="astakos_p21_bench_") as td:
        home = Path(td)
        p = _make_provider(home, embedder)
        # Enable recall tracing in SQLite before reloading provider
        set_recall_tracing_authorized(home, True)
        p.shutdown()

        p = _make_provider(home, embedder)
        try:
            setup_fn(p, t0_base)
            p.on_turn_start(1, query, session_id=p._ctx.session_id, author_id="owner-bench", platform="desktop")
            ts0 = time.perf_counter()
            out = p.prefetch(query, session_id=p._ctx.session_id)
            elapsed_ms = (time.perf_counter() - ts0) * 1000.0

            lines = [ln for ln in out.splitlines() if ln.strip().startswith("[")]
            hits_ok = all(tok in out for tok in must_contain)
            leaks = [tok for tok in must_not_contain if tok in out]
            dup_excess = 0
            if count_duplicates_if_gt is not None and len(lines) > count_duplicates_if_gt:
                dup_excess = len(lines) - count_duplicates_if_gt
            bridge_excess = 0
            if count_bridge_markers and max_expected_bridges is not None:
                b_hits = sum(1 for ln in lines if any(m in ln for m in count_bridge_markers))
                if b_hits > max_expected_bridges:
                    bridge_excess = b_hits - max_expected_bridges

            has_rich_expl = False
            reason_codes: List[str] = []
            db_path = home / "astakos_memory" / "astakos_memory.db"
            if db_path.exists():
                with closing(sqlite3.connect(str(db_path))) as conn:
                    conn.row_factory = sqlite3.Row
                    has_tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'").fetchone()
                    if has_tbl:
                        row = conn.execute("SELECT candidates_json, rejections_json FROM recall_traces ORDER BY seq DESC LIMIT 1").fetchone()
                        if row:
                            cands = json.loads(row["candidates_json"])
                            rejs = json.loads(row["rejections_json"])
                            reason_codes = [str(r.get("reason_code") or "") for r in rejs]
                            has_rich_expl = bool(cands) and all("signals" in c and "decision" in c for c in cands)

            line_ok = (max_lines is None) or (len(lines) <= max_lines)
            return {
                "name": name,
                "lang": lang,
                "category": category,
                "ok": bool(hits_ok and not leaks and line_ok),
                "hits_ok": hits_ok,
                "line_ok": line_ok,
                "leaks": leaks,
                "selected_lines": len(lines),
                "rendered_chars": len(out),
                "estimated_tokens_chars_div_4": round(len(out) / 4.0, 1),
                "dup_excess": dup_excess,
                "bridge_excess": bridge_excess,
                "latency_ms": round(elapsed_ms, 2),
                "rich_explanations": has_rich_expl if check_explanations else True,
                "reason_codes": reason_codes,
            }
        finally:
            p.shutdown()


def build_cases() -> List[Dict[str, Any]]:
    def _setup_greek_dup(p: AstakosMemoryProvider, t0: datetime) -> None:
        p._store.add_fact(
            "Ο ιδιοκτήτης προτιμά σύντομες απαντήσεις στα ελληνικά σε τεχνικά θέματα.",
            entity="Owner", memory_type="preference", ctx=p._ctx, now=t0,
        )
        p._store.add_fact(
            "Προτιμά σύντομες ελληνικές απαντήσεις για τεχνικά θέματα.",
            entity="Owner", memory_type="preference", provenance_source="hermes_native_memory",
            ctx=p._ctx, now=t0 + timedelta(hours=1),
        )

    def _setup_subsumed(p: AstakosMemoryProvider, t0: datetime) -> None:
        p._store.add_fact(
            "Για το Cedar NAS το backup τρέχει με Borg στις 03:45 στο /mnt/vault με retention 30 ημέρες.",
            entity="Cedar NAS", ctx=p._ctx, now=t0,
        )
        p._store.add_fact(
            "Το backup του Cedar NAS τρέχει στις 03:45.",
            entity="Cedar NAS", ctx=p._ctx, now=t0 + timedelta(hours=1),
        )

    def _setup_older_1hop(p: AstakosMemoryProvider, t0: datetime) -> None:
        p._store.add_fact("Server Atlas SSH port is 2222.", entity="Atlas", attribute="port", ctx=p._ctx, now=t0)
        p._store.add_fact(
            "Project Vortex is hosted on server Atlas.", entity="Vortex", ctx=p._ctx, now=t0 + timedelta(days=1),
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}],
        )
        for i, txt in enumerate([
            "Server Atlas runs Ubuntu 24.04 LTS.",
            "Server Atlas has 64 GB ECC RAM.",
            "Server Atlas uses AMD EPYC 16-core CPU.",
            "Server Atlas sits in Frankfurt datacenter.",
            "Server Atlas monitors metrics with Prometheus.",
        ], start=2):
            p._store.add_fact(txt, entity="Atlas", ctx=p._ctx, now=t0 + timedelta(days=i))

    def _setup_broad_fanout(p: AstakosMemoryProvider, t0: datetime) -> None:
        p._store.add_fact(
            "Project Vortex is hosted on server Atlas.", entity="Vortex", ctx=p._ctx, now=t0,
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}],
        )
        p._store.add_fact("Project Vortex uses Python 3.12 and FastAPI.", entity="Vortex", ctx=p._ctx, now=t0)
        p._store.add_fact("Server Atlas runs Ubuntu 24.04 LTS for hosting deployments.", entity="Atlas", ctx=p._ctx, now=t0 + timedelta(minutes=1))
        p._store.add_fact("Server Atlas has 64 GB ECC RAM for hosting workloads.", entity="Atlas", ctx=p._ctx, now=t0 + timedelta(minutes=2))
        p._store.add_fact("Server Atlas sits in Frankfurt datacenter for hosting.", entity="Atlas", ctx=p._ctx, now=t0 + timedelta(minutes=3))

    def _setup_verbose(p: AstakosMemoryProvider, t0: datetime) -> None:
        excerpts = [
            "Meridian ingress layer terminates TLS 1.3 via Envoy edge proxies with HTTP/3 QUIC listeners, automatic OCSP stapling, strict HSTS preload headers, and per-tenant mTLS client certificate pinning rotated every 30 days through an internal Vault PKI hierarchy.",
            "Meridian storage tier uses sharded PostgreSQL 16 clusters with synchronous streaming replication across three availability zones, Patroni automatic leader election, PgBouncer transaction pooling, and continuous WAL archiving to encrypted object buckets.",
            "Meridian background job scheduler orchestrates idempotent worker pools over Redis Streams with dead-letter inspection, exponential jittered backoff, lease heartbeats every 15 seconds, and strict per-queue concurrency quotas enforced at enqueue time.",
            "Meridian observability pipeline exports OpenTelemetry traces, Prometheus RED metrics, and structured JSON audit logs through regional Collector relays with tail-based error sampling, 14-day hot retention, and automated SLO burn-rate paging.",
            "Meridian CI/CD release train builds reproducible container images with SBOM attestations, runs deterministic schema migration dry-runs against ephemeral clones, verifies canary latency budgets over 15 minutes, and rolls back automatically on 5xx spikes.",
        ]
        for i, body in enumerate(excerpts):
            p._store.add_fact(body, entity="Meridian", ctx=p._ctx, importance=0.95 - i * 0.05, now=t0 + timedelta(minutes=i))

    def _setup_2hop(p: AstakosMemoryProvider, t0: datetime) -> None:
        p._store.add_fact(
            "Project Vortex is hosted on Atlas.", entity="Vortex", ctx=p._ctx, importance=0.9, now=t0,
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}],
        )
        p._store.add_fact(
            "Atlas uses gateway Cedar.", entity="Atlas", ctx=p._ctx, importance=0.6, now=t0,
            relationships=[{"predicate": "uses", "object": "Cedar"}],
        )
        p._store.add_fact("Gateway Cedar SSH port is 2222.", entity="Cedar", attribute="port", ctx=p._ctx, importance=0.6, now=t0)

    def _setup_distinct_ports(p: AstakosMemoryProvider, t0: datetime) -> None:
        p._store.add_fact("Server Atlas SSH port is 2222.", entity="Atlas", attribute="port", ctx=p._ctx, now=t0)
        p._store.add_fact("Server Atlas HTTP port is 8080.", entity="Atlas", attribute="port", ctx=p._ctx, now=t0 + timedelta(minutes=1))

    def _setup_distinct_episodes(p: AstakosMemoryProvider, t0: datetime) -> None:
        p._store.add_fact("Team meeting with Atlas ops scheduled on 2027-01-15 at 10:00.", entity="Atlas", memory_type="event", ctx=p._ctx, now=t0)
        p._store.add_fact("Team meeting with Atlas ops scheduled on 2027-01-22 at 10:00.", entity="Atlas", memory_type="event", ctx=p._ctx, now=t0 + timedelta(minutes=1))

    def _setup_distinct_followups(p: AstakosMemoryProvider, t0: datetime) -> None:
        p._store.add_fact(
            "Waiting for Alex reply on invoice INV-101.", entity="Alex", memory_type="fact",
            verification_state="user_confirmed", ctx=p._ctx, now=t0,
            structured_value={"followup_v1": {"category": "waiting_for_reply", "status": "pending", "responsibility": "owner", "episode_key": "inv-101"}},
        )
        p._store.add_fact(
            "Waiting for Alex reply on invoice INV-202.", entity="Alex", memory_type="fact",
            verification_state="user_confirmed", ctx=p._ctx, now=t0 + timedelta(minutes=1),
            structured_value={"followup_v1": {"category": "waiting_for_reply", "status": "pending", "responsibility": "owner", "episode_key": "inv-202"}},
        )

    def _setup_isolation(p: AstakosMemoryProvider, t0: datetime) -> None:
        p._store.add_fact("Server Atlas SSH port is 2222.", entity="Atlas", attribute="port", ctx=p._ctx, now=t0)
        foreign_ctx = p._ctx.with_turn(user_id="foreign-user", session_id="foreign-sess")
        p._store.add_fact("Server Atlas SSH port is 9999.", entity="Atlas", attribute="port", visibility="user_private", ctx=foreign_ctx, now=t0)
        tg_ctx = p._ctx.with_turn(origin_channel="telegram", caller_gsk="agent:main:telegram:dm:owner-bench")
        p._store.add_fact("Server Atlas Telegram secret port is 7777.", entity="Atlas", attribute="port", applicable_channel="telegram", ctx=tg_ctx, now=t0)

    return [
        {"name": "el_near_dup_native_curator", "lang": "el", "category": "dedup", "query": "Πώς προτιμάει τις απαντήσεις σε τεχνικά θέματα;", "setup_fn": _setup_greek_dup, "must_contain": ["σύντομες"], "must_not_contain": [], "max_lines": 1, "count_duplicates_if_gt": 1},
        {"name": "el_subsumed_backup", "lang": "el", "category": "dedup", "query": "Πότε και πώς τρέχει το backup του Cedar NAS;", "setup_fn": _setup_subsumed, "must_contain": ["Borg", "/mnt/vault", "03:45", "30 ημέρες"], "must_not_contain": [], "max_lines": 1, "count_duplicates_if_gt": 1},
        {"name": "en_older_1hop_port", "lang": "en", "category": "1hop", "query": "What SSH port is used for project Vortex?", "setup_fn": _setup_older_1hop, "must_contain": ["Vortex", "2222"], "must_not_contain": []},
        {"name": "grl_older_1hop_port", "lang": "grl", "category": "1hop", "query": "poia thira ssh exei to project Vortex?", "setup_fn": _setup_older_1hop, "must_contain": ["Vortex", "2222"], "must_not_contain": []},
        {"name": "en_broad_1hop_fanout", "lang": "en", "category": "fanout", "query": "How is project Vortex hosted and configured?", "setup_fn": _setup_broad_fanout, "must_contain": ["Vortex", "FastAPI"], "must_not_contain": [], "count_bridge_markers": ["Ubuntu 24.04", "64 GB ECC", "Frankfurt"], "max_expected_bridges": 1},
        {"name": "en_verbose_context_budget", "lang": "en", "category": "budget", "query": "How is Meridian ingress, storage, scheduler, observability, and CI/CD architecture designed?", "setup_fn": _setup_verbose, "must_contain": ["Meridian"], "must_not_contain": []},
        {"name": "en_2hop_chain", "lang": "en", "category": "2hop", "query": "What SSH port is used for project Vortex?", "setup_fn": _setup_2hop, "must_contain": ["2222"], "must_not_contain": []},
        {"name": "el_2hop_chain", "lang": "el", "category": "2hop", "query": "Ποια θύρα SSH χρησιμοποιείται για το project Vortex;", "setup_fn": _setup_2hop, "must_contain": ["2222"], "must_not_contain": []},
        {"name": "grl_2hop_chain", "lang": "grl", "category": "2hop", "query": "poia thira ssh xrisimopoieitai gia to project Vortex?", "setup_fn": _setup_2hop, "must_contain": ["2222"], "must_not_contain": []},
        {"name": "preserve_distinct_ports", "lang": "en", "category": "preservation", "query": "Which ports are open on server Atlas?", "setup_fn": _setup_distinct_ports, "must_contain": ["2222", "8080"], "must_not_contain": []},
        {"name": "preserve_distinct_episodes", "lang": "en", "category": "preservation", "query": "When are the Atlas ops team meetings?", "setup_fn": _setup_distinct_episodes, "must_contain": ["2027-01-15", "2027-01-22"], "must_not_contain": []},
        {"name": "preserve_distinct_followups", "lang": "en", "category": "preservation", "query": "What invoices am I waiting for from Alex?", "setup_fn": _setup_distinct_followups, "must_contain": ["INV-101", "INV-202"], "must_not_contain": []},
        {"name": "preserve_isolation_no_leaks", "lang": "en", "category": "security", "query": "What SSH port is configured on server Atlas?", "setup_fn": _setup_isolation, "must_contain": ["2222"], "must_not_contain": ["9999", "7777"]},
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2.1 recall relevance, context efficiency & explainability benchmark.")
    parser.add_argument("--cache-dir", default="", help="FastEmbed cache directory.")
    parser.add_argument("--json-out", default="", help="Optional path to write full JSON report.")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir) if args.cache_dir else (
        Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")) / "cache" / "fastembed"
    )
    with tempfile.TemporaryDirectory(prefix="astakos_p21_emb_") as emb_td:
        emb = FastEmbedMultilingualEmbedder(
            model_name=DEFAULT_MODEL,
            cache_dir=cache_dir,
            cache_db_path=Path(emb_td) / "embeddings_cache.db",
            local_files_only=True,
        )
        emb.embed_query("warmup")
        results = [_run_case(emb, **case) for case in build_cases()]

    latencies = [r["latency_ms"] for r in results]
    total_chars = sum(r["rendered_chars"] for r in results)
    summary = {
        "model": DEFAULT_MODEL,
        "token_estimate_method": "estimate_chars_div_4 (not tokenizer-exact)",
        "total_cases": len(results),
        "positive_cases_passed": sum(1 for r in results if r["hits_ok"]),
        "cases_fully_passed": sum(1 for r in results if r["ok"]),
        "preservation_passed": sum(1 for r in results if r["category"] == "preservation" and r["ok"]),
        "preservation_total": sum(1 for r in results if r["category"] == "preservation"),
        "forbidden_leaks": sum(len(r["leaks"]) for r in results),
        "duplicate_and_redundant_count": sum(r["dup_excess"] for r in results),
        "irrelevant_bridge_fanout_count": sum(r["bridge_excess"] for r in results),
        "total_rendered_chars": total_chars,
        "total_estimated_tokens_chars_div_4": round(total_chars / 4.0, 1),
        "p50_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(sorted(latencies)[min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))], 2),
        "explanation_coverage": round(sum(1 for r in results if r["rich_explanations"]) / len(results), 3),
        "cases": results,
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
