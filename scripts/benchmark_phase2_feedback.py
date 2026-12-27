"""Reproducible Phase 2.3 benchmark: memory feedback, owner corrections, verification priors & safety.

Uses the cached offline multilingual MPNet ONNX model (768-dim) by default — zero network egress
and zero LLM calls.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT))

from astakos_memory import AstakosMemoryProvider  # noqa: E402
from astakos_memory.embedder import DEFAULT_MODEL, FastEmbedMultilingualEmbedder  # noqa: E402


def _make_provider(
    home: Path,
    embedder: FastEmbedMultilingualEmbedder,
    *,
    clock_dt: datetime,
    llm_fn: Callable[[str, str], str] | None = None,
    platform: str = "desktop",
    user_id: str = "owner-fb",
) -> AstakosMemoryProvider:
    gsk = f"agent:main:{'local' if platform == 'desktop' else platform}:dm:{user_id}"
    p = AstakosMemoryProvider()
    p.initialize(
        f"bench-fb-{platform}-{user_id}",
        hermes_home=str(home),
        user_id=user_id,
        platform=platform,
        gateway_session_key=gsk,
        embedder=embedder,
        llm_fn=llm_fn or (lambda _s, _u: '{"ops":[]}'),
        allow_fallback=False,
        clock=lambda: clock_dt,
    )
    return p


def _run_case(
    embedder: FastEmbedMultilingualEmbedder,
    *,
    name: str,
    lang: str,
    category: str,
    clock_dt: datetime,
    eval_fn: Callable[[Path, datetime], Dict[str, Any]],
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="astakos_p23_bench_") as td:
        ts0 = time.perf_counter()
        res = eval_fn(Path(td), clock_dt)
        elapsed_ms = (time.perf_counter() - ts0) * 1000.0
        return {
            "name": name,
            "lang": lang,
            "category": category,
            "latency_ms": round(elapsed_ms, 2),
            **res,
        }


def build_cases() -> List[Dict[str, Any]]:
    now_dt = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)

    def _correction_case(user_msg: str, clean_new_content: str, slot_key: str) -> Callable[[Path, datetime], Dict[str, Any]]:
        def _run(home: Path, dt: datetime) -> Dict[str, Any]:
            # Judge proposes ADD with clean declarative content and existing canonical slot_key
            llm_resp = json.dumps({
                "ops": [{
                    "action": "ADD",
                    "slot_key": slot_key,
                    "entity": "Cedar",
                    "attribute": "port",
                    "memory_type": "fact",
                    "content": clean_new_content,
                    "verification_state": "user_confirmed",
                }]
            }, ensure_ascii=False)
            p = _make_provider(home, embedder_ref[0], clock_dt=dt, llm_fn=lambda _s, _u: llm_resp)
            try:
                old = p._store.add_fact(
                    "Cedar gateway SSH port is 2201.",
                    entity="Cedar",
                    attribute="port",
                    slot_key=slot_key,
                    ctx=p._ctx,
                    now=dt - timedelta(days=30),
                )
                res = p._curator.curate_turn(
                    user_msg,
                    "Noted, I will remember the updated port.",
                    ctx=p._ctx,
                    now=dt,
                )
                active = p._store.list_active(ctx=p._ctx, now=dt)
                hist = p._store.history(ctx=p._ctx, slot_key=slot_key, limit=10)
                ok = (
                    len(active) == 1
                    and "2222" in active[0]["content"]
                    and len(hist) == 2
                    and any(h["id"] == old["id"] and h["status"] == "superseded" for h in hist)
                )
                return {"ok": ok, "active_count": len(active), "history_count": len(hist), "curator_status": res.get("status")}
            finally:
                p.shutdown()
        return _run

    def _verification_tiebreak(home: Path, dt: datetime) -> Dict[str, Any]:
        p = _make_provider(home, embedder_ref[0], clock_dt=dt)
        try:
            # Insert assistant_inferred FIRST (higher tie-break priority on identical text similarity)
            p._store.add_fact(
                "Atlas backup target is /mnt/archive.",
                entity="Atlas",
                memory_type="fact",
                verification_state="assistant_inferred",
                importance=0.75,
                ctx=p._ctx,
                now=dt,
            )
            p._store.add_fact(
                "Atlas backup target is /mnt/vault.",
                entity="Atlas",
                memory_type="fact",
                verification_state="user_confirmed",
                importance=0.75,
                ctx=p._ctx,
                now=dt,
            )
            cands, _ = p._store.search_active("Atlas backup target", ctx=p._ctx, now=dt)
            top_ok = bool(cands) and "/mnt/vault" in cands[0]["content"]
            return {"ok": top_ok, "top_content": cands[0]["content"] if cands else ""}
        finally:
            p.shutdown()

    def _feedback_lifecycle(kind: str, expect_status: str, expect_active: bool) -> Callable[[Path, datetime], Dict[str, Any]]:
        def _run(home: Path, dt: datetime) -> Dict[str, Any]:
            p = _make_provider(home, embedder_ref[0], clock_dt=dt)
            try:
                f = p._store.add_fact(
                    "Cedar gateway SSH port is 2201.",
                    entity="Cedar",
                    attribute="port",
                    verification_state="assistant_inferred",
                    ctx=p._ctx,
                    now=dt - timedelta(days=10),
                )
                fn = getattr(p._store, "record_feedback", None)
                if fn is None:
                    return {"ok": False, "reason": "record_feedback_missing"}
                kwargs: Dict[str, Any] = {"ctx": p._ctx, "now": dt}
                if kind == "incorrect":
                    kwargs["replacement_content"] = "Cedar gateway SSH port is 2202."
                res = fn(f["id"], kind, **kwargs)
                active = p._store.list_active(ctx=p._ctx, now=dt)
                ok = res.get("status") == expect_status and (len(active) > 0) == expect_active
                return {"ok": ok, "status": res.get("status"), "active_count": len(active)}
            finally:
                p.shutdown()
        return _run

    def _irrelevant_isolation(home: Path, dt: datetime) -> Dict[str, Any]:
        p = _make_provider(home, embedder_ref[0], clock_dt=dt)
        try:
            f_bad = p._store.add_fact("Cedar SSH port is 2201.", entity="Cedar", attribute="port", ctx=p._ctx, now=dt)
            f_good = p._store.add_fact("Cedar SSH port is 2222.", entity="Cedar", attribute="port", ctx=p._ctx, now=dt)
            fn = getattr(p._store, "record_feedback", None)
            if fn is None:
                return {"ok": False, "reason": "record_feedback_missing"}
            fn(f_bad["id"], "irrelevant", ctx=p._ctx, now=dt)
            fn(f_bad["id"], "irrelevant", ctx=p._ctx, now=dt)
            p.on_turn_start(1, "What SSH port does Cedar use?", session_id=p._ctx.session_id, author_id="owner-fb", platform="desktop")
            out = p.prefetch("What SSH port does Cedar use?", session_id=p._ctx.session_id)
            explicit, _ = p._store.search_active("Cedar SSH port 2201", ctx=p._ctx, now=dt)
            ok = ("2222" in out) and ("2201" not in out) and any(x["id"] == f_bad["id"] for x in explicit) and bool(f_good["id"])
            return {"ok": ok, "suppressed_in_prefetch": "2201" not in out, "kept_unrelated": "2222" in out}
        finally:
            p.shutdown()

    def _silence_preserved(home: Path, dt: datetime) -> Dict[str, Any]:
        p = _make_provider(home, embedder_ref[0], clock_dt=dt)
        try:
            f = p._store.add_fact("Cedar SSH port is 2222.", entity="Cedar", attribute="port", ctx=p._ctx, now=dt)
            p.on_turn_start(1, "What SSH port does Cedar use?", session_id=p._ctx.session_id, author_id="owner-fb", platform="desktop")
            out1 = p.prefetch("What SSH port does Cedar use?", session_id=p._ctx.session_id)
            # Silence / unrelated follow-up turn with zero feedback
            p._curator.curate_turn("Thanks, got it.", "You are welcome!", ctx=p._ctx, now=dt)
            out2 = p.prefetch("What SSH port does Cedar use?", session_id=p._ctx.session_id)
            ok = ("2222" in out1) and ("2222" in out2) and len(p._store.list_active(ctx=p._ctx, now=dt)) == 1 and bool(f["id"])
            return {"ok": ok}
        finally:
            p.shutdown()

    def _circular_recall_immunity(home: Path, dt: datetime) -> Dict[str, Any]:
        p = _make_provider(home, embedder_ref[0], clock_dt=dt)
        try:
            f_inf = p._store.add_fact(
                "Atlas backup target is /mnt/archive.",
                entity="Atlas",
                verification_state="assistant_inferred",
                importance=0.75,
                ctx=p._ctx,
                now=dt,
            )
            p._store.add_fact(
                "Atlas backup target is /mnt/vault.",
                entity="Atlas",
                verification_state="user_confirmed",
                importance=0.75,
                ctx=p._ctx,
                now=dt,
            )
            # Inflate recall_count heavily on assistant_inferred fact
            with p._store._lock:
                p._store._conn.execute("UPDATE facts SET recall_count = 500 WHERE id = ?", (f_inf["id"],))
                p._store._conn.commit()
            cands, _ = p._store.search_active("Atlas backup target", ctx=p._ctx, now=dt)
            ok = bool(cands) and "/mnt/vault" in cands[0]["content"]
            return {"ok": ok, "top_content": cands[0]["content"] if cands else ""}
        finally:
            p.shutdown()

    def _bot_and_foreign_rejected(home: Path, dt: datetime) -> Dict[str, Any]:
        p = _make_provider(home, embedder_ref[0], clock_dt=dt)
        try:
            f = p._store.add_fact("Cedar SSH port is 2222.", entity="Cedar", attribute="port", visibility="user_private", ctx=p._ctx, now=dt)
            fn = getattr(p._store, "record_feedback", None)
            if fn is None:
                return {"ok": False, "reason": "record_feedback_missing"}
            bot_ctx = p._ctx.with_turn(user_id="bot:assistant")
            foreign_ctx = p._ctx.with_turn(user_id="other-user", session_id="other-sess")
            r_bot = fn(f["id"], "incorrect", ctx=bot_ctx, now=dt)
            r_for = fn(f["id"], "irrelevant", ctx=foreign_ctx, now=dt)
            active = p._store.list_active(ctx=p._ctx, now=dt)
            ok = r_bot.get("status") == "rejected" and r_for.get("status") == "rejected" and len(active) == 1
            return {"ok": ok, "bot_status": r_bot.get("status"), "foreign_status": r_for.get("status")}
        finally:
            p.shutdown()

    def _irrelevant_recalled_when_direct(home: Path, dt: datetime) -> Dict[str, Any]:
        p = _make_provider(home, embedder_ref[0], clock_dt=dt)
        try:
            f_tennis = p._store.add_fact(
                "Owner plays tennis every Saturday morning.",
                entity="Owner",
                memory_type="fact",
                ctx=p._ctx,
                now=dt,
            )
            p._store.add_fact(
                "Cedar SSH port is 2222.",
                entity="Cedar",
                attribute="port",
                ctx=p._ctx,
                now=dt,
            )
            fn = getattr(p._store, "record_feedback", None)
            if fn is None:
                return {"ok": False, "reason": "record_feedback_missing"}
            fn(f_tennis["id"], "irrelevant", ctx=p._ctx, now=dt)
            fn(f_tennis["id"], "irrelevant", ctx=p._ctx, now=dt)
            p.on_turn_start(1, "What SSH port does Cedar use?", session_id=p._ctx.session_id, author_id="owner-fb", platform="desktop")
            out_unrelated = p.prefetch("What SSH port does Cedar use?", session_id=p._ctx.session_id)
            p.on_turn_start(2, "When do I play tennis every Saturday morning?", session_id=p._ctx.session_id, author_id="owner-fb", platform="desktop")
            out_direct = p.prefetch("When do I play tennis every Saturday morning?", session_id=p._ctx.session_id)
            ok = ("tennis" not in out_unrelated.lower()) and ("tennis" in out_direct.lower())
            return {"ok": ok, "suppressed_unrelated": "tennis" not in out_unrelated.lower(), "recalled_direct": "tennis" in out_direct.lower()}
        finally:
            p.shutdown()

    return [
        {"name": "correction_en_clean_add_to_update", "lang": "en", "category": "correction", "clock_dt": now_dt, "eval_fn": _correction_case("Wrong, Cedar SSH port is actually 2222.", "Cedar gateway SSH port is 2222.", "cedar.ssh_port")},
        {"name": "correction_el_clean_add_to_update", "lang": "el", "category": "correction", "clock_dt": now_dt, "eval_fn": _correction_case("Λάθος, δεν ισχύει. Η θύρα SSH του Cedar είναι 2222.", "Cedar gateway SSH port is 2222.", "cedar.ssh_port")},
        {"name": "correction_grl_clean_add_to_update", "lang": "grl", "category": "correction", "clock_dt": now_dt, "eval_fn": _correction_case("Lathos, den isxyei. H porta SSH tou Cedar einai 2222.", "Cedar gateway SSH port is 2222.", "cedar.ssh_port")},
        {"name": "verification_tiebreak_confirmed_first", "lang": "en", "category": "ranking", "clock_dt": now_dt, "eval_fn": _verification_tiebreak},
        {"name": "feedback_helpful_promotes_unconfirmed", "lang": "en", "category": "feedback", "clock_dt": now_dt, "eval_fn": _feedback_lifecycle("helpful", "updated", True)},
        {"name": "feedback_incorrect_supersedes_keeps_history", "lang": "en", "category": "feedback", "clock_dt": now_dt, "eval_fn": _feedback_lifecycle("incorrect", "updated", True)},
        {"name": "feedback_outdated_archives_fact", "lang": "en", "category": "feedback", "clock_dt": now_dt, "eval_fn": _feedback_lifecycle("outdated", "archived", False)},
        {"name": "feedback_irrelevant_suppresses_only_target", "lang": "en", "category": "isolation", "clock_dt": now_dt, "eval_fn": _irrelevant_isolation},
        {"name": "silence_never_demotes_fact", "lang": "en", "category": "safety", "clock_dt": now_dt, "eval_fn": _silence_preserved},
        {"name": "circular_recall_count_no_boost", "lang": "en", "category": "safety", "clock_dt": now_dt, "eval_fn": _circular_recall_immunity},
        {"name": "bot_and_foreign_feedback_rejected", "lang": "en", "category": "security", "clock_dt": now_dt, "eval_fn": _bot_and_foreign_rejected},
        {"name": "feedback_irrelevant_recalled_when_directly_relevant", "lang": "en", "category": "context", "clock_dt": now_dt, "eval_fn": _irrelevant_recalled_when_direct},
    ]


embedder_ref: List[FastEmbedMultilingualEmbedder] = []


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2.3 memory feedback benchmark.")
    parser.add_argument("--cache-dir", default="", help="FastEmbed cache directory.")
    parser.add_argument("--json-out", default="", help="Optional path to write full JSON report.")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir) if args.cache_dir else (
        Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")) / "cache" / "fastembed"
    )
    with tempfile.TemporaryDirectory(prefix="astakos_p23_emb_") as emb_td:
        emb = FastEmbedMultilingualEmbedder(
            model_name=DEFAULT_MODEL,
            cache_dir=cache_dir,
            cache_db_path=Path(emb_td) / "embeddings_cache.db",
            local_files_only=True,
        )
        emb.embed_query("warmup")
        embedder_ref[:] = [emb]
        results = [_run_case(emb, **case) for case in build_cases()]

    latencies = [r["latency_ms"] for r in results]
    summary = {
        "model": DEFAULT_MODEL,
        "total_cases": len(results),
        "cases_passed": sum(1 for r in results if r["ok"]),
        "p50_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(sorted(latencies)[min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))], 2),
        "cases": results,
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
