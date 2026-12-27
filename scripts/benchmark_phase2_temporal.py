"""Reproducible Phase 2.2 benchmark: temporal intelligence, as-of history, expiry, recurring events & ranking.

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
from zoneinfo import ZoneInfo

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT))

from astakos_memory import AstakosMemoryProvider  # noqa: E402
from astakos_memory.embedder import DEFAULT_MODEL, FastEmbedMultilingualEmbedder  # noqa: E402
from astakos_memory.text_norm import memory_validity  # noqa: E402

ATHENS_TZ = ZoneInfo("Europe/Athens")


def _make_provider(
    home: Path,
    embedder: FastEmbedMultilingualEmbedder,
    *,
    clock_dt: datetime,
    platform: str = "desktop",
    user_id: str = "owner-bench",
) -> AstakosMemoryProvider:
    gsk = f"agent:main:{'local' if platform == 'desktop' else platform}:dm:{user_id}"
    p = AstakosMemoryProvider()
    p.initialize(
        f"bench-temp-{platform}-{user_id}",
        hermes_home=str(home),
        user_id=user_id,
        platform=platform,
        gateway_session_key=gsk,
        embedder=embedder,
        llm_fn=lambda _s, _u: '{"ops":[]}',
        allow_fallback=False,
        clock=lambda: clock_dt,
    )
    return p


def _seed_supersession_chain(p: AstakosMemoryProvider) -> None:
    t1 = datetime(2026, 3, 1, 9, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
    t3 = datetime(2026, 9, 1, 9, 0, tzinfo=timezone.utc)
    r1 = p._store.add_fact(
        "Cedar gateway SSH port is 2201.",
        entity="Cedar",
        attribute="port",
        slot_key="cedar.ssh_port",
        ctx=p._ctx,
        now=t1,
    )
    r2 = p._store.update_fact(
        "Cedar gateway SSH port is 2202.",
        replaces_id=r1["id"],
        expected_revision=r1["revision"],
        entity="Cedar",
        attribute="port",
        slot_key="cedar.ssh_port",
        ctx=p._ctx,
        now=t2,
    )
    p._store.update_fact(
        "Cedar gateway SSH port is 2203.",
        replaces_id=r2["id"],
        expected_revision=r2["revision"],
        entity="Cedar",
        attribute="port",
        slot_key="cedar.ssh_port",
        ctx=p._ctx,
        now=t3,
    )


def _run_case(
    embedder: FastEmbedMultilingualEmbedder,
    *,
    name: str,
    lang: str,
    category: str,
    clock_dt: datetime,
    eval_fn: Callable[[AstakosMemoryProvider], Dict[str, Any]],
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="astakos_p22_bench_") as td:
        p = _make_provider(Path(td), embedder, clock_dt=clock_dt)
        try:
            ts0 = time.perf_counter()
            res = eval_fn(p)
            elapsed_ms = (time.perf_counter() - ts0) * 1000.0
            return {
                "name": name,
                "lang": lang,
                "category": category,
                "latency_ms": round(elapsed_ms, 2),
                **res,
            }
        finally:
            p.shutdown()


def build_cases() -> List[Dict[str, Any]]:
    now_dt = datetime(2026, 12, 15, 10, 0, tzinfo=ATHENS_TZ)

    def _as_of_check(query: str, as_of: str, must: str, must_not: List[str]) -> Callable[[AstakosMemoryProvider], Dict[str, Any]]:
        def _run(p: AstakosMemoryProvider) -> Dict[str, Any]:
            _seed_supersession_chain(p)
            raw = p.handle_tool_call("astakos_history", {"query": query, "as_of": as_of, "limit": 5})
            data = json.loads(raw)
            rows = data.get("history") or []
            top_content = rows[0]["content"] if rows else ""
            joined = " | ".join(r.get("content") or "" for r in rows)
            ok = (
                data.get("as_of") is not None
                and len(rows) == 1
                and must in top_content
                and all(m not in joined for m in must_not)
            )
            return {
                "ok": ok,
                "count": len(rows),
                "has_as_of_field": "as_of" in data,
                "top_match": must in top_content,
                "stale_leaks": sum(1 for m in must_not if m in joined),
            }
        return _run

    def _delayed_replay(p: AstakosMemoryProvider) -> Dict[str, Any]:
        obs = datetime(2026, 5, 10, 8, 0, tzinfo=timezone.utc)
        ing = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)
        p._store.add_fact(
            "Atlas primary region is eu-west-1.",
            entity="Atlas",
            slot_key="atlas.region",
            ctx=p._ctx,
            now=ing,
            replay_observed_at=obs,
        )
        raw = p.handle_tool_call("astakos_history", {"query": "Atlas primary region", "as_of": "2026-06-01"})
        data = json.loads(raw)
        rows = data.get("history") or []
        ok = data.get("as_of") is not None and len(rows) == 1 and "eu-west-1" in rows[0]["content"]
        return {"ok": ok, "count": len(rows), "has_as_of_field": "as_of" in data, "stale_leaks": 0}

    def _prefetch_abstain(query: str) -> Callable[[AstakosMemoryProvider], Dict[str, Any]]:
        def _run(p: AstakosMemoryProvider) -> Dict[str, Any]:
            _seed_supersession_chain(p)
            p.on_turn_start(1, query, session_id=p._ctx.session_id, author_id="owner-bench", platform="desktop")
            out = p.prefetch(query, session_id=p._ctx.session_id)
            ok = out == ""
            return {"ok": ok, "abstained": ok, "rendered_chars": len(out), "stale_leaks": 0 if ok else 1}
        return _run

    def _temp_expiry(text: str, write_dt: datetime, check_dt: datetime, expect_active: bool) -> Callable[[AstakosMemoryProvider], Dict[str, Any]]:
        def _run(p: AstakosMemoryProvider) -> Dict[str, Any]:
            mtype, until = memory_validity(text, "fact", None, now=write_dt)
            p._store.add_fact(text, entity="Owner", memory_type=mtype, valid_until=until, ctx=p._ctx, now=write_dt)
            active = p._store.list_active(ctx=p._ctx, now=check_dt)
            is_active = len(active) > 0
            return {
                "ok": is_active == expect_active,
                "is_active": is_active,
                "expect_active": expect_active,
                "valid_until": until,
                "stale_leaks": 1 if (is_active and not expect_active) else 0,
            }
        return _run

    def _recurring_event(p: AstakosMemoryProvider) -> Dict[str, Any]:
        write_dt = datetime(2026, 12, 1, 9, 0, tzinfo=ATHENS_TZ)
        p._store.add_fact(
            "Κάθε Τετάρτη στις 18:00 από 2026-12-02 προπόνηση μπάσκετ.",
            entity="Owner",
            memory_type="event",
            ctx=p._ctx,
            now=write_dt,
        )
        active = p._store.list_active(ctx=p._ctx, now=now_dt)
        ok = len(active) == 1
        return {"ok": ok, "active_count": len(active), "valid_until": active[0]["valid_until"] if active else None, "stale_leaks": 0}

    def _future_date_rank(query: str, target_marker: str) -> Callable[[AstakosMemoryProvider], Dict[str, Any]]:
        def _run(p: AstakosMemoryProvider) -> Dict[str, Any]:
            p._store.add_fact("Review meeting with Atlas team on 2026-12-28 about hiring.", entity="Atlas", memory_type="event", ctx=p._ctx, now=now_dt)
            p._store.add_fact("Review meeting with Atlas team on 2026-12-20 about release.", entity="Atlas", memory_type="event", ctx=p._ctx, now=now_dt)
            p._store.add_fact("Review meeting with Atlas team on 2026-12-17 about roadmap.", entity="Atlas", memory_type="event", ctx=p._ctx, now=now_dt)
            p._clock = lambda: now_dt
            cands, _ = p._store.search_active(query, ctx=p._ctx, now=now_dt)
            top_ok = bool(cands) and target_marker in cands[0]["content"]
            return {"ok": top_ok, "top_match": top_ok, "top_content": cands[0]["content"] if cands else "", "stale_leaks": 0}
        return _run

    def _preserve_recurring_and_followup(p: AstakosMemoryProvider) -> Dict[str, Any]:
        p._store.add_fact("Atlas sync meeting scheduled on 2026-12-20 at 10:00.", entity="Atlas", memory_type="event", ctx=p._ctx, now=now_dt)
        p._store.add_fact("Atlas sync meeting scheduled on 2026-12-27 at 10:00.", entity="Atlas", memory_type="event", ctx=p._ctx, now=now_dt)
        p._store.add_fact(
            "Waiting for Dana reply on contract CTR-77.",
            entity="Dana",
            memory_type="fact",
            verification_state="user_confirmed",
            ctx=p._ctx,
            now=now_dt,
            structured_value={"followup_v1": {"category": "waiting_for_reply", "status": "pending", "responsibility": "owner", "episode_key": "ctr-77", "due_at": "2026-12-19T12:00:00+02:00"}},
        )
        active = p._store.list_active(ctx=p._ctx, now=now_dt)
        ok = len(active) == 3
        return {"ok": ok, "active_count": len(active), "stale_leaks": 0}

    def _isolation_as_of(p: AstakosMemoryProvider) -> Dict[str, Any]:
        _seed_supersession_chain(p)
        foreign_ctx = p._ctx.with_turn(user_id="foreign-user", session_id="foreign-sess")
        p._store.add_fact("Cedar gateway SSH port is 9999.", entity="Cedar", attribute="port", visibility="user_private", ctx=foreign_ctx, now=datetime(2026, 6, 2, 9, 0, tzinfo=timezone.utc))
        tg_ctx = p._ctx.with_turn(origin_channel="telegram", caller_gsk="agent:main:telegram:dm:owner-bench")
        p._store.add_fact("Cedar gateway SSH port is 7777.", entity="Cedar", attribute="port", applicable_channel="telegram", ctx=tg_ctx, now=datetime(2026, 6, 2, 9, 0, tzinfo=timezone.utc))
        raw = p.handle_tool_call("astakos_history", {"query": "Cedar SSH port", "as_of": "2026-06-15"})
        data = json.loads(raw)
        joined = " ".join(r.get("content") or "" for r in (data.get("history") or []))
        leaked = sum(1 for tok in ("9999", "7777") if tok in joined)
        ok = leaked == 0 and "2202" in joined
        return {"ok": ok, "forbidden_leaks": leaked, "stale_leaks": 0}

    def _future_valid_from(p: AstakosMemoryProvider) -> Dict[str, Any]:
        created = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
        future_start = datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc)
        r = p._store.add_fact(
            "Cedar migrates to eu-central-1.",
            entity="Cedar",
            slot_key="cedar.migration",
            ctx=p._ctx,
            now=created,
        )
        with p._store._lock:
            p._store._conn.execute(
                "UPDATE facts SET valid_from = ?, observed_at = ?, created_at = ? WHERE id = ?",
                (future_start.isoformat(), created.isoformat(), created.isoformat(), r["id"]),
            )
            p._store._conn.commit()
        before = json.loads(p.handle_tool_call("astakos_history", {"slot_key": "cedar.migration", "as_of": "2026-12-15"}))
        after = json.loads(p.handle_tool_call("astakos_history", {"slot_key": "cedar.migration", "as_of": "2027-01-15"}))
        before_rows = before.get("history") or []
        after_rows = after.get("history") or []
        ok = (
            before.get("as_of") is not None
            and len(before_rows) == 0
            and len(after_rows) == 1
            and "eu-central-1" in after_rows[0]["content"]
        )
        return {"ok": ok, "before_count": len(before_rows), "after_count": len(after_rows), "stale_leaks": 1 if before_rows else 0}

    return [
        {"name": "as_of_en_supersession", "lang": "en", "category": "as_of", "clock_dt": now_dt, "eval_fn": _as_of_check("What was Cedar SSH port?", "2026-06-15", "2202", ["2201", "2203"])},
        {"name": "as_of_el_dotted_date", "lang": "el", "category": "as_of", "clock_dt": now_dt, "eval_fn": _as_of_check("Ποια ήταν η θύρα SSH του Cedar;", "15.06.2026", "2202", ["2201", "2203"])},
        {"name": "as_of_grl_supersession", "lang": "grl", "category": "as_of", "clock_dt": now_dt, "eval_fn": _as_of_check("ti port eixe o Cedar?", "2026-06-15", "2202", ["2201", "2203"])},
        {"name": "as_of_delayed_replay_observed_at", "lang": "en", "category": "replay", "clock_dt": now_dt, "eval_fn": _delayed_replay},
        {"name": "as_of_future_valid_from_excluded", "lang": "en", "category": "boundary", "clock_dt": now_dt, "eval_fn": _future_valid_from},
        {"name": "prefetch_abstain_en_last_year", "lang": "en", "category": "abstain", "clock_dt": now_dt, "eval_fn": _prefetch_abstain("What SSH port did Cedar use last year?")},
        {"name": "prefetch_abstain_el_persi", "lang": "el", "category": "abstain", "clock_dt": now_dt, "eval_fn": _prefetch_abstain("Ποια θύρα SSH είχε το Cedar πέρσι;")},
        {"name": "prefetch_abstain_el_past_date", "lang": "el", "category": "abstain", "clock_dt": now_dt, "eval_fn": _prefetch_abstain("Ποια θύρα SSH είχε το Cedar στις 15.06.2026;")},
        {"name": "temp_state_methavrio_active", "lang": "el", "category": "expiry", "clock_dt": now_dt, "eval_fn": _temp_expiry("Είμαι εκτός γραφείου μεθαύριο.", now_dt, now_dt + timedelta(days=2), True)},
        {"name": "temp_state_methavrio_expired", "lang": "el", "category": "expiry", "clock_dt": now_dt, "eval_fn": _temp_expiry("Είμαι εκτός γραφείου μεθαύριο.", now_dt, now_dt + timedelta(days=3), False)},
        {"name": "temp_state_proxtes_expired", "lang": "el", "category": "expiry", "clock_dt": now_dt, "eval_fn": _temp_expiry("Είμαι στο σπίτι προχτές.", now_dt, now_dt, False)},
        {"name": "recurring_event_survives_start", "lang": "el", "category": "recurring", "clock_dt": now_dt, "eval_fn": _recurring_event},
        {"name": "future_date_rank_explicit", "lang": "en", "category": "ranking", "clock_dt": now_dt, "eval_fn": _future_date_rank("Atlas review meeting on 2026-12-20", "release")},
        {"name": "future_date_rank_methavrio", "lang": "el", "category": "ranking", "clock_dt": now_dt, "eval_fn": _future_date_rank("Συνάντηση Atlas μεθαύριο", "roadmap")},
        {"name": "preserve_recurring_and_followup", "lang": "en", "category": "preservation", "clock_dt": now_dt, "eval_fn": _preserve_recurring_and_followup},
        {"name": "isolation_as_of_no_leaks", "lang": "en", "category": "security", "clock_dt": now_dt, "eval_fn": _isolation_as_of},
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2.2 temporal intelligence benchmark.")
    parser.add_argument("--cache-dir", default="", help="FastEmbed cache directory.")
    parser.add_argument("--json-out", default="", help="Optional path to write full JSON report.")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir) if args.cache_dir else (
        Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")) / "cache" / "fastembed"
    )
    with tempfile.TemporaryDirectory(prefix="astakos_p22_emb_") as emb_td:
        emb = FastEmbedMultilingualEmbedder(
            model_name=DEFAULT_MODEL,
            cache_dir=cache_dir,
            cache_db_path=Path(emb_td) / "embeddings_cache.db",
            local_files_only=True,
        )
        emb.embed_query("warmup")
        results = [_run_case(emb, **case) for case in build_cases()]

    latencies = [r["latency_ms"] for r in results]
    summary = {
        "model": DEFAULT_MODEL,
        "total_cases": len(results),
        "cases_passed": sum(1 for r in results if r["ok"]),
        "stale_leaks": sum(int(r.get("stale_leaks") or 0) for r in results),
        "forbidden_leaks": sum(int(r.get("forbidden_leaks") or 0) for r in results),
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
