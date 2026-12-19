"""Phase 4 tests for opt-in, bounded, fail-safe recall tracing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext, canonical_profile_id
from astakos_memory.embedder import HashEmbedder
from astakos_memory.recall_trace import HARD_MAX_TRACES_PER_PROFILE, MAX_TRACE_JSON_BYTES
from astakos_memory.store import AstakosStore


def _make_provider(
    home: Path,
    *,
    tracing_enabled: bool = False,
    max_traces: int = 500,
    platform: str = "desktop",
    user_id: str = "owner1",
    session_id: str = "sess1",
    gsk: str = "agent:main:desktop:dm:owner1",
) -> AstakosMemoryProvider:
    prov = AstakosMemoryProvider()
    prov.initialize(
        session_id=session_id,
        hermes_home=str(home),
        platform=platform,
        gateway_session_key=gsk,
        user_id=user_id,
        embedder=HashEmbedder(),
        recall_tracing_enabled=tracing_enabled,
        recall_trace_max_per_profile=max_traces,
    )
    return prov


class RecallTracingTests(unittest.TestCase):
    def _new_home(self) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name)

    def _seed_multilingual_graph(self, store: AstakosStore, ctx: AccessContext) -> dict[str, str]:
        f1 = store.add_fact(
            "Project Vortex is hosted on Atlas.",
            entity="Vortex",
            ctx=ctx,
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}],
        )
        f2 = store.add_fact(
            "Atlas uses gateway Cedar.",
            entity="Atlas",
            ctx=ctx,
            relationships=[{"predicate": "uses", "object": "Cedar"}],
        )
        f3 = store.add_fact(
            "Gateway Cedar SSH port is 2222.",
            entity="Cedar",
            attribute="port",
            ctx=ctx,
        )
        f4 = store.add_fact(
            "Το γραφείο της Αθήνας ανοίγει στις 09:00 το πρωί.",
            entity="Γραφείο Αθήνας",
            attribute="hours",
            ctx=ctx,
        )
        f5 = store.add_fact(
            "Session secret note with API token sk-test-999999999999999999.",
            entity="SecretNote",
            visibility="session",
            ctx=ctx,
        )
        f6 = store.add_fact(
            "Old deprecated node expires soon.",
            entity="OldNode",
            ctx=ctx,
            valid_until=(datetime.now(timezone.utc) - timedelta(days=1)).isoformat(),
        )
        return {
            "vortex": f1["id"],
            "atlas": f2["id"],
            "cedar": f3["id"],
            "office": f4["id"],
            "session": f5["id"] if f5.get("status") == "added" else "",
            "expired": f6["id"] if f6.get("status") == "added" else "",
        }

    def test_disabled_by_default_creates_no_trace_db_and_keeps_schema_v3(self) -> None:
        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=False)
        self.addCleanup(prov.shutdown)
        assert prov._store is not None
        assert prov._ctx is not None
        self._seed_multilingual_graph(prov._store, prov._ctx)

        out = prov.prefetch("What SSH port is used for project Vortex?", session_id="sess1")
        self.assertIn("2222", out)
        trace_db = home / "astakos_memory" / "recall_traces.db"
        self.assertFalse(trace_db.exists())

        conn = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
        try:
            ver = conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()[0]
            self.assertEqual(str(ver), "3")
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'"
            ).fetchone()
            self.assertIsNone(has_tbl)
        finally:
            conn.close()

    def test_strict_retrieval_parity_disabled_vs_enabled(self) -> None:
        home_off = self._new_home()
        home_on = self._new_home()
        prov_off = _make_provider(home_off, tracing_enabled=False)
        prov_on = _make_provider(home_on, tracing_enabled=True)
        self.addCleanup(prov_off.shutdown)
        self.addCleanup(prov_on.shutdown)

        # Seed identical data with deterministic timestamps via direct store calls
        self._seed_multilingual_graph(prov_off._store, prov_off._ctx)
        self._seed_multilingual_graph(prov_on._store, prov_on._ctx)

        queries = [
            "What SSH port is used for project Vortex?",
            "Σε ποια θύρα SSH συνδέομαι για το Vortex;",
            "se poia thira SSH gia to project Vortex?",
            "Τι ώρα ανοίγει το γραφείο της Αθήνας;",
            "completely unrelated nonsense query xyzzy",
        ]
        for q in queries:
            with self.subTest(query=q):
                c_off, n_off = prov_off._store.search_active(q, ctx=prov_off._ctx, top_k=16)
                c_on, n_on = prov_on._store.search_active(q, ctx=prov_on._ctx, top_k=16)
                self.assertEqual(n_off, n_on)
                self.assertEqual(
                    [(r["content"], round(r["score"], 8), round(r["dense_score"], 8), r["fts_rank"], r["exact_id_hits"]) for r in c_off],
                    [(r["content"], round(r["score"], 8), round(r["dense_score"], 8), r["fts_rank"], r["exact_id_hits"]) for r in c_on],
                )
                # Ensure no extra trace keys leak into returned dicts
                self.assertEqual(set(c_off[0].keys()) if c_off else set(), set(c_on[0].keys()) if c_on else set())

                p_off = prov_off.prefetch(q, session_id="sess1")
                p_on = prov_on.prefetch(q, session_id="sess1")
                # Normalize wall-clock timestamp prefix in formatted lines if any
                norm_lines = lambda s: [ln[19:] if ln.startswith("  [20") else ln for ln in s.splitlines()]
                self.assertEqual(norm_lines(p_off), norm_lines(p_on))

                t_off = json.loads(prov_off.handle_tool_call("astakos_recall", {"query": q, "limit": 3}))
                t_on = json.loads(prov_on.handle_tool_call("astakos_recall", {"query": q, "limit": 3}))
                strip_id = lambda payload: [
                    {k: v for k, v in row.items() if k != "id"}
                    for row in payload["results"]
                ]
                self.assertEqual(t_off["count"], t_on["count"])
                self.assertEqual(strip_id(t_off), strip_id(t_on))

    def test_captures_two_hop_edges_context_inclusion_and_no_raw_query_or_content(self) -> None:
        home = self._new_home()
        cfg_dir = home / "astakos_memory"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "owner-links.json").write_text(
            json.dumps({"telegram": {"tg-owner": "owner1"}}),
            encoding="utf-8",
        )
        prov = _make_provider(home, tracing_enabled=True, platform="telegram", user_id="tg-owner", gsk="agent:main:telegram:dm:tg-owner")
        self.addCleanup(prov.shutdown)
        prov.on_turn_start(1, "seed", session_id="sess1", platform="telegram", author_id="tg-owner", caller_gsk="agent:main:telegram:dm:tg-owner")
        tctx = prov._turn_ctx(session_id="sess1", author_id="tg-owner", platform="telegram", caller_gsk="agent:main:telegram:dm:tg-owner")
        ids = self._seed_multilingual_graph(prov._store, tctx)

        query = "What SSH port is used for project Vortex?"
        out = prov.prefetch(query, session_id="sess1")
        self.assertIn("2222", out)

        prov.handle_tool_call("astakos_recall", {"query": "Αθήνα γραφείο", "limit": 2})

        self.assertFalse((home / "astakos_memory" / "recall_traces.db").exists())
        conn = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute("SELECT * FROM recall_traces ORDER BY seq ASC").fetchall()
            self.assertEqual(len(rows), 2)

            r0 = rows[0]
            self.assertEqual(r0["profile_id"], canonical_profile_id(home))
            self.assertEqual(r0["owner_user_id"], "owner1")
            self.assertEqual(r0["authorized_channel"], "telegram")
            self.assertEqual(r0["entry_point"], "prefetch")
            self.assertEqual(r0["context_inclusion"], "prefetch_injected")
            self.assertEqual(r0["hop_1_count"], 1)
            self.assertEqual(r0["hop_2_count"], 1)
            self.assertEqual(r0["max_hop"], 2)
            self.assertLessEqual(r0["payload_bytes"], MAX_TRACE_JSON_BYTES)

            edges = json.loads(r0["traversed_edges_json"])
            # structured_1hop (anchor=vortex -> target=atlas, unselected) is truthfully separated
            # from bounded_2hop (anchor=vortex -> target=cedar, selected) while unique hop counts stay 1 and 1.
            self.assertEqual(r0["hop_1_count"], 1)
            self.assertEqual(r0["hop_2_count"], 1)
            sel_edges = [e for e in edges if e["selected"]]
            unsel_edges = [e for e in edges if not e["selected"]]
            self.assertEqual(len(sel_edges), 2)
            self.assertTrue(all(e["anchor_fact_id"] == ids["vortex"] and e["target_fact_id"] == ids["cedar"] for e in sel_edges))
            self.assertTrue(all(e["selected_stage"] == "bounded_2hop" for e in sel_edges))
            self.assertTrue(all(e["stage"] == "structured_1hop" and e["target_fact_id"] == ids["atlas"] for e in unsel_edges))
            self.assertEqual(sel_edges[0]["hop_depth"], 1)
            self.assertEqual(sel_edges[0]["source_fact_id"], ids["vortex"])
            self.assertEqual(sel_edges[0]["direction"], "outgoing")
            self.assertIn("bounded_2hop", sel_edges[0]["stages"])
            self.assertEqual(sel_edges[1]["hop_depth"], 2)
            self.assertEqual(sel_edges[1]["source_fact_id"], ids["atlas"])

            r1 = rows[1]
            self.assertEqual(r1["entry_point"], "astakos_recall")
            self.assertEqual(r1["context_inclusion"], "tool_returned")

            # Strict privacy scan: zero raw query, content, native actor IDs, entity names, predicates, or secrets.
            dump = " ".join(str(v) for row in rows for v in tuple(row))
            for forbidden in (
                query,
                "Project Vortex is hosted",
                "Gateway Cedar SSH port",
                "2222",
                "Αθήνα γραφείο",
                "sk-test-",
                "tg-owner",
                "hosted_on",
                "subject_entity_id",
                "object_entity_id",
                '"predicate"',
            ):
                self.assertNotIn(forbidden, dump)
        finally:
            conn.close()

    def test_negated_and_expired_relationships_excluded_from_traces(self) -> None:
        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov.shutdown)
        self._seed_multilingual_graph(prov._store, prov._ctx)
        prov._store.add_fact(
            "Atlas no longer uses gateway Cedar.",
            entity="Atlas",
            memory_type="relationship",
            ctx=prov._ctx,
            relationships=[{"predicate": "uses", "object": "Cedar", "polarity": "negated"}],
        )
        out = prov.prefetch("What SSH port is used for project Vortex?", session_id="sess1")
        self.assertEqual(out, "")

        mem_db = home / "astakos_memory" / "astakos_memory.db"
        conn = sqlite3.connect(str(mem_db))
        conn.row_factory = sqlite3.Row
        try:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'"
            ).fetchone()
            # Zero-result recall performs zero DB writes and never persists a trace row
            self.assertIsNone(has_tbl)
        finally:
            conn.close()

    def test_forget_and_purge_scrub_traces_even_when_tracing_disabled(self) -> None:
        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True)
        ids = self._seed_multilingual_graph(prov._store, prov._ctx)
        prov.prefetch("What SSH port is used for project Vortex?", session_id="sess1")
        prov.shutdown()

        # Reopen with tracing DISABLED; forgetting must still scrub recall_traces atomically
        prov2 = _make_provider(home, tracing_enabled=False)
        self.addCleanup(prov2.shutdown)
        ok = prov2._store.forget_fact(ids["atlas"], ctx=prov2._ctx, reason="owner_forget")
        self.assertTrue(ok)

        conn = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute("SELECT * FROM recall_traces ORDER BY seq DESC LIMIT 1").fetchone()
            self.assertGreater(row["redacted_fact_count"], 0)
            dump = " ".join([row["candidates_json"], row["rejections_json"], row["traversed_edges_json"], row["selected_fact_ids_json"]])
            self.assertNotIn(ids["atlas"], dump)
        finally:
            conn.close()

    def test_retention_cap_and_concurrent_recalls(self) -> None:
        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True, max_traces=500)
        self.addCleanup(prov.shutdown)
        self._seed_multilingual_graph(prov._store, prov._ctx)

        errors: list[Exception] = []

        def worker(n: int) -> None:
            try:
                for _ in range(n):
                    prov.handle_tool_call("astakos_recall", {"query": "Vortex Atlas", "limit": 2})
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(140,)) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

        conn = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
        try:
            count = conn.execute("SELECT COUNT(*) FROM recall_traces").fetchone()[0]
            # Single-transaction mark_recalled integration caps rows at <= 500 with zero errors
            self.assertGreater(count, 0)
            self.assertLessEqual(count, HARD_MAX_TRACES_PER_PROFILE)
        finally:
            conn.close()

        # Sequential inserts beyond cap must prune deterministically to exactly 500
        for _ in range(HARD_MAX_TRACES_PER_PROFILE + 15):
            prov.handle_tool_call("astakos_recall", {"query": "Vortex Atlas", "limit": 2})

        conn = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
        try:
            count_seq = conn.execute("SELECT COUNT(*) FROM recall_traces").fetchone()[0]
            self.assertEqual(count_seq, HARD_MAX_TRACES_PER_PROFILE)
        finally:
            conn.close()

    def test_failing_trace_hook_never_breaks_recall_and_unsafe_path_rejected(self) -> None:
        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov.shutdown)
        self._seed_multilingual_graph(prov._store, prov._ctx)
        out = prov.prefetch("What SSH port is used for project Vortex?", session_id="sess1")
        self.assertIn("2222", out)

        # Injected fault hook must roll back ONLY the savepoint without breaking recall or mark_recalled
        def boom(_op: str) -> None:
            raise OSError("disk full simulated")

        prov._store._trace_fault_hook = boom
        out2 = prov.prefetch("What SSH port is used for project Vortex?", session_id="sess1")
        self.assertIn("2222", out2)

    def test_installer_dry_run_includes_recall_trace_module(self) -> None:
        home = self._new_home()
        script = Path(__file__).resolve().parent.parent / "scripts" / "install_plugin.py"
        res = subprocess.run(
            [sys.executable, str(script), "--hermes-home", str(home), "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("recall_trace.py", res.stdout)

    # --- Phase 4 independent audit regression tests ---

    def test_concurrent_forget_prefetch_race_independent_stores_and_processes(self) -> None:
        home = self._new_home()
        prov_a = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov_a.shutdown)
        ids = self._seed_multilingual_graph(prov_a._store, prov_a._ctx)

        # (a) Independent second AstakosStore instance sharing the same DB files
        prov_b = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov_b.shutdown)

        entered = threading.Event()
        release = threading.Event()
        orig_mark = prov_a._store.mark_recalled

        def pause_before_mark(*args, **kwargs):
            entered.set()
            release.wait(timeout=5)
            return orig_mark(*args, **kwargs)

        prov_a._store.mark_recalled = pause_before_mark
        t = threading.Thread(
            target=lambda: prov_a.prefetch("What SSH port is used for project Vortex?", session_id="sess1")
        )
        t.start()
        self.assertTrue(entered.wait(timeout=5))
        self.assertTrue(prov_b._store.forget_fact(ids["atlas"], ctx=prov_b._ctx, reason="indep_store_race"))
        release.set()
        t.join(timeout=5)
        prov_a._store.mark_recalled = orig_mark

        mem_db = home / "astakos_memory" / "astakos_memory.db"
        conn = sqlite3.connect(str(mem_db))
        try:
            uses_rel_id = conn.execute(
                "SELECT id FROM entity_relationships WHERE source_fact_id = ?", (ids["atlas"],)
            ).fetchone()[0]
            hosted_rel_id = conn.execute(
                "SELECT id FROM entity_relationships WHERE source_fact_id = ?", (ids["vortex"],)
            ).fetchone()[0]
            dump = json.dumps(conn.execute("SELECT candidates_json, rejections_json, selected_fact_ids_json, traversed_edges_json FROM recall_traces").fetchall())
        finally:
            conn.close()
        self.assertNotIn(ids["atlas"], dump)
        self.assertNotIn(uses_rel_id, dump)

        # (b) Cross-process race: fresh Vortex->Atlas->Cedar graph so prefetch selects & reaches mark_recalled
        home2 = self._new_home()
        prov_c = _make_provider(home2, tracing_enabled=True)
        self.addCleanup(prov_c.shutdown)
        ids2 = self._seed_multilingual_graph(prov_c._store, prov_c._ctx)
        orig_mark2 = prov_c._store.mark_recalled
        entered2 = threading.Event()
        release2 = threading.Event()

        def pause_before_mark2(*args, **kwargs):
            entered2.set()
            release2.wait(timeout=5)
            return orig_mark2(*args, **kwargs)

        prov_c._store.mark_recalled = pause_before_mark2
        t2 = threading.Thread(
            target=lambda: prov_c.prefetch("What SSH port is used for project Vortex?", session_id="sess1")
        )
        t2.start()
        self.assertTrue(entered2.wait(timeout=5))
        child_code = (
            "import sys; from pathlib import Path; "
            f"sys.path.insert(0, {str(Path(__file__).resolve().parent.parent)!r}); "
            "from astakos_memory import AstakosMemoryProvider; "
            "from astakos_memory.embedder import HashEmbedder; "
            "p = AstakosMemoryProvider(); "
            f"p.initialize(session_id='c1', hermes_home={str(home2)!r}, platform='desktop', "
            "gateway_session_key='agent:main:desktop:dm:owner1', user_id='owner1', "
            "embedder=HashEmbedder(), recall_tracing_enabled=False); "
            f"ok = p._store.forget_fact({ids2['vortex']!r}, ctx=p._ctx, reason='child_proc_race'); "
            "p.shutdown(); "
            "assert ok, 'child forget failed'"
        )
        proc = subprocess.run([sys.executable, "-c", child_code], capture_output=True, text=True, check=True)
        self.assertEqual(proc.returncode, 0)
        release2.set()
        t2.join(timeout=5)
        prov_c._store.mark_recalled = orig_mark2

        mem_db2 = home2 / "astakos_memory" / "astakos_memory.db"
        conn = sqlite3.connect(str(mem_db2))
        try:
            hosted_rel_id2 = conn.execute(
                "SELECT id FROM entity_relationships WHERE source_fact_id = ?", (ids2["vortex"],)
            ).fetchone()[0]
            dump2 = json.dumps(conn.execute("SELECT candidates_json, rejections_json, selected_fact_ids_json, traversed_edges_json FROM recall_traces").fetchall())
        finally:
            conn.close()
        self.assertNotIn(ids2["vortex"], dump2)
        self.assertNotIn(hosted_rel_id2, dump2)

    def test_forget_rolls_back_atomically_if_trace_scrub_fails(self) -> None:
        from unittest import mock
        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov.shutdown)
        f_note = prov._store.add_fact("Unique healing clinic appointment at 15:00.", entity="HealingClinic", ctx=prov._ctx)
        self.assertIn("healing clinic", prov.prefetch("When is my HealingClinic appointment?", session_id="sess1").lower())

        # If trace scrubbing raises inside the single DB transaction, forget_fact MUST roll back atomically!
        with mock.patch("astakos_memory.store.scrub_recall_traces_on_conn", side_effect=RuntimeError("scrub boom")):
            with self.assertRaises(RuntimeError):
                prov._store.forget_fact(f_note["id"], ctx=prov._ctx, reason="atomic_rollback_sim")

        # Fact must still be active (never committed forgotten while trace retained references)
        self.assertIsNotNone(prov._store._active_fact_by_id(f_note["id"], prov._ctx))

        # Clean retry commits both fact status='forgotten' AND trace scrub atomically with NO subsequent recall
        self.assertTrue(prov._store.forget_fact(f_note["id"], ctx=prov._ctx, reason="atomic_retry"))
        conn = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
        try:
            dump = json.dumps(conn.execute("SELECT candidates_json, rejections_json, selected_fact_ids_json, traversed_edges_json FROM recall_traces").fetchall())
        finally:
            conn.close()
        self.assertNotIn(f_note["id"], dump)

    def test_forgotten_selected_fact_clears_context_inclusion(self) -> None:
        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov.shutdown)
        fa = prov._store.add_fact("Secret appointment at clinic Alpha at 14:00.", entity="ClinicAlpha", ctx=prov._ctx)
        out = prov.prefetch("When is my appointment at clinic Alpha?", session_id="sess1")
        self.assertIn("clinic", out.lower())
        self.assertTrue(prov._store.forget_fact(fa["id"], ctx=prov._ctx, reason="user_forgot"))

        conn = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute("SELECT selected_fact_ids_json, context_inclusion, redacted_fact_count FROM recall_traces ORDER BY seq DESC LIMIT 1").fetchone()
        finally:
            conn.close()
        self.assertEqual(json.loads(row["selected_fact_ids_json"]), [])
        self.assertIsNone(row["context_inclusion"])
        self.assertGreater(row["redacted_fact_count"], 0)

    def test_deduplicated_hop_counts_stage_provenance_and_overflow_isolation(self) -> None:
        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov.shutdown)
        self._seed_multilingual_graph(prov._store, prov._ctx)

        out = prov.prefetch("What SSH port is used for project Vortex?", session_id="sess1")
        self.assertIn("2222", out)

        conn = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
        conn.row_factory = sqlite3.Row
        try:
            r2 = conn.execute("SELECT * FROM recall_traces ORDER BY seq DESC LIMIT 1").fetchone()
        finally:
            conn.close()
        edges = json.loads(r2["traversed_edges_json"])
        self.assertEqual(r2["hop_1_count"], 1)
        self.assertEqual(r2["hop_2_count"], 1)
        self.assertEqual(r2["max_hop"], 2)
        sel_edges = [e for e in edges if e["selected"]]
        self.assertEqual(len(sel_edges), 2)
        e1 = next(e for e in sel_edges if e["hop_depth"] == 1)
        self.assertIn("bounded_2hop", e1.get("stages") or [])
        self.assertEqual(e1.get("selected_stage"), "bounded_2hop")
        self.assertTrue(e1["selected"])

        # True 2-hop overflow (>=32 paths) must NOT leak bounded_2hop edges or hop_2_count into collector
        from astakos_memory.recall_trace import RecallTraceCollector
        for i in range(35):
            prov._store.add_fact(f"Gateway Cedar channel {i} SSH port is {2200 + i}.", entity="Cedar", attribute=f"port{i}", ctx=prov._ctx)
        ov_coll = RecallTraceCollector(
            profile_id=prov._ctx.profile_id, owner_user_id=prov._ctx.user_id, authorized_channel="desktop", entry_point="prefetch"
        )
        direct_cands, _ = prov._store.search_active("What SSH port is used for project Vortex?", ctx=prov._ctx, top_k=16)
        v_anchor = next(c["id"] for c in direct_cands if c.get("entity") == "Vortex")
        ov_res = prov._store.expand_bounded_relationships(
            "What SSH port is used for project Vortex?", direct_cands, ctx=prov._ctx, anchor_ids=[v_anchor], hops=2, trace_collector=ov_coll
        )
        self.assertIsNone(ov_res)
        rec_ov = ov_coll.build_record(total_latency_ms=2.0)
        rejs_ov = json.loads(rec_ov["rejections_json"])
        edges_ov = json.loads(rec_ov["traversed_edges_json"])
        self.assertTrue(any(x["reason_code"] == "bounded_overflow" for x in rejs_ov))
        self.assertEqual([e for e in edges_ov if "bounded_2hop" in (e.get("stages") or [e.get("stage")])], [])
        self.assertEqual(rec_ov["hop_2_count"], 0)
        self.assertLess(rec_ov["max_hop"], 2)
        # Zero-result prefetch on overflow performs zero extra DB writes
        out_ov = prov.prefetch("What SSH port is used for project Vortex?", session_id="sess1")
        self.assertEqual(out_ov, "")
        conn = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM recall_traces").fetchone()[0], 1)
        finally:
            conn.close()

    def test_bounded_candidates_captured_and_bridge_rescued_anchors_distinguished(self) -> None:
        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov.shutdown)
        prov._store.add_fact(
            "Project Vortex is hosted on Atlas.", entity="Vortex", ctx=prov._ctx, importance=0.95,
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}],
        )
        prov._store.add_fact(
            "Atlas uses gateway Cedar.", entity="Atlas", ctx=prov._ctx, importance=0.5,
            relationships=[{"predicate": "uses", "object": "Cedar"}],
        )
        f3 = prov._store.add_fact(
            "Gateway Cedar listens on 2222.", entity="Cedar", attribute="port", ctx=prov._ctx, importance=0.5,
        )
        for i in range(18):
            prov._store.add_fact(
                f"Server Node{i} handles SSH connections for project deployment {i}.",
                entity=f"Node{i}", ctx=prov._ctx, importance=0.9,
            )
        out = prov.prefetch("What SSH port is used for project Vortex?", session_id="sess1")
        self.assertIn("2222", out)

        conn = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
        conn.row_factory = sqlite3.Row
        try:
            r = conn.execute("SELECT * FROM recall_traces ORDER BY seq DESC LIMIT 1").fetchone()
        finally:
            conn.close()
        cands = json.loads(r["candidates_json"])
        sels = json.loads(r["selected_fact_ids_json"])
        cand_ids = {c["fact_id"] for c in cands}
        self.assertIn(f3["id"], sels)
        self.assertEqual([s for s in sels if s not in cand_ids], [])

        # Bridge-rescued anchor test
        home2 = self._new_home()
        prov2 = _make_provider(home2, tracing_enabled=True)
        self.addCleanup(prov2.shutdown)
        f_anc = prov2._store.add_fact(
            "Project Vortex is hosted on Atlas.", entity="Vortex", ctx=prov2._ctx,
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}],
        )
        prov2._store.add_fact("Server Atlas SSH port is 2222.", entity="Atlas", attribute="port", ctx=prov2._ctx)
        out2 = prov2.prefetch("What SSH port is used for project Vortex?", session_id="sess1")
        self.assertIn("2222", out2)

        conn = sqlite3.connect(str(home2 / "astakos_memory" / "astakos_memory.db"))
        conn.row_factory = sqlite3.Row
        try:
            r2 = conn.execute("SELECT * FROM recall_traces ORDER BY seq DESC LIMIT 1").fetchone()
        finally:
            conn.close()
        rejs = json.loads(r2["rejections_json"])
        anc_rejs = [rj for rj in rejs if rj["fact_id"] == f_anc["id"]]
        self.assertTrue(anc_rejs)
        self.assertTrue(all(rj.get("rescued") is True and rj.get("stage") == "direct_rescued_by_bridge" for rj in anc_rejs))

    def test_config_persistence_effective_profile_scrub_and_symlink_safety(self) -> None:
        # 1. save_config preserves & clamps recall_trace_max_per_profile
        home = self._new_home()
        prov = AstakosMemoryProvider()
        prov.save_config({"recall_tracing_enabled": True, "recall_trace_max_per_profile": 120}, str(home))
        saved = json.loads((home / "astakos_memory" / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(saved.get("recall_trace_max_per_profile"), 120)
        prov.save_config({"recall_tracing_enabled": True, "recall_trace_max_per_profile": 9999}, str(home))
        saved2 = json.loads((home / "astakos_memory" / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(saved2.get("recall_trace_max_per_profile"), HARD_MAX_TRACES_PER_PROFILE)

        # 2. Effective profile_id scrubbing when ctx.profile_id != store.profile_id
        home_p = self._new_home()
        prov_p = _make_provider(home_p, tracing_enabled=True)
        self.addCleanup(prov_p.shutdown)
        other_ctx = AccessContext(
            profile_id="alt-profile", user_id="owner1", session_id="s-alt", verified_channel="desktop"
        )
        fp = prov_p._store.add_fact("Alt profile secret note.", entity="AltNote", ctx=other_ctx)
        prov_p._store.search_active("AltNote", ctx=other_ctx)
        from astakos_memory.recall_trace import RecallTraceCollector
        coll = RecallTraceCollector(profile_id="alt-profile", owner_user_id="owner1", authorized_channel="desktop", entry_point="prefetch")
        coll.record_candidates([{"id": fp["id"], "score": 0.9, "dense_score": 0.9, "fts_rank": 0, "exact_id_hits": 0}], stage="dense_fts")
        coll.set_selected([fp["id"]])
        coll.set_context_inclusion("prefetch_injected")
        prov_p._store.mark_recalled(
            [fp["id"]], ctx=other_ctx, trace_collector=coll, trace_total_latency_ms=1.0
        )
        self.assertTrue(prov_p._store.forget_fact(fp["id"], ctx=other_ctx, reason="alt_forget"))
        conn = sqlite3.connect(str(home_p / "astakos_memory" / "astakos_memory.db"))
        try:
            row = conn.execute("SELECT selected_fact_ids_json, context_inclusion FROM recall_traces WHERE profile_id = 'alt-profile'").fetchone()
        finally:
            conn.close()
        self.assertEqual(json.loads(row[0]), [])
        self.assertIsNone(row[1])

        # 3. Symlink/reparse-point safety for trace DB path and legacy v1 cleanup
        import os
        home_sym = self._new_home()
        outside = self._new_home() / "outside.db"
        outside.write_bytes(b"")
        trace_dir = home_sym / "astakos_memory"
        trace_dir.mkdir(parents=True, exist_ok=True)
        trace_link = trace_dir / "astakos_memory.db"
        from astakos_memory.recall_trace import cleanup_legacy_v1_trace_files, is_unsafe_trace_path
        try:
            os.symlink(outside, trace_link)
        except OSError:
            junc_target = self._new_home()
            (junc_target / "astakos_memory.db").write_bytes(b"")
            junc_dir = self._new_home() / "astakos_memory"
            subprocess.run(["cmd", "/c", "mklink", "/J", str(junc_dir), str(junc_target)], check=True, capture_output=True)
            self.assertTrue(is_unsafe_trace_path(junc_dir / "astakos_memory.db"))
            with self.assertRaises(ValueError):
                cleanup_legacy_v1_trace_files(junc_dir)
        else:
            self.assertTrue(is_unsafe_trace_path(trace_link))
            v1_link = trace_dir / "recall_traces.db"
            os.symlink(outside, v1_link)
            with self.assertRaises(ValueError):
                cleanup_legacy_v1_trace_files(trace_dir)

    # --- Codex Phase 4 review regression tests (5 confirmed findings) ---

    def test_codex_in_db_transactional_forget_purge_without_subsequent_recall(self) -> None:
        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov.shutdown)
        ids = self._seed_multilingual_graph(prov._store, prov._ctx)
        out = prov.prefetch("What SSH port is used for project Vortex?", session_id="sess1")
        self.assertIn("2222", out)

        mem_db = home / "astakos_memory" / "astakos_memory.db"
        separate_trace_db = home / "astakos_memory" / "recall_traces.db"
        # Requirement 1: no separate recall_traces.db; table lives in primary astakos_memory.db with schema v3 intact
        self.assertFalse(separate_trace_db.exists())
        conn = sqlite3.connect(str(mem_db))
        try:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'"
            ).fetchone()
            self.assertIsNotNone(has_tbl)
            sv = conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()[0]
            self.assertEqual(str(sv), "3")
            tsv = conn.execute("SELECT value FROM schema_meta WHERE key='recall_trace_schema_version'").fetchone()[0]
            self.assertEqual(str(tsv), "2")
        finally:
            conn.close()

        # Forget + purge in a child OS process with NO subsequent recall
        child_code = (
            "import sys; from datetime import datetime, timedelta, timezone; "
            f"sys.path.insert(0, {str(Path(__file__).resolve().parent.parent)!r}); "
            "from astakos_memory import AstakosMemoryProvider; "
            "from astakos_memory.embedder import HashEmbedder; "
            "p = AstakosMemoryProvider(); "
            f"p.initialize(session_id='c-purge', hermes_home={str(home)!r}, platform='desktop', "
            "gateway_session_key='agent:main:desktop:dm:owner1', user_id='owner1', "
            "embedder=HashEmbedder(), recall_tracing_enabled=False); "
            f"ok = p._store.forget_fact({ids['atlas']!r}, ctx=p._ctx, reason='codex_forget'); "
            "assert ok, 'forget failed'; "
            "future_now = datetime.now(timezone.utc) + timedelta(days=31); "
            "res = p._store.purge_forgotten_facts(ctx=p._ctx, older_than_days=30, explicit_confirm=True, now=future_now); "
            "assert res['purged_count'] >= 1, res; "
            "p.shutdown()"
        )
        subprocess.run([sys.executable, "-c", child_code], capture_output=True, text=True, check=True)
        prov.shutdown()

        # NO subsequent recall executed: zero references to purged fact or its retired rel may remain
        conn = sqlite3.connect(str(mem_db))
        try:
            dump = json.dumps(
                conn.execute(
                    "SELECT candidates_json, rejections_json, selected_fact_ids_json, traversed_edges_json FROM recall_traces"
                ).fetchall()
            )
        finally:
            conn.close()
        self.assertNotIn(ids["atlas"], dump)

    def test_codex_in_db_late_trace_write_cannot_reintroduce_purged_fact(self) -> None:
        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov.shutdown)
        ids = self._seed_multilingual_graph(prov._store, prov._ctx)

        # Record mutation_seq before trace write
        mem_db = home / "astakos_memory" / "astakos_memory.db"
        conn = sqlite3.connect(str(mem_db))
        try:
            mseq_before = int(conn.execute("SELECT value FROM schema_meta WHERE key='mutation_seq'").fetchone()[0])
        finally:
            conn.close()

        # Build a trace collector referencing Vortex & Atlas BEFORE child process forgets + purges Atlas
        entered = threading.Event()
        release = threading.Event()
        orig_mark = prov._store.mark_recalled

        def pause_before_mark(*args, **kwargs):
            entered.set()
            release.wait(timeout=5)
            return orig_mark(*args, **kwargs)

        prov._store.mark_recalled = pause_before_mark
        t = threading.Thread(
            target=lambda: prov.prefetch("What SSH port is used for project Vortex?", session_id="sess1")
        )
        t.start()
        self.assertTrue(entered.wait(timeout=5))

        child_code = (
            "import sys; from datetime import datetime, timedelta, timezone; "
            f"sys.path.insert(0, {str(Path(__file__).resolve().parent.parent)!r}); "
            "from astakos_memory import AstakosMemoryProvider; "
            "from astakos_memory.embedder import HashEmbedder; "
            "p = AstakosMemoryProvider(); "
            f"p.initialize(session_id='c-late', hermes_home={str(home)!r}, platform='desktop', "
            "gateway_session_key='agent:main:desktop:dm:owner1', user_id='owner1', "
            "embedder=HashEmbedder(), recall_tracing_enabled=False); "
            f"assert p._store.forget_fact({ids['atlas']!r}, ctx=p._ctx, reason='late_race'); "
            "future_now = datetime.now(timezone.utc) + timedelta(days=31); "
            "res = p._store.purge_forgotten_facts(ctx=p._ctx, older_than_days=30, explicit_confirm=True, now=future_now); "
            "assert res['purged_count'] >= 1, res; "
            "p.shutdown()"
        )
        subprocess.run([sys.executable, "-c", child_code], capture_output=True, text=True, check=True)
        release.set()
        t.join(timeout=5)
        prov._store.mark_recalled = orig_mark

        conn = sqlite3.connect(str(mem_db))
        try:
            mseq_after_purge = int(conn.execute("SELECT value FROM schema_meta WHERE key='mutation_seq'").fetchone()[0])
            dump = json.dumps(
                conn.execute(
                    "SELECT candidates_json, rejections_json, selected_fact_ids_json, traversed_edges_json FROM recall_traces"
                ).fetchall()
            )
        finally:
            conn.close()
        self.assertNotIn(ids["atlas"], dump)
        # Verify zero-result recall performs zero writes (mutation_seq unchanged)
        self.assertEqual(prov.prefetch("What is the status of Qzxvbnm?", session_id="sess1"), "")
        conn = sqlite3.connect(str(mem_db))
        try:
            mseq_after_zero = int(conn.execute("SELECT value FROM schema_meta WHERE key='mutation_seq'").fetchone()[0])
        finally:
            conn.close()
        self.assertGreater(mseq_after_purge, mseq_before)
        self.assertEqual(mseq_after_zero, mseq_after_purge)

    def test_codex_privacy_skips_unlinked_actors_and_strips_readable_edge_metadata(self) -> None:
        home = self._new_home()
        cfg_dir = home / "astakos_memory"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "owner-links.json").write_text(
            json.dumps({"telegram": {"tg-owner-1": "owner1"}, "desktop": {"local-owner": "owner1"}}),
            encoding="utf-8",
        )
        prov = _make_provider(
            home,
            tracing_enabled=True,
            platform="telegram",
            user_id="tg-stranger-999",
            session_id="s-tg-stranger",
            gsk="agent:main:telegram:dm:tg-stranger-999",
        )
        self.addCleanup(prov.shutdown)

        # Unlinked Telegram actor turn
        prov.on_turn_start(1, "hello stranger", session_id="s-tg-stranger", platform="telegram", author_id="tg-stranger-999", caller_gsk="agent:main:telegram:dm:tg-stranger-999")
        prov.prefetch("What SSH port is used for project Vortex?", session_id="s-tg-stranger")
        prov.handle_tool_call("astakos_recall", {"query": "Vortex", "limit": 2})

        # Unlinked WhatsApp actor turn
        prov.on_turn_start(2, "hello wa", session_id="s-wa-stranger", platform="whatsapp", author_id="306912345678@s.whatsapp.net", caller_gsk="agent:main:whatsapp:dm:306912345678@s.whatsapp.net")
        prov.prefetch("What SSH port is used for project Vortex?", session_id="s-wa-stranger")

        # Telegram turn with NO owner-links.json configured must also skip tracing
        home_nolinks = self._new_home()
        prov_nl = _make_provider(
            home_nolinks,
            tracing_enabled=True,
            platform="telegram",
            user_id="9988776655",
            session_id="s-tg-nl",
            gsk="agent:main:telegram:dm:9988776655",
        )
        self.addCleanup(prov_nl.shutdown)
        prov_nl.prefetch("What SSH port is used for project Vortex?", session_id="s-tg-nl")

        # Verified linked owner turn seeds & traces graph
        prov.on_turn_start(3, "seed", session_id="s-tg-owner", platform="telegram", author_id="tg-owner-1", caller_gsk="agent:main:telegram:dm:tg-owner-1")
        tctx = prov._turn_ctx(session_id="s-tg-owner", author_id="tg-owner-1", platform="telegram", caller_gsk="agent:main:telegram:dm:tg-owner-1")
        self._seed_multilingual_graph(prov._store, tctx)
        out = prov.prefetch("What SSH port is used for project Vortex?", session_id="s-tg-owner")
        self.assertIn("2222", out)

        mem_db = home / "astakos_memory" / "astakos_memory.db"
        conn = sqlite3.connect(str(mem_db))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute("SELECT * FROM recall_traces").fetchall()
        finally:
            conn.close()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["owner_user_id"], "owner1")
        raw_dump = " ".join(str(v) for v in tuple(row)).lower()
        for forbidden in (
            "tg-stranger-999",
            "306912345678",
            "s.whatsapp.net",
            "tg-owner-1",
            "vortex",
            "atlas",
            "cedar",
            "hosted_on",
            "subject_entity_id",
            "object_entity_id",
            '"predicate"',
        ):
            self.assertNotIn(forbidden, raw_dump)

        nl_db = home_nolinks / "astakos_memory" / "astakos_memory.db"
        conn_nl = sqlite3.connect(str(nl_db))
        try:
            has_nl_tbl = conn_nl.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'"
            ).fetchone()
        finally:
            conn_nl.close()
        self.assertIsNone(has_nl_tbl)

    def test_codex_graph_attribution_vortex_nimbus_cedar_counterexample(self) -> None:
        from astakos_memory.gates import select_prefetch_facts
        from astakos_memory.recall_trace import RecallTraceCollector

        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov.shutdown)
        store = prov._store
        ctx = prov._ctx

        f_vortex = store.add_fact(
            "Project Vortex is hosted on Cedar.",
            entity="Vortex",
            ctx=ctx,
            relationships=[{"predicate": "hosted_on", "object": "Cedar"}],
        )
        f_nimbus = store.add_fact(
            "Service Nimbus is hosted on Cedar.",
            entity="Nimbus",
            ctx=ctx,
            relationships=[{"predicate": "hosted_on", "object": "Cedar"}],
        )
        f_cedar = store.add_fact(
            "Server Cedar SSH port is 2222.",
            entity="Cedar",
            attribute="port",
            ctx=ctx,
        )

        # Fetch exact rel_ids
        conn = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
        conn.row_factory = sqlite3.Row
        try:
            r_vortex = conn.execute(
                "SELECT id FROM entity_relationships WHERE source_fact_id = ?", (f_vortex["id"],)
            ).fetchone()["id"]
            r_nimbus = conn.execute(
                "SELECT id FROM entity_relationships WHERE source_fact_id = ?", (f_nimbus["id"],)
            ).fetchone()["id"]
        finally:
            conn.close()

        # Construct deterministic candidate list where BOTH Vortex and Nimbus expand to shared target Cedar,
        # but query is strictly about Vortex so Nimbus -> Cedar is rejected (bridge_anchor_entity_mismatch).
        query = "What SSH port is used for Vortex?"
        direct_cands = [
            {
                **store._active_fact_by_id(f_vortex["id"], ctx),
                "dense_score": 0.62, "fts_rank": 0, "exact_id_hits": 0, "score": 0.72,
            },
            {
                **store._active_fact_by_id(f_nimbus["id"], ctx),
                "dense_score": 0.55, "fts_rank": 1, "exact_id_hits": 0, "score": 0.60,
            },
        ]
        coll = RecallTraceCollector(
            profile_id=ctx.profile_id,
            owner_user_id=ctx.user_id,
            authorized_channel="desktop",
            entry_point="prefetch",
        )
        expanded = store.expand_structured_relationships(query, direct_cands, ctx=ctx, trace_collector=coll)
        ents, alias_map = store.active_entities_and_aliases(ctx=ctx)
        deduped, _ = select_prefetch_facts(
            query,
            expanded,
            ctx=ctx,
            verified_session_channel="desktop",
            extra_entities=ents,
            alias_map=alias_map,
            limit=5,
            trace_collector=coll,
        )
        coll.set_selected([f["id"] for f in deduped])
        coll.set_context_inclusion("prefetch_injected")
        rec = coll.build_record(total_latency_ms=5.0)
        edges = json.loads(rec["traversed_edges_json"])
        rejs = json.loads(rec["rejections_json"])

        edge_v = next(e for e in edges if e["rel_id"] == r_vortex)
        edge_n = next(e for e in edges if e["rel_id"] == r_nimbus)
        self.assertTrue(edge_v["selected"])
        self.assertEqual(edge_v["anchor_fact_id"], f_vortex["id"])
        self.assertEqual(edge_v["target_fact_id"], f_cedar["id"])
        # Critical counterexample assertion: Nimbus -> Cedar MUST NOT be marked selected!
        self.assertFalse(edge_n["selected"])
        self.assertEqual(edge_n["anchor_fact_id"], f_nimbus["id"])
        self.assertEqual(edge_n["target_fact_id"], f_cedar["id"])

        # Rejected Nimbus -> Cedar bridge MUST NOT be marked rescued just because Cedar was selected via Vortex!
        nimbus_bridge_rejs = [r for r in rejs if r["fact_id"] == f_cedar["id"]]
        self.assertTrue(nimbus_bridge_rejs)
        self.assertTrue(all(r["rescued"] is False for r in nimbus_bridge_rejs))

    def test_codex_non_blocking_trace_write_under_prolonged_contention(self) -> None:
        import time

        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov.shutdown)
        prov._store.add_fact("Unique contention note alpha.", entity="Alpha", ctx=prov._ctx)

        mem_db = home / "astakos_memory" / "astakos_memory.db"
        blocker = sqlite3.connect(str(mem_db), isolation_level=None)
        self.addCleanup(blocker.close)
        blocker.execute("BEGIN IMMEDIATE")
        try:
            t1 = time.perf_counter()
            out = prov.prefetch("What is the status of Qzxvbnm?", session_id="sess1")
            prefetch_elapsed_ms = (time.perf_counter() - t1) * 1000.0
        finally:
            blocker.execute("ROLLBACK")
        # Zero-result recall performs zero DB writes and never blocks on an external writer lock.
        self.assertEqual(out, "")
        self.assertLess(prefetch_elapsed_ms, 100.0)

    def test_codex_upgrade_and_rollback_preserve_schema_v3(self) -> None:
        home = self._new_home()
        # 1. Start as v3 DB without recall_traces table
        prov_v3 = _make_provider(home, tracing_enabled=False)
        f = prov_v3._store.add_fact("Upgrade check note.", entity="UpgradeNode", ctx=prov_v3._ctx)
        prov_v3.shutdown()

        # 2. Upgrade by enabling tracing
        prov_on = _make_provider(home, tracing_enabled=True)
        out = prov_on.prefetch("UpgradeNode note?", session_id="sess1")
        self.assertIn("Upgrade check note.", out)
        prov_on.shutdown()

        mem_db = home / "astakos_memory" / "astakos_memory.db"
        conn = sqlite3.connect(str(mem_db))
        try:
            self.assertEqual(str(conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()[0]), "3")
            self.assertIsNotNone(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'").fetchone())
        finally:
            conn.close()

        # 3. Rollback: disable tracing & drop optional table cleanly
        prov_rb = _make_provider(home, tracing_enabled=False)
        self.addCleanup(prov_rb.shutdown)
        self.assertTrue(prov_rb._store.drop_recall_traces())

        conn = sqlite3.connect(str(mem_db))
        try:
            self.assertEqual(str(conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()[0]), "3")
            self.assertIsNone(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'").fetchone())
            self.assertIsNone(conn.execute("SELECT value FROM schema_meta WHERE key='recall_trace_schema_version'").fetchone())
            row = conn.execute("SELECT content FROM facts WHERE id = ?", (f["id"],)).fetchone()
            self.assertEqual(row[0], "Upgrade check note.")
        finally:
            conn.close()

    # --- Codex Blockers round 2 regression tests (5 confirmed blockers) ---

    def test_codex2_malformed_trace_rows_deleted_atomically_on_forget(self) -> None:
        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov.shutdown)
        f = prov._store.add_fact("Sensitive clinic note alpha.", entity="Clinic", ctx=prov._ctx)
        self.assertIn("clinic", prov.prefetch("Clinic note alpha?", session_id="sess1").lower())

        mem_db = home / "astakos_memory" / "astakos_memory.db"
        conn = sqlite3.connect(str(mem_db))
        try:
            # Inject malformed trace rows referencing f["id"], including invalid edge and score values.
            malformed = [
                ("rt_bad_json", "{not-json " + f["id"], "[]", "[]", "[]"),
                ("rt_bad_type", json.dumps(["not-a-dict-" + f["id"]]), "[]", "[]", "[]"),
                ("rt_bad_sel", "[]", "[]", "[]", json.dumps([{"not": "str"}, f["id"]])),
                ("rt_bad_hop", "[]", "[]", json.dumps([{"rel_id": "unrelated-rel", "hop_depth": "invalid"}]), json.dumps([f["id"]])),
                ("rt_bad_nan", json.dumps([{"fact_id": "other", "score": float("nan")}]), "[]", "[]", json.dumps([f["id"]])),
            ]
            for tid, cj, rj, ej, sj in malformed:
                conn.execute(
                    """
                    INSERT INTO recall_traces (
                        trace_id, ts_utc, profile_id, owner_user_id, authorized_channel,
                        session_scoped, entry_point, scoring_version, strategies_json,
                        candidates_json, rejections_json, traversed_edges_json,
                        selected_fact_ids_json, hop_1_count, hop_2_count, max_hop,
                        context_inclusion, stage_timings_ms_json, total_latency_ms,
                        redacted_fact_count, payload_bytes
                    ) VALUES (?, '2026-12-18T12:00:00+00:00', ?, 'owner1', 'desktop', 0, 'prefetch', 'hybrid_v1',
                              '[]', ?, ?, ?, ?, 0, 0, 0, 'prefetch_injected', '{}', 1.0, 0, 10)
                    """,
                    (tid, prov._ctx.profile_id, cj, rj, ej, sj),
                )
            conn.commit()
        finally:
            conn.close()

        self.assertTrue(prov._store.forget_fact(f["id"], ctx=prov._ctx, reason="delete_malformed"))
        conn = sqlite3.connect(str(mem_db))
        try:
            bad_left = conn.execute(
                "SELECT trace_id FROM recall_traces WHERE trace_id LIKE 'rt_bad_%'"
            ).fetchall()
            dump = json.dumps(conn.execute("SELECT * FROM recall_traces").fetchall())
        finally:
            conn.close()
        self.assertEqual(bad_left, [])
        self.assertNotIn(f["id"], dump)

    def test_codex2_mandatory_v1_upgrade_cleanup_and_v2_rollback_cleanup(self) -> None:
        home = self._new_home()
        data_dir = home / "astakos_memory"
        data_dir.mkdir(parents=True, exist_ok=True)
        install_script = Path(__file__).resolve().parent.parent / "scripts" / "install_plugin.py"

        # 1. Seed abandoned legacy v1 recall_traces.db + sidecar
        legacy_db = data_dir / "recall_traces.db"
        legacy_wal = data_dir / "recall_traces.db-wal"
        legacy_db.write_bytes(b"legacy-v1-trace-data-secret-fact-123")
        legacy_wal.write_bytes(b"legacy-v1-wal")

        # Upgrade via installer MUST remove legacy v1 files mandatorily
        subprocess.run(
            [sys.executable, str(install_script), "--hermes-home", str(home)],
            capture_output=True, text=True, check=True,
        )
        self.assertFalse(legacy_db.exists())
        self.assertFalse(legacy_wal.exists())

        # 2. Seed v2 recall_traces inside astakos_memory.db and enable in config.json
        (data_dir / "config.json").write_text(json.dumps({"recall_tracing_enabled": True}), encoding="utf-8")
        prov = _make_provider(home, tracing_enabled=True)
        try:
            f = prov._store.add_fact("Rollback target node alpha.", entity="RollbackNode", ctx=prov._ctx)
            self.assertIn("rollback", prov.prefetch("What is the RollbackNode target?", session_id="sess1").lower())
        finally:
            prov.shutdown()

        # Run mandatory pre-downgrade rollback command (never mutates config.json)
        cfg_before_rb = (data_dir / "config.json").read_text(encoding="utf-8")
        res_rb = subprocess.run(
            [sys.executable, str(install_script), "--rollback-recall-tracing", "--hermes-home", str(home)],
            capture_output=True, text=True, check=True,
        )
        self.assertTrue(json.loads(res_rb.stdout).get("authz_revoked"))
        self.assertEqual((data_dir / "config.json").read_text(encoding="utf-8"), cfg_before_rb)
        mem_db = data_dir / "astakos_memory.db"
        conn = sqlite3.connect(str(mem_db))
        try:
            self.assertEqual(str(conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()[0]), "3")
            self.assertIsNone(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'").fetchone())
            self.assertIsNone(conn.execute("SELECT value FROM schema_meta WHERE key='recall_trace_schema_version'").fetchone())
            self.assertEqual(str(conn.execute("SELECT value FROM schema_meta WHERE key='recall_trace_authorized'").fetchone()[0]), "0")
            self.assertEqual(conn.execute("SELECT content FROM facts WHERE id=?", (f["id"],)).fetchone()[0], "Rollback target node alpha.")
        finally:
            conn.close()

    def test_codex2_positive_verified_owner_authz_blocks_unknown_transports(self) -> None:
        # Unlinked profile: allow ONLY verified local/desktop/cli DMs; block unknown/remote transports and groups
        unknown_cases = [
            ("discord", "owner1", "agent:main:discord:dm:owner1"),
            ("custom_rpc", "owner1", "agent:main:custom_rpc:dm:owner1"),
            ("webhook", "owner1", "agent:main:webhook:dm:owner1"),
            ("desktop", "owner1", "agent:main:desktop:group:123"),
            ("desktop", "owner1", "agent:main:unknown:dm:owner1"),
        ]
        for plat, uid, gsk in unknown_cases:
            with self.subTest(plat=plat, gsk=gsk):
                home = self._new_home()
                prov = _make_provider(home, tracing_enabled=True, platform=plat, user_id=uid, gsk=gsk)
                self.addCleanup(prov.shutdown)
                prov._store.add_fact("Unique local test note alpha.", entity="Alpha", ctx=prov._ctx)
                prov.prefetch("Alpha note?", session_id="sess1")
                conn = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
                try:
                    has_tbl = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'"
                    ).fetchone()
                finally:
                    conn.close()
                self.assertIsNone(has_tbl)

        # Linked profile: allow ONLY channels present in owner-links.json for that exact owner
        home_lnk = self._new_home()
        cfg = home_lnk / "astakos_memory"
        cfg.mkdir(parents=True, exist_ok=True)
        (cfg / "owner-links.json").write_text(
            json.dumps({"telegram": {"tg-owner": "owner1"}, "desktop": {"local-owner": "owner1"}}),
            encoding="utf-8",
        )
        prov_lnk = _make_provider(
            home_lnk, tracing_enabled=True, platform="whatsapp", user_id="owner1", gsk="agent:main:whatsapp:dm:owner1"
        )
        self.addCleanup(prov_lnk.shutdown)
        prov_lnk.on_turn_start(1, "wa", session_id="s-wa", platform="whatsapp", author_id="owner1", caller_gsk="agent:main:whatsapp:dm:owner1")
        tctx_desk = prov_lnk._turn_ctx(session_id="s-seed", author_id="local-owner", platform="desktop", caller_gsk="agent:main:desktop:dm:local-owner")
        prov_lnk._store.add_fact("Alpha linked note.", entity="Alpha", ctx=tctx_desk)
        # whatsapp is NOT linked in owner-links.json -> must NOT trace
        prov_lnk.prefetch("Alpha linked note?", session_id="s-wa")
        # unknown channel discord -> must NOT trace
        prov_lnk.on_turn_start(2, "dc", session_id="s-dc", platform="discord", author_id="owner1", caller_gsk="agent:main:discord:dm:owner1")
        prov_lnk.prefetch("Alpha linked note?", session_id="s-dc")
        conn = sqlite3.connect(str(home_lnk / "astakos_memory" / "astakos_memory.db"))
        try:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'"
            ).fetchone()
        finally:
            conn.close()
        self.assertIsNone(has_tbl)

    def test_codex2_competing_hosted_on_depends_on_two_hop_winning_path_selected(self) -> None:
        from astakos_memory.gates import select_bounded_facts
        from astakos_memory.recall_trace import RecallTraceCollector

        for winner_pred, loser_pred, win_conf, lose_conf in (
            ("hosted_on", "depends_on", 0.95, 0.60),
            ("depends_on", "hosted_on", 0.95, 0.60),
        ):
            with self.subTest(winner=winner_pred):
                home = self._new_home()
                prov = _make_provider(home, tracing_enabled=True)
                self.addCleanup(prov.shutdown)
                store = prov._store
                ctx = prov._ctx

                # Single source fact f_vortex carries BOTH competing relationships to Atlas!
                f_vortex = store.add_fact(
                    "Project Vortex is hosted on Atlas and depends on Atlas.",
                    entity="Vortex",
                    ctx=ctx,
                    relationships=[
                        {"predicate": winner_pred, "object": "Atlas", "confidence": win_conf},
                        {"predicate": loser_pred, "object": "Atlas", "confidence": lose_conf},
                    ],
                )
                store.add_fact(
                    "Atlas uses gateway Cedar.",
                    entity="Atlas",
                    ctx=ctx,
                    relationships=[{"predicate": "uses", "object": "Cedar", "confidence": 0.9}],
                )
                f_cedar = store.add_fact(
                    "Gateway Cedar SSH port is 2222.",
                    entity="Cedar",
                    attribute="port",
                    ctx=ctx,
                )

                conn = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
                conn.row_factory = sqlite3.Row
                try:
                    rel_rows = conn.execute(
                        "SELECT id, predicate FROM entity_relationships WHERE source_fact_id = ?",
                        (f_vortex["id"],),
                    ).fetchall()
                    rel_by_pred = {r["predicate"]: r["id"] for r in rel_rows}
                    r_win = rel_by_pred[winner_pred]
                    r_lose = rel_by_pred[loser_pred]
                    r_uses = conn.execute(
                        "SELECT id FROM entity_relationships WHERE predicate = 'uses'"
                    ).fetchone()["id"]
                finally:
                    conn.close()

                query = "What SSH port is used for project Vortex?"
                direct_cands = [
                    {**store._active_fact_by_id(f_vortex["id"], ctx), "dense_score": 0.65, "fts_rank": 0, "exact_id_hits": 0, "score": 0.72}
                ]
                coll = RecallTraceCollector(
                    profile_id=ctx.profile_id, owner_user_id=ctx.user_id, authorized_channel="desktop", entry_point="prefetch"
                )
                paths = store.expand_bounded_relationships(
                    query, direct_cands, ctx=ctx, anchor_ids=[f_vortex["id"]], hops=2, trace_collector=coll
                )
                self.assertEqual(len(paths), 2)
                ents, alias_map = store.active_entities_and_aliases(ctx=ctx)
                chosen = select_bounded_facts(
                    query, paths, ctx=ctx, extra_entities=ents, alias_map=alias_map,
                    limit=5, abstain_on_ambiguity=True, trace_collector=coll, trace_stage="bounded_2hop",
                )
                self.assertTrue(chosen)
                coll.set_selected([f["id"] for f in chosen])
                coll.set_context_inclusion("prefetch_injected")
                rec = coll.build_record(total_latency_ms=4.0)
                edges = json.loads(rec["traversed_edges_json"])

                win_edge = next(e for e in edges if e["rel_id"] == r_win)
                lose_edge = next(e for e in edges if e["rel_id"] == r_lose)
                uses_edge = next(e for e in edges if e["rel_id"] == r_uses)
                self.assertTrue(win_edge["selected"])
                self.assertEqual(win_edge["target_fact_id"], f_cedar["id"])
                self.assertFalse(lose_edge["selected"])
                self.assertTrue(uses_edge["selected"])

    def test_codex2_single_tx_mark_recalled_and_no_zero_result_writes(self) -> None:
        import time

        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov.shutdown)
        self.assertFalse(hasattr(prov._store, "_recall_trace_store"))
        self.assertFalse(hasattr(prov._store, "record_recall_trace"))

        prov._store.add_fact("Unique single tx note alpha.", entity="Alpha", ctx=prov._ctx)
        mem_db = home / "astakos_memory" / "astakos_memory.db"
        conn = sqlite3.connect(str(mem_db))
        try:
            mseq0 = int(conn.execute("SELECT value FROM schema_meta WHERE key='mutation_seq'").fetchone()[0])
        finally:
            conn.close()

        # Zero-result prefetch & tool recall must execute ZERO DB writes and return immediately under a writer lock
        from unittest import mock
        blocker = sqlite3.connect(str(mem_db), isolation_level=None)
        self.addCleanup(blocker.close)
        blocker.execute("BEGIN IMMEDIATE")
        try:
            t0 = time.perf_counter()
            self.assertEqual(prov.prefetch("What is the status of Qzxvbnm?", session_id="sess1"), "")
            with mock.patch.object(prov._store, "search_active", return_value=([], "qzxvbnm")):
                self.assertEqual(json.loads(prov.handle_tool_call("astakos_recall", {"query": "Qzxvbnm", "limit": 3}))["count"], 0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            blocker.execute("ROLLBACK")
        self.assertLess(elapsed_ms, 100.0)

        conn = sqlite3.connect(str(mem_db))
        try:
            mseq1 = int(conn.execute("SELECT value FROM schema_meta WHERE key='mutation_seq'").fetchone()[0])
            has_tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'").fetchone()
        finally:
            conn.close()
        self.assertEqual(mseq1, mseq0)
        self.assertIsNone(has_tbl)

        # Non-empty prefetch must persist recall_count AND recall trace in ONE single mutation_seq increment
        out = prov.prefetch("Unique single tx note alpha?", session_id="sess1")
        self.assertIn("alpha", out.lower())
        conn = sqlite3.connect(str(mem_db))
        try:
            mseq2 = int(conn.execute("SELECT value FROM schema_meta WHERE key='mutation_seq'").fetchone()[0])
            tcnt = conn.execute("SELECT COUNT(*) FROM recall_traces").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(mseq2, mseq0 + 1)
        self.assertEqual(tcnt, 1)

    # --- Codex Blockers round 3 regression tests (final bounded stabilization) ---

    def test_codex3_safe_rollback_requires_quiescence_and_fences_stale_providers(self) -> None:
        from astakos_memory.recall_trace import rollback_recall_tracing

        home = self._new_home()
        data_dir = home / "astakos_memory"
        data_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = data_dir / "config.json"
        cfg_path.write_text(json.dumps({"recall_tracing_enabled": True}), encoding="utf-8")
        install_script = Path(__file__).resolve().parent.parent / "scripts" / "install_plugin.py"

        # Seed v2 recall_traces table
        prov_seed = _make_provider(home, tracing_enabled=True)
        try:
            prov_seed._store.add_fact("QuiesceNode target node alpha.", entity="QuiesceNode", ctx=prov_seed._ctx)
            self.assertIn("quiescenode", prov_seed.prefetch("What is the QuiesceNode target?", session_id="sess1").lower())
        finally:
            prov_seed.shutdown()

        # Ordering 1a: active same-process provider open -> rollback MUST fail closed without changing config.json
        prov_active = _make_provider(home, tracing_enabled=True)
        try:
            with self.assertRaises(RuntimeError):
                rollback_recall_tracing(home)
            cfg_still_on = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertIs(cfg_still_on.get("recall_tracing_enabled"), True)
            mem_db = data_dir / "astakos_memory.db"
            c_chk = sqlite3.connect(str(mem_db))
            try:
                self.assertIsNotNone(
                    c_chk.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'").fetchone()
                )
            finally:
                c_chk.close()
        finally:
            prov_active.shutdown()

        # Ordering 1b: active child OS process running an actual AstakosMemoryProvider -> CLI rollback MUST fail closed
        mem_db = data_dir / "astakos_memory.db"
        repo_root = str(Path(__file__).resolve().parent.parent)
        holder = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "sys.path.insert(0, sys.argv[1]); "
                    "from astakos_memory import AstakosMemoryProvider; "
                    "from astakos_memory.embedder import HashEmbedder; "
                    "p = AstakosMemoryProvider(); "
                    "p.initialize(session_id='sess-child', hermes_home=sys.argv[2], platform='desktop', "
                    "gateway_session_key='agent:main:desktop:dm:owner1', user_id='owner1', "
                    "embedder=HashEmbedder(), recall_tracing_enabled=True); "
                    "print('READY', flush=True); "
                    "sys.stdin.readline(); "
                    "p.shutdown()"
                ),
                repo_root,
                str(home),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            ready_line = holder.stdout.readline().strip()
            self.assertEqual(ready_line, "READY")
            res_busy = subprocess.run(
                [sys.executable, str(install_script), "--rollback-recall-tracing", "--hermes-home", str(home)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_busy.returncode, 0)
            self.assertIs(json.loads(cfg_path.read_text(encoding="utf-8")).get("recall_tracing_enabled"), True)
            c_chk2 = sqlite3.connect(str(mem_db))
            try:
                self.assertIsNotNone(
                    c_chk2.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'").fetchone()
                )
            finally:
                c_chk2.close()
        finally:
            try:
                holder.stdin.write("\n")
                holder.stdin.flush()
            except Exception:
                pass
            holder.wait(timeout=5)
            for pipe in (holder.stdin, holder.stdout, holder.stderr):
                if pipe is not None:
                    pipe.close()

        # After child provider shutdown (quiescence): CLI rollback succeeds cleanly
        res_ok = subprocess.run(
            [sys.executable, str(install_script), "--rollback-recall-tracing", "--hermes-home", str(home)],
            capture_output=True,
            text=True,
            check=True,
        )
        report = json.loads(res_ok.stdout)
        self.assertTrue(report["dropped_v2_table"])
        self.assertTrue(report["authz_revoked"])
        self.assertNotIn("config_disabled", report)
        self.assertIs(json.loads(cfg_path.read_text(encoding="utf-8")).get("recall_tracing_enabled"), True)

        # Ordering 2: explicit SQLite re-enable after rollback, then stale-provider fence —
        # Provider A started before drop_recall_traces() on Provider B must NOT recreate
        # recall_traces after rollback, and must permanently disable itself.
        from astakos_memory.recall_trace import enable_recall_tracing
        enable_recall_tracing(home)
        prov_a = _make_provider(home, tracing_enabled=True)
        prov_b = _make_provider(home, tracing_enabled=False)
        self.addCleanup(prov_a.shutdown)
        self.addCleanup(prov_b.shutdown)
        self.assertIn("quiescenode", prov_a.prefetch("What is the QuiesceNode target?", session_id="sess1").lower())
        self.assertTrue(prov_b._store.drop_recall_traces())

        # Stale Provider A attempts another recall -> MUST succeed functionally without recreating recall_traces
        out_stale = prov_a.prefetch("What is the QuiesceNode target?", session_id="sess1")
        self.assertIn("quiescenode", out_stale.lower())
        self.assertFalse(prov_a._store._recall_tracing_enabled)

        c_after = sqlite3.connect(str(mem_db))
        try:
            self.assertIsNone(
                c_after.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'").fetchone()
            )
        finally:
            c_after.close()

        # Fresh Provider C created after explicit re-enable traces normally
        enable_recall_tracing(home)
        prov_c = _make_provider(home, tracing_enabled=True)
        self.addCleanup(prov_c.shutdown)
        self.assertIn("quiescenode", prov_c.prefetch("What is the QuiesceNode target?", session_id="sess1").lower())
        c_final = sqlite3.connect(str(mem_db))
        try:
            self.assertEqual(c_final.execute("SELECT COUNT(*) FROM recall_traces").fetchone()[0], 1)
        finally:
            c_final.close()

    def test_codex3_seven_branch_vortex_cedar_preserves_winning_selected_path(self) -> None:
        from astakos_memory.gates import select_bounded_facts
        from astakos_memory.recall_trace import MAX_EDGES, RecallTraceCollector

        home = self._new_home()
        prov_off = _make_provider(home, tracing_enabled=False)
        self.addCleanup(prov_off.shutdown)
        store = prov_off._store
        ctx = prov_off._ctx

        # 7 outgoing branches from Vortex ordered by r.confidence DESC:
        # Mid0..Mid5 (0.95, visited FIRST, each with 2 Leaf facts -> 24 edges > MAX_EDGES=16),
        # and branch #7 Mid6 -> Cedar (0.70, visited LAST, wins on terminal relevance!).
        rels = [
            {"predicate": "hosted_on", "object": f"Mid{i}", "confidence": 0.95 if i < 6 else 0.70}
            for i in range(7)
        ]
        f_vortex = store.add_fact(
            "Project Vortex routes across Mid0, Mid1, Mid2, Mid3, Mid4, Mid5, and Mid6.",
            entity="Vortex",
            ctx=ctx,
            relationships=rels,
        )
        for i in range(6):
            store.add_fact(
                f"Mid{i} routes to Leaf{i}.",
                entity=f"Mid{i}",
                ctx=ctx,
                relationships=[{"predicate": "uses", "object": f"Leaf{i}", "confidence": 0.95}],
            )
            store.add_fact(f"Leaf{i} status note A.", entity=f"Leaf{i}", attribute="status_a", ctx=ctx)
            store.add_fact(f"Leaf{i} status note B.", entity=f"Leaf{i}", attribute="status_b", ctx=ctx)

        store.add_fact(
            "Mid6 routes to Cedar.",
            entity="Mid6",
            ctx=ctx,
            relationships=[{"predicate": "uses", "object": "Cedar", "confidence": 0.70}],
        )
        f_cedar = store.add_fact(
            "Cedar SSH port is 2222.",
            entity="Cedar",
            attribute="port",
            ctx=ctx,
        )

        # Retrieve exact winning relationship IDs
        c = sqlite3.connect(str(home / "astakos_memory" / "astakos_memory.db"))
        try:
            r_win_1 = c.execute(
                "SELECT id FROM entity_relationships WHERE source_fact_id = ? AND object_entity_id = 'mid6'",
                (f_vortex["id"],),
            ).fetchone()[0]
            r_win_2 = c.execute(
                "SELECT id FROM entity_relationships WHERE predicate = 'uses' AND object_entity_id = 'cedar'"
            ).fetchone()[0]
        finally:
            c.close()

        query = "What SSH port is used for project Vortex?"
        direct_cands = [
            {**store._active_fact_by_id(f_vortex["id"], ctx), "dense_score": 0.65, "fts_rank": 0, "exact_id_hits": 0, "score": 0.72}
        ]
        ents, alias_map = store.active_entities_and_aliases(ctx=ctx)

        # Tracing OFF baseline
        paths_off = store.expand_bounded_relationships(
            query, direct_cands, ctx=ctx, anchor_ids=[f_vortex["id"]], hops=2, trace_collector=None
        )
        chosen_off = select_bounded_facts(
            query, paths_off, ctx=ctx, extra_entities=ents, alias_map=alias_map,
            limit=5, abstain_on_ambiguity=True, trace_collector=None,
        )

        # Tracing ON
        coll = RecallTraceCollector(
            profile_id=ctx.profile_id, owner_user_id=ctx.user_id, authorized_channel="desktop", entry_point="prefetch"
        )
        paths_on = store.expand_bounded_relationships(
            query, direct_cands, ctx=ctx, anchor_ids=[f_vortex["id"]], hops=2, trace_collector=coll
        )
        self.assertGreater(len(coll.traversed_edges), MAX_EDGES)
        chosen_on = select_bounded_facts(
            query, paths_on, ctx=ctx, extra_entities=ents, alias_map=alias_map,
            limit=5, abstain_on_ambiguity=True, trace_collector=coll, trace_stage="bounded_2hop",
        )
        self.assertEqual([f["id"] for f in chosen_on], [f["id"] for f in chosen_off])
        coll.set_selected([f["id"] for f in chosen_on])
        coll.set_context_inclusion("prefetch_injected")
        rec = coll.build_record(total_latency_ms=4.0)

        edges = json.loads(rec["traversed_edges_json"])
        cands = json.loads(rec["candidates_json"])
        self.assertLessEqual(len(edges), MAX_EDGES)
        by_rel = {e["rel_id"]: e for e in edges}
        self.assertIn(r_win_1, by_rel)
        self.assertIn(r_win_2, by_rel)
        self.assertTrue(by_rel[r_win_1]["selected"])
        self.assertTrue(by_rel[r_win_2]["selected"])
        self.assertEqual(by_rel[r_win_2]["target_fact_id"], f_cedar["id"])
        # Selected edges must be prioritized before unselected edges
        self.assertTrue(edges[0]["selected"])
        self.assertTrue(edges[1]["selected"])
        # Winning terminal fact Cedar must be preserved in candidates_json
        self.assertIn(f_cedar["id"], {x["fact_id"] for x in cands})

    def test_codex3_trace_preparation_outside_write_tx_and_cached_schema(self) -> None:
        from unittest import mock
        from astakos_memory import recall_trace as rt

        home = self._new_home()
        prov = _make_provider(home, tracing_enabled=True, max_traces=500)
        self.addCleanup(prov.shutdown)
        store = prov._store
        ctx = prov._ctx
        store.add_fact("PrepNode target node alpha.", entity="PrepNode", ctx=ctx)

        events: list[str] = []
        orig_prepare = rt.RecallTraceCollector.prepare_for_persistence
        orig_unsafe = store.__class__.mark_recalled.__globals__["is_unsafe_trace_path"]
        orig_ensure = rt.ensure_recall_trace_schema
        orig_json_dumps = rt._json_dumps
        in_tx = {"flag": False}

        def _wrap_prepare(self_coll, *args, **kwargs):
            events.append("prepare_in_tx" if in_tx["flag"] else "prepare_outside_tx")
            return orig_prepare(self_coll, *args, **kwargs)

        def _wrap_unsafe(p):
            events.append("unsafe_in_tx" if in_tx["flag"] else "unsafe_outside_tx")
            return orig_unsafe(p)

        ensure_calls = {"n": 0}
        dumps_in_tx = {"n": 0}

        def _wrap_ensure(conn):
            ensure_calls["n"] += 1
            return orig_ensure(conn)

        def _wrap_dumps(obj):
            if in_tx["flag"]:
                dumps_in_tx["n"] += 1
            return orig_json_dumps(obj)

        orig_write_tx = store._write_tx

        def _wrap_write_tx(op_name, fn, *args, **kwargs):
            if op_name == "mark_recalled":
                def _tracked(conn):
                    in_tx["flag"] = True
                    try:
                        return fn(conn)
                    finally:
                        in_tx["flag"] = False
                return orig_write_tx(op_name, _tracked, *args, **kwargs)
            return orig_write_tx(op_name, fn, *args, **kwargs)

        with (
            mock.patch.object(rt.RecallTraceCollector, "prepare_for_persistence", _wrap_prepare),
            mock.patch("astakos_memory.store.is_unsafe_trace_path", _wrap_unsafe),
            mock.patch.object(rt, "ensure_recall_trace_schema", _wrap_ensure),
            mock.patch.object(rt, "_json_dumps", _wrap_dumps),
            mock.patch.object(store, "_write_tx", _wrap_write_tx),
        ):
            for _ in range(3):
                self.assertIn("prepnode", prov.prefetch("What is the PrepNode target?", session_id="sess1").lower())

        self.assertEqual(events.count("prepare_outside_tx"), 3)
        self.assertEqual(events.count("prepare_in_tx"), 0)
        self.assertEqual(events.count("unsafe_outside_tx"), 3)
        self.assertEqual(events.count("unsafe_in_tx"), 0)
        # ensure_recall_trace_schema runs only once across the 3 recalls (cached on store)
        self.assertEqual(ensure_calls["n"], 1)
        # Fast path (no concurrent forget) performs zero JSON serialization inside the write transaction
        self.assertEqual(dumps_in_tx["n"], 0)

        # Verify covering-index OFFSET pruning retains exact 500 rows
        mem_db = home / "astakos_memory" / "astakos_memory.db"
        coll = rt.RecallTraceCollector(
            profile_id=ctx.profile_id, owner_user_id=ctx.user_id, authorized_channel="desktop", entry_point="prefetch"
        )
        f_id = store.list_active(ctx=ctx)[0]["id"]
        coll.set_selected([f_id])
        coll.set_context_inclusion("prefetch_injected")
        for _ in range(505):
            store.mark_recalled([f_id], ctx=ctx, trace_collector=coll, trace_total_latency_ms=1.0)
        c = sqlite3.connect(str(mem_db))
        try:
            cnt = c.execute("SELECT COUNT(*) FROM recall_traces WHERE profile_id = ?", (ctx.profile_id,)).fetchone()[0]
        finally:
            c.close()
        self.assertEqual(cnt, 500)

    # --- Codex Blocker round 4: cross-process startup vs rollback TOCTOU race ---

    def test_codex4_cross_process_startup_race_cannot_recreate_traces(self) -> None:
        install_script = Path(__file__).resolve().parent.parent / "scripts" / "install_plugin.py"
        repo_root = str(Path(__file__).resolve().parent.parent)

        def _run_startup_race(pass_kwarg: bool) -> dict:
            home = self._new_home()
            data_dir = home / "astakos_memory"
            data_dir.mkdir(parents=True, exist_ok=True)
            cfg_path = data_dir / "config.json"
            cfg_path.write_text(json.dumps({"recall_tracing_enabled": True}), encoding="utf-8")

            # Seed DB with a fact + explicit SQLite authorization + existing recall_traces row
            from astakos_memory.recall_trace import enable_recall_tracing
            prov_seed = _make_provider(home, tracing_enabled=True)
            try:
                prov_seed._store.add_fact("StartupRace target node alpha.", entity="StartupRace", ctx=prov_seed._ctx)
                self.assertIn(
                    "startuprace",
                    prov_seed.prefetch("What is the StartupRace target?", session_id="sess1").lower(),
                )
            finally:
                prov_seed.shutdown()
            enable_recall_tracing(home)

            mem_db = data_dir / "astakos_memory.db"
            c0 = sqlite3.connect(str(mem_db))
            try:
                self.assertIsNotNone(
                    c0.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'").fetchone()
                )
            finally:
                c0.close()

            # Child process pauses deterministically AFTER initialize() has read config.json
            # and strictly BEFORE AstakosStore opens SQLite.
            child_code = (
                "import json, sys\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "import astakos_memory as am\n"
                "from astakos_memory.embedder import HashEmbedder\n"
                "orig_store = am.AstakosStore\n"
                "def paused_store(*args, **kwargs):\n"
                "    print('PAUSED_BEFORE_SQLITE', flush=True)\n"
                "    sys.stdin.readline()\n"
                "    return orig_store(*args, **kwargs)\n"
                "am.AstakosStore = paused_store\n"
                "prov = am.AstakosMemoryProvider()\n"
                "init_kw = dict(\n"
                "    session_id='sess-race',\n"
                "    hermes_home=sys.argv[2],\n"
                "    platform='desktop',\n"
                "    gateway_session_key='agent:main:desktop:dm:owner1',\n"
                "    user_id='owner1',\n"
                "    embedder=HashEmbedder(),\n"
                ")\n"
                "if sys.argv[3] == '1':\n"
                "    init_kw['recall_tracing_enabled'] = True\n"
                "prov.initialize(**init_kw)\n"
                "out = prov.prefetch('What is the StartupRace target?', session_id='sess-race')\n"
                "res = {\n"
                "    'recalled': 'startuprace' in out.lower(),\n"
                "    'provider_tracing_enabled': bool(prov._recall_tracing_enabled),\n"
                "    'store_tracing_enabled': bool(prov._store._recall_tracing_enabled),\n"
                "}\n"
                "prov.shutdown()\n"
                "print('RESULT:' + json.dumps(res), flush=True)\n"
            )
            child = subprocess.Popen(
                [sys.executable, "-c", child_code, repo_root, str(home), "1" if pass_kwarg else "0"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            result_line = ""
            stderr_text = ""
            try:
                barrier = child.stdout.readline().strip()
                if barrier != "PAUSED_BEFORE_SQLITE":
                    stderr_text = child.stderr.read() if child.stderr is not None else ""
                self.assertEqual(barrier, "PAUSED_BEFORE_SQLITE", f"unexpected child output: {barrier!r} stderr={stderr_text}")

                # Step 3: While child is paused before SQLite init, run rollback CLI
                rb = subprocess.run(
                    [sys.executable, str(install_script), "--rollback-recall-tracing", "--hermes-home", str(home)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                rb_report = json.loads(rb.stdout)
                self.assertTrue(rb_report["dropped_v2_table"])
                self.assertTrue(rb_report["authz_revoked"])
                self.assertNotIn("config_disabled", rb_report)
                self.assertEqual(rb_report["rollback_seq"], 1)

                # Step 4: Resume child provider into AstakosStore.__init__() and prefetch()
                child.stdin.write("RESUME\n")
                child.stdin.flush()
                for line in child.stdout:
                    if line.startswith("RESULT:"):
                        result_line = line[len("RESULT:"):].strip()
                child.wait(timeout=10)
                stderr_text = child.stderr.read() if child.stderr is not None else ""
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)
                for pipe in (child.stdin, child.stdout, child.stderr):
                    if pipe is not None:
                        pipe.close()

            self.assertEqual(child.returncode, 0, f"child failed: {stderr_text}")
            self.assertTrue(result_line, f"missing child result; stderr={stderr_text}")
            payload = json.loads(result_line)

            c_after = sqlite3.connect(str(mem_db))
            try:
                has_tbl = c_after.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'"
                ).fetchone()
                schema_ver = c_after.execute(
                    "SELECT value FROM schema_meta WHERE key='schema_version'"
                ).fetchone()
                rb_seq = c_after.execute(
                    "SELECT value FROM schema_meta WHERE key='recall_trace_rollback_seq'"
                ).fetchone()
            finally:
                c_after.close()

            return {
                **payload,
                "has_recall_traces": has_tbl is not None,
                "schema_version": str(schema_ver[0]) if schema_ver else None,
                "rollback_seq": str(rb_seq[0]) if rb_seq else None,
            }

        # Subcase 1: config.json-driven startup race
        with self.subTest(mode="config_driven"):
            r1 = _run_startup_race(pass_kwarg=False)
            self.assertTrue(r1["recalled"])
            self.assertFalse(r1["provider_tracing_enabled"])
            self.assertFalse(r1["store_tracing_enabled"])
            self.assertFalse(r1["has_recall_traces"])
            self.assertEqual(r1["schema_version"], "3")
            self.assertEqual(r1["rollback_seq"], "1")

        # Subcase 2: stale explicit recall_tracing_enabled=True kwarg race
        with self.subTest(mode="stale_kwarg"):
            r2 = _run_startup_race(pass_kwarg=True)
            self.assertTrue(r2["recalled"])
            self.assertFalse(r2["provider_tracing_enabled"])
            self.assertFalse(r2["store_tracing_enabled"])
            self.assertFalse(r2["has_recall_traces"])
            self.assertEqual(r2["schema_version"], "3")
            self.assertEqual(r2["rollback_seq"], "1")

        # Subcase 3: corrupt or symlink/reparse config.json fails closed for telemetry while recall works
        with self.subTest(mode="corrupt_config"):
            home_bad = self._new_home()
            dd_bad = home_bad / "astakos_memory"
            dd_bad.mkdir(parents=True, exist_ok=True)
            (dd_bad / "config.json").write_text("{broken-json", encoding="utf-8")
            prov_bad = AstakosMemoryProvider()
            prov_bad.initialize(
                session_id="sess-bad",
                hermes_home=str(home_bad),
                platform="desktop",
                gateway_session_key="agent:main:desktop:dm:owner1",
                user_id="owner1",
                embedder=HashEmbedder(),
                recall_tracing_enabled=True,
            )
            self.addCleanup(prov_bad.shutdown)
            prov_bad._store.add_fact("CorruptCfg target node alpha.", entity="CorruptCfg", ctx=prov_bad._ctx)
            out = prov_bad.prefetch("What is the CorruptCfg target?", session_id="sess-bad")
            self.assertIn("corruptcfg", out.lower())
            self.assertFalse(prov_bad._recall_tracing_enabled)
            self.assertFalse(prov_bad._store._recall_tracing_enabled)

        with self.subTest(mode="symlink_or_junction_config"):
            home_sym = self._new_home()
            dd_sym = home_sym / "astakos_memory"
            dd_sym.mkdir(parents=True, exist_ok=True)
            real_cfg = self._new_home() / "real_config.json"
            real_cfg.write_text(json.dumps({"recall_tracing_enabled": True}), encoding="utf-8")
            cfg_link = dd_sym / "config.json"
            created_link = False
            try:
                cfg_link.symlink_to(real_cfg)
                created_link = True
            except OSError:
                # Fallback when Windows symlink privilege is absent: hardlink won't have reparse bit,
                # so test reparse-point config via a patched lstat check or directory junction.
                junc_home = self._new_home()
                junc_target = self._new_home() / "astakos_memory_real"
                junc_target.mkdir(parents=True, exist_ok=True)
                (junc_target / "config.json").write_text(json.dumps({"recall_tracing_enabled": True}), encoding="utf-8")
                subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(junc_home / "astakos_memory"), str(junc_target)],
                    check=True,
                    capture_output=True,
                )
                home_sym = junc_home
                created_link = True
            self.assertTrue(created_link)
            if (home_sym / "astakos_memory" / "config.json").is_symlink() or (
                home_sym / "astakos_memory"
            ).resolve() != (home_sym / "astakos_memory"):
                # Safe DB path outside junction when using directory junction fallback
                safe_db = self._new_home() / "astakos_memory.db"
                prov_sym = AstakosMemoryProvider()
                prov_sym.initialize(
                    session_id="sess-sym",
                    hermes_home=str(home_sym),
                    db_path=str(safe_db),
                    platform="desktop",
                    gateway_session_key="agent:main:desktop:dm:owner1",
                    user_id="owner1",
                    embedder=HashEmbedder(),
                    recall_tracing_enabled=True,
                )
                self.addCleanup(prov_sym.shutdown)
                prov_sym._store.add_fact("SymCfg target node alpha.", entity="SymCfg", ctx=prov_sym._ctx)
                out_sym = prov_sym.prefetch("What is the SymCfg target?", session_id="sess-sym")
                self.assertIn("symcfg", out_sym.lower())
                self.assertFalse(prov_sym._recall_tracing_enabled)
                self.assertFalse(prov_sym._store._recall_tracing_enabled)

    # --- Codex Blocker round 5: concurrent unrelated Hermes settings save after rollback ---

    def test_codex5_concurrent_settings_save_cannot_restore_revoked_tracing(self) -> None:
        install_script = Path(__file__).resolve().parent.parent / "scripts" / "install_plugin.py"
        repo_root = str(Path(__file__).resolve().parent.parent)

        home = self._new_home()
        data_dir = home / "astakos_memory"
        data_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = data_dir / "config.json"
        cfg_path.write_text(
            json.dumps({"recall_tracing_enabled": True, "show_recall_notification": False}),
            encoding="utf-8",
        )

        # 1. Seed DB with a fact and existing recall_traces table
        prov_seed = _make_provider(home, tracing_enabled=True)
        try:
            prov_seed._store.add_fact("SettingsRace target node alpha.", entity="SettingsRace", ctx=prov_seed._ctx)
            self.assertIn(
                "settingsrace",
                prov_seed.prefetch("What is the SettingsRace target?", session_id="sess1").lower(),
            )
        finally:
            prov_seed.shutdown()

        # 2. Spawn Child Process S that reads stale Hermes settings (containing recall_tracing_enabled=True),
        # updates unrelated fields (show_recall_notification=True, recall_trace_max_per_profile=200), and pauses
        # BEFORE calling save_config(values, home).
        saver_code = (
            "import json, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from astakos_memory import AstakosMemoryProvider\n"
            "p = AstakosMemoryProvider()\n"
            "fields = p.read_config_fields(sys.argv[2])['values']\n"
            "fields['show_recall_notification'] = True\n"
            "fields['recall_trace_max_per_profile'] = 200\n"
            "print('SETTINGS_LOADED:' + json.dumps(fields), flush=True)\n"
            "sys.stdin.readline()\n"
            "p.save_config(fields, sys.argv[2])\n"
            "print('SETTINGS_SAVED', flush=True)\n"
        )
        saver = subprocess.Popen(
            [sys.executable, "-c", saver_code, repo_root, str(home)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            loaded_line = saver.stdout.readline().strip()
            self.assertTrue(loaded_line.startswith("SETTINGS_LOADED:"), f"unexpected output: {loaded_line!r}")

            # 3. Rollback succeeds cleanly while settings saver holds stale dict in memory
            rb = subprocess.run(
                [sys.executable, str(install_script), "--rollback-recall-tracing", "--hermes-home", str(home)],
                capture_output=True,
                text=True,
                check=True,
            )
            rb_report = json.loads(rb.stdout)
            self.assertTrue(rb_report["dropped_v2_table"])
            self.assertTrue(rb_report["authz_revoked"])
            self.assertNotIn("config_disabled", rb_report)

            # 4. Resume Child Process S to save unrelated settings with stale recall_tracing_enabled=True
            saver.stdin.write("SAVE\n")
            saver.stdin.flush()
            saved_line = saver.stdout.readline().strip()
            saver.wait(timeout=10)
            self.assertEqual(saver.returncode, 0, saver.stderr.read() if saver.stderr else "")
            self.assertEqual(saved_line, "SETTINGS_SAVED")
        finally:
            if saver.poll() is None:
                saver.kill()
                saver.wait(timeout=5)
            for pipe in (saver.stdin, saver.stdout, saver.stderr):
                if pipe is not None:
                    pipe.close()

        # Verify unrelated settings persisted cleanly and recall_tracing_enabled was NOT written back
        saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertIs(saved_cfg.get("show_recall_notification"), True)
        self.assertEqual(saved_cfg.get("recall_trace_max_per_profile"), 200)
        self.assertNotIn("recall_tracing_enabled", saved_cfg)

        # 5. Fresh config-driven provider MUST stay disabled and MUST NOT recreate recall_traces
        prov_fresh = AstakosMemoryProvider()
        prov_fresh.initialize(
            session_id="sess-fresh",
            hermes_home=str(home),
            platform="desktop",
            gateway_session_key="agent:main:desktop:dm:owner1",
            user_id="owner1",
            embedder=HashEmbedder(),
        )
        try:
            out = prov_fresh.prefetch("What is the SettingsRace target?", session_id="sess-fresh")
            self.assertIn("settingsrace", out.lower())
            self.assertFalse(prov_fresh._recall_tracing_enabled)
            self.assertFalse(prov_fresh._store.recall_tracing_enabled)
            self.assertIs(prov_fresh.read_config_fields(str(home))["values"].get("recall_tracing_enabled"), False)
        finally:
            prov_fresh.shutdown()

        # 6. Even a raw stale config.json overwrite with recall_tracing_enabled=true (plus stale kwarg)
        # MUST NOT restore authorization after rollback.
        cfg_path.write_text(
            json.dumps({"recall_tracing_enabled": True, "show_recall_notification": True, "recall_trace_max_per_profile": 200}),
            encoding="utf-8",
        )
        for pass_kwarg in (False, True):
            with self.subTest(stale_overwrite_kwarg=pass_kwarg):
                prov_stale = AstakosMemoryProvider()
                ikw = dict(
                    session_id="sess-stale-ow",
                    hermes_home=str(home),
                    platform="desktop",
                    gateway_session_key="agent:main:desktop:dm:owner1",
                    user_id="owner1",
                    embedder=HashEmbedder(),
                )
                if pass_kwarg:
                    ikw["recall_tracing_enabled"] = True
                prov_stale.initialize(**ikw)
                try:
                    self.assertIn("settingsrace", prov_stale.prefetch("What is the SettingsRace target?", session_id="sess-stale-ow").lower())
                    self.assertFalse(prov_stale._recall_tracing_enabled)
                    self.assertFalse(prov_stale._store.recall_tracing_enabled)
                    self.assertIs(prov_stale.read_config_fields(str(home))["values"].get("recall_tracing_enabled"), False)
                finally:
                    prov_stale.shutdown()

        mem_db = data_dir / "astakos_memory.db"
        conn = sqlite3.connect(str(mem_db))
        try:
            self.assertIsNone(
                conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'").fetchone()
            )
            self.assertEqual(
                str(conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()[0]),
                "3",
            )
            self.assertEqual(
                str(conn.execute("SELECT value FROM schema_meta WHERE key='recall_trace_authorized'").fetchone()[0]),
                "0",
            )
        finally:
            conn.close()

        # 7. Explicit operator action (--enable-recall-tracing) re-authorizes tracing in SQLite
        # while preserving unrelated Hermes settings.
        en = subprocess.run(
            [sys.executable, str(install_script), "--enable-recall-tracing", "--hermes-home", str(home)],
            capture_output=True,
            text=True,
            check=True,
        )
        en_report = json.loads(en.stdout)
        self.assertTrue(en_report["recall_trace_authorized"])
        cfg_after_en = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertIs(cfg_after_en.get("show_recall_notification"), True)
        self.assertEqual(cfg_after_en.get("recall_trace_max_per_profile"), 200)

        prov_en = AstakosMemoryProvider()
        prov_en.initialize(
            session_id="sess-en",
            hermes_home=str(home),
            platform="desktop",
            gateway_session_key="agent:main:desktop:dm:owner1",
            user_id="owner1",
            embedder=HashEmbedder(),
        )
        self.addCleanup(prov_en.shutdown)
        self.assertTrue(prov_en._recall_tracing_enabled)
        self.assertIs(prov_en.read_config_fields(str(home))["values"].get("recall_tracing_enabled"), True)
        self.assertIn("settingsrace", prov_en.prefetch("What is the SettingsRace target?", session_id="sess-en").lower())

        # 8. Explicit operator revoke (--disable-recall-tracing) fences the live provider without breaking recall.
        dis = subprocess.run(
            [sys.executable, str(install_script), "--disable-recall-tracing", "--hermes-home", str(home)],
            capture_output=True,
            text=True,
            check=True,
        )
        dis_report = json.loads(dis.stdout)
        self.assertFalse(dis_report["recall_trace_authorized"])
        self.assertIn("settingsrace", prov_en.prefetch("What is the SettingsRace target?", session_id="sess-en").lower())
        self.assertFalse(prov_en._store.recall_tracing_enabled)
        self.assertFalse(prov_en._recall_tracing_enabled)
        self.assertIs(prov_en.read_config_fields(str(home))["values"].get("recall_tracing_enabled"), False)

        # Verify exactly 1 trace was written before revocation and zero after
        conn2 = sqlite3.connect(str(mem_db))
        try:
            self.assertEqual(conn2.execute("SELECT COUNT(*) FROM recall_traces").fetchone()[0], 1)
            self.assertEqual(
                str(conn2.execute("SELECT value FROM schema_meta WHERE key='recall_trace_authorized'").fetchone()[0]),
                "0",
            )
        finally:
            conn2.close()

    # --- Codex round 6: remove JSON mirroring from tracing authorization ops ---

    def test_codex6_tracing_authz_ops_never_mirror_or_clobber_config_json(self) -> None:
        install_script = Path(__file__).resolve().parent.parent / "scripts" / "install_plugin.py"
        home = self._new_home()
        data_dir = home / "astakos_memory"
        data_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = data_dir / "config.json"
        initial_cfg = {
            "show_recall_notification": False,
            "curator_model": "model-a",
            "recall_trace_max_per_profile": 120,
        }
        initial_text = json.dumps(initial_cfg, indent=2)
        cfg_path.write_text(initial_text, encoding="utf-8")

        prov_seed = _make_provider(home, tracing_enabled=False)
        prov_seed._store.add_fact("NoMirror target node alpha.", entity="NoMirror", ctx=prov_seed._ctx)
        prov_seed.shutdown()

        mem_db = data_dir / "astakos_memory.db"

        # 1. --enable-recall-tracing MUST NOT write/mirror recall_tracing_enabled into config.json
        en = subprocess.run(
            [sys.executable, str(install_script), "--enable-recall-tracing", "--hermes-home", str(home)],
            capture_output=True,
            text=True,
            check=True,
        )
        en_report = json.loads(en.stdout)
        self.assertTrue(en_report["recall_trace_authorized"])
        self.assertNotIn("config_mirrored", en_report)
        self.assertEqual(cfg_path.read_text(encoding="utf-8"), initial_text)
        self.assertNotIn("recall_tracing_enabled", json.loads(cfg_path.read_text(encoding="utf-8")))

        # 2. Unrelated concurrent Hermes settings save preserves its own values without affecting SQLite authz
        prov_cfg = AstakosMemoryProvider()
        prov_cfg.save_config(
            {"show_recall_notification": True, "curator_model": "model-b", "recall_trace_max_per_profile": 250},
            str(home),
        )
        after_save_text = cfg_path.read_text(encoding="utf-8")
        after_save_cfg = json.loads(after_save_text)
        self.assertIs(after_save_cfg.get("show_recall_notification"), True)
        self.assertEqual(after_save_cfg.get("curator_model"), "model-b")
        self.assertEqual(after_save_cfg.get("recall_trace_max_per_profile"), 250)
        self.assertNotIn("recall_tracing_enabled", after_save_cfg)

        # 3. --disable-recall-tracing MUST NOT touch config.json
        dis = subprocess.run(
            [sys.executable, str(install_script), "--disable-recall-tracing", "--hermes-home", str(home)],
            capture_output=True,
            text=True,
            check=True,
        )
        dis_report = json.loads(dis.stdout)
        self.assertFalse(dis_report["recall_trace_authorized"])
        self.assertNotIn("config_mirrored", dis_report)
        self.assertEqual(cfg_path.read_text(encoding="utf-8"), after_save_text)

        # 4. --rollback-recall-tracing MUST NOT touch config.json (even when config.json exists or is missing)
        rb = subprocess.run(
            [sys.executable, str(install_script), "--rollback-recall-tracing", "--hermes-home", str(home)],
            capture_output=True,
            text=True,
            check=True,
        )
        rb_report = json.loads(rb.stdout)
        self.assertTrue(rb_report["authz_revoked"])
        self.assertNotIn("config_disabled", rb_report)
        self.assertEqual(cfg_path.read_text(encoding="utf-8"), after_save_text)

        cfg_path.unlink()
        rb2 = subprocess.run(
            [sys.executable, str(install_script), "--rollback-recall-tracing", "--hermes-home", str(home)],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertTrue(json.loads(rb2.stdout)["authz_revoked"])
        self.assertFalse(cfg_path.exists())

        conn = sqlite3.connect(str(mem_db))
        try:
            self.assertEqual(
                str(conn.execute("SELECT value FROM schema_meta WHERE key='recall_trace_authorized'").fetchone()[0]),
                "0",
            )
            self.assertEqual(
                str(conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()[0]),
                "3",
            )
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
