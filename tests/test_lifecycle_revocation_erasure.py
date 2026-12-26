"""Phase 1.3B regression tests: reversible revocation, authorized restoration, permanent erasure,
cache/FTS/vector/trace cleanup, crash recovery, Bridge delivery safety, and Explorer compatibility.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext, canonical_profile_id
from astakos_memory.embedder import HashEmbedder, SqliteEmbeddingsCache
from astakos_memory.recall_trace import RecallTraceCollector
from astakos_memory.store import AstakosStore, StaleCuratorResponse
from astakos_memory.vector_backend import SqliteVecBackend


class _CachedHashEmbedder(HashEmbedder):
    """Deterministic test embedder backed by a real SqliteEmbeddingsCache."""

    def __init__(self, cache_db_path: Path, dim: int = 128, model_name: str = "cached-hash-test") -> None:
        super().__init__(dim=dim, model_name=model_name)
        self._cache = SqliteEmbeddingsCache(cache_db_path, max_l1=256, max_l2=1024)

    def _embed_with_cache(self, text: str, role: str) -> np.ndarray:
        hit = self._cache.get(self.model_name, self.dim, role, text)
        if hit is not None:
            return hit
        vec = self._embed_one(text)
        self._cache.put_many(self.model_name, self.dim, role, [(text, vec)])
        return vec

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_with_cache(text, "query")

    def embed_documents(self, texts) -> list[np.ndarray]:
        return [self._embed_with_cache(t, "document") for t in texts]

    def invalidate_texts(self, items) -> dict:
        return self._cache.delete_texts(items)

    def clear_cache(self) -> dict:
        return self._cache.clear_all()

    def cache_stats(self) -> dict:
        return {"model_name": self.model_name, "dim": self.dim, **self._cache.stats()}

    def close(self) -> None:
        super().close()
        self._cache.close()


class LifecycleRevocationErasureTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        self.data_dir = self.home / "astakos_memory"
        self.data_dir.mkdir(parents=True)
        self.db_path = self.data_dir / "astakos_memory.db"
        self.cache_db_path = self.data_dir / "embeddings_cache.db"
        self.profile_id = canonical_profile_id(self.home)
        self.embedder = _CachedHashEmbedder(self.cache_db_path)
        self.addCleanup(self.embedder.close)
        self.store = AstakosStore(
            self.db_path,
            self.embedder,
            profile_id=self.profile_id,
            recall_tracing_enabled=True,
        )
        self.addCleanup(self.store.close)
        self.now = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
        self.ctx_owner = AccessContext(
            profile_id=self.profile_id,
            user_id="owner-1",
            session_id="sess-1",
            origin_channel="desktop",
            verified_channel="desktop",
        )
        self.ctx_tg = AccessContext(
            profile_id=self.profile_id,
            user_id="owner-1",
            session_id="sess-tg",
            origin_channel="telegram",
            verified_channel="telegram",
        )
        self.ctx_other = AccessContext(
            profile_id=self.profile_id,
            user_id="owner-2",
            session_id="sess-2",
            origin_channel="desktop",
            verified_channel="desktop",
        )
        self.ctx_foreign_profile = AccessContext(
            profile_id=canonical_profile_id(self.home / "other-profile"),
            user_id="owner-1",
            session_id="sess-1",
            origin_channel="desktop",
            verified_channel="desktop",
        )

    def _raw_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _cache_count(self) -> int:
        if not self.cache_db_path.exists():
            return 0
        conn = sqlite3.connect(str(self.cache_db_path))
        try:
            return int(conn.execute("SELECT COUNT(*) FROM embeddings_cache").fetchone()[0])
        finally:
            conn.close()

    def test_authz_and_tool_guards_fail_closed(self) -> None:
        fact = self.store.add_fact(
            "Cedar gateway runs exclusively on telegram channel.",
            ctx=self.ctx_tg,
            slot_key="cedar.channel_note",
            entity="Cedar",
            visibility="user_private",
            applicable_channel="telegram",
            now=self.now,
        )
        self.assertEqual(fact["status"], "added")
        fid = fact["id"]

        # Foreign owner, foreign profile, and wrong channel all fail closed
        for bad_ctx in (self.ctx_other, self.ctx_foreign_profile, self.ctx_owner):
            self.assertEqual(self.store.revoke_fact(fid, ctx=bad_ctx)["status"], "rejected")
            self.assertEqual(self.store.erase_fact(fid, ctx=bad_ctx, explicit_confirm=True)["status"], "rejected")

        # Strict boolean explicit_confirm required
        for bad_confirm in (False, 1, "true", None):
            res = self.store.erase_fact(fid, ctx=self.ctx_tg, explicit_confirm=bad_confirm)  # type: ignore[arg-type]
            self.assertEqual(res, {"status": "rejected", "reason": "explicit_confirm_required"})

        # Revoked fact cannot be restored by foreign owner, foreign profile, or wrong channel
        rev = self.store.revoke_fact(fid, ctx=self.ctx_tg, expected_revision=1, reason="pause", now=self.now)
        self.assertEqual(rev["status"], "revoked")
        for bad_ctx in (self.ctx_other, self.ctx_foreign_profile, self.ctx_owner):
            self.assertEqual(self.store.restore_fact(fid, ctx=bad_ctx)["status"], "rejected")

        # Provider tool guards require trusted author when owner-links.json exists
        (self.data_dir / "owner-links.json").write_text(
            json.dumps({"desktop": {"owner-1": "owner-1"}, "telegram": {"tg-1": "owner-1"}}),
            encoding="utf-8",
        )
        prov = AstakosMemoryProvider()
        prov.initialize(
            "sess-p1",
            hermes_home=str(self.home),
            platform="telegram",
            gateway_session_key="agent:main:telegram:dm:tg-1",
            embedder=self.embedder,
            recall_tracing_enabled=False,
        )
        self.addCleanup(prov.shutdown)
        for tool, args in (
            ("astakos_revoke", {"fact_id": fid}),
            ("astakos_restore", {"fact_id": fid}),
            ("astakos_erase", {"fact_id": fid, "confirm": True}),
        ):
            out = json.loads(prov.handle_tool_call(tool, args, turn_author=None))
            self.assertEqual(out, {"status": "rejected", "reason": "missing_trusted_author"})

        # Non-boolean confirm rejected via tool handle
        bad_tool = json.loads(prov.handle_tool_call(
            "astakos_erase", {"fact_id": fid, "confirm": "yes"},
            turn_author={"id": "tg-1", "is_bot": False},
        ))
        self.assertEqual(bad_tool, {"status": "rejected", "reason": "explicit_confirm_required"})

        # Valid owner tool call restores successfully
        ok_tool = json.loads(prov.handle_tool_call(
            "astakos_restore", {"fact_id": fid, "expected_revision": rev["revision"]},
            turn_author={"id": "tg-1", "is_bot": False},
        ))
        self.assertEqual(ok_tool["status"], "restored")
        self.assertEqual(ok_tool["revision"], 3)

    def test_revoke_restore_forget_erase_and_relationship_lifecycle(self) -> None:
        future_exp = (self.now + timedelta(days=14)).isoformat()
        added = self.store.add_fact(
            "Vortex hosted_on Atlas in Athens.",
            ctx=self.ctx_owner,
            slot_key="vortex.host",
            entity="Vortex",
            attribute="host",
            visibility="user_private",
            valid_until=future_exp,
            relationships=[{
                "subject": "Vortex",
                "predicate": "hosted_on",
                "object": "Atlas",
                "confidence": 0.9,
                "polarity": "positive",
                "evidence": "Vortex hosted_on Atlas",
            }],
            relationship_evidence="Vortex hosted_on Atlas in Athens.",
            now=self.now,
        )
        fid = added["id"]
        unrelated = self.store.add_fact(
            "Atlas runs SSH on port 2222.",
            ctx=self.ctx_owner,
            slot_key="atlas.ssh",
            entity="Atlas",
            attribute="ssh_port",
            visibility="user_private",
            now=self.now,
        )
        self.assertEqual(unrelated["status"], "added")

        # Add a pre-existing forgotten relationship on the same source fact
        conn = self._raw_conn()
        old_rel_id = "rel-old-forgotten"
        try:
            conn.execute(
                """INSERT INTO entity_relationships (
                       id, profile_id, subject_entity_id, subject_name, predicate,
                       object_entity_id, object_name, source_fact_id, confidence,
                       polarity, status, valid_from, valid_until, visibility,
                       session_id, owner_user_id, applicable_channel, created_at, updated_at
                   ) VALUES (?, ?, 'vortex', 'Vortex', 'depends_on', 'legacy', 'Legacy', ?, 0.8,
                             'positive', 'forgotten', ?, ?, 'user_private', '', 'owner-1', NULL, ?, ?)""",
                (old_rel_id, self.profile_id, fid, self.now.isoformat(), self.now.isoformat(),
                 self.now.isoformat(), self.now.isoformat()),
            )
            conn.commit()
        finally:
            conn.close()

        # Revoke: rev 1 -> 2, invisible in active/history, visible in list_revoked
        rev_time = self.now + timedelta(minutes=5)
        rev = self.store.revoke_fact(fid, ctx=self.ctx_owner, expected_revision=1, reason="temp_revoke", now=rev_time)
        self.assertEqual(rev["status"], "revoked")
        self.assertEqual(rev["revision"], 2)
        self.assertEqual(rev["retired_relationships"], 1)
        self.assertEqual([r["id"] for r in self.store.list_revoked(ctx=self.ctx_owner)], [fid])
        self.assertNotIn(fid, [r["id"] for r in self.store.list_active(ctx=self.ctx_owner)])
        self.assertNotIn(fid, [r["id"] for r in self.store.history(ctx=self.ctx_owner)])

        # Stale expected_revision rejected on restore
        self.assertEqual(
            self.store.restore_fact(fid, ctx=self.ctx_owner, expected_revision=1)["reason"],
            "stale_revision",
        )
        # Double revoke rejected
        self.assertEqual(
            self.store.revoke_fact(fid, ctx=self.ctx_owner)["reason"],
            "fact_not_revocable:revoked",
        )

        # Restore: rev 2 -> 3, previous valid_until preserved, ONLY matching revoked rel restored
        rest = self.store.restore_fact(
            fid, ctx=self.ctx_owner, expected_revision=2, reason="resume", now=rev_time + timedelta(minutes=5),
        )
        self.assertEqual(rest["status"], "restored")
        self.assertEqual(rest["revision"], 3)
        self.assertEqual(rest["restored_relationships"], 1)
        self.assertEqual(rest["valid_until"], future_exp)
        self.assertEqual(self.store.list_revoked(ctx=self.ctx_owner), [])
        conn = self._raw_conn()
        try:
            rels = {r["predicate"]: r["status"] for r in conn.execute(
                "SELECT predicate, status FROM entity_relationships WHERE source_fact_id = ?", (fid,)
            ).fetchall()}
            self.assertEqual(rels, {"hosted_on": "active", "depends_on": "forgotten"})
        finally:
            conn.close()

        # Terminal forget on a revoked fact clears revocation metadata & is non-restorable
        rev2 = self.store.revoke_fact(fid, ctx=self.ctx_owner, expected_revision=3, reason="again", now=rev_time + timedelta(minutes=10))
        self.assertEqual(rev2["revision"], 4)
        self.assertTrue(self.store.forget_fact(fid, ctx=self.ctx_owner, reason="final_forget", now=rev_time + timedelta(minutes=11)))
        self.assertEqual(self.store.restore_fact(fid, ctx=self.ctx_owner)["reason"], "forgotten_fact_not_restorable")
        self.assertEqual(self.store.revoke_fact(fid, ctx=self.ctx_owner)["reason"], "fact_not_revocable:forgotten")
        conn = self._raw_conn()
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM fact_revocations WHERE fact_id = ?", (fid,)).fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM revoked_relationships WHERE fact_id = ?", (fid,)).fetchone()[0], 0)
            rels = {r["predicate"]: r["status"] for r in conn.execute(
                "SELECT predicate, status FROM entity_relationships WHERE source_fact_id = ?", (fid,)
            ).fetchall()}
            self.assertEqual(rels, {"hosted_on": "forgotten", "depends_on": "forgotten"})
        finally:
            conn.close()

        # Unrelated fact untouched
        self.assertIn(unrelated["id"], [r["id"] for r in self.store.list_active(ctx=self.ctx_owner)])

    def test_restore_conflict_with_newer_active_slot(self) -> None:
        old = self.store.add_fact(
            "Meridian timeout is 15 seconds.",
            ctx=self.ctx_owner,
            slot_key="meridian.timeout",
            entity="Meridian",
            attribute="timeout",
            visibility="user_private",
            now=self.now,
        )
        self.assertEqual(self.store.revoke_fact(old["id"], ctx=self.ctx_owner, now=self.now)["status"], "revoked")
        newer = self.store.add_fact(
            "Meridian timeout is 45 seconds.",
            ctx=self.ctx_owner,
            slot_key="meridian.timeout",
            entity="Meridian",
            attribute="timeout",
            visibility="user_private",
            now=self.now + timedelta(minutes=1),
        )
        self.assertEqual(newer["status"], "added")
        conflict = self.store.restore_fact(old["id"], ctx=self.ctx_owner, now=self.now + timedelta(minutes=2))
        self.assertEqual(conflict["status"], "rejected")
        self.assertEqual(conflict["reason"], "canonical_slot_conflict")
        self.assertEqual(conflict["conflicting_fact_id"], newer["id"])
        active_ids = [r["id"] for r in self.store.list_active(ctx=self.ctx_owner)]
        self.assertEqual(active_ids, [newer["id"]])

    def test_concurrent_curator_fenced_against_revoke_and_erase(self) -> None:
        f1 = self.store.add_fact(
            "Nimbus cache backend is Redis.",
            ctx=self.ctx_owner,
            slot_key="nimbus.cache",
            entity="Nimbus",
            visibility="user_private",
            now=self.now,
        )
        with self.assertRaises(StaleCuratorResponse):
            with self.store.curator_write_fence():
                with self.store.curator_network_window():
                    self.assertEqual(self.store.revoke_fact(f1["id"], ctx=self.ctx_owner)["status"], "revoked")

        self.assertEqual(self.store.restore_fact(f1["id"], ctx=self.ctx_owner)["status"], "restored")
        with self.assertRaises(StaleCuratorResponse):
            with self.store.curator_write_fence():
                with self.store.curator_network_window():
                    self.assertEqual(
                        self.store.erase_fact(f1["id"], ctx=self.ctx_owner, explicit_confirm=True)["status"],
                        "erased",
                    )

    def test_erase_cleans_fts_cache_traces_entities_tombstone_and_preserves_shared(self) -> None:
        secret_phrase = "ZephyrQuantumErasureSentinel9941"
        content = f"Project {secret_phrase} runs on ObsidianX."
        shared_text = "Shared identical text retained across facts."
        f_erase = self.store.add_fact(
            content,
            ctx=self.ctx_owner,
            slot_key="zephyr.secret_slot",
            entity=secret_phrase,
            aliases=[f"{secret_phrase}_alias"],
            visibility="user_private",
            relationships=[{
                "subject": secret_phrase,
                "predicate": "runs_on",
                "object": "ObsidianX",
                "confidence": 0.95,
                "polarity": "positive",
                "evidence": f"{secret_phrase} runs on ObsidianX",
            }],
            relationship_evidence=content,
            now=self.now,
        )
        f_shared_del = self.store.add_fact(
            shared_text,
            ctx=self.ctx_owner,
            slot_key="shared.del",
            entity="SharedA",
            visibility="user_private",
            now=self.now,
        )
        f_shared_keep = self.store.add_fact(
            shared_text,
            ctx=self.ctx_other,
            slot_key="shared.keep",
            entity="SharedB",
            visibility="user_private",
            now=self.now,
        )
        self.assertEqual(f_shared_keep["status"], "added")
        self.assertNotEqual(f_shared_del["id"], f_shared_keep["id"])

        # Record recall trace referencing erased fact + insert one malformed trace row
        collector = RecallTraceCollector(
            profile_id=self.profile_id,
            owner_user_id="owner-1",
            authorized_channel="desktop",
            entry_point="astakos_recall",
        )
        hits, _ = self.store.search_active(secret_phrase, ctx=self.ctx_owner, trace_collector=collector)
        self.assertTrue(any(h["id"] == f_erase["id"] for h in hits))
        collector.set_selected([f_erase["id"]], has_session_facts=False)
        collector.set_context_inclusion("tool_returned")
        self.store.mark_recalled([f_erase["id"]], ctx=self.ctx_owner, trace_collector=collector, trace_total_latency_ms=1.2)
        conn = self._raw_conn()
        try:
            conn.execute(
                """INSERT INTO recall_traces (
                       trace_id, ts_utc, profile_id, owner_user_id, authorized_channel,
                       entry_point, strategies_json, candidates_json, rejections_json,
                       traversed_edges_json, selected_fact_ids_json,
                       stage_timings_ms_json, total_latency_ms
                   ) VALUES ('malformed-1', ?, ?, 'owner-1', 'desktop', 'prefetch', '[]', '{bad-json', '[]', '[]', '[]', '{}', 0.0)""",
                (self.now.isoformat(), self.profile_id),
            )
            conn.commit()
        finally:
            conn.close()

        # Verify secure_delete is ON
        diag_before = self.store.get_diagnostics(ctx=self.ctx_owner)
        self.assertTrue(diag_before["secure_delete"])
        self.assertFalse(diag_before["pending_cleanup"])

        # Erase primary fact
        er = self.store.erase_fact(f_erase["id"], ctx=self.ctx_owner, explicit_confirm=True, now=self.now + timedelta(minutes=1))
        self.assertEqual(er["status"], "erased")
        self.assertEqual(er["erased_relationships"], 1)
        self.assertEqual(er["cache_cleanup"]["status"], "cleaned")
        self.assertGreaterEqual(er["cache_cleanup"]["deleted_rows"], 1)

        # Erase one copy of shared text -> cache entry MUST stay because f_shared_keep still references it
        shared_key = SqliteEmbeddingsCache.make_key(self.embedder.model_name, self.embedder.dim, "document", shared_text)
        er_shared = self.store.erase_fact(f_shared_del["id"], ctx=self.ctx_owner, explicit_confirm=True)
        self.assertEqual(er_shared["status"], "erased")
        cache_conn = sqlite3.connect(str(self.cache_db_path))
        try:
            self.assertIsNotNone(
                cache_conn.execute("SELECT 1 FROM embeddings_cache WHERE key = ?", (shared_key,)).fetchone()
            )
            erased_key = SqliteEmbeddingsCache.make_key(self.embedder.model_name, self.embedder.dim, "document", content)
            self.assertIsNone(
                cache_conn.execute("SELECT 1 FROM embeddings_cache WHERE key = ?", (erased_key,)).fetchone()
            )
        finally:
            cache_conn.close()

        # Verify FTS5, entities, aliases, relationships, traces, and content-free curator_log tombstone
        content_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
        conn = self._raw_conn()
        try:
            self.assertIsNone(conn.execute("SELECT 1 FROM facts WHERE id = ?", (f_erase["id"],)).fetchone())
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM facts_fts WHERE facts_fts MATCH ?", (f'"{secret_phrase.lower()}"',)
            ).fetchone()[0], 0)
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM entity_relationships WHERE source_fact_id = ?", (f_erase["id"],)
            ).fetchone()[0], 0)
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM fact_entity_aliases WHERE fact_id = ?", (f_erase["id"],)
            ).fetchone()[0], 0)
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM entities WHERE profile_id = ? AND canonical_name IN (?, 'ObsidianX')",
                (self.profile_id, secret_phrase),
            ).fetchone()[0], 0)
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM recall_traces WHERE trace_id = 'malformed-1'"
            ).fetchone()[0], 0)
            for row in conn.execute("SELECT candidates_json, selected_fact_ids_json FROM recall_traces").fetchall():
                self.assertNotIn(f_erase["id"], str(row["candidates_json"]))
                self.assertNotIn(f_erase["id"], str(row["selected_fact_ids_json"]))
            # Original ADD row ID/action/target_id/ts preserved, mutable columns scrubbed
            log_rows = conn.execute(
                "SELECT id, action, target_id, slot_key, reason, session_id FROM curator_log WHERE target_id = ? ORDER BY id ASC",
                (f_erase["id"],),
            ).fetchall()
            self.assertGreaterEqual(len(log_rows), 2)
            self.assertEqual(log_rows[0]["action"], "ADD")
            self.assertEqual(log_rows[-1]["action"], "ERASE")
            for lr in log_rows:
                self.assertIsNone(lr["slot_key"])
                self.assertEqual(lr["reason"], "erased")
                self.assertEqual(lr["session_id"], "")
                self.assertNotIn(secret_phrase, json.dumps(dict(lr)))
                self.assertNotIn(content_sha, json.dumps(dict(lr)))
        finally:
            conn.close()

        # Verify shared surviving fact (other owner) remains intact & purge_forgotten_facts uses the same engine
        self.assertIn(f_shared_keep["id"], [r["id"] for r in self.store.list_active(ctx=self.ctx_other)])
        old_dt = self.now - timedelta(days=45)
        f_old = self.store.add_fact("LegacyOldFact7788", ctx=self.ctx_owner, visibility="user_private", now=old_dt)
        self.assertTrue(self.store.forget_fact(f_old["id"], ctx=self.ctx_owner, now=old_dt))
        self.assertEqual(
            self.store.purge_forgotten_facts(ctx=self.ctx_owner, older_than_days=30, explicit_confirm=1)["status"],  # type: ignore[arg-type]
            "rejected",
        )
        purged = self.store.purge_forgotten_facts(
            ctx=self.ctx_owner, older_than_days=30, explicit_confirm=True, now=self.now,
        )
        self.assertEqual(purged["status"], "purged")
        self.assertEqual(purged["purged_count"], 1)
        self.assertEqual(purged["cache_cleanup"]["status"], "cleaned")

        # Explicit storage compaction works cleanly
        comp = self.store.compact_storage(vacuum=True, rebuild_fts=True)
        self.assertEqual(comp["fts_status"], "rebuilt")
        self.assertEqual(comp["vacuum_status"], "completed")

    def test_sqlite_vec_delete_and_restore_when_available(self) -> None:
        try:
            import sqlite_vec  # noqa: F401
        except ImportError:
            self.skipTest("sqlite-vec not installed")
        vec_db = self.data_dir / "vec_test.db"
        vec_store = AstakosStore(vec_db, HashEmbedder(dim=32), profile_id=self.profile_id, use_sqlite_vec=True)
        self.addCleanup(vec_store.close)
        f = vec_store.add_fact("Helios runs on port 9090.", ctx=self.ctx_owner, visibility="user_private", now=self.now)
        fid = f["id"]
        with vec_store._lock:
            self.assertIn(fid, [r[0] for r in vec_store._conn.execute("SELECT fact_id FROM facts_vec").fetchall()])
        hits_add, _ = vec_store.search_active("Helios 9090", ctx=self.ctx_owner, now=self.now)
        self.assertIn(fid, [h["id"] for h in hits_add])

        self.assertEqual(vec_store.revoke_fact(fid, ctx=self.ctx_owner)["status"], "revoked")
        conn = sqlite3.connect(str(vec_db))
        try:
            backend = SqliteVecBackend()
            self.assertTrue(backend.is_available(conn))
            self.assertNotIn(fid, [r[0] for r in conn.execute("SELECT fact_id FROM facts_vec").fetchall()])
        finally:
            conn.close()

        self.assertEqual(vec_store.restore_fact(fid, ctx=self.ctx_owner)["status"], "restored")
        with vec_store._lock:
            same_conn_ids = [r[0] for r in vec_store._conn.execute("SELECT fact_id FROM facts_vec").fetchall()]
            self.assertIn(fid, same_conn_ids)
        conn = sqlite3.connect(str(vec_db))
        try:
            backend = SqliteVecBackend()
            self.assertTrue(backend.is_available(conn))
            ext_ids = [r[0] for r in conn.execute("SELECT fact_id FROM facts_vec").fetchall()]
            self.assertIn(
                fid, ext_ids,
                msg=f"facts_vec missing {fid} after restore (sqlite={sqlite3.sqlite_version}, "
                    f"sqlite_vec={getattr(sqlite_vec, '__version__', '?')}, "
                    f"same_conn_all={same_conn_ids}, ext_all={ext_ids})",
            )
        finally:
            conn.close()
        hits_rest, _ = vec_store.search_active("Helios 9090", ctx=self.ctx_owner, now=self.now)
        self.assertIn(fid, [h["id"] for h in hits_rest])

        self.assertEqual(vec_store.erase_fact(fid, ctx=self.ctx_owner, explicit_confirm=True)["status"], "erased")
        conn = sqlite3.connect(str(vec_db))
        try:
            backend = SqliteVecBackend()
            self.assertTrue(backend.is_available(conn))
            self.assertNotIn(fid, [r[0] for r in conn.execute("SELECT fact_id FROM facts_vec").fetchall()])
        finally:
            conn.close()

    def test_erase_clears_historical_model_cache_entries(self) -> None:
        hist_cache_db = self.data_dir / "hist_cache.db"
        hist_mem_db = self.data_dir / "hist_mem.db"
        target_text = "HistoricalModelErasureSentinel4412"
        other_text = "UnrelatedHistoricalSurvivor5523"

        emb_a = _CachedHashEmbedder(hist_cache_db, dim=128, model_name="model-a")
        store_a = AstakosStore(hist_mem_db, emb_a, profile_id=self.profile_id)
        fa = store_a.add_fact(target_text, ctx=self.ctx_owner, visibility="user_private", now=self.now)
        f_keep = store_a.add_fact(other_text, ctx=self.ctx_owner, visibility="user_private", now=self.now)
        store_a.close()
        emb_a.close()

        emb_b = _CachedHashEmbedder(hist_cache_db, dim=64, model_name="model-b")
        store_b = AstakosStore(hist_mem_db, emb_b, profile_id=self.profile_id)
        self.addCleanup(store_b.close)
        self.addCleanup(emb_b.close)
        self.assertEqual(store_b.reindex(), 2)

        key_a = SqliteEmbeddingsCache.make_key("model-a", 128, "document", target_text)
        key_b = SqliteEmbeddingsCache.make_key("model-b", 64, "document", target_text)
        key_keep_b = SqliteEmbeddingsCache.make_key("model-b", 64, "document", other_text)
        cache_conn = sqlite3.connect(str(hist_cache_db))
        try:
            self.assertIsNotNone(cache_conn.execute("SELECT 1 FROM embeddings_cache WHERE key = ?", (key_a,)).fetchone())
            self.assertIsNotNone(cache_conn.execute("SELECT 1 FROM embeddings_cache WHERE key = ?", (key_b,)).fetchone())
        finally:
            cache_conn.close()

        er = store_b.erase_fact(fa["id"], ctx=self.ctx_owner, explicit_confirm=True, now=self.now)
        self.assertEqual(er["status"], "erased")
        self.assertEqual(er["cache_cleanup"]["status"], "cleaned")
        cache_conn = sqlite3.connect(str(hist_cache_db))
        try:
            self.assertIsNone(cache_conn.execute("SELECT 1 FROM embeddings_cache WHERE key = ?", (key_a,)).fetchone())
            self.assertIsNone(cache_conn.execute("SELECT 1 FROM embeddings_cache WHERE key = ?", (key_b,)).fetchone())
            self.assertIsNotNone(cache_conn.execute("SELECT 1 FROM embeddings_cache WHERE key = ?", (key_keep_b,)).fetchone())
        finally:
            cache_conn.close()
        self.assertIn(f_keep["id"], [r["id"] for r in store_b.list_active(ctx=self.ctx_owner)])

    def test_unauthorized_restore_does_not_reembed_private_content(self) -> None:
        fact = self.store.add_fact(
            "PrivateRevokedReembedSentinel7741",
            ctx=self.ctx_tg,
            slot_key="priv.reembed",
            visibility="user_private",
            applicable_channel="telegram",
            now=self.now,
        )
        fid = fact["id"]
        self.assertEqual(self.store.revoke_fact(fid, ctx=self.ctx_tg, now=self.now)["status"], "revoked")
        # Force missing embedding so restore would need re-embedding if authorized
        conn = self._raw_conn()
        try:
            conn.execute("UPDATE facts SET embedding = NULL, embed_model = '' WHERE id = ?", (fid,))
            conn.commit()
        finally:
            conn.close()

        with patch.object(self.embedder, "embed_documents", side_effect=AssertionError("must not embed for unauthorized caller")):
            for bad_ctx in (self.ctx_other, self.ctx_foreign_profile, self.ctx_owner):
                res = self.store.restore_fact(fid, ctx=bad_ctx, now=self.now)
                self.assertEqual(res["status"], "rejected")

    def test_restore_reembed_racing_with_concurrent_erase_cleans_cache(self) -> None:
        text = "RestoreEraseRaceSentinel9912"
        fact = self.store.add_fact(text, ctx=self.ctx_owner, visibility="user_private", now=self.now)
        fid = fact["id"]
        self.assertEqual(self.store.revoke_fact(fid, ctx=self.ctx_owner, now=self.now)["status"], "revoked")
        # Force missing embedding so restore_fact() must re-embed outside the write lock
        conn = self._raw_conn()
        try:
            conn.execute("UPDATE facts SET embedding = NULL, embed_model = '' WHERE id = ?", (fid,))
            conn.commit()
        finally:
            conn.close()
        key = SqliteEmbeddingsCache.make_key(self.embedder.model_name, self.embedder.dim, "document", text)
        orig_embed_docs = self.embedder.embed_documents

        def _racing_embed_docs(texts):
            # Erase commits and finishes cleanup BEFORE _embed_documents repopulates the cache!
            er = self.store.erase_fact(fid, ctx=self.ctx_owner, explicit_confirm=True, now=self.now)
            self.assertEqual(er["status"], "erased")
            self.assertFalse(self.store.get_diagnostics(ctx=self.ctx_owner)["pending_cleanup"])
            return orig_embed_docs(texts)

        with patch.object(self.embedder, "embed_documents", side_effect=_racing_embed_docs):
            res = self.store.restore_fact(fid, ctx=self.ctx_owner, now=self.now)
        self.assertEqual(res, {"status": "rejected", "reason": "not_found_or_erased"})
        self.assertFalse(self.store.get_diagnostics(ctx=self.ctx_owner)["pending_cleanup"])
        self.assertNotIn(key, self.embedder._cache._l1)
        cache_conn = sqlite3.connect(str(self.cache_db_path))
        try:
            self.assertIsNone(cache_conn.execute("SELECT 1 FROM embeddings_cache WHERE key = ?", (key,)).fetchone())
        finally:
            cache_conn.close()

    def test_later_erase_preserves_and_clears_earlier_failed_cleanup(self) -> None:
        text_a = "CleanupGapFactAlpha8811"
        text_b = "CleanupGapFactBeta8822"
        fa = self.store.add_fact(text_a, ctx=self.ctx_owner, visibility="user_private", now=self.now)
        fb = self.store.add_fact(text_b, ctx=self.ctx_owner, visibility="user_private", now=self.now)
        key_a = SqliteEmbeddingsCache.make_key(self.embedder.model_name, self.embedder.dim, "document", text_a)
        key_b = SqliteEmbeddingsCache.make_key(self.embedder.model_name, self.embedder.dim, "document", text_b)

        # First erase fails during cache invalidation -> seq 1 pending, text_a still cached
        with patch.object(self.embedder, "invalidate_texts", side_effect=sqlite3.OperationalError("database is locked")):
            er_a = self.store.erase_fact(fa["id"], ctx=self.ctx_owner, explicit_confirm=True, now=self.now)
        self.assertEqual(er_a["status"], "erased")
        self.assertEqual(er_a["cache_cleanup"]["status"], "pending_retry")
        self.assertTrue(self.store.get_diagnostics(ctx=self.ctx_owner)["pending_cleanup"])

        # Case 1: if full clear also fails on erase B, watermark MUST stay pending (never jump past A)
        with patch.object(self.embedder, "clear_cache", side_effect=sqlite3.OperationalError("still locked")):
            er_b = self.store.erase_fact(fb["id"], ctx=self.ctx_owner, explicit_confirm=True, now=self.now)
        self.assertEqual(er_b["status"], "erased")
        self.assertEqual(er_b["cache_cleanup"]["status"], "pending_retry")
        self.assertTrue(self.store.get_diagnostics(ctx=self.ctx_owner)["pending_cleanup"])
        cache_conn = sqlite3.connect(str(self.cache_db_path))
        try:
            self.assertIsNotNone(cache_conn.execute("SELECT 1 FROM embeddings_cache WHERE key = ?", (key_a,)).fetchone())
        finally:
            cache_conn.close()

        # Case 2: subsequent erase C sees cur_done < target_seq - 1 -> executes full clear wiping A, B, and C
        fc = self.store.add_fact("CleanupGapFactGamma8833", ctx=self.ctx_owner, visibility="user_private", now=self.now)
        er_c = self.store.erase_fact(fc["id"], ctx=self.ctx_owner, explicit_confirm=True, now=self.now)
        self.assertEqual(er_c["status"], "erased")
        self.assertEqual(er_c["cache_cleanup"]["status"], "cleared_pending")
        self.assertFalse(self.store.get_diagnostics(ctx=self.ctx_owner)["pending_cleanup"])
        cache_conn = sqlite3.connect(str(self.cache_db_path))
        try:
            self.assertIsNone(cache_conn.execute("SELECT 1 FROM embeddings_cache WHERE key = ?", (key_a,)).fetchone())
            self.assertIsNone(cache_conn.execute("SELECT 1 FROM embeddings_cache WHERE key = ?", (key_b,)).fetchone())
        finally:
            cache_conn.close()

    def test_crash_interrupted_cache_cleanup_recovers_idempotently(self) -> None:
        f = self.store.add_fact(
            "CrashRecoveryUniqueFact1234",
            ctx=self.ctx_owner,
            visibility="user_private",
            now=self.now,
        )
        self.assertGreater(self._cache_count(), 0)

        def _boom(op: str) -> None:
            if op == "post_erase_cache_cleanup":
                raise RuntimeError("simulated crash before cache delete")

        self.store._fault_hook = _boom
        try:
            with self.assertRaises(RuntimeError):
                self.store.erase_fact(f["id"], ctx=self.ctx_owner, explicit_confirm=True)
        finally:
            self.store._fault_hook = None

        # Fact is erased in DB, cache still populated, pending_cleanup=True
        self.assertTrue(self.store.get_diagnostics(ctx=self.ctx_owner)["pending_cleanup"])
        self.assertGreater(self._cache_count(), 0)

        # Reopening AstakosStore automatically finishes pending cleanup idempotently
        self.store.close()
        reopened_embedder = _CachedHashEmbedder(self.cache_db_path)
        self.addCleanup(reopened_embedder.close)
        reopened = AstakosStore(self.db_path, reopened_embedder, profile_id=self.profile_id)
        self.addCleanup(reopened.close)
        self.store = reopened
        self.assertFalse(reopened.get_diagnostics(ctx=self.ctx_owner)["pending_cleanup"])
        self.assertEqual(self._cache_count(), 0)
        self.assertEqual(reopened.recover_pending_cleanup()["status"], "clean")

    def test_bridge_delivery_safety_and_restore_non_reactivation(self) -> None:
        bridge_repo = os.environ.get("ASTAKOS_BRIDGE_REPO")
        if not bridge_repo:
            self.skipTest("ASTAKOS_BRIDGE_REPO not set")
        if bridge_repo not in sys.path:
            sys.path.insert(0, bridge_repo)
        from astakos_followup_bridge import (
            AstakosReadOnlyClient,
            AutonomousCoexistenceReader,
            BridgeAccessContext,
            BridgeStore,
            DeliveryRunner,
            NotificationRenderer,
            OwnerLinkPolicy,
            ParsedTransportResult,
            RecipientAuthorizer,
            Reconciler,
            SendGate,
            SendGatePolicy,
        )

        class _NoopTransport:
            def __init__(self) -> None:
                self.calls = []

            def send(self, **kwargs):
                self.calls.append(kwargs)
                return ParsedTransportResult(outcome="sent", message_id="msg-1")

        ro = AstakosReadOnlyClient(self.db_path)
        self.addCleanup(ro.close)
        bstore = BridgeStore(self.home / "bridge.db", astakos_client=ro)
        self.addCleanup(bstore.close)
        reconciler = Reconciler(bstore, ro)
        bctx = BridgeAccessContext(
            profile_id=self.profile_id,
            owner_user_id="owner-1",
            verified_channel="telegram",
            origin_channel="telegram",
            gateway_session_key="agent:main:telegram:dm:555000111",
        )
        owner_links = OwnerLinkPolicy(
            links={"desktop": {"owner-1": "owner-1"}, "telegram": {"555000111": "owner-1"}},
            linked_owners=frozenset({"owner-1"}),
        )
        recip = RecipientAuthorizer({("owner-1", "telegram"): "telegram:555000111"}, owner_links=owner_links)
        auto_db = self.home / "auto.db"
        conn = sqlite3.connect(str(auto_db))
        conn.execute("CREATE TABLE IF NOT EXISTS followups (id INTEGER PRIMARY KEY, key TEXT, kind TEXT, why TEXT, subject TEXT, status TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)")
        conn.commit()
        conn.close()
        gate = SendGate(bstore, policy=SendGatePolicy(timezone="UTC"), autonomous_reader=AutonomousCoexistenceReader(auto_db))
        transport = _NoopTransport()
        runner = DeliveryRunner(
            bstore, ro, gate, NotificationRenderer(default_language="en"), recip,
            transport=transport, live_delivery_enabled=True, clock=lambda: self.now,
        )

        def _mk(slot: str, text: str, *, max_sends: int = 1, dep_fact_id: str | None = None, initial_status: str | None = None):
            f = self.store.add_fact(
                text, ctx=self.ctx_owner, slot_key=slot, entity=slot,
                visibility="user_private",
                structured_value={"followup_v1": {"category": "task", "status": "pending", "responsibility": "owner", "episode_key": slot}},
                now=self.now - timedelta(hours=2),
            )
            created = bstore.create_followup(
                ctx=bctx, fact_id=f["id"], title=text, trigger_kind="waiting_external",
                next_eval_at=(self.now - timedelta(minutes=5)).isoformat(),
                delivery_channel="telegram", max_sends=max_sends,
                dependency_fact_id=dep_fact_id, initial_status=initial_status,
                now=self.now - timedelta(hours=1),
            )
            self.assertEqual(created["status"], "created")
            return f["id"], created["id"]

        # 1. Revoke blocks PreSendVerifier and cancels via Reconciler (no false restore_detected)
        f1, fu1 = _mk("rev.one", "Wait for reply from Alice")
        self.assertEqual(self.store.revoke_fact(f1, ctx=self.ctx_owner, now=self.now)["status"], "revoked")
        chk = runner.verifier.verify(fu1, ctx=bctx, require_lease=False, now=self.now)
        self.assertFalse(chk.ok)
        self.assertEqual(chk.reason, "fact_not_active:revoked")
        rep = reconciler.reconcile(ctx=bctx, now=self.now)
        self.assertFalse(rep.restore_detected)
        self.assertEqual(bstore.get_followup(fu1, ctx=bctx)["status"], "cancelled")
        # Restoring does NOT reactivate cancelled reminder
        self.assertEqual(self.store.restore_fact(f1, ctx=self.ctx_owner, now=self.now + timedelta(minutes=1))["status"], "restored")
        reconciler.reconcile(ctx=bctx, now=self.now + timedelta(minutes=2))
        self.assertEqual(bstore.get_followup(fu1, ctx=bctx)["status"], "cancelled")

        # 2. In-flight claimed lease defers reconciler, PreSendVerifier blocks send, then cancels cleanly
        f2, fu2 = _mk("rev.inflight", "Wait for invoice confirmation")
        lease = bstore.claim_due_followup(
            fu2, ctx=bctx, worker_id="w1", lease_seconds=60, now=self.now,
        )
        self.assertEqual(lease["status"], "claimed")
        lease_gen = int(lease["lease_generation"])
        self.assertEqual(self.store.revoke_fact(f2, ctx=self.ctx_owner, now=self.now)["status"], "revoked")
        # Before attempt claim: leased PreSendVerifier blocks on fact_not_active:revoked
        chk2_pre = runner.verifier.verify(
            fu2, ctx=bctx, require_lease=True, worker_id="w1",
            expected_lease_generation=lease_gen, now=self.now,
        )
        self.assertFalse(chk2_pre.ok)
        self.assertEqual(chk2_pre.reason, "fact_not_active:revoked")
        # With an already-claimed attempt: reconciler defers safely and PreSendVerifier refuses duplicate send
        claim = bstore.claim_delivery_attempt(
            fu2, ctx=bctx, worker_id="w1", idempotency_key="idem-rev-inflight-1",
            bound_fact_id=f2, bound_revision=1, target_channel="telegram",
            target_recipient="telegram:555000111", lease_generation=lease_gen,
            now=self.now,
        )
        self.assertEqual(claim["status"], "claimed")
        rep_def = reconciler.reconcile(ctx=bctx, now=self.now)
        self.assertGreaterEqual(rep_def.deferred_count, 1)
        chk2 = runner.verifier.verify(
            fu2, ctx=bctx, require_lease=True, worker_id="w1",
            expected_lease_generation=lease_gen, now=self.now,
        )
        self.assertFalse(chk2.ok)
        self.assertEqual(chk2.reason, "delivery_attempt_in_flight")
        self.assertEqual(transport.calls, [])
        # Release/fail attempt then reconcile -> cancelled cleanly
        bstore.finalize_delivery_attempt(
            claim["attempt_id"], status="failed", ctx=bctx, worker_id="w1",
            lease_generation=lease_gen, error_code="aborted_pre_send", now=self.now,
        )
        bstore.release_lease(fu2, ctx=bctx, worker_id="w1", lease_generation=lease_gen, now=self.now)
        reconciler.reconcile(ctx=bctx, now=self.now + timedelta(seconds=5))
        self.assertEqual(bstore.get_followup(fu2, ctx=bctx)["status"], "cancelled")

        # 3. Completed, uncertain_sent, and erased follow-ups never reactivate
        f3, fu3 = _mk("rev.done", "Already completed reminder")
        bstore.transition_status(fu3, "completed", ctx=bctx, actor="owner", event_type="COMPLETED", now=self.now)
        self.assertEqual(self.store.revoke_fact(f3, ctx=self.ctx_owner, now=self.now)["status"], "revoked")
        self.assertEqual(self.store.restore_fact(f3, ctx=self.ctx_owner, now=self.now)["status"], "restored")
        reconciler.reconcile(ctx=bctx, now=self.now + timedelta(seconds=10))
        self.assertEqual(bstore.get_followup(fu3, ctx=bctx)["status"], "completed")

        f4, fu4 = _mk("rev.erase", "Reminder bound to erased fact")
        self.assertEqual(self.store.erase_fact(f4, ctx=self.ctx_owner, explicit_confirm=True, now=self.now)["status"], "erased")
        rep_er = reconciler.reconcile(ctx=bctx, now=self.now + timedelta(seconds=15))
        self.assertFalse(rep_er.restore_detected)
        self.assertEqual(bstore.get_followup(fu4, ctx=bctx)["status"], "cancelled")

        # 4. Revoking a dependency_fact_id transitions blocked follow-up to needs_recheck
        dep = self.store.add_fact("Dependency server ready", ctx=self.ctx_owner, slot_key="dep.srv", visibility="user_private", now=self.now - timedelta(hours=2))
        _f5, fu5 = _mk("rev.dep", "Dependent task", dep_fact_id=dep["id"], initial_status="blocked")
        self.assertEqual(self.store.revoke_fact(dep["id"], ctx=self.ctx_owner, now=self.now)["status"], "revoked")
        reconciler.reconcile(ctx=bctx, now=self.now + timedelta(seconds=20))
        self.assertEqual(bstore.get_followup(fu5, ctx=bctx)["status"], "needs_recheck")

    def test_explorer_snapshot_compatibility(self) -> None:
        exp_repo = os.environ.get("ASTAKOS_EXPLORER_REPO")
        if not exp_repo:
            self.skipTest("ASTAKOS_EXPLORER_REPO not set")
        if exp_repo not in sys.path:
            sys.path.insert(0, exp_repo)
        import server as exp_server
        from astakos_memory import authz as authz_mod

        f_keep = self.store.add_fact("Active explorer fact", ctx=self.ctx_owner, visibility="user_private", now=self.now)
        f_rev = self.store.add_fact("REVOKED_EXPLORER_SECRET", ctx=self.ctx_owner, visibility="user_private", now=self.now)
        self.assertEqual(self.store.revoke_fact(f_rev["id"], ctx=self.ctx_owner, now=self.now)["status"], "revoked")

        policy = {
            "sql_retrieval_filter": authz_mod.sql_retrieval_filter,
            "sql_read_filter": authz_mod.sql_read_filter,
            "can_read_fact": authz_mod.can_read_fact,
        }
        snap = exp_server.snapshot(
            self.db_path, policy, self.ctx_owner,
            now=self.now.isoformat(), verified_channels=("desktop",),
        )
        self.assertEqual(snap["schema"], 3)
        visible_ids = [f["id"] for f in snap["facts"]]
        self.assertIn(f_keep["id"], visible_ids)
        self.assertNotIn(f_rev["id"], visible_ids)
        self.assertNotIn("REVOKED_EXPLORER_SECRET", json.dumps(snap))


if __name__ == "__main__":
    unittest.main()
