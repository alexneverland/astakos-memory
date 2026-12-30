"""Stage A tests: deterministic lifecycle review, read-only Bridge inspection, fair cursor, diagnostics."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from astakos_memory.authz import AccessContext
from astakos_memory.diagnostics import collect_unified_diagnostics
from astakos_memory.embedder import Embedder
from astakos_memory.lifecycle_review import (
    BridgeLifecycleReader,
    LifecycleReviewPolicy,
    LifecycleReviewer,
)
from astakos_memory.store import AstakosStore, SCHEMA_VERSION


class _FakeEmbedder(Embedder):
    model_name = "fake-mpnet"
    dim = 4

    def embed_documents(self, texts):
        out = []
        for idx, t in enumerate(texts):
            v = np.array([1.0, 0.2, 0.1, 0.05], dtype=np.float32)
            v[idx % 4] += (len(t) % 13) * 0.07
            out.append(v / np.linalg.norm(v))
        return np.stack(out) if out else np.zeros((0, 4), dtype=np.float32)

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def _create_bridge_db(
    home: Path,
    *,
    schema_version: int = 6,
    followups: list[dict] = (),
    candidates: list[dict] = (),
) -> Path:
    db_path = home / "plugin-data" / "astakos-followup-bridge" / "bridge.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE cursor_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)")
    conn.execute("INSERT INTO cursor_meta VALUES ('schema_version', ?, '2026-12-30T00:00:00+00:00')", (str(schema_version),))
    conn.execute(
        """CREATE TABLE followups (
            id TEXT PRIMARY KEY, profile_id TEXT, owner_user_id TEXT,
            bound_fact_id TEXT, root_fact_id TEXT, status TEXT,
            close_reason TEXT DEFAULT '', sends_count INTEGER DEFAULT 0,
            max_sends INTEGER DEFAULT 1, updated_at_utc TEXT
        )"""
    )
    conn.execute(
        """CREATE TABLE candidate_cases (
            id TEXT PRIMARY KEY, source_fact_id TEXT, decision TEXT,
            reason TEXT DEFAULT '', followup_id TEXT, updated_at TEXT
        )"""
    )
    for f in followups:
        conn.execute(
            "INSERT INTO followups VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                f["id"], f["profile_id"], f["owner_user_id"],
                f.get("bound_fact_id", ""), f.get("root_fact_id", ""),
                f["status"], f.get("close_reason", ""),
                f.get("sends_count", 0), f.get("max_sends", 1),
                f.get("updated_at_utc", "2026-12-30T00:00:00+00:00"),
            ),
        )
    for c in candidates:
        conn.execute(
            "INSERT INTO candidate_cases VALUES (?,?,?,?,?,?)",
            (
                c["id"], c["source_fact_id"], c["decision"],
                c.get("reason", ""), c.get("followup_id", ""),
                c.get("updated_at", "2026-12-30T00:00:00+00:00"),
            ),
        )
    conn.commit()
    conn.close()
    return db_path


class TestLifecycleStageA(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self.profile_id = str(self.home.resolve()).lower()
        self.owner_id = "owner-1"
        self.ctx = AccessContext(
            profile_id=self.profile_id,
            user_id=self.owner_id,
            verified_channel="desktop",
            session_id="sess-1",
        )
        self.db_path = self.home / "astakos_memory" / "astakos_memory.db"
        self.store = AstakosStore(self.db_path, _FakeEmbedder(), profile_id=self.profile_id)
        self.now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    def tearDown(self):
        self.store.close()
        self._tmp.cleanup()

    def _add_followup(
        self,
        ep: str,
        *,
        category: str = "task",
        status: str = "pending",
        responsibility: str | None = "owner",
        start_at: str | None = None,
        due_at: str | None = None,
        importance: float = 0.75,
        created_at: datetime | None = None,
        content: str | None = None,
    ) -> str:
        fv: dict = {"category": category, "status": status, "episode_key": ep}
        if responsibility is not None:
            fv["responsibility"] = responsibility
        if start_at is not None:
            fv["start_at"] = start_at
        if due_at is not None:
            fv["due_at"] = due_at
        res = self.store.add_fact(
            content or f"Tracked commitment {ep}",
            ctx=self.ctx,
            visibility="user_private",
            importance=importance,
            verification_state="user_confirmed",
            structured_value={"followup_v1": fv},
            now=created_at or self.now,
        )
        self.assertEqual(res["status"], "added")
        return res["id"]

    def test_schema_version_preserved_and_additive_tables_exist(self):
        with closing(sqlite3.connect(str(self.db_path))) as conn:
            ver = conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()[0]
            self.assertEqual(int(ver), SCHEMA_VERSION)
            self.assertEqual(SCHEMA_VERSION, 3)
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            self.assertIn("followup_lifecycle_reviews", tables)
            self.assertIn("followup_dedup_decisions", tables)

    def test_missing_and_incompatible_bridge_db_fail_closed_as_unknown(self):
        fid = self._add_followup(
            "old-appt-1",
            category="appointment",
            status="scheduled",
            start_at="2026-12-10",
            created_at=self.now - timedelta(days=25),
        )
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(enable_auto_archive=False),
            clock=lambda: self.now,
        )
        rep = reviewer.run_pass(self.ctx, force=True)
        self.assertFalse(rep.bridge_available)
        self.assertEqual(rep.bridge_reason, "bridge_db_missing")
        rev = self.store.get_followup_lifecycle_review(fid)
        self.assertIsNotNone(rev)
        self.assertEqual(rev["bridge_state"], "bridge_unavailable")
        self.assertEqual(rev["disposition"], "stale_unresolved")
        self.assertEqual(rev["reason_code"], "bridge_unavailable_hold")

        # Incompatible schema must also fail closed.
        _create_bridge_db(self.home, schema_version=5)
        snap = BridgeLifecycleReader(self.home).snapshot(profile_id=self.profile_id, owner_user_id=self.owner_id)
        self.assertFalse(snap.available)
        self.assertEqual(snap.reason, "bridge_schema_mismatch")

    def test_overdue_important_and_deadline_obligations_never_auto_archive(self):
        f_deadline = self._add_followup(
            "invoice-due",
            category="deadline",
            due_at="2026-12-01",
            importance=0.75,
            created_at=self.now - timedelta(days=35),
        )
        f_important = self._add_followup(
            "important-appt",
            category="appointment",
            status="scheduled",
            start_at="2026-12-05",
            importance=0.90,
            created_at=self.now - timedelta(days=30),
        )
        f_regular = self._add_followup(
            "past-appt",
            category="appointment",
            status="scheduled",
            start_at="2026-12-10",
            importance=0.70,
            created_at=self.now - timedelta(days=25),
        )
        _create_bridge_db(self.home, schema_version=6)
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(enable_auto_archive=True),
            clock=lambda: self.now,
        )
        reviewer.run_pass(self.ctx, force=True)
        r_dl = self.store.get_followup_lifecycle_review(f_deadline)
        r_imp = self.store.get_followup_lifecycle_review(f_important)
        r_reg = self.store.get_followup_lifecycle_review(f_regular)
        self.assertEqual(r_dl["disposition"], "stale_unresolved")
        self.assertEqual(r_dl["reason_code"], "overdue_deadline_obligation")
        self.assertEqual(r_imp["disposition"], "stale_unresolved")
        self.assertEqual(r_imp["reason_code"], "overdue_important_obligation")
        self.assertEqual(r_reg["disposition"], "archived_unconfirmed")
        self.assertEqual(r_reg["reason_code"], "past_event_horizon_unconfirmed")

    def test_fair_cursor_over_more_than_25_items_no_starvation(self):
        created_ids = sorted(
            self._add_followup(f"ep-{i:03d}", created_at=self.now - timedelta(days=2))
            for i in range(60)
        )
        _create_bridge_db(self.home, schema_version=6)
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(max_items_per_pass=25, enable_auto_archive=False),
            clock=lambda: self.now,
        )
        r1 = reviewer.run_pass(self.ctx)
        r2 = reviewer.run_pass(self.ctx)
        r3 = reviewer.run_pass(self.ctx)
        self.assertEqual(r1.items_scanned, 25)
        self.assertEqual(r2.items_scanned, 25)
        self.assertEqual(r3.items_scanned, 10)
        self.assertEqual(r3.cursor_after, "")  # Wrapped around cleanly.
        self.assertTrue(reviewer.run_pass(self.ctx).skipped_not_due)
        for fid in created_ids:
            self.assertIsNotNone(self.store.get_followup_lifecycle_review(fid))

    def test_leading_resolved_facts_do_not_starve_later_pending_followups(self):
        # Insert 110 completed facts BEFORE one pending fact to verify SQL-level filtering!
        for i in range(110):
            self._add_followup(f"done-{i:03d}", status="completed", created_at=self.now - timedelta(days=5))
        pending_id = self._add_followup("late-pending", status="pending", created_at=self.now - timedelta(days=2))
        page = self.store.list_followup_facts_page(self.ctx, after_id="", limit=25, include_resolved=False, now=self.now)
        self.assertIn(pending_id, {f["id"] for f in page})

    def test_unchanged_records_skipped_without_reprocessing_on_later_day(self):
        fid = self._add_followup("stable-task", created_at=self.now - timedelta(days=2))
        _create_bridge_db(self.home, schema_version=6)
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(enable_auto_archive=False),
            clock=lambda: self.now,
        )
        r1 = reviewer.run_pass(self.ctx, force=True)
        self.assertEqual(r1.dispositions_updated, 1)
        self.assertEqual(r1.skipped_unchanged, 0)

        # Next day, same horizon bucket & evidence -> zero DB writes!
        later = self.now + timedelta(days=1)
        r2 = reviewer.run_pass(self.ctx, force=True, now=later)
        self.assertEqual(r2.items_scanned, 1)
        self.assertEqual(r2.skipped_unchanged, 1)
        self.assertEqual(r2.dispositions_updated, 0)
        self.assertIsNotNone(self.store.get_followup_lifecycle_review(fid))

    def test_recent_recall_uses_last_recalled_at_not_cumulative_count(self):
        fid_stale = self._add_followup(
            "old-recalled-appt",
            category="appointment",
            status="scheduled",
            start_at="2026-12-10",
            created_at=self.now - timedelta(days=25),
        )
        fid_recent = self._add_followup(
            "recent-recalled-appt",
            category="appointment",
            status="scheduled",
            start_at="2026-12-10",
            created_at=self.now - timedelta(days=25),
        )
        # High cumulative count with stale timestamp (20d ago) must NOT grant recent grace.
        # Recent last_recalled_at (2d ago) DOES grant grace -> stale_unresolved.
        with closing(sqlite3.connect(str(self.db_path))) as conn:
            conn.execute(
                "UPDATE facts SET recall_count = 50, last_recalled_at = ? WHERE id = ?",
                ((self.now - timedelta(days=20)).isoformat(), fid_stale),
            )
            conn.execute(
                "UPDATE facts SET recall_count = 1, last_recalled_at = ? WHERE id = ?",
                ((self.now - timedelta(days=2)).isoformat(), fid_recent),
            )
            conn.commit()
        _create_bridge_db(self.home, schema_version=6)
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(enable_auto_archive=True),
            clock=lambda: self.now,
        )
        reviewer.run_pass(self.ctx, force=True)
        self.assertEqual(self.store.get_followup_lifecycle_review(fid_stale)["disposition"], "archived_unconfirmed")
        self.assertEqual(self.store.get_followup_lifecycle_review(fid_recent)["disposition"], "stale_unresolved")
        self.assertEqual(self.store.get_followup_lifecycle_review(fid_recent)["reason_code"], "recently_recalled_past_event")

    def test_safe_defaults_first_startup_and_cli_dry_run_make_zero_archives(self):
        import io
        from contextlib import redirect_stdout
        from astakos_memory import AstakosMemoryProvider
        from astakos_memory.lifecycle_review import main as lifecycle_cli_main

        default_pol = LifecycleReviewPolicy()
        self.assertFalse(default_pol.enable_auto_archive)
        self.assertFalse(default_pol.enable_agent_reconciliation)
        self.assertFalse(default_pol.enable_duplicate_detection)
        self.assertFalse(default_pol.semantic_dedup_enabled)
        self.assertEqual(default_pol.dedup_resolution_mode, "flag_only")

        # Past historical appointment eligible for archival ONLY if auto-archive is explicitly enabled.
        fid = self._add_followup(
            "past-appt-safe-default",
            category="appointment",
            start_at="2026-12-10",
            created_at=self.now - timedelta(days=25),
        )
        _create_bridge_db(self.home, schema_version=6)
        (self.home / "astakos_memory" / "owner-links.json").write_text(
            json.dumps({"desktop": {"desktop-1": self.owner_id}}),
            encoding="utf-8",
        )

        # CLI --dry-run must exit 0, preview count, and perform zero DB writes.
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = lifecycle_cli_main(["--hermes-home", str(self.home), "--dry-run", "--force"])
        self.assertEqual(rc, 0)
        preview = json.loads(buf.getvalue())
        self.assertTrue(preview.get("dry_run"))
        self.assertEqual(preview.get("archived_unconfirmed"), 0)
        self.assertIsNone(self.store.get_followup_lifecycle_review(fid))
        self.assertIsNotNone(self.store._active_fact_by_id(fid, self.ctx, now=self.now))

        # Provider first-startup piggyback with default config (and string "false") must NOT auto-archive.
        pv = AstakosMemoryProvider()
        pv._store = self.store
        pv._owns_store = True
        pv._closed = False
        pv._hermes_home = self.home
        pv._now = lambda: self.now
        pv._provider_config_snapshot = {
            "lifecycle_review_enabled": "true",
            "lifecycle_auto_archive_enabled": "false",
        }
        pv._maybe_run_lifecycle_review(self.ctx)
        self.assertIsNotNone(self.store._active_fact_by_id(fid, self.ctx, now=self.now))
        rev = self.store.get_followup_lifecycle_review(fid)
        self.assertIsNotNone(rev)
        self.assertNotEqual(rev["disposition"], "archived_unconfirmed")

    def test_diagnostics_exposes_zero_pii_independent_lifecycle_counts(self):
        f_sup = self._add_followup("secret-title-shopping-list", content="Private groceries milk bread")
        f_agt = self._add_followup("agent-job-1", responsibility="agent")
        _create_bridge_db(
            self.home,
            schema_version=6,
            followups=[{
                "id": "bf-1",
                "profile_id": self.profile_id,
                "owner_user_id": self.owner_id,
                "bound_fact_id": f_sup,
                "status": "cancelled",
                "sends_count": 1,
                "max_sends": 1,
            }],
            candidates=[
                {"id": "c-1", "source_fact_id": f_sup, "decision": "suppressed", "reason": "owner_cancelled", "followup_id": "bf-1"},
                {"id": "c-2", "source_fact_id": f_agt, "decision": "rejected", "reason": "not_owner_responsibility"},
            ],
        )
        reviewer = LifecycleReviewer(self.store, hermes_home=self.home, clock=lambda: self.now)
        reviewer.run_pass(self.ctx, force=True)
        diag = collect_unified_diagnostics(store=self.store, ctx=self.ctx, hermes_home=self.home, now=self.now)
        fl = diag["ecosystem"]["followup_lifecycle"]
        self.assertEqual(fl["outcomes"]["active_unresolved"], 2)
        self.assertEqual(fl["active_dimensions"]["notifications_suppressed"], 1)
        self.assertEqual(fl["active_dimensions"]["agent_owned_pending"], 1)
        # Strictly zero PII in diagnostics output!
        blob = json.dumps(fl)
        self.assertNotIn("groceries", blob)
        self.assertNotIn("owner-1", blob)
        self.assertNotIn(f_sup, blob)


if __name__ == "__main__":
    unittest.main()
