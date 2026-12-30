"""Stage B tests: safe archival, suppression preservation, rc.18 ambiguity preserved, late owner resolution."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from astakos_memory.authz import AccessContext
from astakos_memory.embedder import Embedder
from astakos_memory.followup import (
    competing_pending_followups,
    is_archived_unconfirmed_followup,
    is_notification_suppressed_followup,
)
from astakos_memory.lifecycle_review import LifecycleReviewPolicy, LifecycleReviewer
from astakos_memory.store import AstakosStore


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


def _create_bridge_db(home: Path, *, followups=(), candidates=()) -> Path:
    db_path = home / "plugin-data" / "astakos-followup-bridge" / "bridge.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("CREATE TABLE cursor_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)")
        conn.execute("INSERT INTO cursor_meta VALUES ('schema_version', '6', '2026-12-30T00:00:00+00:00')")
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
    return db_path


class TestLifecycleStageB(unittest.TestCase):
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

    def _add_followup(self, ep: str, content: str, *, category="appointment", status="scheduled", start_at=None, importance=0.75, created_at=None):
        fv = {"category": category, "status": status, "responsibility": "owner", "episode_key": ep}
        if start_at:
            fv["start_at"] = start_at
        res = self.store.add_fact(
            content,
            ctx=self.ctx,
            visibility="user_private",
            importance=importance,
            verification_state="user_confirmed",
            structured_value={"followup_v1": fv},
            now=created_at or self.now,
        )
        self.assertEqual(res["status"], "added")
        return res["id"]

    def test_archival_does_not_fabricate_completion_and_allows_late_owner_resolution(self):
        fid = self._add_followup(
            "clinic-visit-2026-12-10",
            "Appointment at the clinic on 2026-12-10.",
            start_at="2026-12-10",
            created_at=self.now - timedelta(days=25),
        )
        _create_bridge_db(self.home)
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(enable_auto_archive=True),
            clock=lambda: self.now,
        )
        rep = reviewer.run_pass(self.ctx, force=True)
        self.assertEqual(rep.archived_unconfirmed, 1)

        # Fact is archived, original status preserved (NOT completed or cancelled!).
        with closing(sqlite3.connect(str(self.db_path))) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT status, revision, structured_value_json FROM facts WHERE id=?", (fid,)).fetchone()
        self.assertEqual(row["status"], "archived")
        self.assertEqual(row["revision"], 2)
        import json
        sv = json.loads(row["structured_value_json"])
        self.assertTrue(is_archived_unconfirmed_followup(sv))
        self.assertEqual(sv["followup_v1"]["status"], "scheduled")  # Honest!

        # Historically accessible via list_archived_unconfirmed_followups.
        hist = self.store.list_archived_unconfirmed_followups(self.ctx)
        self.assertEqual([h["id"] for h in hist], [fid])

        # Late explicit owner completion resolves cleanly via lineage supersession.
        resolved = self.store.resolve_archived_followup(
            fid,
            2,
            ctx=self.ctx,
            new_status="completed",
            content="Owner confirmed the 2026-12-10 clinic visit was completed.",
            now=self.now,
        )
        self.assertEqual(resolved["status"], "updated")
        self.assertEqual(resolved["resolved_status"], "completed")
        self.assertEqual(resolved["revision"], 3)
        self.assertEqual(resolved["superseded_ids"], [fid])
        self.assertEqual(self.store.list_archived_unconfirmed_followups(self.ctx), [])

    def test_resolve_archived_followup_enforces_completion_validator(self):
        fid = self._add_followup(
            "clinic-visit-val",
            "Appointment at the clinic on 2026-12-10.",
            start_at="2026-12-10",
            created_at=self.now - timedelta(days=25),
        )
        _create_bridge_db(self.home)
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(enable_auto_archive=True),
            clock=lambda: self.now,
        )
        reviewer.run_pass(self.ctx, force=True)

        def _reject_validator(old_fact, live_pending):
            return {"reason": "conflicting_completion_date"}

        rej = self.store.resolve_archived_followup(
            fid, 2, ctx=self.ctx, new_status="completed",
            content="Wrong date claim.", pending_completion_validator=_reject_validator, now=self.now,
        )
        self.assertEqual(rej["status"], "rejected")
        self.assertEqual(rej["reason"], "conflicting_completion_date")
        # Remains archived_unconfirmed untouched!
        self.assertEqual([h["id"] for h in self.store.list_archived_unconfirmed_followups(self.ctx)], [fid])

    def test_curator_late_resolution_of_archived_unconfirmed_without_polluting_active_ambiguity(self):
        from astakos_memory.curator import AstakosCurator

        f_arch = self._add_followup(
            "clinic-visit-archived",
            "Appointment at the clinic on 2026-12-10.",
            start_at="2026-12-10",
            created_at=self.now - timedelta(days=25),
        )
        f_active = self._add_followup(
            "clinic-followup-active",
            "Call the clinic for blood test results.",
            category="task",
            status="pending",
            created_at=self.now - timedelta(days=1),
        )
        _create_bridge_db(self.home)
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(enable_auto_archive=True),
            clock=lambda: self.now,
        )
        reviewer.run_pass(self.ctx, force=True)

        # Confirm archived item is NOT in active pending list (never pollutes ambiguity).
        active_ids = {f["id"] for f in self.store.list_active_pending_followups(self.ctx, now=self.now)}
        self.assertNotIn(f_arch, active_ids)
        self.assertIn(f_active, active_ids)

        captured_prompts: list[str] = []

        def _fake_llm(system_prompt: str, user_prompt: str) -> str:
            captured_prompts.append(user_prompt)
            return (
                '{"ops": [{"action": "UPDATE", "replaces_id": "' + f_arch + '", '
                '"content": "Owner completed the 2026-12-10 clinic visit.", '
                '"memory_type": "fact", "verification_state": "user_confirmed", '
                '"evidence_span": "went to the clinic appointment on 2026-12-10", '
                '"structured_value": {"followup_v1": {"category": "appointment", "status": "completed", '
                '"responsibility": "owner", "episode_key": "clinic-visit-archived"}}}]}'
            )

        curator = AstakosCurator(self.store, llm_fn=_fake_llm)
        out = curator.curate_turn(
            user_text="Actually I went to the clinic appointment on 2026-12-10.",
            assistant_text="Great, glad you made it.",
            ctx=self.ctx,
            now=self.now,
        )
        self.assertEqual(out["status"], "curated")
        self.assertTrue(any("archived_unconfirmed" in p for p in captured_prompts))
        self.assertEqual(self.store.list_archived_unconfirmed_followups(self.ctx), [])

    def test_curator_rejects_archived_resolution_with_conflicting_owner_date(self):
        from astakos_memory.curator import AstakosCurator

        f_arch = self._add_followup(
            "clinic-visit-date-conflict",
            "Appointment at the clinic on 2026-12-10.",
            start_at="2026-12-10",
            created_at=self.now - timedelta(days=25),
        )
        _create_bridge_db(self.home)
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(enable_auto_archive=True),
            clock=lambda: self.now,
        )
        reviewer.run_pass(self.ctx, force=True)

        def _fake_llm(system_prompt: str, user_prompt: str) -> str:
            return (
                '{"ops": [{"action": "UPDATE", "replaces_id": "' + f_arch + '", '
                '"content": "Owner completed the clinic visit on 2026-12-20.", '
                '"memory_type": "fact", "verification_state": "user_confirmed", '
                '"evidence_span": "went to the clinic appointment on 2026-12-20", '
                '"structured_value": {"followup_v1": {"category": "appointment", "status": "completed", '
                '"responsibility": "owner", "episode_key": "clinic-visit-date-conflict"}}}]}'
            )

        curator = AstakosCurator(self.store, llm_fn=_fake_llm)
        out = curator.curate_turn(
            user_text="Actually I went to the clinic appointment on 2026-12-20.",
            assistant_text="Got it.",
            ctx=self.ctx,
            now=self.now,
        )
        op_results = out.get("results") or []
        self.assertTrue(
            any(r.get("status") == "rejected" and r.get("reason") == "conflicting_completion_date" for r in op_results),
            out,
        )
        # Archived fact remains untouched.
        self.assertEqual([h["id"] for h in self.store.list_archived_unconfirmed_followups(self.ctx)], [f_arch])

    def test_forgotten_fact_cannot_be_resurrected_via_resolve_archived(self):
        fid = self._add_followup("forgotten-ep", "Forgotten task.")
        self.store.forget_fact(fid, ctx=self.ctx, reason="owner_forget", now=self.now)
        res = self.store.resolve_archived_followup(
            fid,
            1,
            ctx=self.ctx,
            new_status="completed",
            content="Should not resurrect.",
            now=self.now,
        )
        self.assertEqual(res["status"], "rejected")
        self.assertEqual(res["reason"], "target_not_archived_unconfirmed")

    def test_suppressed_commitments_remain_active_and_eligible_for_resolution_and_ambiguity(self):
        f_sup = self._add_followup(
            "kitchen-stools-pickup",
            "Pickup the kitchen stools from the store.",
            category="task",
            status="scheduled",
        )
        f_peer = self._add_followup(
            "kitchen-stools-cash",
            "Withdraw cash for the kitchen stools.",
            category="task",
            status="pending",
        )
        _create_bridge_db(
            self.home,
            followups=[{
                "id": "bf-sup",
                "profile_id": self.profile_id,
                "owner_user_id": self.owner_id,
                "bound_fact_id": f_sup,
                "status": "cancelled",
                "sends_count": 1,
                "max_sends": 1,
            }],
            candidates=[{
                "id": "c-sup",
                "source_fact_id": f_sup,
                "decision": "suppressed",
                "reason": "owner_cancelled",
                "followup_id": "bf-sup",
            }],
        )
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(enable_auto_archive=True),
            clock=lambda: self.now,
        )
        reviewer.run_pass(self.ctx, force=True)

        # Suppressed record MUST remain active and returned by list_active_pending_followups!
        pending = self.store.list_active_pending_followups(self.ctx, now=self.now)
        pending_ids = {f["id"] for f in pending}
        self.assertIn(f_sup, pending_ids)
        self.assertIn(f_peer, pending_ids)

        # Review table tracks suppression independently without mutating outcome.
        rev = self.store.get_followup_lifecycle_review(f_sup)
        self.assertEqual(rev["notification_suppressed"], 1)
        self.assertEqual(rev["disposition"], "notifications_suppressed")

        # Ambiguity check MUST still see the suppressed commitment!
        target = next(f for f in pending if f["id"] == f_peer)
        comp = competing_pending_followups(
            target,
            pending,
            owner_text="Done with the kitchen stools.",
            now=self.now,
        )
        self.assertTrue(any(c["id"] == f_sup for c in comp))

    def test_active_bridge_followup_never_auto_archived(self):
        fid = self._add_followup(
            "active-bridge-appt",
            "Active enrolled appointment.",
            category="appointment",
            status="scheduled",
            start_at="2026-12-10",
            created_at=self.now - timedelta(days=25),
        )
        _create_bridge_db(
            self.home,
            followups=[{
                "id": "bf-act",
                "profile_id": self.profile_id,
                "owner_user_id": self.owner_id,
                "bound_fact_id": fid,
                "status": "active",
                "sends_count": 0,
                "max_sends": 1,
            }],
            candidates=[{
                "id": "c-act",
                "source_fact_id": fid,
                "decision": "enrolled",
                "reason": "explicit_schedule",
                "followup_id": "bf-act",
            }],
        )
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(enable_auto_archive=True),
            clock=lambda: self.now,
        )
        rep = reviewer.run_pass(self.ctx, force=True)
        self.assertEqual(rep.archived_unconfirmed, 0)
        self.assertIsNotNone(self.store._active_fact_by_id(fid, self.ctx, now=self.now))


if __name__ == "__main__":
    unittest.main()
