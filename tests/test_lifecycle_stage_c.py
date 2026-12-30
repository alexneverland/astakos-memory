"""Stage C tests: verified 7-state agent execution reconciliation & anti-false-completion guards."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from astakos_memory.authz import AccessContext
from astakos_memory.embedder import Embedder
from astakos_memory.hygiene import classify_synthetic_user_turn, inspect_turn_messages
from astakos_memory.lifecycle_review import (
    LifecycleReviewPolicy,
    LifecycleReviewer,
    evaluate_turn_tool_receipt,
)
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


def _write_cron_jobs(home: Path, jobs: list[dict]) -> Path:
    cron_path = home / "cron" / "jobs.json"
    cron_path.parent.mkdir(parents=True, exist_ok=True)
    cron_path.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
    return cron_path


class TestLifecycleStageC(unittest.TestCase):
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

    def _add_agent_task(
        self,
        ep: str,
        *,
        job_id: str | None = None,
        schedule_kind: str = "once",
        expected_run_at: str | None = None,
        verifiable_ok: bool = False,
        start_at: str | None = None,
        created_at: datetime | None = None,
    ) -> str:
        fv: dict = {
            "category": "task",
            "status": "scheduled" if (job_id or start_at) else "pending",
            "responsibility": "agent",
            "episode_key": ep,
        }
        if start_at:
            fv["start_at"] = start_at
        if job_id:
            ref: dict = {
                "kind": "hermes_cron",
                "job_id": job_id,
                "schedule_kind": schedule_kind,
                "completion_verifiable_by_job_ok": verifiable_ok,
            }
            if expected_run_at:
                ref["expected_run_at"] = expected_run_at
            fv["agent_execution_ref"] = ref
            fv["agent_execution"] = {"status": "scheduled"}
        res = self.store.add_fact(
            f"Agent task {ep}",
            ctx=self.ctx,
            visibility="user_private",
            importance=0.75,
            verification_state="user_confirmed",
            structured_value={"followup_v1": fv},
            now=created_at or (self.now - timedelta(hours=2)),
        )
        self.assertEqual(res["status"], "added")
        return res["id"]

    def test_generic_tool_exit_zero_maps_to_attempted_not_completed(self):
        messages = [
            {"role": "user", "content": "Run the check"},
            {"role": "tool", "name": "terminal", "tool_call_id": "call-1", "content": '{"exit_code": 0, "output": "ok"}'},
            {"role": "assistant", "content": "Done! Everything is completed!"},
        ]
        info = inspect_turn_messages(messages, "Run the check")
        self.assertEqual(len(info.tool_receipts), 1)
        st, reason, verified = evaluate_turn_tool_receipt(info.tool_receipts[0])
        self.assertEqual(st, "attempted")
        self.assertFalse(verified)

    def test_partial_tool_execution_stays_partially_completed(self):
        messages = [
            {"role": "user", "content": "Process both items"},
            {"role": "tool", "name": "worker", "tool_call_id": "call-2", "content": '{"status": "partial", "partial": true}'},
        ]
        info = inspect_turn_messages(messages, "Process both items")
        st, _, verified = evaluate_turn_tool_receipt(info.tool_receipts[0])
        self.assertEqual(st, "partially_completed")
        self.assertFalse(verified)

    def test_cronjob_manage_receipt_extracts_safe_job_metadata(self):
        messages = [
            {"role": "user", "content": "Check AC at noon"},
            {
                "role": "tool",
                "name": "cronjob_manage",
                "tool_call_id": "call-3",
                "content": json.dumps({
                    "status": "created",
                    "job_id": "job-ac-001",
                    "schedule": {"kind": "once", "run_at": "2026-12-30T12:00:00+02:00"},
                }),
            },
        ]
        info = inspect_turn_messages(messages, "Check AC at noon")
        r = info.tool_receipts[0]
        self.assertEqual(r.cron_job_id, "job-ac-001")
        self.assertEqual(r.schedule_kind, "once")
        self.assertEqual(r.expected_run_at, "2026-12-30T12:00:00+02:00")
        self.assertFalse(r.has_explicit_completion_signal)

    def test_one_shot_cron_verified_vs_unverified_and_failed_vs_missing(self):
        f_ver = self._add_agent_task("agent-ver", job_id="j-ver", verifiable_ok=True)
        f_unver = self._add_agent_task("agent-unver", job_id="j-unver", verifiable_ok=False)
        f_fail = self._add_agent_task("agent-fail", job_id="j-fail", verifiable_ok=True)
        f_miss = self._add_agent_task("agent-miss", job_id="j-deleted", verifiable_ok=True)
        _write_cron_jobs(self.home, [
            {"id": "j-ver", "state": "completed", "last_status": "ok", "last_run_at": (self.now - timedelta(minutes=10)).isoformat()},
            {"id": "j-unver", "state": "completed", "last_status": "ok", "last_run_at": (self.now - timedelta(minutes=10)).isoformat()},
            {"id": "j-fail", "state": "completed", "last_status": "error", "last_run_at": (self.now - timedelta(minutes=10)).isoformat()},
        ])
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(enable_agent_reconciliation=True, enable_auto_archive=False),
            clock=lambda: self.now,
        )
        reviewer.run_pass(self.ctx, force=True)

        # Verified self-contained job -> completed with provenance_source='cron_receipt'.
        ver_fact = self.store._active_fact_by_id(f_ver, self.ctx, now=self.now)
        self.assertEqual(ver_fact["structured_value"]["followup_v1"]["status"], "completed")
        self.assertEqual(ver_fact["structured_value"]["followup_v1"]["agent_execution"]["status"], "completed")
        self.assertEqual(ver_fact["provenance_source"], "cron_receipt")

        # Unverified side-effect job -> attempted, stays pending!
        unver_fact = self.store._active_fact_by_id(f_unver, self.ctx, now=self.now)
        self.assertEqual(unver_fact["structured_value"]["followup_v1"]["status"], "scheduled")
        self.assertEqual(unver_fact["structured_value"]["followup_v1"]["agent_execution"]["status"], "attempted")

        # Failed job -> failed, NEVER owner cancelled!
        fail_fact = self.store._active_fact_by_id(f_fail, self.ctx, now=self.now)
        self.assertEqual(fail_fact["structured_value"]["followup_v1"]["status"], "scheduled")
        self.assertEqual(fail_fact["structured_value"]["followup_v1"]["agent_execution"]["status"], "failed")

        # Deleted/missing job -> unknown, NEVER owner cancelled!
        miss_fact = self.store._active_fact_by_id(f_miss, self.ctx, now=self.now)
        self.assertEqual(miss_fact["structured_value"]["followup_v1"]["status"], "scheduled")
        self.assertEqual(miss_fact["structured_value"]["followup_v1"]["agent_execution"]["status"], "unknown")

    def test_recurring_cron_occurrence_mismatch_rejected(self):
        expected = self.now - timedelta(hours=1)
        f_rec = self._add_agent_task(
            "agent-rec",
            job_id="j-rec",
            schedule_kind="cron",
            expected_run_at=expected.isoformat(),
            verifiable_ok=True,
        )
        # last_run_at is from yesterday (24h earlier) -> occurrence mismatch!
        _write_cron_jobs(self.home, [
            {"id": "j-rec", "state": "scheduled", "last_status": "ok", "last_run_at": (expected - timedelta(days=1)).isoformat()},
        ])
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(enable_agent_reconciliation=True, enable_auto_archive=False),
            clock=lambda: self.now,
        )
        reviewer.run_pass(self.ctx, force=True)
        rec_fact = self.store._active_fact_by_id(f_rec, self.ctx, now=self.now)
        self.assertEqual(rec_fact["structured_value"]["followup_v1"]["status"], "scheduled")
        self.assertEqual(
            rec_fact["structured_value"]["followup_v1"]["agent_execution"]["reason"],
            "recurring_occurrence_mismatch",
        )

    def test_unverified_past_dated_agent_task_archives_as_unconfirmed(self):
        fid = self._add_agent_task(
            "agent-old-unlinked",
            start_at="2026-12-20T12:00:00+00:00",
            created_at=self.now - timedelta(days=10),
        )
        reviewer = LifecycleReviewer(
            self.store,
            hermes_home=self.home,
            policy=LifecycleReviewPolicy(enable_agent_reconciliation=True, enable_auto_archive=True),
            clock=lambda: self.now,
        )
        rep = reviewer.run_pass(self.ctx, force=True)
        self.assertEqual(rep.archived_unconfirmed, 1)
        rev = self.store.get_followup_lifecycle_review(fid)
        self.assertEqual(rev["disposition"], "archived_unconfirmed")
        self.assertEqual(rev["reason_code"], "past_agent_schedule_unconfirmed")

    def test_synthetic_cron_turn_still_blocked_as_owner_confirmation(self):
        is_syn, _reason = classify_synthetic_user_turn(
            "[Cron delivery: j-ver] Task completed successfully.",
            agent_context="cron",
        )
        self.assertTrue(is_syn)


if __name__ == "__main__":
    unittest.main()
