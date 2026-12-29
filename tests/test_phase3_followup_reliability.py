"""Synthetic regression tests for Phase 3 real-world follow-up reliability (Memory side)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext, canonical_profile_id
from astakos_memory.curator import AstakosCurator, _CURATOR_SYSTEM_PROMPT
from astakos_memory.embedder import HashEmbedder
from astakos_memory.followup import (
    is_pending_tracked_followup,
    reconcile_followup_patch,
    sanitize_followup_v1,
)
from astakos_memory.reminder_context import ReminderReference
from astakos_memory.store import AstakosStore


class Phase3FollowupReliabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name).resolve()
        self.mem_dir = self.home / "astakos_memory"
        self.mem_dir.mkdir(parents=True)
        self.profile_id = canonical_profile_id(self.home)
        self.owner = "owner-synth-1"
        self.foreign_owner = "owner-synth-2"
        self.tg_actor = "100200300"
        self.store = AstakosStore(self.mem_dir / "astakos_memory.db", HashEmbedder(), profile_id=self.profile_id)
        self.addCleanup(self.store.close)
        self.desktop_ctx = AccessContext(
            profile_id=self.profile_id,
            user_id=self.owner,
            session_id="desk-1",
            gateway_session_key="agent:main:local:dm:desk-1",
            origin_channel="desktop",
            verified_channel="desktop",
        )
        self.tg_ctx = AccessContext(
            profile_id=self.profile_id,
            user_id=self.owner,
            session_id="tg-1",
            gateway_session_key=f"agent:main:telegram:dm:{self.tg_actor}",
            origin_channel="telegram",
            verified_channel="telegram",
        )
        self.foreign_ctx = AccessContext(
            profile_id=self.profile_id,
            user_id=self.foreign_owner,
            session_id="for-1",
            gateway_session_key="agent:main:local:dm:for-1",
            origin_channel="desktop",
            verified_channel="desktop",
        )

    def test_acknowledged_flag_sanitization_and_reconciliation(self) -> None:
        # Strict boolean accepted on pending envelopes without check_at/recheck_at.
        ack = sanitize_followup_v1({
            "category": "commitment",
            "status": "in_progress",
            "responsibility": "owner",
            "episode_key": "shift-synth-2026-12-26",
            "start_at": "2026-12-26T14:00:00+02:00",
            "end_at": "2026-12-26T22:00:00+02:00",
            "acknowledged": True,
        })
        self.assertIsNotNone(ack)
        self.assertTrue(ack["acknowledged"])
        self.assertEqual(ack["end_at"], "2026-12-26T22:00:00+02:00")

        # Non-boolean acknowledged values are ignored.
        non_bool = sanitize_followup_v1({
            "category": "commitment",
            "status": "in_progress",
            "responsibility": "owner",
            "episode_key": "shift-synth-2026-12-26",
            "acknowledged": "yes",
        })
        self.assertNotIn("acknowledged", non_bool)

        # Explicit recheck (check_at) always wins over acknowledged=True.
        with_check = sanitize_followup_v1({
            "category": "commitment",
            "status": "scheduled",
            "responsibility": "owner",
            "episode_key": "shift-synth-2026-12-26",
            "check_at": "2026-12-26T18:00:00+02:00",
            "acknowledged": True,
        })
        self.assertNotIn("acknowledged", with_check)

        # Completed envelopes drop acknowledged.
        done = sanitize_followup_v1({
            "category": "commitment",
            "status": "completed",
            "responsibility": "owner",
            "episode_key": "shift-synth-2026-12-26",
            "acknowledged": True,
        })
        self.assertNotIn("acknowledged", done)

        # Reconcile patch clears notification_question when acknowledged=True and clears acknowledged on reschedule/resolve.
        old_sv = {"followup_v1": {
            "category": "commitment",
            "status": "scheduled",
            "responsibility": "owner",
            "episode_key": "shift-synth-2026-12-26",
            "notification_title": "Synthetic Shift",
            "notification_question": "Still on for the shift?",
            "start_at": "2026-12-26T14:00:00+02:00",
        }}
        patch_ack = {"followup_v1": {
            "category": "commitment",
            "status": "in_progress",
            "acknowledged": True,
            "end_at": "2026-12-26T22:00:00+02:00",
        }}
        merged_ack = reconcile_followup_patch(
            old_sv, patch_ack, {"followup_v1": {**old_sv["followup_v1"], **patch_ack["followup_v1"]}}
        )
        self.assertTrue(merged_ack["followup_v1"]["acknowledged"])
        self.assertNotIn("notification_question", merged_ack["followup_v1"])
        self.assertFalse(is_pending_tracked_followup("fact", "", merged_ack))

        # Later explicit reschedule with check_at clears acknowledged.
        patch_recheck = {"followup_v1": {
            "category": "commitment",
            "status": "scheduled",
            "check_at": "2026-12-26T19:00:00+02:00",
        }}
        merged_recheck = reconcile_followup_patch(
            merged_ack, patch_recheck, {"followup_v1": {**merged_ack["followup_v1"], **patch_recheck["followup_v1"]}}
        )
        self.assertNotIn("acknowledged", merged_recheck["followup_v1"])
        self.assertTrue(is_pending_tracked_followup("fact", "", merged_recheck))

        # Explicit acknowledged=False clears acknowledged.
        patch_unack = {"followup_v1": {"category": "commitment", "status": "scheduled", "acknowledged": False}}
        merged_unack = reconcile_followup_patch(
            merged_ack, patch_unack, {"followup_v1": {**merged_ack["followup_v1"], **patch_unack["followup_v1"]}}
        )
        self.assertNotIn("acknowledged", merged_unack["followup_v1"])
        self.assertTrue(is_pending_tracked_followup("fact", "", merged_unack))

        # Resolving clears acknowledged.
        patch_done = {"followup_v1": {"category": "commitment", "status": "completed"}}
        merged_done = reconcile_followup_patch(
            merged_ack, patch_done, {"followup_v1": {**merged_ack["followup_v1"], **patch_done["followup_v1"]}}
        )
        self.assertNotIn("acknowledged", merged_done["followup_v1"])
        self.assertFalse(is_pending_tracked_followup("fact", "", merged_done))

        # SQL parity: if a stored record carries both acknowledged=true and check_at/recheck_at,
        # list_active_pending_followups() must still return it (matching Python validator precedence).
        t_sql = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
        for anchor_key in ("check_at", "recheck_at"):
            row = self.store.add_fact(
                f"Shift with explicit {anchor_key}.",
                ctx=self.desktop_ctx,
                entity=f"SqlParity-{anchor_key}",
                attribute="shift",
                memory_type="fact",
                visibility="user_private",
                verification_state="user_confirmed",
                structured_value={"followup_v1": {
                    "category": "commitment",
                    "status": "in_progress",
                    "responsibility": "owner",
                    "episode_key": f"sql-parity-{anchor_key}",
                    anchor_key: "2026-12-26T18:00:00+02:00",
                }},
                now=t_sql,
            )
            raw_sv = json.dumps({"followup_v1": {
                "category": "commitment",
                "status": "in_progress",
                "responsibility": "owner",
                "episode_key": f"sql-parity-{anchor_key}",
                "acknowledged": True,
                anchor_key: "2026-12-26T18:00:00+02:00",
            }})
            with self.store._lock, self.store._conn:
                self.store._conn.execute(
                    "UPDATE facts SET structured_value_json=? WHERE id=?", (raw_sv, row["id"])
                )
            pending_ids = {f["id"] for f in self.store.list_active_pending_followups(self.desktop_ctx, now=t_sql)}
            self.assertIn(row["id"], pending_ids)

    def test_case1_reminder_reply_acknowledges_started_commitment_without_completing(self) -> None:
        t0 = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)
        added = self.store.add_fact(
            "Maya has a shift on 2026-12-26 from 14:00 to 22:00.",
            ctx=self.desktop_ctx,
            entity="Maya",
            attribute="shift",
            memory_type="fact",
            visibility="user_private",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "commitment",
                "status": "scheduled",
                "responsibility": "owner",
                "episode_key": "maya-shift-2026-12-26",
                "notification_title": "Maya shift",
                "start_at": "2026-12-26T14:00:00+02:00",
            }},
            now=t0,
        )
        fid = added["id"]
        self.assertEqual(len(self.store.list_active_pending_followups(self.tg_ctx, now=t0)), 1)

        seen_prompts: list[str] = []

        def mock_llm(sys_prompt: str, user_prompt: str) -> str:
            seen_prompts.append(sys_prompt + "\n" + user_prompt)
            return json.dumps({"ops": [{
                "action": "UPDATE",
                "replaces_id": fid,
                "content": "Maya left for work; shift confirmed 14:00-22:00 on 2026-12-26.",
                "memory_type": "fact",
                "entity": "Maya",
                "attribute": "shift",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "commitment",
                    "status": "in_progress",
                    "responsibility": "owner",
                    "episode_key": "maya-shift-2026-12-26",
                    "start_at": "2026-12-26T14:00:00+02:00",
                    "end_at": "2026-12-26T22:00:00+02:00",
                    "acknowledged": True,
                }},
            }]})

        curator = AstakosCurator(self.store, llm_fn=mock_llm)
        t_reply = datetime(2026, 12, 26, 12, 13, tzinfo=timezone.utc)
        ref = ReminderReference(fid, 1, "Astakos - Reminder: Maya shift")
        res = curator.curate_turn(
            "Confirmed 2 to 10, she already left for work.",
            "Got it, shift confirmed 14:00-22:00.",
            ctx=self.tg_ctx,
            reminder_reference=ref,
            now=t_reply,
            share_owner_channels=True,
        )
        self.assertEqual(res["ops_applied"], 1, res)
        self.assertIn("acknowledged", seen_prompts[0])
        self.assertIn("in_progress", seen_prompts[0])

        # Memory keeps in_progress (NOT falsely completed), removes from active pending shortlist.
        pending = self.store.list_active_pending_followups(self.tg_ctx, now=t_reply)
        self.assertEqual(pending, [])
        # Foreign owner still cannot see the fact.
        self.assertEqual(self.store.list_active_pending_followups(self.foreign_ctx, now=t_reply), [])
        recalled, _ = self.store.search_active("Maya shift", ctx=self.desktop_ctx, top_k=5, now=t_reply)
        self.assertEqual(len(recalled), 1)
        fv = recalled[0]["structured_value"]["followup_v1"]
        self.assertEqual(fv["status"], "in_progress")
        self.assertTrue(fv["acknowledged"])
        self.assertEqual(fv["end_at"], "2026-12-26T22:00:00+02:00")

        # Unrelated reply yields NOOP.
        noop_curator = AstakosCurator(self.store, llm_fn=lambda s, u: json.dumps({"ops": [{"action": "NOOP"}]}))
        noop_res = noop_curator.curate_turn("Thanks!", "You are welcome.", ctx=self.tg_ctx, now=t_reply)
        self.assertEqual(noop_res["ops_applied"], 0)

    def test_case2_ongoing_outcome_checkin_single_episode_and_private_isolation(self) -> None:
        t0 = datetime(2026, 12, 28, 19, 58, tzinfo=timezone.utc)
        added = self.store.add_fact(
            "Relative abroad experienced a health incident; awaiting further update.",
            ctx=self.desktop_ctx,
            entity="Relative",
            attribute="health_situation",
            memory_type="fact",
            visibility="user_private",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "outcome_checkin",
                "status": "pending",
                "responsibility": "owner",
                "episode_key": "relative-health-2026-12-28",
                "notification_title": "Relative update",
                "notification_question": "How is your relative doing today?",
            }},
            now=t0,
        )
        fid = added["id"]
        self.assertIsNone(added.get("valid_until"))

        # Follow-up detail updates the SAME outcome_checkin episode instead of duplicating it.
        curator = AstakosCurator(self.store, llm_fn=lambda s, u: json.dumps({"ops": [{
            "action": "UPDATE",
            "replaces_id": fid,
            "content": "Relative received treatment and is speaking clearly with no obvious symptoms.",
            "memory_type": "fact",
            "entity": "Relative",
            "attribute": "health_situation",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "outcome_checkin",
                "status": "in_progress",
                "responsibility": "owner",
                "episode_key": "relative-health-2026-12-28",
                "notification_title": "Relative update",
                "notification_question": "How is your relative doing today?",
            }},
        }]}))
        t1 = datetime(2026, 12, 28, 20, 5, tzinfo=timezone.utc)
        res = curator.curate_turn("They are doing okay and speaking normally.", "Glad to hear.", ctx=self.desktop_ctx, now=t1)
        self.assertEqual(res["ops_applied"], 1, res)
        pending = self.store.list_active_pending_followups(self.desktop_ctx, now=t1)
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["visibility"], "user_private")
        self.assertEqual(pending[0]["structured_value"]["followup_v1"]["episode_key"], "relative-health-2026-12-28")
        # Foreign owner sees zero private check-ins.
        self.assertEqual(self.store.list_active_pending_followups(self.foreign_ctx, now=t1), [])

    def test_case3_implicit_completion_alongside_event_add_and_ambiguity_guard(self) -> None:
        t0 = datetime(2026, 12, 28, 15, 30, tzinfo=timezone.utc)
        boots = self.store.add_fact(
            "Plan to buy new running shoes on 2026-12-29.",
            ctx=self.desktop_ctx,
            entity="Alex",
            attribute="shoe_purchase",
            memory_type="fact",
            visibility="user_private",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task",
                "status": "pending",
                "responsibility": "owner",
                "episode_key": "alex-shoes-2026-12-21",
                "start_at": "2026-12-29",
            }},
            now=t0,
        )
        bid = boots["id"]

        def mock_llm(s, u):
            return json.dumps({"ops": [
                {
                    "action": "ADD",
                    "content": "Alex visited the park for an hour on 2026-12-29.",
                    "memory_type": "event",
                    "entity": "Alex",
                    "attribute": "park_visit",
                    "verification_state": "user_confirmed",
                },
                {
                    "action": "UPDATE",
                    "replaces_id": bid,
                    "content": "Alex already has the new running shoes and tested them at the park on 2026-12-29.",
                    "memory_type": "fact",
                    "entity": "Alex",
                    "attribute": "shoe_purchase",
                    "verification_state": "user_confirmed",
                    "structured_value": {"followup_v1": {
                        "category": "task",
                        "status": "completed",
                        "responsibility": "owner",
                        "episode_key": "alex-shoes-2026-12-21",
                    }},
                },
            ]})

        curator = AstakosCurator(self.store, llm_fn=mock_llm)
        t1 = datetime(2026, 12, 29, 12, 55, tzinfo=timezone.utc)
        res = curator.curate_turn(
            "Went to the park for an hour; he wanted to try out the new shoes.",
            "Nice, glad he tried them out.",
            ctx=self.desktop_ctx,
            now=t1,
        )
        self.assertEqual(res["ops_applied"], 2, res)
        self.assertEqual(self.store.list_active_pending_followups(self.desktop_ctx, now=t1), [])

        # Ambiguity guard: two competing pending tasks block blind completion.
        t2 = datetime(2026, 12, 29, 14, 0, tzinfo=timezone.utc)
        p1 = self.store.add_fact(
            "Buy outdoor shoes for Jordan.",
            ctx=self.desktop_ctx,
            entity="Jordan",
            attribute="shoes_a",
            memory_type="fact",
            visibility="user_private",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "pending", "responsibility": "owner", "episode_key": "jordan-a",
            }},
            now=t2,
        )
        self.store.add_fact(
            "Buy indoor shoes for Jordan.",
            ctx=self.desktop_ctx,
            entity="Jordan",
            attribute="shoes_b",
            memory_type="fact",
            visibility="user_private",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "pending", "responsibility": "owner", "episode_key": "jordan-b",
            }},
            now=t2,
        )
        amb_curator = AstakosCurator(self.store, llm_fn=lambda s, u: json.dumps({"ops": [{
            "action": "UPDATE",
            "replaces_id": p1["id"],
            "content": "Shoes purchased.",
            "memory_type": "fact",
            "entity": "Jordan",
            "attribute": "shoes_a",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "task", "status": "completed", "responsibility": "owner", "episode_key": "jordan-a",
            }},
        }]}))
        amb_res = amb_curator.curate_turn("Got the shoes for Jordan.", "Great.", ctx=self.desktop_ctx, now=t2)
        self.assertEqual(amb_res["ops_applied"], 0)
        self.assertEqual(amb_res["results"][0]["reason"], "clarification_required")

    def test_schedule_reminder_allows_rescheduling_acknowledged_ongoing_item(self) -> None:
        (self.mem_dir / "owner-links.json").write_text(
            json.dumps({"desktop": {"desk-actor": self.owner}}),
            encoding="utf-8",
        )
        (self.mem_dir / "config.json").write_text(json.dumps({}), encoding="utf-8")
        pv = AstakosMemoryProvider()
        self.addCleanup(pv.shutdown)
        pv.initialize(
            "desk-sched",
            hermes_home=str(self.home),
            db_path=str(self.mem_dir / "astakos_memory.db"),
            platform="desktop",
            gateway_session_key="agent:main:local:dm:desk-actor",
            embedder=HashEmbedder(),
            is_multiplexed=True,
        )
        pv.on_turn_start(1, "Check back on Maya's shift in two hours.", author_id="desk-actor")
        tctx = pv._turn_ctx()
        now = datetime.now(timezone.utc)
        added = pv._store.add_fact(
            "Maya is on shift today.",
            ctx=tctx,
            entity="Maya",
            attribute="shift",
            memory_type="fact",
            visibility="user_private",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "commitment",
                "status": "in_progress",
                "responsibility": "owner",
                "episode_key": "maya-ack-resched",
                "start_at": now.isoformat(),
                "acknowledged": True,
            }},
            now=now,
        )
        self.assertEqual(added["status"], "added", added)
        self.assertEqual(pv._store.list_active_pending_followups(tctx, now=now), [])
        future = (now + timedelta(hours=2)).replace(microsecond=0).isoformat()
        res = json.loads(pv.handle_tool_call("astakos_schedule_reminder", {
            "action": "reschedule",
            "fact_id": added["id"],
            "expected_revision": added["revision"],
            "check_at": future,
        }))
        self.assertEqual(res["status"], "committed", res)
        pending = pv._store.list_active_pending_followups(tctx, now=datetime.now(timezone.utc) + timedelta(seconds=1))
        self.assertEqual(len(pending), 1)
        env = pending[0]["structured_value"]["followup_v1"]
        self.assertNotIn("acknowledged", env)
        self.assertEqual(env["check_at"], future)
        self.assertEqual(env["status"], "scheduled")

    def test_acknowledged_ongoing_fact_preserves_lifecycle_validity_with_day_bound_prose(self) -> None:
        t0 = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
        added = self.store.add_fact(
            "Maya has an overnight shift starting 2026-12-26.",
            ctx=self.desktop_ctx,
            entity="Maya",
            attribute="overnight_shift",
            memory_type="fact",
            visibility="user_private",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "commitment",
                "status": "scheduled",
                "responsibility": "owner",
                "episode_key": "maya-overnight-2026-12-26",
                "start_at": "2026-12-26T22:00:00+02:00",
                "end_at": "2026-12-27T06:00:00+02:00",
            }},
            now=t0,
        )
        self.assertIsNone(added.get("valid_until"))

        # Direct update_fact with day-bound prose + acknowledged=True + end_at next morning.
        updated = self.store.update_fact(
            "Maya is on call today, shift ends tomorrow morning.",
            replaces_id=added["id"],
            ctx=self.desktop_ctx,
            entity="Maya",
            attribute="overnight_shift",
            memory_type="fact",
            visibility="user_private",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "commitment",
                "status": "in_progress",
                "responsibility": "owner",
                "episode_key": "maya-overnight-2026-12-26",
                "start_at": "2026-12-26T22:00:00+02:00",
                "end_at": "2026-12-27T06:00:00+02:00",
                "acknowledged": True,
            }},
            now=t0,
        )
        self.assertEqual(updated["status"], "updated", updated)
        self.assertIsNone(updated.get("valid_until"))

        # Curator UPDATE with day-bound prose + acknowledged=True must also avoid inferred midnight expiry.
        curator = AstakosCurator(self.store, llm_fn=lambda s, u: json.dumps({"ops": [{
            "action": "UPDATE",
            "replaces_id": updated["id"],
            "content": "Maya is on call today and confirmed underway until tomorrow morning.",
            "memory_type": "fact",
            "entity": "Maya",
            "attribute": "overnight_shift",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "commitment",
                "status": "in_progress",
                "responsibility": "owner",
                "episode_key": "maya-overnight-2026-12-26",
                "start_at": "2026-12-26T22:00:00+02:00",
                "end_at": "2026-12-27T06:00:00+02:00",
                "acknowledged": True,
            }},
        }]}))
        cur_res = curator.curate_turn(
            "She is on call today, ends tomorrow morning.",
            "Noted.",
            ctx=self.desktop_ctx,
            now=t0,
        )
        self.assertEqual(cur_res["ops_applied"], 1, cur_res)
        # Still active & recallable after local midnight (2026-12-27T01:00 UTC = 03:00 Athens).
        t_after_midnight = datetime(2026, 12, 27, 1, 0, tzinfo=timezone.utc)
        recalled, _ = self.store.search_active("Maya on call", ctx=self.desktop_ctx, top_k=5, now=t_after_midnight)
        self.assertEqual(len(recalled), 1)
        self.assertIsNone(recalled[0].get("valid_until"))
        self.assertTrue(recalled[0]["structured_value"]["followup_v1"]["acknowledged"])

    def test_acknowledged_episode_stays_in_ambiguity_checks_and_blocks_outdated_feedback(self) -> None:
        t0 = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
        (self.mem_dir / "owner-links.json").write_text(
            json.dumps({"desktop": {"desk-actor": self.owner}}),
            encoding="utf-8",
        )
        (self.mem_dir / "config.json").write_text(json.dumps({}), encoding="utf-8")
        # Two competing commitments under the same owner and entity/category; one is acknowledged.
        ack_item = self.store.add_fact(
            "Maya morning shift on 2026-12-26.",
            ctx=self.desktop_ctx,
            entity="Maya",
            attribute="shift_am",
            memory_type="fact",
            visibility="user_private",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "commitment",
                "status": "in_progress",
                "responsibility": "owner",
                "episode_key": "maya-shift-am",
                "acknowledged": True,
            }},
            now=t0,
        )
        pend_item = self.store.add_fact(
            "Maya evening shift on 2026-12-26.",
            ctx=self.desktop_ctx,
            entity="Maya",
            attribute="shift_pm",
            memory_type="fact",
            visibility="user_private",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "commitment",
                "status": "scheduled",
                "responsibility": "owner",
                "episode_key": "maya-shift-pm",
            }},
            now=t0,
        )

        # Notification shortlist suppresses the acknowledged one, but include_acknowledged=True retains both.
        self.assertEqual([f["id"] for f in self.store.list_active_pending_followups(self.desktop_ctx, now=t0)], [pend_item["id"]])
        self.assertEqual(
            {f["id"] for f in self.store.list_active_pending_followups(self.desktop_ctx, now=t0, include_acknowledged=True)},
            {ack_item["id"], pend_item["id"]},
        )

        # Completing EITHER item without a receipt must fail with clarification_required.
        for target_item, ep_key in ((pend_item, "maya-shift-pm"), (ack_item, "maya-shift-am")):
            cur = AstakosCurator(self.store, llm_fn=lambda s, u, tid=target_item["id"], ek=ep_key: json.dumps({"ops": [{
                "action": "UPDATE",
                "replaces_id": tid,
                "content": "Maya finished her shift.",
                "memory_type": "fact",
                "entity": "Maya",
                "attribute": "shift",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "commitment", "status": "completed", "responsibility": "owner", "episode_key": ek,
                }},
            }]}))
            res = cur.curate_turn("Maya finished the shift.", "Noted.", ctx=self.desktop_ctx, now=t0)
            self.assertEqual(res["ops_applied"], 0, res)
            self.assertEqual(res["results"][0]["reason"], "clarification_required", res)

        # Tool update completing either without disambiguation must also return clarification_required.
        pv = AstakosMemoryProvider()
        self.addCleanup(pv.shutdown)
        pv.initialize(
            "desk-amb",
            hermes_home=str(self.home),
            db_path=str(self.mem_dir / "astakos_memory.db"),
            platform="desktop",
            gateway_session_key="agent:main:local:dm:desk-actor",
            embedder=HashEmbedder(),
            is_multiplexed=True,
        )
        pv.on_turn_start(1, "Maya finished her shift.", author_id="desk-actor")
        tool_res = json.loads(pv.handle_tool_call("astakos_remember", {
            "content": "Maya finished her shift.",
            "replaces_id": ack_item["id"],
            "expected_revision": ack_item["revision"],
            "memory_type": "fact",
            "entity": "Maya",
            "attribute": "shift_am",
            "structured_value": {"followup_v1": {
                "category": "commitment", "status": "completed", "responsibility": "owner", "episode_key": "maya-shift-am",
            }},
        }))
        self.assertEqual(tool_res["status"], "rejected", tool_res)
        self.assertEqual(tool_res["reason"], "clarification_required", tool_res)

        # Outdated feedback on an acknowledged unresolved commitment must be rejected.
        fb = self.store.record_feedback(ack_item["id"], "outdated", ctx=self.desktop_ctx, reason="stale", now=t0)
        self.assertEqual(fb["status"], "rejected", fb)
        self.assertEqual(fb["reason"], "tracked_followup_requires_explicit_resolution", fb)

    def test_prompt_contract_is_language_agnostic_and_covers_all_four_cases(self) -> None:
        self.assertIn("acknowledged", _CURATOR_SYSTEM_PROMPT)
        self.assertIn("in_progress", _CURATOR_SYSTEM_PROMPT)
        self.assertIn("outcome_checkin", _CURATOR_SYSTEM_PROMPT)
        self.assertIn('"responsibility":"owner"', _CURATOR_SYSTEM_PROMPT)
        self.assertIn('"verification_state":"user_confirmed"', _CURATOR_SYSTEM_PROMPT)
        self.assertIn("unmistakable indirect evidence", _CURATOR_SYSTEM_PROMPT)
        self.assertIn("never invent an exact clock time", _CURATOR_SYSTEM_PROMPT)
        self.assertIn("end_at", _CURATOR_SYSTEM_PROMPT)
        self.assertLess(len(_CURATOR_SYSTEM_PROMPT), 5900)


if __name__ == "__main__":
    unittest.main()
