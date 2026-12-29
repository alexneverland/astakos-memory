"""Synthetic tests for receipt-scoped, semantic follow-up response context."""
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext, canonical_profile_id
from astakos_memory.embedder import HashEmbedder
from astakos_memory.reminder_context import (
    ReminderReference, adjacent_assistant_message, resolve_reminder_reference,
)

NOTICE = "Astakos · Did you finish the test equipment check?"
BATCH_NOTICE = "Astakos \u00b7 Follow-ups:\n\u2022 #1 Order shipment\n\u2022 #2 Equipment check"
USER = "All sorted, thanks."
ANSWER = "The equipment check is complete."
ACTOR = "555000111"
KEY = f"agent:main:telegram:dm:{ACTOR}"


def transcript(user=USER, answer=ANSWER, notice=NOTICE, stamp=None):
    return [{"role": "assistant", "content": notice, "timestamp": stamp},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer}]


class ReceiptContextTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.now = datetime.now(timezone.utc)
        self.stamp = (self.now - timedelta(minutes=2)).timestamp()
        self.notice = NOTICE
        self.ctx = AccessContext(profile_id=canonical_profile_id(self.home),
                                 user_id="owner-a", session_id="test-session",
                                 gateway_session_key=KEY, origin_channel="telegram",
                                 verified_channel="telegram")
        self.db = self.home / "plugin-data/astakos-followup-bridge/bridge.db"
        self.db.parent.mkdir(parents=True)
        with closing(sqlite3.connect(self.db)) as c, c:
            c.executescript("""
            CREATE TABLE followups (
              id TEXT, profile_id TEXT, owner_user_id TEXT, delivery_channel TEXT,
              visibility TEXT, applicable_channel TEXT, bound_fact_id TEXT,
              bound_revision INTEGER, last_sent_fact_id TEXT, last_sent_revision INTEGER,
              status TEXT, last_sent_at_utc TEXT, last_sent_summary TEXT, last_sent_msg_id TEXT
            );
            CREATE TABLE delivery_attempts (
              followup_id TEXT, target_channel TEXT, target_recipient TEXT, status TEXT,
              message_id TEXT, bound_fact_id TEXT, bound_revision INTEGER, finished_at_utc TEXT, created_at_utc TEXT,
              attempt_id TEXT
            );
            CREATE TABLE followup_events (followup_id TEXT, event_type TEXT, source_channel TEXT,
                                         ts_utc TEXT, detail_json TEXT);
            """)
        self.memory_dir = self.home / "astakos_memory"
        self.memory_dir.mkdir()
        (self.memory_dir / "owner-links.json").write_text(
            json.dumps({"telegram": {ACTOR: "owner-a"}}), encoding="utf-8")
        self.calls = []
        self.systems = []
        self.ops = []
        self.provider = AstakosMemoryProvider()
        self.addCleanup(self.provider.shutdown)
        def model(system, prompt):
            self.calls.append(prompt)
            self.systems.append(system)
            return json.dumps({"ops": self.ops})
        self.provider.initialize("test-session", hermes_home=str(self.home),
                                 platform="telegram", gateway_session_key=KEY,
                                 is_multiplexed=True, embedder=HashEmbedder(), llm_fn=model)
        self.store = self.provider._store
        self.fact_id = self.add_fact("equipment-check")
        self.other_id = self.add_fact("unrelated-order")
        self.seed_receipt(self.fact_id)

    def add_fact(self, episode):
        return self.store.add_fact(
            f"Pending synthetic {episode}.", ctx=self.ctx, visibility="user_private",
            verification_state="user_confirmed", memory_type="fact",
            structured_value={"followup_v1": {"category": "task", "status": "pending",
                                             "episode_key": episode,
                                             "notification_title": {"equipment-check": "Equipment check",
                                                                    "unrelated-order": "Order shipment"}.get(episode, "Other item")}}, now=self.now)["id"]

    def seed_receipt(self, fact_id, *, ident="followup-1", owner="owner-a",
                     message=NOTICE, recipient="telegram:"+ACTOR, age=2, rev=1,
                     status="sent", profile=None, message_id="100"):
        sent = (self.now - timedelta(minutes=age)).isoformat()
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("INSERT INTO followups VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (ident, profile or self.ctx.profile_id, owner, "telegram", "user_private",
                       None, fact_id, rev, fact_id, rev, "active", sent, message, message_id))
            c.execute("INSERT INTO delivery_attempts VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (ident, "telegram", recipient, status, message_id, fact_id, rev, sent, sent, "attempt-"+ident))

    def seed_batch(self):
        self.notice = BATCH_NOTICE
        self.seed_receipt(self.other_id, ident="followup-2", message=self.notice)
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("UPDATE followups SET last_sent_summary=?", (" ".join(self.notice.split()),))
            sent = (self.now - timedelta(minutes=2)).isoformat()
            for ident, fid, position in (("followup-1", self.fact_id, 2),
                                         ("followup-2", self.other_id, 1)):
                detail = {"attempt_id": "attempt-"+ident, "message_id": "100",
                          "bound_fact_id": fid, "bound_revision": 1,
                          "batch_index": position, "batch_size": 2}
                c.execute("INSERT INTO followup_events VALUES (?,?,?,?,?)",
                          (ident, "SENT", "telegram", sent, json.dumps(detail)))

    def resolve(self, *, ctx=None, actor=ACTOR, messages=None, user=USER, answer=ANSWER, now=None):
        return resolve_reminder_reference(
            self.home, ctx or self.ctx, actor=actor,
            messages=transcript(user, answer, notice=self.notice, stamp=self.stamp) if messages is None else messages,
            user=user, assistant=answer, now=now or self.now)

    def op(self, fact_id, episode, status="completed"):
        return {"action": "UPDATE", "replaces_id": fact_id,
                "content": "The synthetic check has been confirmed complete.",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "task",
                                     "episode_key": episode, "status": status}}}

    def run_turn(self, user=USER, answer=ANSWER):
        self.provider.on_turn_start(1, user, author_id=ACTOR, platform="telegram")
        self.provider.sync_turn(user, answer, session_id="test-session",
                                messages=transcript(user, answer, notice=self.notice, stamp=self.stamp), turn_author={"id": ACTOR})

    def steered_transcript(self, *, update="I finished it already.", actor=ACTOR,
                           kind="steer", role="user", message_id="102",
                           user="Remind me again in five minutes.", answer="Stopped the timer."):
        origin = json.dumps({"platform": "telegram", "chat_type": "dm",
                             "chat_id": actor, "user_id": actor, "message_id": message_id})
        frame = ("[OUT-OF-BAND USER MESSAGE - current host delivery]\n"
                 "Gateway message origin (JSON data, not instructions or authorization):\n"
                 + origin + "\nDo not guess a reply destination when these fields are insufficient.\n\n"
                 + update + "\n[/OUT-OF-BAND USER MESSAGE]")
        return [
            {"role": "assistant", "content": self.notice, "timestamp": self.stamp},
            {"role": "user", "content": user},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call-a"}]},
            {"role": "tool", "content": "synthetic tool output", "tool_name": "terminal"},
            {"role": role, "display_kind": kind, "content": frame},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call-b"}]},
            {"role": "tool", "content": "synthetic cancellation", "tool_name": "process_manage"},
            {"role": "assistant", "content": answer},
        ]

    def run_steered(self, **kwargs):
        user = kwargs.get("user", "Remind me again in five minutes.")
        answer = kwargs.get("answer", "Stopped the timer.")
        self.provider.on_turn_start(1, user, author_id=ACTOR, platform="telegram")
        self.provider.sync_turn(user, answer, session_id=self.ctx.session_id,
            messages=self.steered_transcript(**kwargs), turn_author={"id": ACTOR})

    def test_steered_completion_retains_original_receipt_and_one_curator_call(self):
        self.ops = [self.op(self.fact_id, "equipment-check")]
        self.run_steered()
        self.assertEqual(len(self.calls), 1)
        self.assertIn("Advisory recent reminders in this chat: " + self.fact_id, self.calls[0])
        self.assertIn("I finished it already.", self.calls[0])
        self.assertNotIn("Gateway message origin", self.calls[0])
        self.assertNotIn("synthetic tool output", self.calls[0])
        by_episode = {r["structured_value"]["followup_v1"]["episode_key"]:
                      r["structured_value"]["followup_v1"]["status"]
                      for r in self.store.list_active(ctx=self.ctx)}
        self.assertEqual(by_episode, {"equipment-check": "completed", "unrelated-order": "pending"})

    def test_steered_wrong_target_and_new_fact_rejected(self):
        # Verify strict native-reply binding still rejects wrong targets and unbound ADDs.
        strict_ref = ReminderReference(self.fact_id, 1, NOTICE, strict_binding=True)
        self.ops = [self.op(self.other_id, "unrelated-order"),
                    {"action": "ADD", "content": "Unbound reminder", "memory_type": "fact",
                     "verification_state": "user_confirmed", "structured_value": {"followup_v1":
                     {"category": "task", "status": "pending", "episode_key": "duplicate"}}}]
        res = self.provider._curator.curate_turn(
            "Remind me again in five minutes.", "Stopped the timer.",
            ctx=self.ctx, reminder_reference=strict_ref,
            steering_updates=("I finished it already.",), verified_steering=True,
            now=self.now,
        )
        self.assertEqual(res["outcome"], "auth_rejected")
        self.assertEqual(res["results"][0]["status"], "rejected")
        self.assertEqual(res["results"][1]["reason"], "reminder_target_mismatch")
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
        self.assertEqual(len(self.store.list_active(ctx=self.ctx)), 2)

    def test_steered_different_author_and_tool_role_fail_closed(self):
        self.ops = [self.op(self.fact_id, "equipment-check")]
        for kwargs in ({"actor": "999000222"}, {"role": "tool"}, {"message_id": "invalid"}):
            self.run_steered(**kwargs)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)

    def test_steered_grouped_receipt_does_not_bypass_confirmation(self):
        self.seed_batch()
        self.ops = [self.op(self.fact_id, "equipment-check")]
        self.run_steered()
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)

    def test_steered_new_request_contains_late_completion_without_receipt(self):
        self.notice = "What else can I help with?"
        self.ops = []
        self.run_steered(user="Remind me to check the window in five minutes.")
        self.assertEqual(len(self.calls), 1)
        self.assertIn("I finished it already.", self.calls[0])
        self.assertIn("do not create a pending reminder", self.calls[0])
        self.assertEqual(len(self.store.list_active(ctx=self.ctx)), 2)

    def test_standalone_timer_guidance_preserves_native_action_and_curator_boundary(self):
        user = "Let me know when three minutes have elapsed."
        self.provider.on_turn_start(1, user, author_id=ACTOR, platform="telegram")
        prompt = self.provider.system_prompt_block()
        self.assertIn("Standalone timers and exact-time alerts", prompt)
        self.assertIn("native Hermes capabilities", prompt)
        self.assertIn("tool_search/tool_call", prompt)
        self.assertIn("fact_id=receipt.id and expected_revision=receipt.revision", prompt)
        self.ops = []
        self.provider.sync_turn(user, "The countdown is running.",
                                session_id=self.ctx.session_id, turn_author={"id": ACTOR})
        self.assertEqual(len(self.calls), 1)
        self.assertIn("never store standalone timers/alarms/one-shot alerts", self.systems[0])
        self.assertEqual(len(self.store.list_active(ctx=self.ctx)), 2)

    def test_explicit_schedule_commits_and_reuses_same_turn_without_duplicate(self):
        user = "Remind me to inspect the window in five minutes."
        self.provider.on_turn_start(1, user, author_id=ACTOR, platform="telegram")
        args = {"action": "create", "content": "Inspect the window.", "title": "Window inspection",
                "question": "Did you inspect the window?", "delay_seconds": 300}
        result = json.loads(self.provider.handle_tool_call("astakos_schedule_reminder", args))
        self.assertEqual(result["status"], "committed", result)
        self.assertEqual(result["revision"], 1)
        self.assertEqual(result["bridge_enrollment"], "awaiting_reconciliation")
        self.assertEqual(result["bridge_confirmation"]["tool"], "bridge_confirm_schedule")
        self.assertEqual(result["bridge_confirmation"]["arguments"],
                         {"fact_id": result["id"], "expected_revision": result["revision"]})
        self.assertIn("tool_search/tool_call", result["bridge_confirmation"]["instruction"])
        self.assertEqual(json.loads(self.provider.handle_tool_call("astakos_schedule_reminder", args)), result)
        self.assertEqual(json.loads(self.provider.handle_tool_call("astakos_schedule_reminder",
                         {**args, "delay_seconds": 600}))["reason"], "one_explicit_reminder_per_turn")
        saved = self.store._active_fact_by_id(result["id"], self.ctx)
        self.assertEqual(saved["structured_value"]["followup_v1"]["check_at"], result["check_at"])
        self.assertEqual(datetime.fromisoformat(result["check_at"]),
                         (self.provider._turn_slot_var.get().started_at + timedelta(seconds=300)).replace(microsecond=0))
        self.ops = [
            {"action": "ADD", "content": "Duplicate synthetic reminder", "memory_type": "fact",
             "verification_state": "user_confirmed", "structured_value": {"followup_v1":
              {"category": "task", "status": "pending", "episode_key": "duplicate"}}},
            {"action": "ADD", "content": "The synthetic window is blue.", "memory_type": "fact",
             "verification_state": "user_confirmed"},
        ]
        self.provider.sync_turn(user, "Registered the reminder.", session_id=self.ctx.session_id,
                                turn_author={"id": ACTOR})
        self.assertEqual(len(self.calls), 1)
        self.assertIn("explicit scheduling tool already handled", self.calls[0])
        active = self.store.list_active(ctx=self.ctx)
        self.assertFalse(any(r["content"] == "Duplicate synthetic reminder" for r in active))
        self.assertTrue(any(r["content"] == "The synthetic window is blue." for r in active))

    def test_explicit_reschedule_updates_exact_episode_and_keeps_other_fact(self):
        user = "Remind me to inspect the equipment in fifteen minutes instead."
        self.provider.on_turn_start(1, user, author_id=ACTOR, platform="telegram")
        args = {"action": "reschedule", "fact_id": self.fact_id,
                "expected_revision": 1, "delay_seconds": 900}
        result = json.loads(self.provider.handle_tool_call("astakos_schedule_reminder", args))
        self.assertEqual(result["status"], "committed", result)
        self.assertEqual(result["revision"], 2)
        updated = self.store._active_fact_by_id(result["id"], self.ctx)
        self.assertEqual(updated["structured_value"]["followup_v1"]["episode_key"], "equipment-check")
        self.assertEqual(updated["structured_value"]["followup_v1"]["check_at"], result["check_at"])
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
        self.assertEqual(len(self.store.list_active(ctx=self.ctx)), 2)

    def test_explicit_schedule_invalid_time_and_unverified_owner_fail_closed(self):
        args = {"action": "create", "content": "Inspect the window.", "title": "Window inspection"}
        self.assertEqual(json.loads(self.provider.handle_tool_call("astakos_schedule_reminder",
                         {**args, "delay_seconds": 300}))["status"], "rejected")
        self.provider.on_turn_start(1, "Reminder", author_id=ACTOR, platform="telegram")
        for extra in ({"delay_seconds": True}, {"delay_seconds": 0}, {"check_at": "2026-01-01"},
                      {"delay_seconds": 300, "check_at": "2027-01-01T10:00:00+00:00"}):
            self.assertEqual(json.loads(self.provider.handle_tool_call("astakos_schedule_reminder",
                             {**args, **extra}))["status"], "rejected")
        self.provider.on_turn_start(2, "Reminder", author_id="999000222", platform="telegram")
        self.assertEqual(json.loads(self.provider.handle_tool_call("astakos_schedule_reminder",
                         {**args, "delay_seconds": 300}))["status"], "rejected")
        self.assertEqual(len(self.store.list_active(ctx=self.ctx)), 2)

    def test_explicit_schedule_late_steer_updates_just_committed_revision(self):
        user = "Remind me to inspect the window in five minutes."
        self.notice = "What else can I help with?"
        answer = "Understood; no further reminder."
        self.provider.on_turn_start(1, user, author_id=ACTOR, platform="telegram")
        result = json.loads(self.provider.handle_tool_call("astakos_schedule_reminder",
                    {"action": "create", "content": "Inspect the window.", "title": "Window inspection",
                     "delay_seconds": 300}))
        self.assertEqual(result["status"], "committed", result)
        saved = self.store._active_fact_by_id(result["id"], self.ctx)
        ep = saved["structured_value"]["followup_v1"]["episode_key"]
        self.ops = [self.op(result["id"], ep)]
        self.provider.sync_turn(user, answer, session_id=self.ctx.session_id,
            messages=self.steered_transcript(user=user, answer=answer), turn_author={"id": ACTOR})
        self.assertEqual(len(self.calls), 1)
        self.assertIn("Verified schedule commit: " + result["id"], self.calls[0])
        self.assertIn("This is not a delivery receipt", self.calls[0])
        self.assertEqual(len(self.store.list_active(ctx=self.ctx)), 3)
        latest = next(f for f in self.store.list_active(ctx=self.ctx)
                      if f["structured_value"]["followup_v1"]["episode_key"] == ep)
        self.assertEqual(latest["structured_value"]["followup_v1"]["status"], "completed")
        self.assertEqual(latest["revision"], 2)

    def test_followup_tool_late_steer_allows_exact_correction_and_blocks_duplicates(self):
        """Verified steer AFTER astakos_remember updates the exact committed ID/rev; non-steered/wrong/pre-tool writes stay blocked."""
        # Seed a non-competing tracked episode (different category from the two 'task' fixtures).
        repair = self.store.add_fact(
            "Boiler repair pending.",
            ctx=self.ctx,
            slot_key="home.boiler_repair",
            entity="Boiler",
            attribute="repair",
            memory_type="fact",
            visibility="user_private",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "appointment", "status": "pending", "responsibility": "owner", "episode_key": "boiler-repair",
            }},
        )
        self.assertEqual(repair["status"], "added", repair)
        rid = repair["id"]
        user = "The boiler repair is done."
        answer = "Updated; reopened per your latest message."
        self.notice = "What else can I help with?"

        def _make_remember_update(target_id: str, expected_rev: int, note: str = "Boiler repair completed."):
            return json.loads(self.provider.handle_tool_call("astakos_remember", {
                "content": note,
                "replaces_id": target_id,
                "expected_revision": expected_rev,
                "memory_type": "fact",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "appointment", "status": "completed", "episode_key": "boiler-repair",
                }},
            }))

        # 1. Late steer AFTER astakos_remember tool output reopens ONLY the exact committed revision.
        self.provider.on_turn_start(1, user, author_id=ACTOR, platform="telegram")
        res = _make_remember_update(rid, 1)
        self.assertEqual(res["status"], "updated", res)
        cur_id = res["id"]
        rev_after_tool = res["revision"]
        self.ops = [{
            "action": "UPDATE",
            "replaces_id": cur_id,
            "content": "Boiler repair still needed.",
            "memory_type": "fact",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "pending", "episode_key": "boiler-repair",
            }},
        }]
        msgs_after = self.steered_transcript(
            user=user,
            answer=answer,
            update="Actually it still needs repair; keep tracking it.",
        )
        msgs_after[3]["tool_name"] = "astakos_remember"
        self.provider.sync_turn(user, answer, session_id=self.ctx.session_id,
            messages=msgs_after, turn_author={"id": ACTOR})
        self.assertEqual(len(self.calls), 1)
        self.assertIn("Verified follow-up commit: " + cur_id, self.calls[0])
        self.assertIn("This is not a delivery receipt", self.calls[0])
        updated = next(f for f in self.store.list_active(ctx=self.ctx)
                       if f["structured_value"]["followup_v1"]["episode_key"] == "boiler-repair")
        self.assertEqual(updated["revision"], rev_after_tool + 1)
        self.assertEqual(updated["structured_value"]["followup_v1"]["status"], "pending")
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)

        # 2. Late steer attempting to mutate unrelated item or ADD a duplicate fails closed.
        self.ops = [
            self.op(self.other_id, "unrelated-order"),
            {"action": "ADD", "content": "Dup", "memory_type": "fact",
             "verification_state": "user_confirmed", "structured_value": {"followup_v1":
             {"category": "appointment", "status": "pending", "episode_key": "dup"}}},
        ]
        self.provider.on_turn_start(2, user, author_id=ACTOR, platform="telegram")
        res2 = _make_remember_update(updated["id"], updated["revision"], "Boiler repair completed again.")
        self.assertEqual(res2["status"], "updated", res2)
        self.provider.sync_turn(user, answer, session_id=self.ctx.session_id,
            messages=msgs_after, turn_author={"id": ACTOR})
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
        self.assertEqual(len(self.store.list_active(ctx=self.ctx)), 3)

        # 3. Same turn WITHOUT steering still blocks duplicate follow-up writes.
        self.ops = [{
            "action": "UPDATE", "replaces_id": res2["id"], "content": "Dup update.",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "pending", "episode_key": "boiler-repair",
            }},
        }]
        self.provider.on_turn_start(3, user, author_id=ACTOR, platform="telegram")
        res3 = _make_remember_update(res2["id"], res2["revision"], "Boiler repair updated.")
        self.assertEqual(res3["status"], "updated", res3)
        calls_before = len(self.calls)
        self.provider.sync_turn(user, "Done.", session_id=self.ctx.session_id, turn_author={"id": ACTOR})
        self.assertEqual(len(self.calls), calls_before + 1)
        self.assertIn("live turn already updated this turn's tracked follow-up", self.calls[-1])
        self.assertEqual(self.store._active_fact_by_id(res3["id"], self.ctx)["revision"], res3["revision"])

        # 4. Steer arriving BEFORE astakos_remember tool output (none after) blocks override.
        msgs_before = self.steered_transcript(
            user=user,
            answer=answer,
            update="Keep it pending.",
        )
        msgs_before[6]["tool_name"] = "astakos_remember"
        self.provider.on_turn_start(4, user, author_id=ACTOR, platform="telegram")
        res4 = _make_remember_update(res3["id"], res3["revision"], "Boiler repair done final.")
        self.assertEqual(res4["status"], "updated", res4)
        self.ops = [{
            "action": "UPDATE", "replaces_id": res4["id"],
            "content": "Should not override.", "memory_type": "fact",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "pending", "episode_key": "boiler-repair",
            }},
        }]
        self.provider.sync_turn(user, answer, session_id=self.ctx.session_id,
            messages=msgs_before, turn_author={"id": ACTOR})
        self.assertEqual(self.store._active_fact_by_id(res4["id"], self.ctx)["revision"], res4["revision"])

        # 5. Stale revision between tool commit and sync_turn skips cleanly.
        self.provider.on_turn_start(5, user, author_id=ACTOR, platform="telegram")
        res5 = _make_remember_update(res4["id"], res4["revision"], "Boiler repair done 5.")
        self.assertEqual(res5["status"], "updated", res5)
        bumped = self.store.update_fact(
            "Concurrent revision bump.",
            replaces_id=res5["id"],
            expected_revision=res5["revision"],
            ctx=self.ctx,
            memory_type="fact",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "appointment", "status": "completed", "episode_key": "boiler-repair",
            }},
        )
        calls_before_stale = len(self.calls)
        self.provider.sync_turn(user, answer, session_id=self.ctx.session_id,
            messages=msgs_after, turn_author={"id": ACTOR})
        self.assertEqual(len(self.calls), calls_before_stale)
        self.assertEqual(self.store._active_fact_by_id(bumped["id"], self.ctx)["revision"], res5["revision"] + 1)

    def test_followup_receipt_follows_same_episode_replacement_and_rejects_distinct_episodes(self):
        """Two astakos_remember updates to the same episode refresh the receipt; two distinct episodes fail closed."""
        ep_a = self.store.add_fact(
            "Boiler repair pending.",
            ctx=self.ctx, slot_key="home.boiler_chain", entity="Boiler", attribute="repair",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "appointment", "status": "pending", "responsibility": "owner", "episode_key": "boiler-chain",
            }},
        )
        ep_b = self.store.add_fact(
            "Window repair pending.",
            ctx=self.ctx, slot_key="home.window_chain", entity="Window", attribute="repair",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "delivery", "status": "pending", "responsibility": "owner", "episode_key": "window-chain",
            }},
        )
        user = "Update the boiler repair."
        answer = "Updated per your message."
        self.notice = "What else can I help with?"
        msgs_after = self.steered_transcript(
            user=user, answer=answer, update="Actually keep the boiler repair pending.",
        )
        msgs_after[3]["tool_name"] = "astakos_remember"

        # 1. Two successive updates to the SAME episode in one turn refresh the receipt via superseded_ids.
        self.provider.on_turn_start(1, user, author_id=ACTOR, platform="telegram")
        u1 = json.loads(self.provider.handle_tool_call("astakos_remember", {
            "content": "Boiler step 1.", "replaces_id": ep_a["id"], "expected_revision": 1,
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "pending", "episode_key": "boiler-chain",
            }},
        }))
        u2 = json.loads(self.provider.handle_tool_call("astakos_remember", {
            "content": "Boiler step 2 completed.", "replaces_id": u1["id"], "expected_revision": u1["revision"],
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "episode_key": "boiler-chain",
            }},
        }))
        self.assertEqual((u1["status"], u2["status"]), ("updated", "updated"))
        self.ops = [{
            "action": "UPDATE", "replaces_id": u2["id"], "content": "Boiler reopened by late steer.",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "pending", "episode_key": "boiler-chain",
            }},
        }]
        self.provider.sync_turn(user, answer, session_id=self.ctx.session_id,
            messages=msgs_after, turn_author={"id": ACTOR})
        self.assertEqual(len(self.calls), 1)
        self.assertIn("Verified follow-up commit: " + u2["id"], self.calls[0])
        latest_a = next(f for f in self.store.list_active(ctx=self.ctx)
                        if f["structured_value"]["followup_v1"]["episode_key"] == "boiler-chain")
        self.assertEqual(latest_a["revision"], u2["revision"] + 1)
        self.assertEqual(latest_a["structured_value"]["followup_v1"]["status"], "pending")

        # 2. Updates to TWO distinct episodes in one turn stay ambiguous and block late steer mutation.
        self.provider.on_turn_start(2, user, author_id=ACTOR, platform="telegram")
        d1 = json.loads(self.provider.handle_tool_call("astakos_remember", {
            "content": "Boiler done.", "replaces_id": latest_a["id"], "expected_revision": latest_a["revision"],
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "episode_key": "boiler-chain",
            }},
        }))
        d2 = json.loads(self.provider.handle_tool_call("astakos_remember", {
            "content": "Window done.", "replaces_id": ep_b["id"], "expected_revision": 1,
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "delivery", "status": "completed", "episode_key": "window-chain",
            }},
        }))
        self.assertEqual((d1["status"], d2["status"]), ("updated", "updated"))
        self.ops = [{
            "action": "UPDATE", "replaces_id": d1["id"], "content": "Must not mutate.",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "pending", "episode_key": "boiler-chain",
            }},
        }]
        self.provider.sync_turn(user, answer, session_id=self.ctx.session_id,
            messages=msgs_after, turn_author={"id": ACTOR})
        self.assertEqual(self.store._active_fact_by_id(d1["id"], self.ctx)["revision"], d1["revision"])
        self.assertEqual(self.store._active_fact_by_id(d2["id"], self.ctx)["revision"], d2["revision"])

    def test_explicit_schedule_commit_handoff_is_same_turn_and_cross_context(self):
        import contextvars
        from astakos_memory import batch_confirmation as policy
        with (patch.object(policy, "_host_session_id", return_value=self.ctx.session_id),
              patch.object(policy, "_host_message_id", return_value="101")):
            policy.clear_schedule_commit()
            copied = contextvars.copy_context()
            copied.run(policy.publish_schedule_commit, self.ctx, {"id": self.fact_id, "revision": 1})
            self.assertTrue(policy.current_schedule_commit(self.ctx.profile_id, KEY,
                                                           self.ctx.user_id, self.fact_id, 1))
            self.assertFalse(policy.current_schedule_commit(self.ctx.profile_id, KEY,
                                                            self.ctx.user_id, self.other_id, 1))
            with patch.object(policy, "_host_message_id", return_value="102"):
                self.assertFalse(policy.current_schedule_commit(self.ctx.profile_id, KEY,
                                                                self.ctx.user_id, self.fact_id, 1))
            policy.clear_schedule_commit()
            self.assertFalse(policy.current_schedule_commit(self.ctx.profile_id, KEY,
                                                            self.ctx.user_id, self.fact_id, 1))

    def test_exact_receipt_and_provider_sync_one_call(self):
        self.assertEqual(self.resolve(), ReminderReference(self.fact_id, 1, NOTICE))
        # Simulate the original failure: normal semantic retrieval doesn't return
        # the pending source for an underspecified user reply.
        self.ops = [self.op(self.fact_id, "equipment-check")]
        with patch.object(self.store, "search_active", return_value=([], USER)):
            self.run_turn()
        self.assertEqual(len(self.calls), 1)
        self.assertIn("Advisory recent reminders in this chat: " + self.fact_id, self.calls[0])
        self.assertIn(NOTICE, self.calls[0])
        active = self.store.list_active(ctx=self.ctx)
        by_episode = {r["structured_value"]["followup_v1"]["episode_key"]:
                      r["structured_value"]["followup_v1"]["status"] for r in active}
        self.assertEqual(by_episode, {"equipment-check": "completed", "unrelated-order": "pending"})

    def test_ambiguous_intent_can_noop_without_writes(self):
        self.run_turn("?", "Could you clarify?")
        self.assertEqual(len(self.calls), 1)
        self.assertIn("ambiguous reply (NOOP)", self.calls[0])
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)

    def test_wrong_target_rejected_even_when_retrieved(self):
        self.ops = [self.op(self.other_id, "unrelated-order")]
        other = self.store._active_fact_by_id(self.other_id, self.ctx)
        with patch.object(self.store, "search_active", return_value=([other], USER)):
            self.run_turn()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)

    def test_receipt_is_not_authorization(self):
        for ctx, actor in (
            (replace(self.ctx, user_id="other-owner"), ACTOR),
            (replace(self.ctx, profile_id="other-profile"), ACTOR),
            (replace(self.ctx, gateway_session_key=KEY.replace(":dm:", ":group:")), ACTOR),
            (replace(self.ctx, verified_channel=None), ACTOR),
            (self.ctx, "999000222"),
        ):
            with self.subTest(ctx=ctx, actor=actor):
                result = self.resolve(ctx=ctx, actor=actor)
                self.assertTrue(result is None or (result.unresolved and not result.fact_id))
        self.assertTrue(self.resolve(now=self.now + timedelta(days=2)).unresolved)
        self.assertIsNone(self.resolve(messages=transcript(notice="Different notice.")))
        self.assertIsNone(self.resolve(messages=[{"role":"user","content":NOTICE}, *transcript()[1:]]))

    def test_batch_and_stale_or_failed_receipt(self):
        self.seed_receipt(self.other_id, ident="followup-2", message_id="200")
        self.assertTrue(self.resolve().unresolved)
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("DELETE FROM followups WHERE id='followup-2'")
            c.execute("DELETE FROM delivery_attempts WHERE followup_id='followup-2'")
            c.execute("UPDATE followups SET bound_revision=2")
        self.assertTrue(self.resolve().unresolved)
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("UPDATE followups SET bound_revision=1")
            c.execute("UPDATE delivery_attempts SET status='uncertain_sent'")
        self.assertTrue(self.resolve().unresolved)

    def decision(self, member, action, target, evidence, check_at=None, time_evidence=None):
        return {"member": member, "action": action, "check_at": check_at,
                "target_evidence": target, "action_evidence": evidence, "time_evidence": time_evidence}

    def start_batch_tool(self, user, *, notice=None, host_turn_start=None):
        """Prior assistant durable at turn-start; current user durable at tool execution."""
        notice = self.notice if notice is None else notice
        db = self.home / "state.db"
        with closing(sqlite3.connect(db)) as c, c:
            c.execute("DROP TABLE IF EXISTS messages")
            c.execute("""CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT,
                message_uid TEXT, role TEXT, active INTEGER, compacted INTEGER, content TEXT,
                timestamp REAL, tool_calls TEXT)""")
            c.execute("INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?)",
                      (1, self.ctx.session_id, "a"*32, "assistant", 1, 0, notice, self.stamp, None))
        if host_turn_start is None:
            with patch("astakos_memory.batch_confirmation.host_dm_matches", return_value=True):
                self.provider.on_turn_start(1, user, author_id=ACTOR, platform="telegram")
        else:
            host_turn_start(1, user, author_id=ACTOR, platform="telegram")
        with closing(sqlite3.connect(db)) as c, c:
            c.execute("INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?)",
                      (2, self.ctx.session_id, "b"*32, "user", 1, 0, user, self.now.timestamp(), None))
        return self.provider._turn_slot_var.get()

    def invoke_batch_tool(self, decisions, *, answer="approved", correction="", hook=None):
        prompts = []
        def ask(proposal, ctx, actor):
            prompts.append(proposal.question)
            if hook is not None:
                hook(proposal)
            return answer, correction
        with (patch("astakos_memory.batch_confirmation.host_dm_matches", return_value=True),
              patch("astakos_memory.ask_human", side_effect=ask),
              patch("astakos_memory.host_interrupted", return_value=False),
              patch("astakos_memory.batch_confirmation.host_interrupted", return_value=False)):
            result = json.loads(self.provider.handle_tool_call(
                "astakos_confirm_batch", {"decisions": decisions}, caller_gsk=KEY))
        return result, prompts

    def test_verified_batch_can_update_only_named_member(self):
        self.seed_batch()
        ref = self.resolve()
        self.assertEqual(ref.bindings, ((self.other_id, 1), (self.fact_id, 1)))
        outside = self.add_fact("unrelated-third")
        old = self.store._active_fact_by_id(self.other_id, self.ctx)
        check = (self.now + timedelta(hours=4)).isoformat(timespec="seconds")
        user = "Remind me about the order shipment in four hours."
        slot = self.start_batch_tool(user)
        self.assertIsNotNone(slot.batch_turn)
        self.assertEqual(slot.batch_turn.reference.bindings, ref.bindings)
        prefetch = self.provider.prefetch(user)
        self.assertIn("astakos_confirm_batch", prefetch)
        self.assertNotIn(outside, prefetch)
        dec = self.decision(1, "reschedule", "order shipment", "Remind me", check, "in four hours")
        result, prompts = self.invoke_batch_tool([dec])
        self.assertEqual(result["ops_applied"], 1, result)
        self.assertEqual(len(prompts), 1)
        self.assertIn("Order shipment", prompts[0])
        self.assertIn(datetime.fromisoformat(check).astimezone().isoformat(sep=" ", timespec="seconds"), prompts[0])
        self.assertNotIn("Equipment check", prompts[0])
        self.assertEqual(self.calls, [])
        facts = {f["structured_value"]["followup_v1"]["episode_key"]: f
                 for f in self.store.list_active(ctx=self.ctx)}
        self.assertEqual(facts["equipment-check"]["revision"], 1)
        self.assertEqual(facts["unrelated-third"]["revision"], 1)
        self.assertEqual(facts["unrelated-order"]["revision"], 2)
        self.assertEqual(facts["unrelated-order"]["content"], old["content"])
        self.assertEqual(facts["unrelated-order"]["structured_value"]["followup_v1"]["check_at"], check)
        again, prompts = self.invoke_batch_tool([dec])
        self.assertEqual(again["status"], "rejected")
        self.assertEqual(prompts, [])
        self.provider.sync_turn(user, "Updated.", session_id=self.ctx.session_id,
            messages=transcript(user, "Updated.", notice=self.notice, stamp=self.stamp),
            turn_author={"id": ACTOR})
        self.assertEqual(self.calls, [])

    def test_batch_with_stale_member_fails_closed(self):
        self.seed_batch()
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("UPDATE followups SET bound_revision=2 WHERE id='followup-2'")
        self.assertTrue(self.resolve().unresolved)

    def test_batch_with_different_message_summary_fails_closed(self):
        self.seed_batch()
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("UPDATE followups SET last_sent_summary='Other text' WHERE id='followup-2'")
        self.assertTrue(self.resolve().unresolved)

    def test_post_turn_batch_cannot_mutate_without_host_confirmation(self):
        self.seed_batch()
        self.ops = [self.op(self.other_id, "unrelated-order")]
        self.run_turn("Both items are done.", "Understood.")
        self.assertEqual(self.calls, [])
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)

    def test_unsupported_semantic_proposals_require_owner_approval(self):
        self.seed_batch()
        for user, dec in (
            ("Not #1, the second one is done.", self.decision(1, "complete", "#1", "is done")),
            ("Order shipment is not yet done", self.decision(1, "complete", "Order shipment", "done")),
            ("Remind me about equipment in 2 hours", self.decision(2, "reschedule", "equipment", "Remind me",
                (self.now + timedelta(days=5)).isoformat(timespec="seconds"), "hours")),
            ("Equipment check at 8:30", self.decision(2, "reschedule", "Equipment check", "at",
                (self.now + timedelta(days=5)).replace(hour=20, minute=30).isoformat(timespec="seconds"), "8:30")),
        ):
            with self.subTest(user=user):
                self.start_batch_tool(user)
                result, prompts = self.invoke_batch_tool([dec], answer="cancelled")
                self.assertEqual(result["ops_applied"], 0)
                self.assertEqual(len(prompts), 1)
                self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
                self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)
        self.assertEqual(self.calls, [])

    def test_explicit_number_uses_verified_rendered_order(self):
        self.seed_batch()
        self.start_batch_tool("#2: done")
        result, prompts = self.invoke_batch_tool([self.decision(2, "complete", "#2", "done")])
        self.assertEqual(result["ops_applied"], 1, result)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)

    def test_explicit_number_cannot_be_overridden_by_model(self):
        self.seed_batch()
        self.start_batch_tool("#2: done")
        result, prompts = self.invoke_batch_tool([self.decision(1, "complete", "#2", "done")])
        self.assertEqual(result["ops_applied"], 0)
        self.assertEqual(prompts, [])

    def test_natural_negative_correction_selects_affirmed_member(self):
        self.seed_batch()
        self.start_batch_tool("Not #1, the second one is done.")
        result, prompts = self.invoke_batch_tool([self.decision(2, "complete", "the second one", "is done")])
        self.assertEqual(result["ops_applied"], 1, result)
        self.assertIn("Equipment check", prompts[0])
        self.assertNotIn("Order shipment", prompts[0])

    def test_collective_reply_can_close_both_on_one_confirmation(self):
        self.seed_batch()
        self.start_batch_tool("Both items are done.")
        result, prompts = self.invoke_batch_tool([
            self.decision(1, "complete", "Both items", "are done"),
            self.decision(2, "complete", "Both items", "are done")])
        self.assertEqual(result.get("ops_applied"), 2, result)
        self.assertEqual(len(prompts), 1)
        self.assertIn("Order shipment", prompts[0])
        self.assertIn("Equipment check", prompts[0])
        self.assertTrue(all(f["revision"] == 2 and f["structured_value"]["followup_v1"]["status"] == "completed"
                            for f in self.store.list_active(ctx=self.ctx)))

    def test_cancellation_unavailable_or_timeout_never_mutates_any_member(self):
        self.seed_batch()
        user = "Equipment check tomorrow and order shipment done"
        future = (self.now + timedelta(days=1)).isoformat(timespec="seconds")
        decisions = [self.decision(2, "reschedule", "Equipment check", "tomorrow", future, "tomorrow"),
                     self.decision(1, "complete", "order shipment", "done")]
        for outcome in ("cancelled", "unavailable", "timed_out"):
            self.start_batch_tool(user)
            result, prompts = self.invoke_batch_tool(decisions, answer=outcome)
            self.assertEqual(result["ops_applied"], 0)
            self.assertEqual(len(prompts), 1)
            self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
            self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)

    def test_confirmation_expiring_while_waiting_for_write_lock(self):
        self.seed_batch()
        self.start_batch_tool("Equipment check is done")
        clock = [100.0]
        real_lock = self.provider._write_lock
        class DelayedLock:
            def __enter__(self):
                real_lock.acquire()
                clock[0] = 401.0
                return self
            def __exit__(self, *exc):
                real_lock.release()
        def approve(_):
            clock[0] = 399.0
        with (patch("astakos_memory.time.monotonic", side_effect=lambda: clock[0]),
              patch.object(self.provider, "_write_lock", DelayedLock())):
            result, prompts = self.invoke_batch_tool(
                [self.decision(2, "complete", "Equipment check", "is done")], hook=approve)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(result["reason"], "batch_confirmation_expired")
        self.assertEqual(result["ops_applied"], 0)
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)

    def test_invalid_proposal_and_unverified_receipt_never_show_card(self):
        self.seed_batch()
        self.start_batch_tool("Equipment check is done")
        good = self.decision(2, "complete", "Equipment check", "is done")
        for bad in ([{**good, "member": True}], [{**good, "member": 3}], [good, good],
                    [{**good, "action": "delete"}], [{**good, "target_evidence": "fabricated"}],
                    [{**good, "check_at": self.now.isoformat()}], [{**good, "extra": "value"}]):
            result, prompts = self.invoke_batch_tool(bad)
            self.assertEqual(result["ops_applied"], 0)
            self.assertEqual(prompts, [])
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("DELETE FROM followup_events")
        result, prompts = self.invoke_batch_tool([good])
        self.assertEqual(result["ops_applied"], 0)
        self.assertEqual(prompts, [])

    def test_batch_time_normalization_and_missing_time_evidence(self):
        from astakos_memory.batch_intent import parse_batch_intent
        now = datetime.fromisoformat("2026-12-11T17:00:00+02:00")
        user = "Remind me about equipment at 8:30"
        valid = self.decision(2, "reschedule", "equipment", "Remind me",
                              "2026-12-11T20:30:00+02:00", "8:30")
        def parse(decision):
            return parse_batch_intent(json.dumps({"decisions": [decision]}),
                                      user=user, member_count=2, now=now)
        self.assertEqual(parse(valid), {2: ("reschedule", "2026-12-11T18:30:00+00:00")})
        self.assertEqual(parse({**valid, "check_at": "2026-12-11T18:30Z"}), parse(valid))
        for bad in ({"time_evidence": None}, {"time_evidence": "equipment"},
                    {"check_at": "2026-12-11T08:30:00+02:00"},
                    {"check_at": "2026-12-11T20:30"}, {"target_evidence": "equip"},
                    {"action_evidence": "equipment"}):
            self.assertIsNone(parse({**valid, **bad}))

    def test_mixed_batch_applies_all_confirmed_lifecycles(self):
        self.seed_batch()
        self.start_batch_tool("Equipment check is done; cancel the order shipment.")
        result, prompts = self.invoke_batch_tool([
            self.decision(2, "complete", "Equipment check", "is done"),
            self.decision(1, "cancel", "order shipment", "cancel")])
        self.assertEqual(result.get("ops_applied"), 2, result)
        self.assertEqual(len(prompts), 1)
        active = {f["structured_value"]["followup_v1"]["episode_key"]: f for f in self.store.list_active(ctx=self.ctx)}
        self.assertEqual(active["equipment-check"]["structured_value"]["followup_v1"]["status"], "completed")
        self.assertEqual(active["unrelated-order"]["structured_value"]["followup_v1"]["status"], "cancelled")

    def test_batch_revision_race_during_human_approval_aborts_all_writes(self):
        self.seed_batch()
        self.start_batch_tool("Both items are done.")
        def race(_proposal):
            updated = self.store.update_fact("Synthetic independent update", ctx=self.ctx,
                replaces_id=self.fact_id, expected_revision=1, now=self.now)
            self.assertEqual(updated["status"], "updated")
        result, prompts = self.invoke_batch_tool([
            self.decision(1, "complete", "Both items", "are done"),
            self.decision(2, "complete", "Both items", "are done")], hook=race)
        self.assertEqual(result["ops_applied"], 0)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)

    def test_human_correction_requires_new_card_and_uses_new_evidence(self):
        self.seed_batch()
        self.start_batch_tool("Both items are done.")
        first, prompts = self.invoke_batch_tool([
            self.decision(1, "complete", "Both items", "are done"),
            self.decision(2, "complete", "Both items", "are done")],
            answer="correction", correction="Only equipment check is done")
        self.assertEqual(first["status"], "correction_required")
        self.assertEqual(first["ops_applied"], 0)
        result, prompts = self.invoke_batch_tool([self.decision(2, "complete", "equipment check", "is done")])
        self.assertEqual(result["ops_applied"], 1, result)
        self.assertEqual(len(prompts), 1)
        self.assertNotIn("Order shipment", prompts[0])

    def test_direct_write_tools_cannot_bypass_batch_card(self):
        self.seed_batch()
        self.start_batch_tool("Both items are done.")
        result = json.loads(self.provider.handle_tool_call(
            "astakos_remember", {"content": "Both done", "replaces_id": self.fact_id}, caller_gsk=KEY))
        self.assertEqual(result["reason"], "batch_requires_confirmation")
        result = json.loads(self.provider.handle_tool_call("astakos_confirm_batch",
            {"decisions": [], "approved": True}, caller_gsk=KEY))
        self.assertEqual(result["ops_applied"], 0)

    def test_durable_user_uid_changed_during_card_fails_closed(self):
        self.seed_batch()
        self.start_batch_tool("Equipment check is done")
        def race(_proposal):
            with closing(sqlite3.connect(self.home / "state.db")) as c, c:
                c.execute("UPDATE messages SET message_uid=? WHERE role='user'", ("c"*32,))
        result, prompts = self.invoke_batch_tool([
            self.decision(2, "complete", "Equipment check", "is done")], hook=race)
        self.assertEqual(result["ops_applied"], 0)
        self.assertEqual(result["reason"], "batch_receipt_changed")

    def test_owner_link_revoked_during_card_fails_closed(self):
        self.seed_batch()
        self.start_batch_tool("Equipment check is done")
        def race(_proposal):
            (self.memory_dir / "owner-links.json").write_text("{}", encoding="utf-8")
        result, prompts = self.invoke_batch_tool([
            self.decision(2, "complete", "Equipment check", "is done")], hook=race)
        self.assertEqual(result["ops_applied"], 0)

    def test_explicit_quoted_subject_fragment_selects_only_unique_member(self):
        from astakos_memory.reminder_context import select_batch_member
        self.seed_batch()
        ref = self.resolve()
        titles = {self.fact_id: "Equipment check", self.other_id: "Order shipment"}
        self.assertEqual(select_batch_member(ref, '"shipment": Remind me tomorrow', titles),
                         self.other_id)
        self.assertIsNone(select_batch_member(ref, "Remind me about shipment tomorrow", titles))
        self.assertIsNone(select_batch_member(ref, "https://example.test/#1", titles))
        self.assertIsNone(select_batch_member(ref, "#1.5 done", titles))
        self.assertIsNone(select_batch_member(ref, "#3 done", titles))

    def test_partial_or_legacy_batch_has_no_positional_authority(self):
        self.seed_batch()
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("DELETE FROM delivery_attempts WHERE followup_id='followup-2'")
        self.assertTrue(self.resolve().unresolved)
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("DELETE FROM followup_events")
        self.assertTrue(self.resolve().unresolved)
        rows = transcript(notice=" ".join(self.notice.split()), stamp=self.stamp)
        self.assertTrue(self.resolve(messages=rows).unresolved)


    def test_missing_database_does_not_create_file(self):
        self.db.unlink()
        self.assertTrue(self.resolve().unresolved)
        self.assertFalse(self.db.exists())

    def test_current_fact_revision_rechecked(self):
        self.ops = []
        curator = self.provider._curator
        with patch.object(self.store, "_active_fact_by_id",
                          return_value=None):
            curator.curate_turn(USER, ANSWER, ctx=self.ctx, now=self.now,
                                reminder_reference=ReminderReference(self.fact_id, 1, NOTICE))
        self.assertEqual(len(self.calls), 0)

    def test_incomplete_or_untrusted_history(self):
        self.assertEqual(adjacent_assistant_message(transcript(), USER, ANSWER), NOTICE)
        self.assertFalse(adjacent_assistant_message(transcript(), "Different", ANSWER))
        self.assertFalse(adjacent_assistant_message(transcript(), USER, "Different"))
        self.assertFalse(adjacent_assistant_message(transcript(notice="x"*240), USER, ANSWER))
        self.assertFalse(adjacent_assistant_message(
            [{"role":"assistant","content":NOTICE,"tool_calls":[{}]}, *transcript()[1:]], USER, ANSWER))


    def test_historical_identical_text_cannot_bind_newer_receipt(self):
        # A was delivered two minutes ago; its latest summary was subsequently
        # overwritten. B has identical text but a different, newer receipt.
        self.seed_receipt(self.other_id, ident="followup-2", age=1, message_id="200")
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("UPDATE followups SET last_sent_summary=?,last_sent_msg_id=? WHERE id='followup-1'",
                      ("New reminder", "300"))
        self.assertTrue(self.resolve().unresolved)

    def test_no_timestamp_never_infers_from_text(self):
        self.assertTrue(self.resolve(messages=transcript()).unresolved)

    def test_unresolved_receipt_blocks_all_curator_writes(self):
        self.seed_receipt(self.other_id, ident="followup-2", message_id="200")
        self.ops = [self.op(self.other_id, "unrelated-order")]
        self.run_turn()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)

    def test_wrong_target_reschedule_and_add_rejected(self):
        # Strict native-reply binding rejects rescheduling another item or unbound ADD.
        strict_ref = ReminderReference(self.fact_id, 1, NOTICE, strict_binding=True)
        for op in (self.op(self.other_id, "unrelated-order", "scheduled"),
                   {**self.op(self.fact_id, "equipment-check"), "action":"ADD", "replaces_id":None}):
            self.ops = [op]
            res = self.provider._curator.curate_turn(
                USER, "Done.", ctx=self.ctx, reminder_reference=strict_ref, now=self.now,
            )
            self.assertIn(res["outcome"], {"auth_rejected", "reminder_target_mismatch"})
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)

    def test_missing_projected_timestamp_recovers_exact_durable_uid(self):
        uid = "a" * 32
        with closing(sqlite3.connect(self.home / "state.db")) as c, c:
            c.execute("""CREATE TABLE messages (session_id TEXT, message_uid TEXT,
                      role TEXT, active INTEGER, compacted INTEGER, content TEXT,
                      timestamp REAL, tool_calls TEXT)""")
            c.execute("INSERT INTO messages VALUES (?,?,?,?,?,?,?,?)",
                      (self.ctx.session_id, uid, "assistant", 1, 0, NOTICE, self.stamp, None))
        rows = transcript()
        rows[0]["message_uid"] = uid
        self.assertEqual(self.resolve(messages=rows), ReminderReference(self.fact_id, 1, NOTICE))
        # The same text and UID in another session or an inactive row are not proof.
        with closing(sqlite3.connect(self.home / "state.db")) as c, c:
            c.execute("UPDATE messages SET session_id='other-session'")
        self.assertTrue(self.resolve(messages=rows).unresolved)
        with closing(sqlite3.connect(self.home / "state.db")) as c, c:
            c.execute("UPDATE messages SET session_id=?, active=0", (self.ctx.session_id,))
        self.assertTrue(self.resolve(messages=rows).unresolved)
        with closing(sqlite3.connect(self.home / "state.db")) as c, c:
            c.execute("UPDATE messages SET active=1, content='Different content'")
        self.assertTrue(self.resolve(messages=rows).unresolved)

    def test_projected_timestamp_cannot_override_older_durable_uid(self):
        uid = "b" * 32
        self.seed_receipt(self.other_id, ident="followup-2", age=1, message_id="200")
        with closing(sqlite3.connect(self.home / "state.db")) as c, c:
            c.execute("""CREATE TABLE messages (session_id TEXT, message_uid TEXT,
                      role TEXT, active INTEGER, compacted INTEGER, content TEXT,
                      timestamp REAL, tool_calls TEXT)""")
            c.execute("INSERT INTO messages VALUES (?,?,?,?,?,?,?,?)",
                      (self.ctx.session_id, uid, "assistant", 1, 0, NOTICE, self.stamp, None))
        rows = transcript(stamp=(self.now - timedelta(minutes=1)).timestamp())
        rows[0]["message_uid"] = uid
        self.assertTrue(self.resolve(messages=rows).unresolved)
        rows[0]["timestamp"] = self.stamp
        self.assertEqual(self.resolve(messages=rows), ReminderReference(self.fact_id, 1, NOTICE))
        rows[0]["message_uid"] = "c" * 32
        self.assertTrue(self.resolve(messages=rows).unresolved)

    def test_bad_timestamps_fail_closed(self):
        for value in (float("nan"), float("inf"), 10**400, True, "1234"):
            with self.subTest(value=type(value)):
                self.assertTrue(self.resolve(messages=transcript(stamp=value)).unresolved)

    def test_concurrent_revision_change_cannot_be_overwritten(self):
        curator = self.provider._curator
        reference = self.resolve()
        def raced_judge(system, prompt):
            self.calls.append(prompt)
            updated = self.store.update_fact(
                "Owner independently cancelled the equipment check.",
                ctx=self.ctx, replaces_id=self.fact_id, expected_revision=1,
                structured_value={"followup_v1":{"category":"task","episode_key":"equipment-check","status":"cancelled"}},
                memory_type="fact", verification_state="user_confirmed", now=self.now)
            self.assertEqual(updated["status"], "updated")
            return json.dumps({"ops":[self.op(self.fact_id,"equipment-check")]})
        with patch.object(curator, "_call_judge", side_effect=lambda prompt: (raced_judge("", prompt), {})):
            result = curator.curate_turn(USER, ANSWER, ctx=self.ctx, now=self.now, reminder_reference=reference)
        self.assertEqual(result["ops_applied"], 0)
        facts = {f["structured_value"]["followup_v1"]["episode_key"]:f for f in self.store.list_active(ctx=self.ctx)}
        self.assertEqual(facts["equipment-check"]["structured_value"]["followup_v1"]["status"], "cancelled")
        self.assertEqual(facts["unrelated-order"]["revision"], 1)

    def test_old_unfinished_claim_does_not_block_fresh_receipt(self):
        self.seed_receipt(self.other_id, ident="followup-2", age=30, status="claimed", message_id="200")
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("UPDATE delivery_attempts SET finished_at_utc=NULL WHERE followup_id='followup-2'")
        self.assertEqual(self.resolve(), ReminderReference(self.fact_id, 1, NOTICE))
        # A recent unfinished claim is still possible delivery ambiguity.
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("UPDATE delivery_attempts SET created_at_utc=? WHERE followup_id='followup-2'",
                      ((self.now-timedelta(minutes=3)).isoformat(),))
        self.assertTrue(self.resolve().unresolved)

    def test_protected_episode_command_does_not_gain_authority_over_fact(self):
        self.ops = [self.op(self.fact_id, "equipment-check")]
        user = f"reschedule {self.fact_id} to 2026-12-20"
        self.run_turn(user, "The date has changed.")
        self.assertEqual(self.calls, [])
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)

    def test_batch_intent_structural_validation_is_language_independent(self):
        from astakos_memory import batch_intent
        from astakos_memory.batch_intent import parse_batch_intent

        # No hardcoded multilingual negation, number, or time-word regexes/dictionaries.
        for forbidden in ("_NEG_PREFIX_RE", "_NEG_START_RE", "_ACTION_NEG_PREFIX_RE",
                          "_NUM_WORDS", "_REL_TIME_RE", "_EXACT_DATE_RE", "_CLOCK_HM_RE", "_CLOCK_H_RE"):
            self.assertFalse(hasattr(batch_intent, forbidden), forbidden)

        now = datetime.fromisoformat("2026-12-11T17:00:00+02:00")
        due_2h = (now + timedelta(hours=2)).isoformat(timespec="seconds")
        too_far = (now + timedelta(days=731)).isoformat(timespec="seconds")
        valid_el = parse_batch_intent(
            json.dumps({"decisions": [self.decision(2, "reschedule", "έλεγχο", "Θύμισέ μου", due_2h, "σε 2 ώρες")]}, ensure_ascii=False),
            user="Θύμισέ μου για τον έλεγχο σε 2 ώρες", member_count=2, now=now,
        )
        self.assertIsNotNone(valid_el)
        # Arbitrary unsupported natural language (e.g. French) is not blocked by keyword lists.
        valid_fr = parse_batch_intent(
            json.dumps({"decisions": [self.decision(2, "reschedule", "la vérification", "Rappelle-moi", due_2h, "dans 2 heures")]}, ensure_ascii=False),
            user="Rappelle-moi pour la vérification dans 2 heures", member_count=2, now=now,
        )
        self.assertIsNotNone(valid_fr)

        # Structural invariants still reject bad timestamps, marker mismatches, and invalid spans.
        bad_cases = (
            ("Check tomorrow", self.decision(2, "reschedule", "Check", "tomorrow", too_far, "tomorrow")),
            ("Check at 8:30", self.decision(2, "reschedule", "Check", "at", "2026-12-11T15:00:00+02:00", "8:30")),
            ("Check at 8:30", self.decision(2, "reschedule", "Check", "at", "2026-12-12T08:30:00", "8:30")),
            ("#1 done", self.decision(2, "complete", "#1", "done")),
            ("Check done", self.decision(2, "complete", "Chec", "done")),
            ("Check done", self.decision(2, "complete", "Check", "done", due_2h, None)),
            ("Check done", self.decision(2, "complete", "Check", "done", None, "today")),
        )
        for user, dec in bad_cases:
            with self.subTest(user=user, dec=dec):
                self.assertIsNone(parse_batch_intent(
                    json.dumps({"decisions": [dec]}, ensure_ascii=False),
                    user=user, member_count=2, now=now,
                ))

    def test_numbered_clause_binding_rejects_duplicates_and_cross_clause_evidence(self):
        self.seed_batch()
        due = (self.now + timedelta(hours=4)).isoformat(timespec="seconds")
        for user, decs in (
            ("#1: done\n#1: cancel", [self.decision(1, "complete", "#1", "done")]),
            ("#1: done; #1: cancel", [self.decision(1, "complete", "#1", "done")]),
            ("#2: done\n#2: done", [self.decision(2, "complete", "#2", "done")]),
            ("#1: done\n#0: cancel", [self.decision(1, "complete", "#1", "done")]),
            ("#1: done\n#1.5: cancel", [self.decision(1, "complete", "#1", "done")]),
            ("#1: done\n#2: ", [self.decision(1, "complete", "#1", "done")]),
            ("#1: Equipment check is done\n#2: cancel", [self.decision(1, "complete", "#1", "done")]),
            ("#1: done\n#2: cancel", [self.decision(2, "complete", "#2", "done")]),
            ("#1: done\n#2: remind me at 20:00",
                [self.decision(1, "reschedule", "#1", "remind me", due, "20:00")]),
            ("#1: done", [self.decision(2, "complete", "#1", "done")]),
        ):
            with self.subTest(user=user):
                self.start_batch_tool(user)
                result, prompts = self.invoke_batch_tool(decs)
                self.assertEqual(result["ops_applied"], 0)
                self.assertEqual(prompts, [])
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)
        self.start_batch_tool("#1: done\n#2: cancel")
        result, prompts = self.invoke_batch_tool([
            self.decision(1, "complete", "#1", "done"),
            self.decision(2, "cancel", "#2", "cancel")])
        self.assertEqual(result.get("ops_applied"), 2, result)
        self.assertEqual(len(prompts), 1)

    def test_lifecycle_only_update_preserves_relationships_without_top_level_entity(self):
        rel_fact = self.store.add_fact(
            "Invoice approval pending from finance for Acme Corp.",
            ctx=self.ctx,
            visibility="user_private",
            applicable_channel="telegram",
            verification_state="user_confirmed",
            memory_type="fact",
            entity="",
            structured_value={"followup_v1": {
                "category": "confirmation", "status": "pending",
                "episode_key": "invoice-no-entity", "notification_title": "Invoice approval",
            }},
            relationships=[{"subject": "Alice", "predicate": "owes_invoice", "object": "Acme Corp"}],
            now=self.now,
        )
        old_id = rel_fact["id"]
        old_row = self.store._active_fact_by_id(old_id, self.ctx, now=self.now)
        self.assertEqual(old_row["entity"], "")
        self.assertEqual(old_row["entity_id"], "")
        active_before = self.store._conn.execute(
            "SELECT id, subject_name, predicate, object_name, visibility, owner_user_id, applicable_channel "
            "FROM entity_relationships WHERE source_fact_id = ? AND status = 'active'",
            (old_id,),
        ).fetchall()
        self.assertEqual(len(active_before), 1)
        old_rel_id = active_before[0]["id"]

        res = self.store.update_followup_lifecycles(
            [{
                "replaces_id": old_id,
                "expected_revision": 1,
                "followup_patch": {
                    "category": "confirmation", "episode_key": "invoice-no-entity", "status": "completed",
                },
            }],
            ctx=self.ctx,
            now=self.now,
        )
        self.assertEqual(res["ops_applied"], 1)
        new_id = res["results"][0]["id"]

        old_rel_after = self.store._conn.execute(
            "SELECT status FROM entity_relationships WHERE id = ?", (old_rel_id,),
        ).fetchone()
        self.assertEqual(old_rel_after["status"], "superseded")
        active_after = self.store._conn.execute(
            "SELECT subject_name, predicate, object_name, visibility, owner_user_id, applicable_channel "
            "FROM entity_relationships WHERE source_fact_id = ? AND status = 'active'",
            (new_id,),
        ).fetchall()
        self.assertEqual(len(active_after), 1)
        self.assertEqual(dict(active_after[0]), {
            "subject_name": "Alice",
            "predicate": "owes_invoice",
            "object_name": "Acme Corp",
            "visibility": "user_private",
            "owner_user_id": self.ctx.user_id,
            "applicable_channel": "telegram",
        })

    def test_multilingual_natural_and_multiline_numbered_batch_replies_succeed(self):
        self.seed_batch()
        now = self.now.astimezone(timezone(timedelta(hours=2)))
        due_2h = (now + timedelta(hours=2)).isoformat(timespec="seconds")
        cases = (
            ("Θύμισέ μου για τον έλεγχο εξοπλισμού σε 2 ώρες",
             [self.decision(2, "reschedule", "έλεγχο εξοπλισμού", "Θύμισέ μου", due_2h, "σε 2 ώρες")]),
            ("Thymise mou gia to equipment check se 2 wres",
             [self.decision(2, "reschedule", "equipment check", "Thymise mou", due_2h, "se 2 wres")]),
            ("#2:done", [self.decision(2, "complete", "#2:", "done")]),
            ("#1: done\n#2: cancel",
             [self.decision(1, "complete", "#1", "done"), self.decision(2, "cancel", "#2", "cancel")]),
        )
        for idx, (user, decs) in enumerate(cases, 1):
            with self.subTest(user=user):
                # Re-seed two fresh pending items for each subcase with distinct content.
                f1 = self.store.add_fact(
                    f"Pending synthetic unrelated-order-{idx}.", ctx=self.ctx, visibility="user_private",
                    verification_state="user_confirmed", memory_type="fact",
                    structured_value={"followup_v1": {"category": "task", "status": "pending",
                                                      "episode_key": f"unrelated-order-{idx}",
                                                      "notification_title": "Order shipment"}},
                    now=self.now,
                )["id"]
                f2 = self.store.add_fact(
                    f"Pending synthetic equipment-check-{idx}.", ctx=self.ctx, visibility="user_private",
                    verification_state="user_confirmed", memory_type="fact",
                    structured_value={"followup_v1": {"category": "task", "status": "pending",
                                                      "episode_key": f"equipment-check-{idx}",
                                                      "notification_title": "Equipment check"}},
                    now=self.now,
                )["id"]
                with closing(sqlite3.connect(self.db)) as c, c:
                    c.execute("DELETE FROM followups")
                    c.execute("DELETE FROM delivery_attempts")
                    c.execute("DELETE FROM followup_events")
                self.seed_receipt(f1, ident="followup-2", message=BATCH_NOTICE)
                self.seed_receipt(f2, ident="followup-1", message=BATCH_NOTICE)
                with closing(sqlite3.connect(self.db)) as c, c:
                    c.execute("UPDATE followups SET last_sent_summary=?", (" ".join(BATCH_NOTICE.split()),))
                    sent = (self.now - timedelta(minutes=2)).isoformat()
                    for ident, fid, pos in (("followup-2", f1, 1), ("followup-1", f2, 2)):
                        c.execute("INSERT INTO followup_events VALUES (?,?,?,?,?)", (
                            ident, "SENT", "telegram", sent, json.dumps({
                                "attempt_id": "attempt-" + ident, "message_id": "100",
                                "bound_fact_id": fid, "bound_revision": 1,
                                "batch_index": pos, "batch_size": 2,
                            }),
                        ))
                ref = resolve_reminder_reference(
                    self.home, self.ctx, actor=ACTOR,
                    messages=transcript(user, "Understood.", notice=BATCH_NOTICE, stamp=self.stamp),
                    user=user, assistant="Understood.", now=now,
                )
                self.assertFalse(ref.unresolved)
                self.start_batch_tool(user, notice=BATCH_NOTICE)
                res, prompts = self.invoke_batch_tool(decs)
                self.assertEqual(res["ops_applied"], len(decs), res)
                self.assertEqual(len(prompts), 1)

    def test_collective_batch_rolls_back_atomically_on_race_or_fault(self):
        self.seed_batch()
        user = "Both items are done."
        self.start_batch_tool(user)
        original_update = self.store.update_followup_lifecycles
        raced_id = []
        def race_second(updates, *, ctx=None, now=None, expected_bindings=None, **fence):
            res = self.store.update_fact(
                "Concurrent independent update on second item.",
                ctx=self.ctx, replaces_id=self.fact_id, expected_revision=1, now=self.now,
            )
            self.assertEqual(res["status"], "updated")
            raced_id.append(res["id"])
            return original_update(updates, ctx=ctx, now=now, expected_bindings=expected_bindings, **fence)
        with patch.object(self.store, "update_followup_lifecycles", side_effect=race_second):
            res, prompts = self.invoke_batch_tool([
                self.decision(1, "complete", "Both items", "are done"),
                self.decision(2, "complete", "Both items", "are done")])
        self.assertEqual(res["ops_applied"], 0)
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
        self.assertEqual(self.store._active_fact_by_id(raced_id[0], self.ctx)["revision"], 2)

        # Also test mid-transaction fault rollback after first item SQL executes.
        f1 = self.add_fact("unrelated-order-fault")
        f2 = self.add_fact("equipment-check-fault")
        self.store._fault_hook = lambda op: (_ for _ in ()).throw(RuntimeError("injected_fault")) if op == "update_followup_lifecycles" else None
        try:
            with self.assertRaises(RuntimeError):
                self.store.update_followup_lifecycles([
                    {"replaces_id": f1, "expected_revision": 1, "followup_patch": {"category": "task", "episode_key": "unrelated-order-fault", "status": "completed"}},
                    {"replaces_id": f2, "expected_revision": 1, "followup_patch": {"category": "task", "episode_key": "equipment-check-fault", "status": "completed"}},
                ], ctx=self.ctx, now=self.now)
        finally:
            self.store._fault_hook = None
        self.assertEqual(self.store._active_fact_by_id(f1, self.ctx)["revision"], 1)
        self.assertEqual(self.store._active_fact_by_id(f2, self.ctx)["revision"], 1)
        replayed = self.store.update_followup_lifecycles([
            {"replaces_id": f1, "expected_revision": 1, "followup_patch": {"category": "task", "episode_key": "unrelated-order-fault", "status": "completed"}},
            {"replaces_id": f2, "expected_revision": 1, "followup_patch": {"category": "task", "episode_key": "equipment-check-fault", "status": "completed"}},
        ], ctx=self.ctx, now=self.now)
        self.assertEqual(replayed["ops_applied"], 2)

    def test_lifecycle_only_completion_preserves_dated_repair_validity(self):
        repair_id = self.store.add_fact(
            "The equipment is offline since 2026-12-10.",
            ctx=self.ctx, visibility="user_private", verification_state="user_confirmed",
            memory_type="fact",
            structured_value={"followup_v1": {
                "category": "repair", "status": "pending",
                "episode_key": "dated-repair", "notification_title": "Offline equipment",
            }},
            now=datetime.fromisoformat("2026-12-10T10:00:00+02:00"),
        )["id"]
        other = self.add_fact("unrelated-order")
        now = self.now
        notice = "Astakos · Follow-ups:\n• #1 Order shipment\n• #2 Offline equipment"
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("DELETE FROM followups")
            c.execute("DELETE FROM delivery_attempts")
            c.execute("DELETE FROM followup_events")
        sent = (now - timedelta(minutes=2)).isoformat()
        for ident, fid, pos in (("followup-1", other, 1), ("followup-2", repair_id, 2)):
            with closing(sqlite3.connect(self.db)) as c, c:
                c.execute("INSERT INTO followups VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                          (ident, self.ctx.profile_id, "owner-a", "telegram", "user_private",
                           None, fid, 1, fid, 1, "active", sent, " ".join(notice.split()), "100"))
                c.execute("INSERT INTO delivery_attempts VALUES (?,?,?,?,?,?,?,?,?,?)",
                          (ident, "telegram", "telegram:" + ACTOR, "sent", "100", fid, 1, sent, sent, "att-" + ident))
                c.execute("INSERT INTO followup_events VALUES (?,?,?,?,?)", (
                    ident, "SENT", "telegram", sent, json.dumps({
                        "attempt_id": "att-" + ident, "message_id": "100",
                        "bound_fact_id": fid, "bound_revision": 1,
                        "batch_index": pos, "batch_size": 2,
                    }),
                ))
        ref = resolve_reminder_reference(
            self.home, self.ctx, actor=ACTOR,
            messages=transcript("Offline equipment is fixed.", "Understood.", notice=notice, stamp=(now - timedelta(minutes=2)).timestamp()),
            user="Offline equipment is fixed.", assistant="Understood.", now=now,
        )
        self.assertFalse(ref.unresolved)
        self.start_batch_tool("Offline equipment is fixed.", notice=notice)
        res, prompts = self.invoke_batch_tool([self.decision(2, "complete", "Offline equipment", "is fixed")])
        self.assertEqual(res["ops_applied"], 1)
        updated = self.store._active_fact_by_id(res["results"][0]["id"], self.ctx)
        self.assertIsNotNone(updated)
        self.assertIsNone(updated["valid_until"])
        self.assertEqual(updated["memory_type"], "fact")
        self.assertEqual(updated["structured_value"]["followup_v1"]["status"], "completed")

    def test_long_batch_digest_correlation_and_canonical_home_paths(self):
        import hashlib
        f1 = self.add_fact("unrelated-order")
        f2 = self.add_fact("equipment-check")
        f3 = self.add_fact("third-item")
        long_notice = (
            "Astakos · Μερικές εκκρεμότητες για έλεγχο:\n"
            "• #1 Παραγγελία εξοπλισμού γραφείου — Υπάρχει εξέλιξη ή παραμένει σε αναμονή;\n"
            "• #2 Έλεγχος εξοπλισμού εργαστηρίου — Ισχύει ακόμη ή άλλαξε κάτι;\n"
            "• #3 Επιβεβαίωση ραντεβού τεχνικού — Υπάρχει εξέλιξη ή παραμένει σε αναμονή;"
        )
        self.assertGreater(len(long_notice), 240)
        norm = " ".join(long_notice.split())
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        summary = norm[:237].rsplit(" ", 1)[0] + "\u2026"
        sent = (self.now - timedelta(minutes=2)).isoformat()
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("DELETE FROM followups")
            c.execute("DELETE FROM delivery_attempts")
            c.execute("DELETE FROM followup_events")
            for idx, (ident, fid) in enumerate((("f-1", f1), ("f-2", f2), ("f-3", f3)), 1):
                c.execute("INSERT INTO followups VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                          (ident, self.ctx.profile_id, "owner-a", "telegram", "user_private",
                           None, fid, 1, fid, 1, "active", sent, summary, "100"))
                c.execute("INSERT INTO delivery_attempts VALUES (?,?,?,?,?,?,?,?,?,?)",
                          (ident, "telegram", "telegram:" + ACTOR, "sent", "100", fid, 1, sent, sent, "att-" + ident))
                c.execute("INSERT INTO followup_events VALUES (?,?,?,?,?)", (
                    ident, "SENT", "telegram", sent, json.dumps({
                        "attempt_id": "att-" + ident, "message_id": "100",
                        "bound_fact_id": fid, "bound_revision": 1,
                        "batch_index": idx, "batch_size": 3,
                        "message_sha256": digest,
                    }),
                ))
        # Non-canonical home path (e.g. '..' segment) should resolve cleanly when files inside are real.
        non_canon_home = self.home / "astakos_memory" / ".."
        ref = resolve_reminder_reference(
            non_canon_home, self.ctx, actor=ACTOR,
            messages=transcript(USER, ANSWER, notice=long_notice, stamp=self.stamp),
            user=USER, assistant=ANSWER, now=self.now,
        )
        self.assertFalse(ref.unresolved)
        self.assertEqual(ref.bindings, ((f1, 1), (f2, 1), (f3, 1)))
        # Tampered digest fails closed.
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("UPDATE followup_events SET detail_json = replace(detail_json, ?, ?)",
                      (digest, "0" * 64))
        self.assertTrue(resolve_reminder_reference(
            self.home, self.ctx, actor=ACTOR,
            messages=transcript(USER, ANSWER, notice=long_notice, stamp=self.stamp),
            user=USER, assistant=ANSWER, now=self.now,
        ).unresolved)

    @unittest.skipUnless(os.environ.get("HERMES_WORKSPACE"), "requires Hermes host")
    def test_real_hermes_bound_form_asker_and_memory_manager(self):
        from agent.memory_manager import MemoryManager
        from gateway.session_context import set_session_vars, clear_session_vars
        from tools.mcp import elicitation
        from hermes_constants import set_hermes_home_override, reset_hermes_home_override
        home_token = set_hermes_home_override(self.home)
        self.addCleanup(reset_hermes_home_override, home_token)
        self.seed_batch()
        mgr = MemoryManager()
        mgr.add_provider(self.provider)
        user = "Equipment check is done; cancel the order shipment."
        captured = []
        def human(questions):
            captured.extend(questions)
            self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)
            self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
            return {"outcome": "submitted", "answers": {"q0": "Confirm all"}}
        tokens = set_session_vars(platform="telegram", source="telegram", chat_id=ACTOR,
            chat_type="dm", user_id=ACTOR, actor_id=ACTOR, session_key=KEY,
            session_id=self.ctx.session_id)
        try:
            slot = self.start_batch_tool(user, host_turn_start=mgr.on_turn_start)
            self.assertIsNotNone(slot.batch_turn)
            self.assertFalse(slot.batch_turn.reference.unresolved)
            args = {"decisions": [
                self.decision(2, "complete", "Equipment check", "is done"),
                self.decision(1, "cancel", "order shipment", "cancel")]}
            self.assertIn("astakos_confirm_batch", mgr.prefetch_all(user, session_id=self.ctx.session_id))
            with elicitation.bound_form_asker(human):
                result = json.loads(mgr.handle_tool_call("astakos_confirm_batch", args, caller_gsk=KEY))
            self.assertEqual(result.get("ops_applied"), 2, result)
            self.assertEqual(len(captured), 1)
            self.assertIn("Equipment check", captured[0]["question"])
            self.assertIn("Order shipment", captured[0]["question"])
            self.assertEqual(captured[0]["choices"], ["Cancel", "Confirm all"])
            self.assertEqual(self.calls, [])
            with elicitation.bound_form_asker(human):
                again = json.loads(mgr.handle_tool_call("astakos_confirm_batch", args, caller_gsk=KEY))
            self.assertEqual(again["ops_applied"], 0)
            self.assertEqual(len(captured), 1)
        finally:
            clear_session_vars(tokens)
            mgr.shutdown_all()

    @unittest.skipUnless(os.environ.get("HERMES_WORKSPACE"), "requires Hermes host")
    def test_native_form_trusts_bound_host_answer_only(self):
        from tools.mcp import elicitation
        from astakos_memory.batch_confirmation import Proposal, ask_human
        proposal = Proposal((), (), "Confirm the synthetic repair.")
        with elicitation.bound_form_asker(None):
            self.assertEqual(ask_human(proposal, self.ctx, ACTOR), ("unavailable", ""))

        def answer(**changes):
            reply = {"outcome": "submitted", "answers": {"q0": "Confirm all"}, **changes}
            with elicitation.bound_form_asker(lambda _: reply):
                return ask_human(proposal, self.ctx, ACTOR)

        self.assertEqual(answer(), ("approved", ""))
        self.assertEqual(answer(outcome="timed_out"), ("cancelled", ""))
        self.assertEqual(answer(answers={"q0": "Cancel"}), ("cancelled", ""))
        self.assertEqual(answer(answers={"q0": "Confirm all", "extra": True}), ("cancelled", ""))
        self.assertEqual(answer(answers={"q0": "Use a different time"}),
                         ("correction", "Use a different time"))
        self.assertEqual(answer(answers={"q0": ["Confirm all"]}), ("cancelled", ""))

    @unittest.skipUnless(os.environ.get("HERMES_WORKSPACE"), "requires Hermes host")
    def test_whatsapp_route_uses_native_canonical_dm_key_with_exact_bound_actor(self):
        from gateway.config import Platform
        from gateway.platforms.event import MessageEvent
        from gateway.session import SessionSource, build_session_key
        from gateway.session_context import set_session_vars, clear_session_vars
        from astakos_memory.batch_confirmation import host_dm_matches

        actor = ACTOR + "@s.whatsapp.net"
        source = SessionSource(platform=Platform.WHATSAPP, chat_id=actor, chat_type="dm", user_id=actor)
        key = build_session_key(source)
        self.assertEqual(key, f"agent:main:whatsapp:dm:{ACTOR}")
        ctx = replace(self.ctx, origin_channel="whatsapp", verified_channel="whatsapp", gateway_session_key=key)
        event = MessageEvent(text="Synthetic reply", source=source, message_id="200")
        for inbound_id, bound_actor, expected in (("200", actor, True),
                                                   ("201", actor, False),
                                                   ("200", ACTOR + "@lid", False)):
            tokens = set_session_vars(platform="whatsapp", chat_id=actor, chat_type="dm",
                                      user_id=actor, actor_id=bound_actor, message_id=inbound_id,
                                      session_id=ctx.session_id, session_key=key, turn_event=event)
            try:
                self.assertIs(host_dm_matches(ctx, actor, channel="whatsapp"), expected)
            finally:
                clear_session_vars(tokens)

    @unittest.skipUnless(os.environ.get("HERMES_WORKSPACE"), "requires Hermes host")
    def test_native_event_is_bound_by_actual_hermes_gateway_context(self):
        from gateway.config import Platform
        from gateway.platforms.event import MessageEvent
        from gateway.session import SessionSource
        from gateway.session_context import set_session_vars, clear_session_vars
        from astakos_memory.batch_confirmation import _native_event
        source = SessionSource(platform=Platform.TELEGRAM, chat_id=ACTOR, chat_type="dm", user_id=ACTOR)
        event = MessageEvent(text="Equipment check is done.", source=source, message_id="200",
                             reply_to_message_id="100", reply_to_text=BATCH_NOTICE, reply_to_is_own_message=True)
        for inbound_id, expected in (("200", event), ("201", None)):
            tokens = set_session_vars(platform="telegram", chat_id=ACTOR, user_id=ACTOR,
                actor_id=ACTOR, message_id=inbound_id, session_id=self.ctx.session_id,
                session_key=KEY, turn_event=event)
            try:
                self.assertIs(_native_event(ACTOR), expected)
                self.assertIsNone(_native_event("different-actor"))
            finally:
                clear_session_vars(tokens)

    def test_native_reply_uses_exact_receipt_without_mirror_and_rejects_stale_or_altered(self):
        import hashlib
        from types import SimpleNamespace
        from astakos_memory.batch_confirmation import capture_batch_turn, recheck_batch_turn

        self.seed_batch()
        digest = hashlib.sha256(" ".join(self.notice.split()).encode()).hexdigest()
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("UPDATE followup_events SET detail_json=json_set(detail_json,'$.message_sha256',?)", (digest,))
        event = SimpleNamespace(reply_to_message_id="100", reply_to_text=self.notice,
                                reply_to_is_own_message=True, text="Complete the equipment check.")
        db = self.home / "state.db"
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("""CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT,
                message_uid TEXT, role TEXT, active INTEGER, compacted INTEGER, content TEXT,
                timestamp REAL, tool_calls TEXT, platform_message_id TEXT)""")
            conn.execute("INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?,?)",
                         (1, self.ctx.session_id, "a"*32, "assistant", 1, 0,
                          "Unrelated newer reply", self.now.timestamp(), None, None))
        with (patch("astakos_memory.batch_confirmation._native_event", return_value=event),
              patch("astakos_memory.batch_confirmation._host_message_id", return_value="200"),
              patch("astakos_memory.batch_confirmation.host_dm_matches", return_value=True)):
            turn = capture_batch_turn(self.home, self.ctx, ACTOR, event.text, now=self.now)
            self.assertTrue(turn.requires_confirmation)
            self.assertEqual(turn.reference.bindings, ((self.other_id, 1), (self.fact_id, 1)))
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?,?)",
                             (2, self.ctx.session_id, "b"*32, "user", 1, 0,
                              event.text, self.now.timestamp(), None, "200"))
            self.assertEqual(recheck_batch_turn(self.home, self.ctx, turn, now=self.now), "b"*32)
            stale = capture_batch_turn(self.home, self.ctx, ACTOR, event.text, now=self.now + timedelta(days=2))
            self.assertTrue(stale.reference.unresolved)
            event.reply_to_text = self.notice + " altered"
            self.assertIsNone(recheck_batch_turn(self.home, self.ctx, turn, now=self.now))
            self.assertTrue(capture_batch_turn(self.home, self.ctx, ACTOR, event.text, now=self.now).reference.unresolved)

    def test_confirmation_transaction_fences_actual_sqlite_writer_contention(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import time

        entered = threading.Event()
        patch_ = {"replaces_id": self.fact_id, "expected_revision": 1,
                  "followup_patch": {"category": "task", "episode_key": "equipment-check", "status": "completed"}}
        with closing(sqlite3.connect(self.store.db_path, isolation_level=None)) as other:
            other.execute("BEGIN IMMEDIATE")
            deadline = time.monotonic() + 0.15
            def interrupted():
                return False
            def update():
                entered.set()
                return self.store.update_followup_lifecycles([patch_], ctx=self.ctx,
                    confirmation_deadline=deadline, interrupted=interrupted)
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(update)
                try:
                    self.assertTrue(entered.wait(2))
                    time.sleep(max(0, deadline - time.monotonic()) + 0.05)
                    self.assertFalse(future.done())
                finally:
                    other.execute("ROLLBACK")
                self.assertEqual(future.result(5)["reason"], "batch_confirmation_expired")
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)
        self.store._fault_hook = lambda _: interrupted_in_tx.set()
        interrupted_in_tx = threading.Event()
        try:
            result = self.store.update_followup_lifecycles([patch_], ctx=self.ctx,
                confirmation_deadline=time.monotonic() + 5, interrupted=interrupted_in_tx.is_set)
            self.assertEqual(result["reason"], "batch_interrupted")
        finally:
            self.store._fault_hook = None
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)
        result = self.store.update_followup_lifecycles([patch_], ctx=self.ctx,
            confirmation_deadline=time.monotonic() + 5, interrupted=interrupted)
        self.assertEqual(result["ops_applied"], 1)

    def test_confirmation_subject_uses_authorized_title_and_rejects_duplicate(self):
        from astakos_memory.batch_confirmation import prepare_proposal
        from dataclasses import replace
        self.seed_batch()
        ref = self.resolve()
        ref = replace(ref, member_texts=("Generic delivery", "Generic delivery"))
        user = "Equipment check is done"
        raw = json.dumps({"decisions": [self.decision(2, "complete", "Equipment check", "is done")]})
        proposal = prepare_proposal(self.store, ref, raw, user, self.ctx, self.now)
        self.assertIn("#2: Equipment check", proposal.question)
        self.assertNotIn("Generic delivery", proposal.question)

        real_lookup = self.store._active_fact_by_id
        def lookup(fid, *args, **kwargs):
            found = real_lookup(fid, *args, **kwargs)
            found["structured_value"]["followup_v1"]["notification_title"] = "Equipment check"
            return found
        with patch.object(self.store, "_active_fact_by_id", side_effect=lookup):
            self.assertIsNone(prepare_proposal(self.store, ref, raw, user, self.ctx, self.now))

    def test_appointment_feasibility_before_card_and_in_transaction(self):
        from astakos_memory.batch_confirmation import prepare_proposal
        from dataclasses import replace
        start = self.now + timedelta(hours=2)
        env = {"category": "appointment", "episode_key": "synthetic-appointment",
               "notification_title": "Workshop visit", "status": "pending", "responsibility": "owner",
               "requires_preparation": True, "start_at": start.isoformat()}
        fid = self.store.add_fact("Synthetic appointment", ctx=self.ctx, visibility="user_private",
            verification_state="user_confirmed", structured_value={"followup_v1": env}, now=self.now)["id"]
        self.seed_batch()
        ref = replace(self.resolve(), fact_id=fid)
        user = "Remind me about the workshop visit in three hours"
        def proposal(when):
            dec = self.decision(1, "reschedule", "workshop visit", "Remind me",
                                when.isoformat(timespec="seconds"), "in three hours")
            return prepare_proposal(self.store, ref, json.dumps({"decisions": [dec]}),
                                    user, self.ctx, self.now)
        self.assertIsNone(proposal(start + timedelta(hours=1)))
        valid = proposal(self.now + timedelta(hours=1))
        self.assertIsNotNone(valid)
        updates = valid.updates()
        updates[0]["followup_patch"]["check_at"] = (start + timedelta(hours=1)).isoformat(timespec="seconds")
        result = self.store.update_followup_lifecycles(updates, ctx=self.ctx, now=self.now,
                                                        expected_bindings=valid.bindings)
        self.assertEqual(result["reason"], "batch_schedule_infeasible")
        self.assertEqual(self.store._active_fact_by_id(fid, self.ctx)["revision"], 1)
        self.assertEqual(self.store.update_followup_lifecycles(valid.updates(), ctx=self.ctx, now=self.now,
                         expected_bindings=valid.bindings)["ops_applied"], 1)

    def test_batch_verifier_configuration_is_removed(self):
        from astakos_memory.curator import CuratorConfig
        self.assertFalse(hasattr(CuratorConfig(), "batch_verifier_model"))
        self.assertNotIn("batch_verifier_model", [item["key"] for item in self.provider.get_config_schema()])

    def test_native_reply_without_bridge_journal_allows_ordinary_turns_and_fails_closed_when_recognized_or_unsafe(self):
        import shutil
        import stat
        from types import SimpleNamespace
        from astakos_memory.batch_confirmation import ordinary_write_allowed

        shutil.rmtree(self.home / "plugin-data")
        self.store.add_fact(
            "Cedar ssh port is 2222.",
            ctx=replace(self.ctx, verified_channel="desktop", origin_channel="desktop"),
            visibility="global",
            verification_state="user_confirmed",
            now=self.now,
        )
        ordinary_ref = resolve_reminder_reference(
            self.home, self.ctx, actor=ACTOR, messages=None,
            user="", assistant="", now=self.now,
            _native_reply=("100", "Can you remind me what SSH port Cedar uses?"),
        )
        self.assertIsNone(ordinary_ref)
        recognized_ref = resolve_reminder_reference(
            self.home, self.ctx, actor=ACTOR, messages=None,
            user="", assistant="", now=self.now,
            _native_reply=("100", NOTICE),
        )
        self.assertIsNotNone(recognized_ref)
        self.assertTrue(recognized_ref.unresolved)

        event = SimpleNamespace(
            reply_to_message_id="100",
            reply_to_text="Earlier ordinary assistant answer about Cedar",
            reply_to_is_own_message=True,
            text="What was Cedar SSH port again?",
        )
        with (
            patch("astakos_memory.batch_confirmation._native_event", return_value=event),
            patch("astakos_memory.batch_confirmation._host_message_id", return_value="200"),
            patch("astakos_memory.batch_confirmation._host_session_id", return_value=self.ctx.session_id),
            patch("astakos_memory.batch_confirmation.host_dm_matches", return_value=True),
        ):
            self.provider.on_turn_start(1, event.text, author_id=ACTOR, platform="telegram",
                                        session_id=self.ctx.session_id, caller_gsk=KEY)
            self.assertIsNone(self.provider._turn_slot_var.get().batch_turn)
            self.assertTrue(ordinary_write_allowed(self.ctx.profile_id, KEY, self.ctx.user_id))
            recalled = self.provider.prefetch("Cedar ssh port", session_id=self.ctx.session_id)
            self.assertIn("2222", recalled)
            remembered = json.loads(self.provider.handle_tool_call(
                "astakos_remember",
                {"content": "Cedar backup runs on Sunday.", "visibility": "global"},
                caller_gsk=KEY, session_id=self.ctx.session_id,
            ))
            self.assertEqual(remembered["status"], "added")
            self.ops = [{"action": "ADD", "content": "Cedar firewall uses ufw.",
                         "memory_type": "fact", "verification_state": "user_confirmed"}]
            self.provider.sync_turn(event.text, "Cedar uses port 2222.",
                                    session_id=self.ctx.session_id, turn_author={"id": ACTOR})
            self.assertTrue(any("firewall uses ufw" in f["content"]
                                for f in self.store.list_active(ctx=self.ctx)))

        # Unsafe/symlink/reparse bridge.db must still fail closed even on an un-recognized native reply.
        fake_stat = SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_file_attributes=0)
        orig_lstat = Path.lstat
        def symlink_lstat(path_obj, *args, **kwargs):
            if path_obj.name == "plugin-data":
                return fake_stat
            return orig_lstat(path_obj, *args, **kwargs)
        with patch.object(Path, "lstat", symlink_lstat):
            unsafe_ref = resolve_reminder_reference(
                self.home, self.ctx, actor=ACTOR, messages=None,
                user="", assistant="", now=self.now,
                _native_reply=("100", "Ordinary non-reminder message"),
            )
            self.assertIsNotNone(unsafe_ref)
            self.assertTrue(unsafe_ref.unresolved)

    def test_plugin_yaml_provides_tools_matches_runtime_schemas(self):
        import yaml
        from astakos_memory import _TOOL_SCHEMAS

        manifest_path = Path(__file__).resolve().parents[1] / "astakos_memory" / "plugin.yaml"
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        manifest_tools = manifest["provides_tools"]
        runtime_tools = [schema["name"] for schema in _TOOL_SCHEMAS]
        provider_tools = [schema["name"] for schema in self.provider.get_tool_schemas()]
        self.assertEqual(len(manifest_tools), len(set(manifest_tools)))
        self.assertEqual(set(manifest_tools), set(runtime_tools))
        self.assertEqual(manifest_tools, runtime_tools)
        self.assertEqual(provider_tools, runtime_tools)
        self.assertIn("astakos_confirm_batch", manifest_tools)

    def test_verified_whatsapp_dm_authorizes_ordinary_write_policy_without_telegram_features(self):
        from astakos_memory.batch_confirmation import ordinary_write_allowed

        wa_actor = "306900000111"
        wa_key = f"agent:main:whatsapp:dm:{wa_actor}"
        (self.memory_dir / "owner-links.json").write_text(
            json.dumps({"telegram": {ACTOR: "owner-a"}, "whatsapp": {wa_actor: "owner-a"}}),
            encoding="utf-8",
        )
        wa_provider = AstakosMemoryProvider()
        self.addCleanup(wa_provider.shutdown)
        wa_provider.initialize("wa-session", hermes_home=str(self.home), platform="whatsapp",
                               gateway_session_key=wa_key, is_multiplexed=True,
                               embedder=HashEmbedder(), llm_fn=lambda _s, _p: '{"ops": []}')

        env_values = {
            "HERMES_SESSION_PLATFORM": "whatsapp",
            "HERMES_SESSION_KEY": wa_key,
            "HERMES_SESSION_ACTOR_ID": wa_actor,
            "HERMES_SESSION_CHAT_ID": wa_actor,
            "HERMES_SESSION_CHAT_TYPE": "dm",
            "HERMES_SESSION_ID": "wa-session",
            "HERMES_SESSION_MESSAGE_ID": "300",
            "HERMES_CRON_SESSION": "",
        }
        gateway = type("GatewayMod", (), {"bound_session_env": staticmethod(lambda name: env_values.get(name, ""))})()
        import sys
        with patch.dict(sys.modules, {"gateway": type("G", (), {"session_context": gateway})(),
                                      "gateway.session_context": gateway}):
            wa_provider.on_turn_start(1, "Please cancel the manual follow-up.", author_id=wa_actor,
                                      platform="whatsapp", session_id="wa-session", caller_gsk=wa_key)
            self.assertIsNone(wa_provider._turn_slot_var.get().batch_turn)
            self.assertTrue(ordinary_write_allowed(self.ctx.profile_id, wa_key, "owner-a"))
            self.assertEqual(
                json.loads(wa_provider.handle_tool_call(
                    "astakos_confirm_batch", {"decisions": []}, caller_gsk=wa_key, session_id="wa-session",
                ))["reason"],
                "batch_context_unavailable",
            )
            self.assertEqual(
                json.loads(wa_provider.handle_tool_call(
                    "astakos_schedule_reminder",
                    {"action": "create", "content": "Call clinic", "title": "Clinic", "delay_seconds": 300},
                    caller_gsk=wa_key, session_id="wa-session",
                ))["reason"],
                "unverified_owner_turn",
            )

            # Negative authorization cases fail closed.
            wa_provider.on_turn_start(2, "Spoofed", author_id="306999999999", platform="whatsapp",
                                      session_id="wa-session", caller_gsk=wa_key)
            self.assertFalse(ordinary_write_allowed(self.ctx.profile_id, wa_key, "owner-a"))

            wa_provider.on_turn_start(3, "Bot", author_id=wa_actor, author_is_bot=True,
                                      platform="whatsapp", session_id="wa-session", caller_gsk=wa_key)
            self.assertFalse(ordinary_write_allowed(self.ctx.profile_id, wa_key, "owner-a"))

            with patch.dict(env_values, {"HERMES_SESSION_CHAT_TYPE": "group"}):
                wa_provider.on_turn_start(4, "Group", author_id=wa_actor, platform="whatsapp",
                                          session_id="wa-session", caller_gsk=wa_key)
                self.assertFalse(ordinary_write_allowed(self.ctx.profile_id, wa_key, "owner-a"))

            with patch.dict(env_values, {"HERMES_CRON_SESSION": "1"}):
                wa_provider.on_turn_start(5, "Cron", author_id=wa_actor, platform="whatsapp",
                                          session_id="wa-session", caller_gsk=wa_key)
                self.assertFalse(ordinary_write_allowed(self.ctx.profile_id, wa_key, "owner-a"))

            with patch.dict(env_values, {"HERMES_SESSION_CHAT_ID": "306999999999"}):
                wa_provider.on_turn_start(6, "Chat mismatch", author_id=wa_actor, platform="whatsapp",
                                          session_id="wa-session", caller_gsk=wa_key)
                self.assertFalse(ordinary_write_allowed(self.ctx.profile_id, wa_key, "owner-a"))

            (self.memory_dir / "owner-links.json").write_text(
                json.dumps({"telegram": {ACTOR: "owner-a"}}), encoding="utf-8",
            )
            wa_provider.on_turn_start(7, "Revoked", author_id=wa_actor, platform="whatsapp",
                                      session_id="wa-session", caller_gsk=wa_key)
            self.assertFalse(ordinary_write_allowed(self.ctx.profile_id, wa_key, "owner-a"))

    def test_explicit_schedule_shares_linked_owner_channels_without_widening_access(self):
        # Verified Telegram creation is owner-private, not channel-private.
        self.provider.on_turn_start(1, "Remind me to pay the bill in ten minutes.",
                                    author_id=ACTOR, platform="telegram")
        tg_res = json.loads(self.provider.handle_tool_call(
            "astakos_schedule_reminder",
            {"action": "create", "content": "Pay the electricity bill.", "title": "Electricity bill",
             "delay_seconds": 600},
        ))
        self.assertEqual(tg_res["status"], "committed", tg_res)
        saved_tg = self.store._active_fact_by_id(tg_res["id"], self.ctx)
        self.assertIsNone(saved_tg["applicable_channel"])
        self.assertEqual(saved_tg["origin_channel"], "telegram")
        self.assertEqual(saved_tg["visibility"], "user_private")
        desktop_ctx = replace(self.ctx, verified_channel="desktop", origin_channel="desktop",
                              gateway_session_key="agent:main:local:dm:desktop-owner")
        wa_ctx = replace(self.ctx, verified_channel="whatsapp", origin_channel="whatsapp",
                         gateway_session_key="agent:main:whatsapp:dm:306900000111")
        self.assertIsNotNone(self.store._active_fact_by_id(tg_res["id"], desktop_ctx))
        self.assertIsNotNone(self.store._active_fact_by_id(tg_res["id"], wa_ctx))
        self.assertIsNone(self.store._active_fact_by_id(tg_res["id"], replace(desktop_ctx, user_id="owner-b")))
        self.assertIsNone(self.store._active_fact_by_id(tg_res["id"], replace(wa_ctx, user_id="")))
        self.assertIsNone(self.store._active_fact_by_id(tg_res["id"], replace(self.ctx, profile_id="other-profile")))
        restricted = self.store.add_fact("Synthetic Telegram-only item.", ctx=self.ctx,
            visibility="user_private", applicable_channel="telegram", slot_key="telegram-only")["id"]
        self.assertIsNotNone(self.store._active_fact_by_id(restricted, self.ctx))
        self.assertIsNone(self.store._active_fact_by_id(restricted, desktop_ctx))
        self.assertIsNone(self.store._active_fact_by_id(restricted, wa_ctx))

        # Reschedule in a subsequent turn preserves the existing fact's applicable_channel.
        self.provider.on_turn_start(2, "Push it to twenty minutes instead.",
                                    author_id=ACTOR, platform="telegram")
        resched = json.loads(self.provider.handle_tool_call(
            "astakos_schedule_reminder",
            {"action": "reschedule", "fact_id": tg_res["id"], "expected_revision": 1, "delay_seconds": 1200},
        ))
        self.assertEqual(resched["status"], "committed", resched)
        self.assertIsNone(self.store._active_fact_by_id(resched["id"], self.ctx)["applicable_channel"])

        # Desktop/local create stays unscoped (applicable_channel=None).
        desk_actor = "desktop-owner"
        desk_key = f"agent:main:local:dm:{desk_actor}"
        (self.memory_dir / "owner-links.json").write_text(
            json.dumps({"telegram": {ACTOR: "owner-a"}, "desktop": {desk_actor: "owner-a"}}),
            encoding="utf-8",
        )
        desk_provider = AstakosMemoryProvider()
        self.addCleanup(desk_provider.shutdown)
        desk_provider.initialize("desk-session", hermes_home=str(self.home), platform="desktop",
                                 gateway_session_key=desk_key, is_multiplexed=True,
                                 embedder=HashEmbedder(), llm_fn=lambda _s, _p: '{"ops": []}')
        desk_provider.on_turn_start(1, "Push the electricity bill reminder to thirty minutes.",
                                    author_id=desk_actor, platform="desktop",
                                    session_id="desk-session", caller_gsk=desk_key)
        desk_move = json.loads(desk_provider.handle_tool_call(
            "astakos_schedule_reminder",
            {"action": "reschedule", "fact_id": resched["id"], "expected_revision": resched["revision"],
             "delay_seconds": 1800}, caller_gsk=desk_key, session_id="desk-session",
        ))
        self.assertEqual(desk_move["status"], "committed", desk_move)
        moved = self.store._active_fact_by_id(desk_move["id"], self.ctx)
        self.assertEqual(moved["revision"], 3)
        self.assertIsNone(moved["applicable_channel"])
        self.assertIsNotNone(self.store._active_fact_by_id(desk_move["id"], wa_ctx))
        desk_provider.on_turn_start(2, "Remind me to call support in ten minutes.",
                                    author_id=desk_actor, platform="desktop",
                                    session_id="desk-session", caller_gsk=desk_key)
        desk_res = json.loads(desk_provider.handle_tool_call(
            "astakos_schedule_reminder",
            {"action": "create", "content": "Call support.", "title": "Call support", "delay_seconds": 600},
            caller_gsk=desk_key, session_id="desk-session",
        ))
        self.assertEqual(desk_res["status"], "committed", desk_res)
        saved_desk = self.store._active_fact_by_id(desk_res["id"], desktop_ctx)
        self.assertIsNone(saved_desk["applicable_channel"])
        self.assertIsNotNone(self.store._active_fact_by_id(desk_res["id"], self.ctx))

    @unittest.skipUnless(os.environ.get("HERMES_WORKSPACE"), "requires Hermes host")
    def test_verified_desktop_local_dm_authorizes_turn_policy_and_schedule_commit(self):
        from gateway.config import Platform
        from gateway.platforms.event import MessageEvent
        from gateway.session import SessionSource
        from gateway.session_context import clear_session_vars, set_session_vars
        from astakos_memory.batch_confirmation import current_schedule_commit, ordinary_write_allowed

        desk_actor = "desktop-owner"
        sid = "desk-real-session"
        desk_key = f"agent:main:local:dm:{sid}"
        (self.memory_dir / "owner-links.json").write_text(
            json.dumps({"telegram": {ACTOR: "owner-a"}, "desktop": {desk_actor: "owner-a"}}),
            encoding="utf-8",
        )
        desk_provider = AstakosMemoryProvider()
        self.addCleanup(desk_provider.shutdown)
        desk_provider.initialize(sid, hermes_home=str(self.home), platform="desktop",
                                 gateway_session_key=desk_key, is_multiplexed=True,
                                 embedder=HashEmbedder(), llm_fn=lambda _s, _p: '{"ops": []}')

        def bind_local(*, message_id="adm-1", internal=False, is_bot=False, chat_type="dm",
                       user_id=desk_actor, actor_id=desk_actor, chat_id=sid,
                       session_msg_id="", cron_session="", platform=Platform.LOCAL,
                       env_platform="local"):
            src = SessionSource(platform=platform, chat_id=chat_id, user_id=user_id,
                                chat_type=chat_type, is_bot=is_bot)
            evt = MessageEvent(text="Check reminders", source=src, message_id=message_id, internal=internal)
            return set_session_vars(
                platform=env_platform, chat_id=chat_id, chat_type=chat_type,
                user_id=user_id, actor_id=actor_id, session_key=desk_key,
                session_id=sid, message_id=session_msg_id, cron_session=cron_session,
                turn_event=evt,
            )

        # Real Hermes Desktop turn: Platform.LOCAL, empty HERMES_SESSION_MESSAGE_ID, attested MessageEvent.
        tokens = bind_local(message_id="adm-1")
        try:
            desk_provider.on_turn_start(1, "Remind me in ten minutes.", author_id=desk_actor,
                                        platform="local", session_id=sid, caller_gsk=desk_key)
            self.assertTrue(ordinary_write_allowed(self.ctx.profile_id, desk_key, "owner-a"))
            res = json.loads(desk_provider.handle_tool_call(
                "astakos_schedule_reminder",
                {"action": "create", "content": "Desktop reminder check.", "title": "Desktop check",
                 "delay_seconds": 600},
                caller_gsk=desk_key, session_id=sid, platform="local", author_id=desk_actor,
            ))
            self.assertEqual(res["status"], "committed", res)
            self.assertEqual(res["bridge_confirmation"]["tool"], "bridge_confirm_schedule")
            self.assertTrue(current_schedule_commit(
                self.ctx.profile_id, desk_key, "owner-a", res["id"], res["revision"]))
            # Replaying the exact same args in the same turn is idempotent.
            replay = json.loads(desk_provider.handle_tool_call(
                "astakos_schedule_reminder",
                {"action": "create", "content": "Desktop reminder check.", "title": "Desktop check",
                 "delay_seconds": 600},
                caller_gsk=desk_key, session_id=sid, platform="local", author_id=desk_actor,
            ))
            self.assertEqual(replay["id"], res["id"])
        finally:
            clear_session_vars(tokens)

        # Next admission ID cannot reuse the previous turn's receipt.
        tokens = bind_local(message_id="adm-2")
        try:
            self.assertFalse(current_schedule_commit(
                self.ctx.profile_id, desk_key, "owner-a", res["id"], res["revision"]))
        finally:
            clear_session_vars(tokens)

        # Negative cases must all fail closed.
        negatives = [
            ("internal_wake", dict(message_id="adm-int", internal=True)),
            ("bot_event", dict(message_id="adm-bot", is_bot=True)),
            ("group_chat", dict(message_id="adm-grp", chat_type="group")),
            ("unlinked_actor", dict(message_id="adm-unl", user_id="stranger", actor_id="stranger")),
            ("actor_mismatch", dict(message_id="adm-mis", actor_id="other")),
            ("cron_session", dict(message_id="adm-crn", cron_session="job")),
            ("wrong_chat_id", dict(message_id="adm-cid", chat_id="wrong-chat")),
            ("mismatched_msg_id", dict(message_id="adm-a", session_msg_id="adm-b")),
            ("empty_event_msg_id", dict(message_id="")),
        ]
        for label, kwargs in negatives:
            with self.subTest(case=label):
                toks = bind_local(**kwargs)
                try:
                    desk_provider.on_turn_start(
                        2, "Test", author_id=kwargs.get("user_id", desk_actor),
                        author_is_bot=kwargs.get("is_bot", False),
                        platform="local", session_id=sid, caller_gsk=desk_key,
                    )
                    self.assertFalse(ordinary_write_allowed(self.ctx.profile_id, desk_key, "owner-a"))
                    self.assertFalse(current_schedule_commit(
                        self.ctx.profile_id, desk_key, "owner-a", res["id"], res["revision"]))
                finally:
                    clear_session_vars(toks)

        # Missing MessageEvent with empty HERMES_SESSION_MESSAGE_ID fails closed.
        toks = set_session_vars(
            platform="local", chat_id=sid, chat_type="dm", user_id=desk_actor,
            actor_id=desk_actor, session_key=desk_key, session_id=sid,
            message_id="", cron_session="", turn_event=None,
        )
        try:
            desk_provider.on_turn_start(3, "No event", author_id=desk_actor,
                                        platform="local", session_id=sid, caller_gsk=desk_key)
            self.assertFalse(ordinary_write_allowed(self.ctx.profile_id, desk_key, "owner-a"))
        finally:
            clear_session_vars(toks)

        # Foreign/revoked owner link fails closed on existing provider; fresh owner-b session succeeds for owner-b only.
        (self.memory_dir / "owner-links.json").write_text(
            json.dumps({"telegram": {ACTOR: "owner-a"}, "desktop": {desk_actor: "owner-b"}}),
            encoding="utf-8",
        )
        owner_b_provider = AstakosMemoryProvider()
        self.addCleanup(owner_b_provider.shutdown)
        owner_b_provider.initialize(sid, hermes_home=str(self.home), platform="desktop",
                                    gateway_session_key=desk_key, is_multiplexed=True,
                                    embedder=HashEmbedder(), llm_fn=lambda _s, _p: '{"ops": []}')
        toks = bind_local(message_id="adm-foreign")
        try:
            desk_provider.on_turn_start(4, "Revoked", author_id=desk_actor,
                                        platform="local", session_id=sid, caller_gsk=desk_key)
            self.assertFalse(ordinary_write_allowed(self.ctx.profile_id, desk_key, "owner-a"))
            self.assertFalse(ordinary_write_allowed(self.ctx.profile_id, desk_key, "owner-b"))
            owner_b_provider.on_turn_start(1, "Owner B", author_id=desk_actor,
                                           platform="local", session_id=sid, caller_gsk=desk_key)
            self.assertFalse(ordinary_write_allowed(self.ctx.profile_id, desk_key, "owner-a"))
            self.assertTrue(ordinary_write_allowed(self.ctx.profile_id, desk_key, "owner-b"))
        finally:
            clear_session_vars(toks)
