"""Synthetic tests for receipt-scoped, semantic follow-up response context."""
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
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
        self.ops = []
        self.provider = AstakosMemoryProvider()
        self.addCleanup(self.provider.shutdown)
        def model(system, prompt):
            self.calls.append(prompt)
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

    def test_exact_receipt_and_provider_sync_one_call(self):
        self.assertEqual(self.resolve(), ReminderReference(self.fact_id, 1, NOTICE))
        # Simulate the original failure: normal semantic retrieval doesn't return
        # the pending source for an underspecified user reply.
        self.ops = [self.op(self.fact_id, "equipment-check")]
        with patch.object(self.store, "search_active", return_value=([], USER)):
            self.run_turn()
        self.assertEqual(len(self.calls), 1)
        self.assertIn("Verified delivery reference: " + self.fact_id, self.calls[0])
        self.assertIn(NOTICE, self.calls[0])
        active = self.store.list_active(ctx=self.ctx)
        by_episode = {r["structured_value"]["followup_v1"]["episode_key"]:
                      r["structured_value"]["followup_v1"]["status"] for r in active}
        self.assertEqual(by_episode, {"equipment-check": "completed", "unrelated-order": "pending"})

    def test_ambiguous_intent_can_noop_without_writes(self):
        self.run_turn("?", "Could you clarify?")
        self.assertEqual(len(self.calls), 1)
        self.assertIn("uncertain, NOOP", self.calls[0])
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

    def test_verified_batch_can_update_only_named_member(self):
        self.seed_batch()
        ref = self.resolve()
        self.assertFalse(ref.unresolved)
        self.assertEqual(ref.bindings, ((self.other_id, 1), (self.fact_id, 1)))
        outside = self.add_fact("unrelated-third")
        self.ops = [
            self.op(self.other_id, "unrelated-order", "scheduled"),
            self.op(outside, "unrelated-third"),
        ]
        self.ops[0]["structured_value"]["followup_v1"].update({
            "responsibility": "owner",
            "check_at": (self.now + timedelta(hours=4)).isoformat(),
        })
        self.ops[0]["content"] = "Owner will check the synthetic order again in four hours."
        self.run_turn("Order shipment: Remind me in four hours.", "Understood.")
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn(self.fact_id, self.calls[0])
        self.assertIn(self.other_id, self.calls[0])
        facts = {f["structured_value"]["followup_v1"]["episode_key"]: f
                 for f in self.store.list_active(ctx=self.ctx)}
        self.assertEqual(facts["equipment-check"]["revision"], 1)
        self.assertEqual(facts["unrelated-third"]["revision"], 1)
        self.assertEqual(facts["unrelated-order"]["revision"], 2)
        self.assertEqual(facts["unrelated-order"]["structured_value"]["followup_v1"]["status"], "scheduled")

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

    def test_ambiguous_batch_cannot_use_model_selected_member(self):
        self.seed_batch()
        self.ops = [self.op(self.other_id, "unrelated-order")]
        for user in ("Done", "Remind me tomorrow", "the second one", "#1 #2 done",
                     "#1 equipment check done", "Equipment check and order shipment done",
                     "Not #1, the second one is done.", "Not #1: the second one is done.",
                     "Not order shipment: done", "Remind me about order shipment: tomorrow",
                     "#1: #2 done", "#1: equipment check done",
                     "#1: not this one, #2 is done", "#1: the \"equipment\" check is done",
                     "#1: ", "#1.5: done", "#01: done"):
            with self.subTest(user=user):
                self.run_turn(user, "Understood.")
                self.assertEqual(self.calls, [])
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)

    def test_explicit_number_uses_verified_rendered_order(self):
        self.seed_batch()
        self.ops = [self.op(self.other_id, "unrelated-order"), self.op(self.fact_id, "equipment-check")]
        self.run_turn("#2: done", "Understood.")
        self.assertEqual(len(self.calls), 1)
        self.assertIn(self.fact_id, self.calls[0])
        self.assertNotIn(self.other_id, self.calls[0])
        self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
        active = {r["structured_value"]["followup_v1"]["episode_key"]: r for r in self.store.list_active(ctx=self.ctx)}
        self.assertEqual(active["equipment-check"]["revision"], 2)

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
        for op in (self.op(self.other_id, "unrelated-order", "scheduled"),
                   {**self.op(self.fact_id, "equipment-check"), "action":"ADD", "replaces_id":None}):
            self.ops = [op]
            self.run_turn()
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
