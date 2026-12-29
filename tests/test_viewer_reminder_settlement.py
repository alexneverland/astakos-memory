"""Regression tests for Hermes Viewer replies inside Telegram DM sessions & outcome separation."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext, canonical_profile_id
from astakos_memory.batch_confirmation import capture_batch_turn
from astakos_memory.embedder import HashEmbedder
from astakos_memory.reminder_context import ReminderReference

ACTOR = "555000111"
OWNER = "owner-a"
KEY = f"agent:main:telegram:dm:{ACTOR}"
SESSION_ID = "20261216_085527_synthetic"
SOFIA_NOTICE = "Astakos · Did Sofia talk to management about her schedule and leave?"
SOFIA_REPLY = "Yes, she spoke to management and they told her the schedule will change, though we do not know the new hours yet."
SOFIA_ANSWER = "Good that she raised it. Send the new schedule when you have it."
SECOND_USER = "Will do."
SECOND_ANSWER = "Whenever you have it, send it over."


class ViewerReminderSettlementTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.now = datetime.now(timezone.utc).replace(microsecond=0)
        self.sent_at = self.now - timedelta(minutes=7)
        self.ctx = AccessContext(
            profile_id=canonical_profile_id(self.home),
            user_id=OWNER,
            session_id=SESSION_ID,
            gateway_session_key=KEY,
            origin_channel="telegram",
            verified_channel="telegram",
        )
        self.bridge_db = self.home / "plugin-data" / "astakos-followup-bridge" / "bridge.db"
        self.bridge_db.parent.mkdir(parents=True)
        with closing(sqlite3.connect(self.bridge_db)) as c, c:
            c.executescript("""
            CREATE TABLE followups (
              id TEXT, profile_id TEXT, owner_user_id TEXT, delivery_channel TEXT,
              visibility TEXT, applicable_channel TEXT, bound_fact_id TEXT,
              bound_revision INTEGER, last_sent_fact_id TEXT, last_sent_revision INTEGER,
              status TEXT, last_sent_at_utc TEXT, last_sent_summary TEXT, last_sent_msg_id TEXT
            );
            CREATE TABLE delivery_attempts (
              followup_id TEXT, target_channel TEXT, target_recipient TEXT, status TEXT,
              message_id TEXT, bound_fact_id TEXT, bound_revision INTEGER, finished_at_utc TEXT,
              created_at_utc TEXT, attempt_id TEXT
            );
            CREATE TABLE followup_events (
              followup_id TEXT, event_type TEXT, source_channel TEXT, ts_utc TEXT, detail_json TEXT
            );
            """)
        self.state_db = self.home / "state.db"
        with closing(sqlite3.connect(self.state_db)) as c, c:
            c.execute("""CREATE TABLE messages (
                id INTEGER PRIMARY KEY, session_id TEXT, message_uid TEXT, role TEXT,
                active INTEGER, compacted INTEGER, content TEXT, timestamp REAL,
                tool_calls TEXT, platform_message_id TEXT, display_kind TEXT
            )""")

        self.memory_dir = self.home / "astakos_memory"
        self.memory_dir.mkdir()
        (self.memory_dir / "owner-links.json").write_text(
            json.dumps({"telegram": {ACTOR: OWNER}}), encoding="utf-8"
        )
        self.calls: list[str] = []
        self.ops: list[dict] = []
        self.provider = AstakosMemoryProvider()
        self.addCleanup(self.provider.shutdown)

        def fake_llm(system: str, prompt: str) -> str:
            self.calls.append(prompt)
            return json.dumps({"ops": self.ops})

        self.provider.initialize(
            SESSION_ID,
            hermes_home=str(self.home),
            platform="telegram",
            gateway_session_key=KEY,
            is_multiplexed=True,
            embedder=HashEmbedder(),
            llm_fn=fake_llm,
        )
        self.store = self.provider._store
        self.fact_id = self.store.add_fact(
            "Sofia needs to speak with management about her schedule and leave.",
            ctx=self.ctx,
            visibility="user_private",
            verification_state="user_confirmed",
            memory_type="fact",
            structured_value={"followup_v1": {
                "category": "commitment",
                "status": "committed",
                "responsibility": "owner",
                "episode_key": "sofia-work-hours-leave-talk",
                "notification_title": "Sofia schedule and leave talk",
                "notification_question": "Did Sofia talk to management about her schedule and leave?",
            }},
            now=self.now - timedelta(days=1),
        )["id"]
        self.other_id = self.store.add_fact(
            "Order parts from vendor.",
            ctx=self.ctx,
            visibility="user_private",
            verification_state="user_confirmed",
            memory_type="fact",
            structured_value={"followup_v1": {
                "category": "delivery",
                "status": "pending",
                "responsibility": "owner",
                "episode_key": "vendor-parts-order",
                "notification_title": "Vendor parts order",
            }},
            now=self.now - timedelta(days=1),
        )["id"]
        self._seed_single_receipt(self.fact_id, SOFIA_NOTICE, msg_id="796")

    def _seed_single_receipt(self, fact_id: str, notice: str, *, msg_id: str = "796", ident: str = "fu-1") -> None:
        sent_iso = self.sent_at.isoformat()
        digest = hashlib.sha256(" ".join(notice.split()).encode("utf-8")).hexdigest()
        with closing(sqlite3.connect(self.bridge_db)) as c, c:
            c.execute(
                "INSERT INTO followups VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ident, self.ctx.profile_id, OWNER, "telegram", "user_private", None,
                 fact_id, 1, fact_id, 1, "active", sent_iso, notice, msg_id),
            )
            c.execute(
                "INSERT INTO delivery_attempts VALUES (?,?,?,?,?,?,?,?,?,?)",
                (ident, "telegram", f"telegram:{ACTOR}", "sent", msg_id, fact_id, 1,
                 sent_iso, sent_iso, f"att-{ident}"),
            )
            c.execute(
                "INSERT INTO followup_events VALUES (?,?,?,?,?)",
                (ident, "SENT", "telegram", sent_iso, json.dumps({
                    "attempt_id": f"att-{ident}",
                    "message_id": msg_id,
                    "bound_fact_id": fact_id,
                    "bound_revision": 1,
                    "batch_index": 1,
                    "batch_size": 1,
                    "message_sha256": digest,
                })),
            )

    def _insert_msg(self, row_id: int, role: str, content: str, ts: float,
                    uid: str, platform_message_id: str | None = None) -> None:
        with closing(sqlite3.connect(self.state_db)) as c, c:
            c.execute(
                "INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (row_id, SESSION_ID, uid, role, 1, 0, content, ts, None, platform_message_id, None),
            )

    @unittest.skipUnless(os.environ.get("HERMES_WORKSPACE"), "requires Hermes host")
    def test_viewer_reply_to_telegram_reminder_settles_and_separates_downstream_outcome(self) -> None:
        """Exact Dec 23 09:22 reproduction: Viewer prompt.submit into Telegram DM session."""
        from gateway.config import Platform
        from gateway.platforms.event import MessageEvent
        from gateway.session import SessionSource
        from gateway.session_context import clear_session_vars, set_session_vars
        from gateway.session_ingress import viewer_turn

        prev_uid = "1" * 32
        self._insert_msg(1, "assistant", SOFIA_NOTICE, self.sent_at.timestamp(), prev_uid, None)

        # live.source.message_id is STALE ("795") while MessageEvent.message_id is the 32-hex admission_id.
        source = SessionSource(
            platform=Platform.TELEGRAM, chat_id=ACTOR, chat_type="dm",
            user_id=ACTOR, message_id="795",
        )
        adm_id_1 = "a" * 32
        event_1 = MessageEvent(text=SOFIA_REPLY, source=source, message_id=adm_id_1)
        live = SimpleNamespace(route=KEY, source=source)

        self.ops = [
            {
                "action": "UPDATE",
                "replaces_id": self.fact_id,
                "content": "Sofia spoke to management about her schedule and leave; they said the schedule will change.",
                "memory_type": "fact",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "commitment",
                    "status": "completed",
                    "responsibility": "owner",
                    "episode_key": "sofia-work-hours-leave-talk",
                }},
            },
            {
                "action": "ADD",
                "content": "Sofia's new work schedule after speaking to management is still unknown.",
                "memory_type": "fact",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "confirmation",
                    "status": "waiting",
                    "responsibility": "owner",
                    "episode_key": "sofia-new-work-schedule",
                    "notification_title": "Sofia new work schedule",
                }},
            },
        ]

        tokens = set_session_vars(
            platform="telegram", chat_id=ACTOR, chat_type="dm", user_id=ACTOR,
            actor_id=ACTOR, message_id="795", session_id=SESSION_ID, session_key=KEY,
            turn_event=event_1,
        )
        vt_tok = viewer_turn.set(live)
        try:
            self.provider.on_turn_start(1, SOFIA_REPLY, author_id=ACTOR, platform="telegram",
                                        session_id=SESSION_ID, caller_gsk=KEY)
            prefetched = self.provider.prefetch(SOFIA_REPLY, session_id=SESSION_ID)
            self.assertNotIn("not verifiable", prefetched)

            self._insert_msg(2, "user", SOFIA_REPLY, self.now.timestamp(), "2" * 32, adm_id_1)
            self.provider.sync_turn(
                SOFIA_REPLY, SOFIA_ANSWER, session_id=SESSION_ID,
                messages=[
                    {"role": "assistant", "content": SOFIA_NOTICE, "timestamp": self.sent_at.timestamp(), "message_uid": prev_uid},
                    {"role": "user", "content": SOFIA_REPLY},
                    {"role": "assistant", "content": SOFIA_ANSWER},
                ],
                turn_author={"id": ACTOR},
            )
            self.assertEqual(len(self.calls), 1)
            updated_orig = self.store._active_fact_by_id(self.fact_id, self.ctx)
            self.assertIsNone(updated_orig, "original revision 1 should be superseded")
            active = self.store.list_active(ctx=self.ctx)
            by_ep = {
                f["structured_value"]["followup_v1"]["episode_key"]: f
                for f in active if "followup_v1" in (f.get("structured_value") or {})
            }
            self.assertEqual(by_ep["sofia-work-hours-leave-talk"]["structured_value"]["followup_v1"]["status"], "completed")
            self.assertEqual(by_ep["sofia-work-hours-leave-talk"]["revision"], 2)
            self.assertIn("sofia-new-work-schedule", by_ep)
            self.assertEqual(by_ep["sofia-new-work-schedule"]["structured_value"]["followup_v1"]["status"], "waiting")
            self.assertEqual(by_ep["vendor-parts-order"]["revision"], 1)

            # Turn 2: ordinary viewer message after a non-Bridge assistant reply must NOT be blocked!
            self._insert_msg(3, "assistant", SOFIA_ANSWER, self.now.timestamp() + 1, "3" * 32, None)
            adm_id_2 = "b" * 32
            event_2 = MessageEvent(text=SECOND_USER, source=source, message_id=adm_id_2)
            clear_session_vars(tokens)
            tokens = set_session_vars(
                platform="telegram", chat_id=ACTOR, chat_type="dm", user_id=ACTOR,
                actor_id=ACTOR, message_id="795", session_id=SESSION_ID, session_key=KEY,
                turn_event=event_2,
            )
            self.provider.on_turn_start(2, SECOND_USER, author_id=ACTOR, platform="telegram",
                                        session_id=SESSION_ID, caller_gsk=KEY)
            self.assertIsNone(self.provider._turn_slot_var.get().batch_turn)
            prefetched_2 = self.provider.prefetch(SECOND_USER, session_id=SESSION_ID)
            self.assertNotIn("not verifiable", prefetched_2)
        finally:
            viewer_turn.reset(vt_tok)
            clear_session_vars(tokens)

    @unittest.skipUnless(os.environ.get("HERMES_WORKSPACE"), "requires Hermes host")
    def test_native_mismatched_and_spoofed_viewer_turns_still_fail_closed(self) -> None:
        from gateway.config import Platform
        from gateway.platforms.event import MessageEvent
        from gateway.session import SessionSource
        from gateway.session_context import clear_session_vars, set_session_vars
        from gateway.session_ingress import viewer_turn

        prev_uid = "1" * 32
        self._insert_msg(1, "assistant", SOFIA_NOTICE, self.sent_at.timestamp(), prev_uid, None)
        source = SessionSource(platform=Platform.TELEGRAM, chat_id=ACTOR, chat_type="dm", user_id=ACTOR, message_id="795")

        # 1. Native turn (viewer_turn is None) with mismatched message_id MUST stay unresolved.
        ev_native = MessageEvent(text=SOFIA_REPLY, source=source, message_id="999")
        tokens = set_session_vars(
            platform="telegram", chat_id=ACTOR, chat_type="dm", user_id=ACTOR,
            actor_id=ACTOR, message_id="795", session_id=SESSION_ID, session_key=KEY,
            turn_event=ev_native,
        )
        try:
            turn = capture_batch_turn(self.home, self.ctx, ACTOR, SOFIA_REPLY, now=self.now)
            self.assertTrue(turn.reference.unresolved)
        finally:
            clear_session_vars(tokens)

        # 2. Viewer turn with mismatched live.route MUST stay unresolved.
        ev_viewer = MessageEvent(text=SOFIA_REPLY, source=source, message_id="c" * 32)
        tokens = set_session_vars(
            platform="telegram", chat_id=ACTOR, chat_type="dm", user_id=ACTOR,
            actor_id=ACTOR, message_id="795", session_id=SESSION_ID, session_key=KEY,
            turn_event=ev_viewer,
        )
        vt_tok = viewer_turn.set(SimpleNamespace(route="agent:main:telegram:dm:other", source=source))
        try:
            turn = capture_batch_turn(self.home, self.ctx, ACTOR, SOFIA_REPLY, now=self.now)
            self.assertTrue(turn.reference.unresolved)
        finally:
            viewer_turn.reset(vt_tok)
            clear_session_vars(tokens)

        # 4. Viewer turn with EMPTY HERMES_SESSION_MESSAGE_ID and spoofed live.route MUST stay unresolved.
        ev_empty = MessageEvent(text=SOFIA_REPLY, source=source, message_id="e" * 32)
        tokens = set_session_vars(
            platform="telegram", chat_id=ACTOR, chat_type="dm", user_id=ACTOR,
            actor_id=ACTOR, message_id="", session_id=SESSION_ID, session_key=KEY,
            turn_event=ev_empty,
        )
        vt_tok = viewer_turn.set(SimpleNamespace(route="agent:main:telegram:dm:other", source=source))
        try:
            turn = capture_batch_turn(self.home, self.ctx, ACTOR, SOFIA_REPLY, now=self.now)
            self.assertTrue(turn.reference.unresolved)
        finally:
            viewer_turn.reset(vt_tok)
            clear_session_vars(tokens)

    @unittest.skipUnless(os.environ.get("HERMES_WORKSPACE"), "requires Hermes host")
    def test_viewer_grouped_batch_reminder_still_requires_confirmation(self) -> None:
        from gateway.config import Platform
        from gateway.platforms.event import MessageEvent
        from gateway.session import SessionSource
        from gateway.session_context import clear_session_vars, set_session_vars
        from gateway.session_ingress import viewer_turn

        batch_notice = "Astakos \u00b7 Follow-ups:\n\u2022 #1 Sofia talk\n\u2022 #2 Vendor order"
        self._seed_single_receipt(self.other_id, batch_notice, msg_id="796", ident="fu-2")
        digest = hashlib.sha256(" ".join(batch_notice.split()).encode("utf-8")).hexdigest()
        sent_iso = self.sent_at.isoformat()
        with closing(sqlite3.connect(self.bridge_db)) as c, c:
            c.execute("UPDATE followups SET last_sent_summary=?", (" ".join(batch_notice.split()),))
            c.execute("DELETE FROM followup_events")
            for ident, fid, pos in (("fu-1", self.fact_id, 1), ("fu-2", self.other_id, 2)):
                c.execute(
                    "INSERT INTO followup_events VALUES (?,?,?,?,?)",
                    (ident, "SENT", "telegram", sent_iso, json.dumps({
                        "attempt_id": f"att-{ident}", "message_id": "796",
                        "bound_fact_id": fid, "bound_revision": 1,
                        "batch_index": pos, "batch_size": 2, "message_sha256": digest,
                    })),
                )
        prev_uid = "4" * 32
        self._insert_msg(1, "assistant", batch_notice, self.sent_at.timestamp(), prev_uid, None)
        source = SessionSource(platform=Platform.TELEGRAM, chat_id=ACTOR, chat_type="dm", user_id=ACTOR, message_id="795")
        ev = MessageEvent(text="Both are done.", source=source, message_id="f" * 32)
        tokens = set_session_vars(
            platform="telegram", chat_id=ACTOR, chat_type="dm", user_id=ACTOR,
            actor_id=ACTOR, message_id="795", session_id=SESSION_ID, session_key=KEY,
            turn_event=ev,
        )
        vt_tok = viewer_turn.set(SimpleNamespace(route=KEY, source=source))
        try:
            self.provider.on_turn_start(1, "Both are done.", author_id=ACTOR, platform="telegram",
                                        session_id=SESSION_ID, caller_gsk=KEY)
            turn = self.provider._turn_slot_var.get().batch_turn
            self.assertIsNotNone(turn)
            self.assertFalse(turn.reference.unresolved)
            self.assertTrue(turn.requires_confirmation)
            # Post-turn curator must NOT mutate grouped items without human confirmation.
            self.ops = [{"action": "UPDATE", "replaces_id": self.fact_id,
                         "content": "Done.", "memory_type": "fact",
                         "verification_state": "user_confirmed",
                         "structured_value": {"followup_v1": {
                             "category": "commitment", "status": "completed",
                             "episode_key": "sofia-work-hours-leave-talk",
                         }}}]
            self._insert_msg(2, "user", "Both are done.", self.now.timestamp(), "5" * 32, "f" * 32)
            self.provider.sync_turn(
                "Both are done.", "Okay.", session_id=SESSION_ID,
                messages=[
                    {"role": "assistant", "content": batch_notice, "timestamp": self.sent_at.timestamp(), "message_uid": prev_uid},
                    {"role": "user", "content": "Both are done."},
                    {"role": "assistant", "content": "Okay."},
                ],
                turn_author={"id": ACTOR},
            )
            self.assertEqual(self.calls, [])
            self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)
            self.assertEqual(self.store._active_fact_by_id(self.other_id, self.ctx)["revision"], 1)
        finally:
            viewer_turn.reset(vt_tok)
            clear_session_vars(tokens)

    def test_companion_add_negative_guards_and_stale_cas(self) -> None:
        ref = ReminderReference(self.fact_id, 1, " ".join(SOFIA_NOTICE.split()))
        resolve_op = {
            "action": "UPDATE",
            "replaces_id": self.fact_id,
            "content": "Sofia spoke to management about her schedule.",
            "memory_type": "fact",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "commitment", "status": "completed",
                "responsibility": "owner", "episode_key": "sofia-work-hours-leave-talk",
            }},
        }

        # 1. ADD alone (without resolving bound fact) MUST be rejected.
        self.ops = [{
            "action": "ADD", "content": "Sofia new schedule unknown.", "memory_type": "fact",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "confirmation", "status": "waiting", "responsibility": "owner",
                "episode_key": "sofia-new-schedule",
            }},
        }]
        res = self.provider._curator.curate_turn(
            SOFIA_REPLY, SOFIA_ANSWER, ctx=self.ctx, reminder_reference=ref, now=self.now,
        )
        self.assertEqual(res["ops_applied"], 0)
        self.assertEqual(res["results"][0]["reason"], "reminder_target_mismatch")

        # 2. If bound UPDATE fails CAS (stale revision), companion ADD MUST NOT commit.
        stale_ref = ReminderReference(self.fact_id, 99, " ".join(SOFIA_NOTICE.split()))
        self.ops = [resolve_op, {
            "action": "ADD", "content": "Sofia new schedule unknown.", "memory_type": "fact",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "confirmation", "status": "waiting", "responsibility": "owner",
                "episode_key": "sofia-new-schedule",
            }},
        }]
        res_stale = self.provider._curator.curate_turn(
            SOFIA_REPLY, SOFIA_ANSWER, ctx=self.ctx, reminder_reference=stale_ref, now=self.now,
        )
        self.assertEqual(res_stale["ops_applied"], 0)
        self.assertEqual(self.store._active_fact_by_id(self.fact_id, self.ctx)["revision"], 1)

        # 3. Companion ADD reusing bound episode_key, widening visibility, or widening channel MUST be rejected.
        ch_fact_id = self.store.add_fact(
            "Telegram-only Sofia reminder.",
            ctx=self.ctx, visibility="user_private", applicable_channel="telegram",
            verification_state="user_confirmed", memory_type="fact",
            structured_value={"followup_v1": {
                "category": "commitment", "status": "committed", "responsibility": "owner",
                "episode_key": "sofia-tg-talk",
            }},
            now=self.now - timedelta(days=1),
        )["id"]
        unrelated_slot_id = self.store.add_fact(
            "Unrelated slot value is 10.",
            ctx=self.ctx, slot_key="unrelated.setting", visibility="user_private",
            verification_state="user_confirmed", memory_type="fact",
            now=self.now - timedelta(days=1),
        )["id"]
        ch_ref = ReminderReference(ch_fact_id, 1, " ".join(SOFIA_NOTICE.split()))
        self.ops = [
            {
                "action": "UPDATE", "replaces_id": ch_fact_id,
                "content": "Telegram-only Sofia reminder completed.", "memory_type": "fact",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "commitment", "status": "completed",
                    "responsibility": "owner", "episode_key": "sofia-tg-talk",
                }},
            },
            # Same episode_key -> rejected
            {
                "action": "ADD", "content": "Duplicate episode.", "memory_type": "fact",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "commitment", "status": "waiting",
                    "responsibility": "owner", "episode_key": "sofia-tg-talk",
                }},
            },
            # Widening visibility to global -> rejected
            {
                "action": "ADD", "content": "Global leak.", "memory_type": "fact",
                "visibility": "global", "verification_state": "user_confirmed",
            },
            # Widening channel to desktop -> rejected
            {
                "action": "ADD", "content": "Desktop leak.", "memory_type": "fact",
                "applicable_channel": "desktop", "verification_state": "user_confirmed",
            },
            # Companion ADD with slot_key + correction wording must NOT overwrite unrelated slot!
            {
                "action": "ADD", "slot_key": "unrelated.setting",
                "content": "Actually, Sofia's new hours are unknown.",
                "memory_type": "fact", "verification_state": "user_confirmed",
            },
        ]
        res_neg = self.provider._curator.curate_turn(
            SOFIA_REPLY, SOFIA_ANSWER, ctx=self.ctx, reminder_reference=ch_ref,
            share_owner_channels=True, now=self.now,
        )
        self.assertEqual(res_neg["results"][0]["status"], "updated")
        self.assertEqual(res_neg["results"][1]["reason"], "reminder_target_mismatch")
        self.assertEqual(res_neg["results"][2]["reason"], "reminder_target_mismatch")
        self.assertEqual(res_neg["results"][3]["reason"], "reminder_target_mismatch")
        self.assertEqual(res_neg["results"][4]["status"], "added")
        # Channel restriction inherited even with share_owner_channels=True!
        added_row = self.store._active_fact_by_id(res_neg["results"][4]["id"], self.ctx)
        self.assertEqual(added_row["applicable_channel"], "telegram")
        # Unrelated slot fact untouched!
        self.assertIsNotNone(self.store._active_fact_by_id(unrelated_slot_id, self.ctx))

    @unittest.skipUnless(
        os.environ.get("HERMES_WORKSPACE") and os.environ.get("ASTAKOS_BRIDGE_REPO"),
        "requires Hermes host and paired Bridge repo",
    )
    def test_paired_bridge_closes_sofia_followup_after_viewer_settlement(self) -> None:
        import sys
        bridge_repo = Path(os.environ["ASTAKOS_BRIDGE_REPO"])
        if str(bridge_repo) not in sys.path:
            sys.path.insert(0, str(bridge_repo))
        from astakos_followup_bridge import AstakosReadOnlyClient, BridgeAccessContext, BridgeStore
        from astakos_followup_bridge.candidates import AutomaticPolicy, CandidateProcessor
        from gateway.config import Platform
        from gateway.platforms.event import MessageEvent
        from gateway.session import SessionSource
        from gateway.session_context import clear_session_vars, set_session_vars
        from gateway.session_ingress import viewer_turn

        # Rebuild real schema-v6 Bridge DB bound to the Sofia fact.
        self.bridge_db.unlink()
        ro_client = AstakosReadOnlyClient(self.store.db_path)
        self.addCleanup(ro_client.close)
        bstore = BridgeStore(self.bridge_db, astakos_client=ro_client)
        self.addCleanup(bstore.close)
        bctx = BridgeAccessContext(
            profile_id=self.ctx.profile_id, owner_user_id=OWNER,
            origin_channel="telegram", verified_channel="telegram",
            gateway_session_key=KEY,
        )
        auto = AutomaticPolicy(ceiling=3, include_unscoped=True,
                               recheck_hours={"commitment": 24, "confirmation": 24, "delivery": 24})
        cfg = SimpleNamespace(
            home=self.home, profile_id=self.ctx.profile_id, owner=OWNER,
            channel="telegram", recipient=ACTOR, language="en",
            automatic=auto, cron_enabled=True, links=lambda: {ACTOR: OWNER},
        )
        # Clear the unrelated setUp Sofia fact so the paired test has a single Sofia commitment.
        self.store.forget_fact(self.fact_id, ctx=self.ctx, reason="test_isolation", source="tool")
        # Re-add Sofia fact after enabling policy so cursor captures it cleanly.
        proc = CandidateProcessor(cfg, bctx, bstore, ro_client, clock=lambda: self.sent_at - timedelta(hours=2))
        proc.set_policy(3)
        sofia_id = self.store.add_fact(
            "Sofia needs to ask management about hours.",
            ctx=self.ctx, visibility="user_private", verification_state="user_confirmed",
            memory_type="fact",
            structured_value={"followup_v1": {
                "category": "commitment", "status": "committed", "responsibility": "owner",
                "episode_key": "sofia-hours-e2e", "notification_title": "Sofia hours talk",
            }},
            now=self.sent_at - timedelta(hours=25),
        )["id"]
        proc.tick()
        [fu] = bstore.list_followups(ctx=bctx, bound_fact_id=sofia_id, channel="telegram")
        sent_iso = self.sent_at.isoformat()
        digest = hashlib.sha256(" ".join(SOFIA_NOTICE.split()).encode("utf-8")).hexdigest()
        with bstore._lock, bstore._conn:
            bstore._conn.execute(
                """INSERT INTO delivery_attempts
                   (attempt_id, followup_id, idempotency_key, bound_fact_id, bound_revision,
                    target_channel, status, message_id, error_code, created_at_utc, finished_at_utc,
                    worker_id, lease_generation, target_recipient)
                   VALUES ('att-e2e', ?, 'idem-e2e', ?, 1, 'telegram', 'sent', '796', NULL, ?, ?, 'w1', 1, ?)""",
                (fu["id"], sofia_id, sent_iso, sent_iso, f"telegram:{ACTOR}"),
            )
            bstore._conn.execute(
                """UPDATE followups
                   SET sends_count=1, last_sent_at_utc=?, last_sent_msg_id='796',
                       last_sent_fact_id=?, last_sent_revision=1, last_sent_summary=?
                   WHERE id=?""",
                (sent_iso, sofia_id, SOFIA_NOTICE, fu["id"]),
            )
            bstore._conn.execute(
                "INSERT INTO followup_events (followup_id, event_type, actor, source_channel, ts_utc, detail_json) VALUES (?, 'SENT', 'w1', 'telegram', ?, ?)",
                (fu["id"], sent_iso, json.dumps({
                    "attempt_id": "att-e2e", "message_id": "796", "bound_fact_id": sofia_id,
                    "bound_revision": 1, "batch_index": 1, "batch_size": 1, "message_sha256": digest,
                })),
            )
        prev_uid = "6" * 32
        self._insert_msg(1, "assistant", SOFIA_NOTICE, self.sent_at.timestamp(), prev_uid, None)
        self._insert_msg(2, "user", SOFIA_REPLY, self.now.timestamp(), "7" * 32, "a" * 32)
        source = SessionSource(platform=Platform.TELEGRAM, chat_id=ACTOR, chat_type="dm", user_id=ACTOR, message_id="795")
        ev = MessageEvent(text=SOFIA_REPLY, source=source, message_id="a" * 32)
        self.ops = [
            {
                "action": "UPDATE", "replaces_id": sofia_id,
                "content": "Sofia spoke to management; schedule will change.",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "commitment", "status": "completed", "responsibility": "owner",
                    "episode_key": "sofia-hours-e2e",
                }},
            },
            {
                "action": "ADD", "content": "New schedule from management is still unknown.",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "confirmation", "status": "waiting", "responsibility": "owner",
                    "episode_key": "sofia-new-schedule-e2e",
                }},
            },
        ]
        tokens = set_session_vars(
            platform="telegram", chat_id=ACTOR, chat_type="dm", user_id=ACTOR,
            actor_id=ACTOR, message_id="795", session_id=SESSION_ID, session_key=KEY,
            turn_event=ev,
        )
        vt_tok = viewer_turn.set(SimpleNamespace(route=KEY, source=source))
        try:
            self.provider.on_turn_start(1, SOFIA_REPLY, author_id=ACTOR, platform="telegram",
                                        session_id=SESSION_ID, caller_gsk=KEY)
            self.provider.sync_turn(
                SOFIA_REPLY, SOFIA_ANSWER, session_id=SESSION_ID,
                messages=[
                    {"role": "assistant", "content": SOFIA_NOTICE, "timestamp": self.sent_at.timestamp(), "message_uid": prev_uid},
                    {"role": "user", "content": SOFIA_REPLY},
                    {"role": "assistant", "content": SOFIA_ANSWER},
                ],
                turn_author={"id": ACTOR},
            )
        finally:
            viewer_turn.reset(vt_tok)
            clear_session_vars(tokens)

        proc.clock = lambda: self.now + timedelta(seconds=5)
        proc.tick()
        after = bstore.get_followup(fu["id"], ctx=bctx, channel="telegram")
        self.assertEqual(after["status"], "completed")
        self.assertEqual(after["close_reason"], "confirmed_completion")
        all_fus = bstore.list_followups(ctx=bctx, channel="telegram", limit=10)
        self.assertEqual(len(all_fus), 2)
        new_fu = [r for r in all_fus if r["id"] != fu["id"]][0]
        self.assertEqual(new_fu["status"], "active")
        self.assertEqual(new_fu["sends_count"], 0)


if __name__ == "__main__":
    unittest.main()
