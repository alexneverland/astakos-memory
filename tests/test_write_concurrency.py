"""Deterministic regressions for blocked curator calls and recall bookkeeping."""

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext
from astakos_memory.embedder import HashEmbedder
from astakos_memory.store import AstakosStore


class WriteConcurrencyTests(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = []
        self.ops = []
        self.provider = AstakosMemoryProvider()
        self.provider.initialize(
            session_id="desktop_session", hermes_home=str(self.home),
            platform="desktop", user_id="test-owner",
            embedder=HashEmbedder(), llm_fn=self.judge,
        )
        self.addCleanup(self.provider.shutdown)
        self.store = self.provider._store
        self.ctx = self.provider._ctx
        self.addCleanup(self.release.set)

    def judge(self, system, prompt):
        self.calls.append(prompt)
        if len(self.calls) == 1:
            self.entered.set()
            if not self.release.wait(10):
                raise TimeoutError("test did not release curator")
        return json.dumps({"ops": self.ops})

    def worker(self, fn):
        done = threading.Event()
        result = []

        def run():
            try:
                result.append(fn())
            except BaseException as exc:
                result.append(exc)
            finally:
                done.set()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        def join():
            self.release.set()
            thread.join(10)
            self.assertFalse(thread.is_alive())
            if result and isinstance(result[0], BaseException):
                raise result[0]

        self.addCleanup(join)
        return done, result

    def start_curator(self):
        done, _ = self.worker(lambda: self.provider.sync_turn(
            "Please remember the Falcon workshop uses the copper cabinet.",
            "I will remember the Falcon workshop's storage location.",
        ))
        self.assertTrue(self.entered.wait(5), "curator never reached the LLM")
        return done

    @staticmethod
    def add_proposal():
        return {"action": "ADD", "content": "The Falcon workshop uses the copper cabinet.",
                "entity": "Falcon workshop", "attribute": "storage", "slot_key": "falcon.storage",
                "memory_type": "fact", "verification_state": "user_confirmed"}

    def test_manual_write_completes_during_curator_and_rejects_stale_add(self):
        original = self.store.add_fact("The Falcon workshop uses the oak cabinet.",
                                       slot_key="falcon.storage", ctx=self.ctx)
        self.ops = [self.add_proposal()]
        sync_done = self.start_curator()
        with closing(sqlite3.connect(self.store.db_path, timeout=0, isolation_level=None)) as probe:
            probe.execute("BEGIN IMMEDIATE")
            probe.execute("ROLLBACK")  # The contention on main was the provider lock.
        done, result = self.worker(lambda: json.loads(self.provider.handle_tool_call(
            "astakos_remember", {"content": "The Falcon workshop uses the steel cabinet.",
                                 "entity": "Falcon workshop", "slot_key": "falcon.storage",
                                 "replaces_id": original["id"], "expected_revision": original["revision"]},
        )))
        self.assertTrue(done.wait(2), "manual write waited for the curator's network response")
        self.assertEqual(result[0]["status"], "updated")
        self.release.set()
        self.assertTrue(sync_done.wait(5))
        rows = self.store.list_active(ctx=self.ctx)
        self.assertEqual([row["content"] for row in rows], ["The Falcon workshop uses the steel cabinet."])
        self.assertEqual(len(self.calls), 1)

    def test_shutdown_completes_while_judge_waits(self):
        self.ops = [self.add_proposal()]
        sync_done = self.start_curator()
        done, _ = self.worker(self.provider.shutdown)
        self.assertTrue(done.wait(2), "shutdown waited for the curator's network response")
        self.release.set()
        self.assertTrue(sync_done.wait(5))
        with closing(sqlite3.connect(self.store.db_path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM facts").fetchone()[0], 0)

    def test_forget_wins_against_curator_and_foreign_forget_stays_denied(self):
        fact = self.store.add_fact("The Falcon workshop uses the steel cabinet.",
                                   slot_key="falcon.storage", visibility="user_private", ctx=self.ctx)
        self.ops = [{**self.add_proposal(), "action": "UPDATE", "replaces_id": fact["id"]}]
        sync_done = self.start_curator()
        foreign = json.loads(self.provider.handle_tool_call(
            "astakos_forget", {"fact_id": fact["id"]}, author_id="other-owner",
        ))
        self.assertFalse(foreign["forgotten"])
        done, result = self.worker(lambda: json.loads(self.provider.handle_tool_call(
            "astakos_forget", {"fact_id": fact["id"]},
        )))
        self.assertTrue(done.wait(2))
        self.assertTrue(result[0]["forgotten"])
        self.release.set()
        self.assertTrue(sync_done.wait(5))
        self.assertEqual(self.store.list_active(ctx=self.ctx), [])
        self.assertEqual(len(self.calls), 1)

    def test_other_store_commit_after_inference_is_checked_inside_write_transaction(self):
        self.ops = [self.add_proposal()]
        other = AstakosStore(self.store.db_path, HashEmbedder(), profile_id=self.ctx.profile_id)
        self.addCleanup(other.close)
        original_add = self.store.add_fact

        def interleaved_add(*args, **kwargs):
            other.add_fact("The Falcon workshop uses the steel cabinet.",
                           slot_key="falcon.storage", ctx=self.ctx)
            return original_add(*args, **kwargs)

        with patch.object(self.store, "add_fact", side_effect=interleaved_add) as write:
            sync_done = self.start_curator()
            self.release.set()
            self.assertTrue(sync_done.wait(5))
            write.assert_called_once()
        self.assertEqual([row["content"] for row in self.store.list_active(ctx=self.ctx)],
                         ["The Falcon workshop uses the steel cabinet."])

    def test_cross_channel_turns_keep_curator_order_and_ignore_local_recall_stats(self):
        self.provider.shutdown()
        links = self.home / "astakos_memory" / "owner-links.json"
        links.write_text(json.dumps({"desktop": {"desk-actor": "test-owner"},
                                     "telegram": {"tg-actor": "test-owner"}}), encoding="utf-8")
        self.provider.initialize(
            session_id="desktop_session", hermes_home=str(self.home), platform="desktop",
            gateway_session_key="agent:main:local:dm:desk", is_multiplexed=True,
            embedder=HashEmbedder(), llm_fn=self.judge,
        )
        self.store = self.provider._store
        owner = AccessContext(profile_id=self.store.profile_id, user_id="test-owner")
        recalled = self.store.add_fact("The workshop stores a canvas apron.",
                                       entity="Workshop", ctx=owner)
        self.ops = [self.add_proposal()]

        def turn(channel, actor, route):
            sid = channel + "_session"
            self.provider.on_turn_start(1, "Remember the Falcon workshop's copper cabinet.",
                                        author_id=actor, platform=channel, caller_gsk=route, session_id=sid)
            self.provider.sync_turn("Remember the Falcon workshop's copper cabinet.",
                                    "I will remember the storage location.",
                                    session_id=sid, turn_author={"id": actor})

        desktop, _ = self.worker(lambda: turn("desktop", "desk-actor", "agent:main:local:dm:desk"))
        self.assertTrue(self.entered.wait(5))
        second_started = threading.Event()

        def telegram():
            second_started.set()
            turn("telegram", "tg-actor", "agent:main:telegram:dm:tg")

        second, _ = self.worker(telegram)
        self.assertTrue(second_started.wait(5))
        self.store.mark_recalled([recalled["id"]], ctx=owner)
        self.assertEqual(len(self.calls), 1)
        self.release.set()
        self.assertTrue(desktop.wait(5))
        self.assertTrue(second.wait(5))
        self.assertEqual(len(self.calls), 2)
        self.assertIn("The Falcon workshop uses the copper cabinet.", self.calls[1])
        rows = [row for row in self.store.list_active(ctx=owner) if row["slot_key"] == "falcon.storage"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["owner_user_id"], "test-owner")
        self.assertEqual(rows[0]["origin_channel"], "desktop")

    def test_repeat_recall_does_not_wait_for_sqlite_writer(self):
        fact = self.store.add_fact("Falcon workshop stores copper tools.", entity="Falcon", ctx=self.ctx)
        fid = fact["id"]
        self.store.mark_recalled([fid], ctx=self.ctx)
        with closing(sqlite3.connect(self.store.db_path, isolation_level=None)) as blocker:
            blocker.execute("BEGIN IMMEDIATE")
            try:
                # The read succeeds in WAL mode. Only its optional stats write must abstain.
                done, result = self.worker(lambda: self.provider.prefetch("Where are the Falcon workshop copper tools?"))
                self.assertTrue(done.wait(2), "repeat recall waited for the SQLite writer")
                self.assertIn("Falcon workshop stores copper tools.", result[0])
                self.assertEqual(blocker.execute("SELECT recall_count FROM facts WHERE id=?", (fid,)).fetchone()[0], 1)
            finally:
                blocker.execute("ROLLBACK")
        self.assertIn("Falcon workshop stores copper tools.", self.provider.prefetch("Where are the Falcon workshop copper tools?"))
        with closing(sqlite3.connect(self.store.db_path)) as db:
            self.assertEqual(db.execute("SELECT recall_count FROM facts WHERE id=?", (fid,)).fetchone()[0], 2)

    def test_first_recall_remains_durable_for_archival(self):
        now = datetime.now(timezone.utc)
        fact = self.store.add_fact("Falcon workshop stores copper tools.", entity="Falcon", ctx=self.ctx,
                                   importance=0.25, now=now - timedelta(days=100))
        self.assertIn("Falcon workshop stores copper tools.", self.provider.prefetch("Where are the Falcon workshop copper tools?"))
        archived = self.store.archive_stale_facts(ctx=self.ctx, now=now)
        self.assertNotIn(fact["id"], archived["archived_ids"])

    def test_bridge_sees_only_authorized_committed_followup_while_curator_waits(self):
        import sys

        bridge_repo = os.environ.get("ASTAKOS_BRIDGE_REPO")
        if not bridge_repo:
            self.skipTest("ASTAKOS_BRIDGE_REPO required")
        with patch.object(sys, "path", [bridge_repo, *sys.path]):
            from astakos_followup_bridge import AstakosReadOnlyClient, BridgeAccessContext

        scope = replace(self.ctx, origin_channel="telegram", verified_channel="telegram")
        followup = {"category": "reply", "status": "waiting", "episode_key": "falcon_reply"}
        old = self.store.add_fact("Falcon workshop is waiting for a supplier reply.",
                                  slot_key="falcon.reply", visibility="user_private",
                                  applicable_channel="telegram", verification_state="user_confirmed",
                                  structured_value={"followup_v1": followup}, ctx=scope)
        client = AstakosReadOnlyClient(self.store.db_path)
        self.addCleanup(client.close)
        reader = BridgeAccessContext(profile_id=self.ctx.profile_id, owner_user_id="test-owner",
                                     origin_channel="telegram", verified_channel="telegram")
        self.ops = [self.add_proposal()]
        sync_done = self.start_curator()
        before = client.get_authorized_fact(old["id"], reader, delivery_channel="telegram")
        self.assertEqual(before["structured_value"]["followup_v1"]["status"], "waiting")
        self.assertIsNone(client.get_authorized_fact(
            old["id"], replace(reader, owner_user_id="other-owner"), delivery_channel="telegram",
        ))
        updated = self.store.update_fact(
            "Falcon workshop received the supplier reply.", replaces_id=old["id"],
            expected_revision=old["revision"], verification_state="user_confirmed",
            structured_value={"followup_v1": {**followup, "status": "completed"}}, ctx=scope,
        )
        self.assertEqual(updated["status"], "updated")
        self.release.set()
        self.assertTrue(sync_done.wait(5))
        after = client.get_authorized_fact(updated["id"], reader, delivery_channel="telegram")
        self.assertEqual(after["structured_value"]["followup_v1"]["status"], "completed")
        self.assertIsNone(client.get_authorized_fact(old["id"], reader, delivery_channel="telegram"))
        self.assertEqual(len(self.store.list_active(ctx=scope)), 1)
