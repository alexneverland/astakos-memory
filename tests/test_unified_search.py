"""Synthetic, profile-scoped unified retrieval regressions."""

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from astakos_memory import AstakosMemoryProvider
from astakos_memory.embedder import HashEmbedder
from astakos_memory.hygiene import extract_recalled_items_from_tool_output
from astakos_memory.unified_search import search


NOW = datetime(2026, 12, 27, tzinfo=timezone.utc)


class UnifiedSearchTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.home = Path(root.name)
        self.provider = AstakosMemoryProvider()
        self.provider.initialize(
            "desktop-turn", hermes_home=str(self.home), user_id="test-owner",
            platform="desktop", gateway_session_key="agent:main:local:dm:test-owner",
            embedder=HashEmbedder(), clock=lambda: NOW,
            llm_fn=lambda *_: self.fail("Unified search must not call a model"),
        )
        self.addCleanup(self.provider.shutdown)
        self.store = self.provider._store
        self.ctx = self.provider._ctx
        self.bridge_db = self.home / "plugin-data" / "astakos-followup-bridge" / "bridge.db"

    def add(self, content, **fields):
        return self.store.add_fact(content, ctx=self.ctx, now=NOW, **fields)["id"]

    def search(self, query, **fields):
        return json.loads(self.provider.handle_tool_call("astakos_search", {"query": query, **fields}))

    def seed_bridge(self, rows):
        self.bridge_db.parent.mkdir(parents=True)
        with closing(sqlite3.connect(self.bridge_db)) as conn:
            conn.executescript("""
                CREATE TABLE cursor_meta(key TEXT PRIMARY KEY, value TEXT);
                INSERT INTO cursor_meta VALUES('schema_version','6');
                CREATE TABLE followups(
                    id TEXT PRIMARY KEY, profile_id TEXT, owner_user_id TEXT, visibility TEXT,
                    applicable_channel TEXT, bound_fact_id TEXT, bound_revision INTEGER,
                    bound_content_sha256 TEXT, bound_structured_sha256 TEXT, status TEXT,
                    next_eval_at_utc TEXT, updated_at_utc TEXT, title TEXT
                );
            """)
            for ident, fact_id, state, content, overrides in rows:
                row = {
                    "id": ident, "profile_id": self.ctx.profile_id, "owner_user_id": self.ctx.user_id,
                    "visibility": "user_private", "applicable_channel": None, "bound_fact_id": fact_id,
                    "bound_revision": 1, "bound_content_sha256": hashlib.sha256(content.encode()).hexdigest(),
                    "bound_structured_sha256": hashlib.sha256(b"{}").hexdigest(), "status": state,
                    "next_eval_at_utc": NOW.isoformat(), "updated_at_utc": NOW.isoformat(),
                    "title": "raw Bridge label must stay internal", **overrides,
                }
                conn.execute(f"INSERT INTO followups VALUES ({','.join('?' for _ in row)})", tuple(row.values()))
            conn.commit()

    def test_merges_current_history_and_exact_followup_without_duplicate_text(self):
        old = "Cedar workshop is on Friday."
        original = self.add(old, entity="Cedar", slot_key="cedar.workshop", visibility="user_private")
        current = "Cedar workshop is on Saturday."
        self.store.update_fact(current, replaces_id=original, ctx=self.ctx, now=NOW)
        followup = "Cedar workshop equipment still needs review."
        active = self.add(followup, entity="Cedar", visibility="user_private")
        self.seed_bridge([
            ("review-now", active, "active", followup, {}),
            ("closed-before", original, "completed", old, {}),
        ])
        result = self.search("Cedar workshop", limit=8)
        by_content = {item["content"]: item for item in result["results"]}
        self.assertEqual(len(result["results"]), len(by_content))
        self.assertEqual(by_content[current]["state"], "current")
        self.assertEqual(by_content[old]["state"], "superseded")
        self.assertEqual(by_content[old]["followups"][0]["status"], "completed")
        self.assertEqual(by_content[followup]["followups"][0]["status"], "active")
        self.assertNotIn("raw Bridge label", json.dumps(result))
        recalled = extract_recalled_items_from_tool_output("astakos_search", result)
        self.assertEqual({item.content: item.status for item in recalled}[old], "historical")

    def test_revoked_forgotten_and_foreign_channel_bindings_do_not_reappear(self):
        facts = {}
        for label in ("visible", "forgotten", "revoked", "foreign", "session"):
            message = f"Cedar workshop {label} evidence"
            facts[label] = message, self.add(
                message, visibility="session" if label == "session" else "user_private",
                applicable_channel="telegram" if label == "foreign" else None,
            )
        self.store.forget_fact(facts["forgotten"][1], ctx=self.ctx, now=NOW)
        self.store.revoke_fact(facts["revoked"][1], ctx=self.ctx, now=NOW)
        self.seed_bridge([(label, fid, "completed", content, {"owner_user_id": "foreign-owner"} if label == "visible" else {})
                          for label, (content, fid) in facts.items()])
        result = self.search("Cedar workshop", limit=8)
        by_content = {item["content"]: item for item in result["results"]}
        self.assertEqual(set(by_content), {facts["visible"][0], facts["session"][0]})
        self.assertTrue(all(not item.get("followups") for item in by_content.values()))

    def test_missing_bridge_and_output_limit(self):
        self.add("Cedar workshop " + "drawing " * 120)
        result = self.search("Cedar workshop", limit=1)
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(result["sources"]["bridge"], "unavailable")
        self.assertEqual(result["sources"]["conversation"], "native_separate")
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False)), 3000)

    def test_incompatible_bridge_leaves_memory_search_available(self):
        content = "Cedar workshop whiteboard"
        fid = self.add(content, visibility="user_private")
        self.seed_bridge([("unreadable-status", fid, "active", content, {})])
        with closing(sqlite3.connect(self.bridge_db)) as conn:
            conn.execute("UPDATE cursor_meta SET value = '7'")
            conn.commit()
        result = self.search("Cedar workshop")
        self.assertEqual(result["sources"]["bridge"], "unavailable")
        self.assertEqual(result["results"][0]["content"], content)
        self.assertNotIn("followups", result["results"][0])

    def test_shared_owner_cross_channel_keeps_channel_and_session_restrictions(self):
        neutral = "Atlas workshop projector"
        bound = "Atlas workshop private desktop setup"
        self.add(neutral, visibility="user_private")
        self.add(bound, visibility="user_private", applicable_channel="desktop")
        self.add("Atlas workshop session only", visibility="session")
        telegram = replace(self.ctx, session_id="telegram-turn", origin_channel="telegram", verified_channel="telegram")
        result, _ = search(self.store, self.home, telegram, {"query": "Atlas workshop", "limit": 8}, NOW)
        self.assertEqual([item["content"] for item in result["results"]], [neutral])
        other = replace(telegram, user_id="different-owner")
        result, _ = search(self.store, self.home, other, {"query": "Atlas workshop"}, NOW)
        self.assertEqual(result["results"], [])
        unverified = replace(telegram, verified_channel=None)
        result, _ = search(self.store, self.home, unverified, {"query": "Atlas workshop"}, NOW)
        self.assertEqual(result["reason"], "verified_owner_required")
        group = replace(telegram, gateway_session_key="agent:main:telegram:group:workshop")
        result, _ = search(self.store, self.home, group, {"query": "Atlas workshop"}, NOW)
        self.assertEqual(result["reason"], "verified_owner_required")

    def test_removed_owner_link_revokes_search_before_provider_reload(self):
        links = self.home / "astakos_memory" / "owner-links.json"
        links.write_text(json.dumps({"desktop": {"local-actor": "test-owner"}}), encoding="utf-8")
        self.provider.shutdown()
        self.provider = AstakosMemoryProvider()
        self.addCleanup(self.provider.shutdown)
        self.provider.initialize(
            "desktop-turn", hermes_home=str(self.home), user_id="test-owner",
            platform="desktop", gateway_session_key="agent:main:local:dm:local-actor",
            embedder=HashEmbedder(), clock=lambda: NOW,
        )
        self.provider._store.add_fact(
            "Atlas is stored in the annex.", ctx=self.provider._ctx, visibility="user_private", now=NOW,
        )

        def find():
            return json.loads(self.provider.handle_tool_call(
                "astakos_search", {"query": "Atlas annex"}, author_id="local-actor",
            ))

        self.assertEqual(len(find()["results"]), 1)
        links.unlink()
        self.assertEqual(find().get("reason"), "verified_owner_required")

    def test_ignores_stale_bridge_binding_and_rechecks_after_revocation(self):
        content = "Cedar workshop whiteboard"
        fid = self.add(content, visibility="user_private")
        self.seed_bridge([("stale", fid, "active", content, {"bound_revision": 9}),
                          ("verified", fid, "cancelled", content, {})])
        result = self.search("Cedar workshop")
        self.assertEqual([entry["id"] for entry in result["results"][0]["followups"]], ["verified"])
        from astakos_memory.unified_search import _bridge_status

        def revoke_after_bridge_read(*args):
            output = _bridge_status(*args)
            self.store.revoke_fact(fid, ctx=self.ctx, now=NOW)
            return output

        with patch("astakos_memory.unified_search._bridge_status", side_effect=revoke_after_bridge_read):
            self.assertEqual(self.search("Cedar workshop")["results"], [])

    def test_as_of_excludes_live_followup_status(self):
        fact = "Cedar workshop whiteboard"
        fid = self.add(fact, visibility="user_private")
        self.seed_bridge([("now-closed", fid, "completed", fact, {})])
        result = self.search("Cedar workshop", as_of=NOW.isoformat())
        self.assertEqual(result["sources"]["bridge"], "not_point_in_time")
        self.assertEqual(result["results"][0]["state"], "as_of")
        self.assertNotIn("followups", result["results"][0])

    @unittest.skipUnless(os.environ.get("HERMES_WORKSPACE"), "Set HERMES_WORKSPACE for native history")
    def test_native_transcript_of_forgotten_fact_is_not_imported_by_unified_search(self):
        from persistence.conversation.messages import NewMessage
        from persistence.conversation.sessions import NewSession
        from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
        from tools.session_search_tool import session_search

        with closing(open_persistence(profile_scope(home=self.home), eager=True)) as transcript:
            transcript.sessions.create(NewSession(
                session_id="audit-session", source="local", user_id="test-owner",
                chat_type="dm", chat_id="test-owner",
            ))
            for content in ("CopperPetal uses the east cabinet.", "LanternBirch is archived in the silver room."):
                transcript.messages.append("audit-session", NewMessage.from_live({"role": "user", "content": content}))
        fid = self.add("CopperPetal uses the east cabinet.", visibility="user_private")
        self.store.forget_fact(fid, ctx=self.ctx, now=NOW)
        with open_persistence_reader(self.home / "state.db") as reader:
            reader.ready()
            for term in ("CopperPetal", "LanternBirch"):
                with self.subTest(term=term):
                    native = json.loads(session_search(query=term, role_filter="user", limit=1, persistence=reader))
                    self.assertEqual(native["count"], 1)
                    result = self.search(term)
                    self.assertEqual(result["results"], [])
                    self.assertEqual(result["sources"]["conversation"], "native_separate")
