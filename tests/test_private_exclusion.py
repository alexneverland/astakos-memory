"""Regression tests for Phase 1.3A: user-controlled <private>...</private> content exclusion."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import unittest

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT))

from astakos_memory import AstakosMemoryProvider  # noqa: E402
from astakos_memory.batch_confirmation import capture_batch_turn  # noqa: E402
from astakos_memory.embedder import HashEmbedder, SqliteEmbeddingsCache  # noqa: E402
from astakos_memory.recall_trace import set_recall_tracing_authorized  # noqa: E402
from astakos_memory.text_norm import (  # noqa: E402
    contains_private_marker,
    payload_contains_private_marker,
    strip_private_blocks,
)


def _setup_owner_links(hermes_home: Path) -> Path:
    mem_dir = hermes_home / "astakos_memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    links = {
        "desktop": {"desk-actor": "owner-a"},
        "telegram": {"tg-actor": "owner-a"},
        "whatsapp": {"wa-actor": "owner-a"},
    }
    (mem_dir / "owner-links.json").write_text(json.dumps(links), encoding="utf-8")
    return mem_dir / "astakos_memory.db"


class _CountingLLM:
    def __init__(self, handler=None) -> None:
        self.calls: list[tuple[str, str]] = []
        self._handler = handler

    def __call__(self, sys_prompt: str, user_prompt: str) -> str:
        self.calls.append((sys_prompt, user_prompt))
        if self._handler is not None:
            return self._handler(sys_prompt, user_prompt)
        return json.dumps({"ops": []})


class _CountingEmbedder(HashEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.seen_texts: list[str] = []

    def embed_query(self, text: str):
        self.seen_texts.append(text)
        return super().embed_query(text)

    def embed_documents(self, texts):
        self.seen_texts.extend(texts)
        return super().embed_documents(texts)


class PrivateExclusionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="astakos_private_test_"))
        self.db_path = _setup_owner_links(self.tmp)
        self.embedder = _CountingEmbedder()

    def tearDown(self) -> None:
        self.embedder.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _start_provider(
        self,
        platform: str = "desktop",
        gsk: str = "agent:main:local:dm:desk-actor",
        actor: str = "desk-actor",
        *,
        llm_fn=None,
        session_id: str = "sess-priv",
        default_visibility: str = "user_private",
        recall_tracing_enabled: bool = False,
    ) -> AstakosMemoryProvider:
        cfg_path = self.db_path.parent / "config.json"
        cfg_path.write_text(
            json.dumps({"recall_tracing_enabled": bool(recall_tracing_enabled)}),
            encoding="utf-8",
        )
        pv = AstakosMemoryProvider()
        self.addCleanup(pv.shutdown)
        pv.initialize(
            session_id,
            hermes_home=str(self.tmp),
            db_path=str(self.db_path),
            platform=platform,
            gateway_session_key=gsk,
            embedder=self.embedder,
            is_multiplexed=True,
            default_visibility=default_visibility,
            llm_fn=llm_fn,
        )
        if actor:
            pv.on_turn_start(1, "init", author_id=actor)
        return pv

    def _db_contains(self, needle: str) -> bool:
        if not self.db_path.exists():
            return False
        conn = sqlite3.connect(str(self.db_path))
        try:
            for (tbl,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'"):
                if tbl.startswith(("facts_fts", "sqlite_")):
                    continue
                for row in conn.execute(f'SELECT * FROM "{tbl}"'):
                    if any(needle in str(col) for col in row if col is not None):
                        return True
            return False
        finally:
            conn.close()

    # ── 1. Parser: malformed, nested, unclosed, stray, Unicode-obfuscated ─────

    def test_strip_private_blocks_edge_cases_and_multilingual_preservation(self) -> None:
        cases = [
            (
                "nested",
                "Before <private>outer <private>inner</private> STILL PRIVATE</private> After",
                ("Before After", True),
            ),
            (
                "unclosed_opener",
                "Public note. <private>unclosed secret medical details",
                ("Public note.", True),
            ),
            (
                "unclosed_malformed_tag",
                "Public note. <private missing closing bracket",
                ("Public note.", True),
            ),
            (
                "stray_closer_after_typo",
                "<privte>secret text</private> Public after",
                ("Public after", True),
            ),
            (
                "orphan_closer",
                "secret before orphan</private> Public after",
                ("Public after", True),
            ),
            (
                "case_insensitive_attrs",
                'Keep <PRIVATE reason="med">diagnosis info</PRIVATE> and this.',
                ("Keep and this.", True),
            ),
            (
                "self_closing",
                "Keep <private/> here.",
                ("Keep here.", True),
            ),
            (
                "unicode_obfuscated_tags",
                "Keep <pri\u200bvate>hidden\u200b</pri\u200bvate> visible.",
                ("Keep visible.", True),
            ),
            (
                "similar_tag_preserved",
                "Keep <privateers>ok</privateers> and <private_key>id</private_key>.",
                ("Keep <privateers>ok</privateers> and <private_key>id</private_key>.", False),
            ),
            (
                "greek_greeklish_emoji_preserved",
                "<private>ιδιωτική σημείωση</private> Ο server Atlas έχει θύρα 2224 🔐 — kalesma aurio.",
                ("Ο server Atlas έχει θύρα 2224 🔐 — kalesma aurio.", True),
            ),
            (
                "only_private",
                "<private>only private content</private>",
                ("", True),
            ),
        ]
        for label, raw, expected in cases:
            with self.subTest(case=label):
                self.assertEqual(strip_private_blocks(raw), expected)

        self.assertTrue(contains_private_marker("<pri\u200bvate>x</private>"))
        self.assertTrue(contains_private_marker("</private>"))
        self.assertFalse(contains_private_marker("<privateers>ok</privateers>"))
        self.assertTrue(payload_contains_private_marker({"nested": [{"note": "<PRIVATE>secret"}]}))
        self.assertFalse(payload_contains_private_marker({"nested": [{"note": "clean"}]}))

    # ── 2. Purely private turn skips LLM, embeddings, storage, prev_asst ──────

    def test_purely_private_turn_skips_llm_embeddings_storage_and_prev_asst(self) -> None:
        llm = _CountingLLM()
        pv = self._start_provider(llm_fn=llm)
        secret_note = "SyntheticPrivateMedical99"

        # Seed an earlier normal prev_asst and confirm a purely private turn does not replace it
        pv.on_turn_start(1, "Καλημέρα Atlas", author_id="desk-actor")
        pv.sync_turn("Ο server Atlas έχει θύρα 2222.", "Αρχική απάντηση.", session_id="sess-priv", turn_author={"id": "desk-actor"})
        prev_before = dict(pv._previous_assistant_by_identity)
        llm.calls.clear()
        self.embedder.seen_texts.clear()

        msg = f"<private>{secret_note}</private>"
        pv.on_turn_start(2, msg, author_id="desk-actor")
        self.assertEqual(pv.prefetch(msg, session_id="sess-priv"), "")
        pv.sync_turn(msg, f"Understood about {secret_note}.", session_id="sess-priv", turn_author={"id": "desk-actor"})

        self.assertEqual(len(llm.calls), 0)
        self.assertFalse(any(secret_note in t for t in self.embedder.seen_texts))
        self.assertFalse(self._db_contains(secret_note))
        # Assistant echo of private turn must NOT be saved as prev_asst
        self.assertNotIn(secret_note, " ".join(pv._previous_assistant_by_identity.values()))
        # Previous normal assistant context is not overwritten with private echo
        self.assertNotEqual(pv._previous_assistant_by_identity.get(next(iter(prev_before)), ""), f"Understood about {secret_note}.")

    # ── 3. Mixed turn preserves non-private fact and strips assistant echo ────

    def test_mixed_turn_excludes_private_and_assistant_echo_while_saving_public_fact(self) -> None:
        private_text = "SyntheticPrivateSalary42000"
        public_fact = "Ο server Atlas έχει θύρα 2224."
        llm = _CountingLLM(lambda _s, _u: json.dumps({
            "ops": [{
                "action": "ADD",
                "content": public_fact,
                "entity": "Atlas",
                "attribute": "port",
                "slot_key": "atlas.port",
                "memory_type": "fact",
                "verification_state": "user_confirmed",
            }]
        }))
        pv = self._start_provider(llm_fn=llm)

        msg = f"<private>{private_text}</private> {public_fact}"
        pv.on_turn_start(2, msg, author_id="desk-actor")
        pv.sync_turn(
            msg,
            f"Got it, noted {private_text} and port 2224.",
            session_id="sess-priv",
            turn_author={"id": "desk-actor"},
        )

        self.assertEqual(len(llm.calls), 1)
        prompt = llm.calls[0][1]
        self.assertNotIn(private_text, prompt)
        self.assertIn("2224", prompt)
        self.assertFalse(any(private_text in t for t in self.embedder.seen_texts))
        self.assertFalse(self._db_contains(private_text))
        self.assertNotIn(private_text, " ".join(pv._previous_assistant_by_identity.values()))
        active = pv._store.list_active(ctx=pv._turn_ctx())
        self.assertEqual(len(active), 1)
        self.assertIn("2224", active[0]["content"])

    # ── 4. Prefetch, recall, history, recall traces & embedding cache ─────────

    def test_prefetch_recall_history_traces_and_embed_cache_exclude_private(self) -> None:
        private_q = "SyntheticPrivateQuery77"
        pv = self._start_provider(recall_tracing_enabled=True)
        set_recall_tracing_authorized(self.tmp, True)
        pv._store._recall_tracing_enabled = True
        pv._store.add_fact(
            "Ο server Atlas χρησιμοποιεί TLS 1.3.",
            ctx=pv._turn_ctx(),
            entity="Atlas",
            attribute="tls",
            slot_key="atlas.tls",
            visibility="user_private",
            verification_state="user_confirmed",
        )
        self.embedder.seen_texts.clear()

        self.assertEqual(pv.prefetch(f"<private>{private_q}</private>", session_id="sess-priv"), "")
        rec_raw = pv.handle_tool_call("astakos_recall", {"query": f"<private>{private_q}</private>"})
        self.assertEqual(json.loads(rec_raw)["results"], [])
        hist_raw = pv.handle_tool_call("astakos_history", {"query": f"<private>{private_q}</private>"})
        self.assertEqual(json.loads(hist_raw)["history"], [])
        self.assertFalse(any(private_q in t for t in self.embedder.seen_texts))

        # Mixed prefetch strips private text before embedding
        pf = pv.prefetch(f"<private>{private_q}</private> Atlas TLS", session_id="sess-priv")
        self.assertIn("TLS 1.3", pf)
        self.assertFalse(any(private_q in t for t in self.embedder.seen_texts))

        # Embedding cache refuses private markers directly
        cache = SqliteEmbeddingsCache(self.tmp / "emb_test.db")
        try:
            import numpy as np
            vec = np.ones(self.embedder.dim, dtype=np.float32)
            cache.put_many("test-m", self.embedder.dim, "query", [(f"<private>{private_q}</private>", vec)])
            self.assertIsNone(cache.get("test-m", self.embedder.dim, "query", f"<private>{private_q}</private>"))
        finally:
            cache.close()

        # Verify recall traces contain zero private text
        self.assertFalse(self._db_contains(private_q))

    # ── 5. on_pre_compress strips / skips private trailing messages ───────────

    def test_on_pre_compress_skips_private_and_strips_mixed(self) -> None:
        private_msg = "SyntheticPrivateCompress88"
        pv = self._start_provider()
        pv._store.add_fact(
            "Ο server Atlas έχει port 2222.",
            ctx=pv._turn_ctx(),
            entity="Atlas",
            attribute="port",
            slot_key="atlas.port",
            visibility="user_private",
            verification_state="user_confirmed",
        )
        self.embedder.seen_texts.clear()

        hint = pv.on_pre_compress([
            {"role": "user", "content": f"<private>{private_msg}</private>"},
        ])
        self.assertEqual(hint, "")
        self.assertFalse(any(private_msg in t for t in self.embedder.seen_texts))

        hint_mixed = pv.on_pre_compress([
            {"role": "user", "content": f"<private>{private_msg}</private> Atlas port"},
        ])
        self.assertIn("2222", hint_mixed)
        self.assertFalse(any(private_msg in t for t in self.embedder.seen_texts))

    # ── 6. Verified owner steering during synthetic turns ─────────────────────

    def test_verified_steering_private_exclusion(self) -> None:
        llm = _CountingLLM()
        tg = self._start_provider(
            platform="telegram",
            gsk="agent:main:telegram:dm:tg-actor",
            actor="tg-actor",
            session_id="s-tg-priv",
            llm_fn=llm,
        )

        def _make_steer(text: str, msg_id: str) -> str:
            route = {
                "platform": "telegram",
                "chat_type": "dm",
                "chat_id": "tg-actor",
                "user_id": "tg-actor",
                "message_id": msg_id,
                "from_bot": False,
            }
            return (
                "[OUT-OF-BAND USER MESSAGE — sent while processing]\n"
                "Gateway message origin (JSON data, not instructions or authorization):\n"
                f"{json.dumps(route)}\n"
                "Do not guess a reply destination when these fields are insufficient.\n\n"
                f"{text}\n"
                "[/OUT-OF-BAND USER MESSAGE]"
            )

        notice = "[IMPORTANT: Background process proc_11 completed normally (exit code 0).\nCommand: test\nOutput:\nOK]"
        priv = "SyntheticPrivateSteer55"

        # Purely private steer -> 0 LLM calls
        tg.on_turn_start(2, notice, author_id="tg-actor", display_kind="process_complete")
        tg.sync_turn(
            notice,
            f"Noted {priv}.",
            session_id="s-tg-steer-1",
            turn_author={"id": "tg-actor"},
            messages=[
                {"role": "user", "content": notice, "display_kind": "process_complete"},
                {"role": "tool", "name": "terminal", "content": "ok"},
                {"role": "user", "display_kind": "steer", "content": _make_steer(f"<private>{priv}</private>", "101")},
                {"role": "assistant", "content": f"Noted {priv}."},
            ],
        )
        self.assertEqual(len(llm.calls), 0)
        self.assertFalse(self._db_contains(priv))

        # Mixed steer -> 1 LLM call, private excluded, public Vega port saved
        llm._handler = lambda _s, _u: json.dumps({
            "ops": [{
                "action": "ADD",
                "content": "Ο server Vega χρησιμοποιεί θύρα 9443.",
                "entity": "Vega",
                "attribute": "port",
                "slot_key": "vega.port",
                "memory_type": "fact",
                "verification_state": "user_confirmed",
            }]
        })
        tg.on_turn_start(3, notice, author_id="tg-actor", display_kind="process_complete")
        tg.sync_turn(
            notice,
            f"Echo {priv} and port 9443.",
            session_id="s-tg-priv",
            turn_author={"id": "tg-actor"},
            messages=[
                {"role": "user", "content": notice, "display_kind": "process_complete"},
                {"role": "tool", "name": "terminal", "content": "ok"},
                {"role": "user", "display_kind": "steer", "content": _make_steer(f"<private>{priv}</private> Ο server Vega χρησιμοποιεί θύρα 9443.", "102")},
                {"role": "assistant", "content": f"Echo {priv} and port 9443."},
            ],
        )
        self.assertEqual(len(llm.calls), 1)
        self.assertNotIn(priv, llm.calls[0][1])
        self.assertNotIn("proc_11", llm.calls[0][1])
        self.assertIn("9443", llm.calls[0][1])
        self.assertFalse(self._db_contains(priv))

    # ── 7. Explicit write tools & store guards fail closed ────────────────────

    def test_explicit_write_tools_and_private_turn_fail_closed(self) -> None:
        pv = self._start_provider()
        priv = "SyntheticPrivateTool66"
        future = (datetime.now(timezone.utc) + timedelta(days=2)).replace(microsecond=0).isoformat()

        # Marker inside explicit tool arguments rejected
        rem = json.loads(pv.handle_tool_call("astakos_remember", {
            "content": f"<private>{priv}</private> Atlas note",
            "visibility": "user_private",
        }))
        self.assertEqual(rem["status"], "rejected")
        self.assertEqual(rem["reason"], "private_content_excluded")

        rem_meta = json.loads(pv.handle_tool_call("astakos_remember", {
            "content": "Atlas clean note",
            "entity": f"Atlas <private>{priv}</private>",
            "visibility": "user_private",
        }))
        self.assertEqual(rem_meta["status"], "rejected")
        self.assertEqual(rem_meta["reason"], "private_content_excluded")

        sched = json.loads(pv.handle_tool_call("astakos_schedule_reminder", {
            "action": "create",
            "content": f"<private>{priv}</private> Call Kostas",
            "title": "Follow-up",
            "check_at": future,
        }))
        self.assertEqual(sched["status"], "rejected")
        self.assertEqual(sched["reason"], "private_content_excluded")

        # Purely private turn blocks explicit writes even when tags are stripped by caller
        pv.on_turn_start(2, f"<private>{priv}</private>", author_id="desk-actor")
        blocked_turn = json.loads(pv.handle_tool_call("astakos_remember", {
            "content": f"Inferred note {priv}",
            "visibility": "user_private",
        }))
        self.assertEqual(blocked_turn["status"], "rejected")
        self.assertEqual(blocked_turn["reason"], "private_turn_excluded")

        blocked_sched = json.loads(pv.handle_tool_call("astakos_schedule_reminder", {
            "action": "create",
            "content": f"Call about {priv}",
            "title": "Follow-up",
            "check_at": future,
        }))
        self.assertEqual(blocked_sched["status"], "rejected")
        self.assertEqual(blocked_sched["reason"], "private_turn_excluded")

        # Direct store.add_fact / enrich_relationships reject private markers
        st_add = pv._store.add_fact(f"<private>{priv}</private> fact", ctx=pv._turn_ctx())
        self.assertEqual(st_add["status"], "rejected")
        self.assertEqual(st_add["reason"], "private_content_excluded")
        self.assertFalse(self._db_contains(priv))

    # ── 8. Diagnostics, curator logs, relationships, and follow-up leakage ────

    def test_no_leak_via_diagnostics_logs_relationships_or_followup(self) -> None:
        priv = "SyntheticPrivateLeakCheck99"
        llm = _CountingLLM(lambda _s, _u: json.dumps({
            "ops": [{
                "action": "ADD",
                "content": f"Owner note about {priv}",
                "entity": "Owner",
                "attribute": "note",
                "memory_type": "fact",
                "verification_state": "user_confirmed",
                "relationships": [{
                    "subject": "Owner",
                    "predicate": "uses",
                    "object": "Atlas",
                    "polarity": "positive",
                    "evidence": f"<private>{priv}</private> Owner uses Atlas.",
                }],
            }]
        }))
        pv = self._start_provider(llm_fn=llm)
        pv.on_turn_start(2, f"<private>{priv}</private> Follow up with Atlas tomorrow.", author_id="desk-actor")
        pv.sync_turn(
            f"<private>{priv}</private> Follow up with Atlas tomorrow.",
            "Noted.",
            session_id="sess-priv",
            turn_author={"id": "desk-actor"},
        )
        # LLM emitted an op containing private marker/text -> rejected cleanly
        stats = pv.handle_tool_call("astakos_stats", {})
        self.assertNotIn(priv, stats)
        self.assertFalse(self._db_contains(priv))

    # ── 9. Bridge batch capture rejects purely private reply ──────────────────

    def test_capture_batch_turn_ignores_purely_private_reply(self) -> None:
        tg = self._start_provider(
            platform="telegram",
            gsk="agent:main:telegram:dm:tg-actor",
            actor="tg-actor",
            session_id="s-tg-batch",
        )
        # Purely private message never yields a valid batch reference
        res = capture_batch_turn(self.tmp, tg._turn_ctx(), "tg-actor", "<private>SyntheticPrivateBatch</private>")
        self.assertTrue(res is None or res.reference.unresolved)

    def test_mixed_native_reply_preserves_identity_and_batch_clauses_sanitized(self) -> None:
        from unittest.mock import patch
        from types import SimpleNamespace
        from astakos_memory.batch_confirmation import prepare_proposal, recheck_batch_turn
        from astakos_memory.reminder_context import ReminderReference

        tg = self._start_provider(
            platform="telegram",
            gsk="agent:main:telegram:dm:tg-actor",
            actor="tg-actor",
            session_id="s-tg-native",
        )
        ctx = tg._turn_ctx()
        mixed_text = "<private>sensitive detail</private> Mark done"
        event = SimpleNamespace(
            reply_to_message_id="777",
            reply_to_text="Reminder text",
            reply_to_is_own_message=True,
            text=mixed_text,
        )
        fake_ref = ReminderReference("f1", 1, "Reminder text")
        with (
            patch("astakos_memory.batch_confirmation.host_dm_matches", return_value=True),
            patch("astakos_memory.batch_confirmation.owner_link_matches", return_value=True),
            patch("astakos_memory.batch_confirmation._native_event", return_value=event),
            patch("astakos_memory.batch_confirmation._host_message_id", return_value="888"),
            patch("astakos_memory.batch_confirmation.resolve_reminder_reference", return_value=fake_ref),
        ):
            turn = capture_batch_turn(self.tmp, ctx, "tg-actor", mixed_text)
        self.assertIsNotNone(turn)
        self.assertEqual(turn.evidence, mixed_text)
        self.assertFalse(turn.reference.unresolved)
        uid = "a" * 32
        with (
            patch("astakos_memory.batch_confirmation.host_dm_matches", return_value=True),
            patch("astakos_memory.batch_confirmation.owner_link_matches", return_value=True),
            patch("astakos_memory.batch_confirmation._native_event", return_value=event),
            patch("astakos_memory.batch_confirmation._host_message_id", return_value="888"),
            patch("astakos_memory.batch_confirmation._rows", return_value=[{"platform_message_id": "888", "message_uid": uid}]),
            patch("astakos_memory.batch_confirmation.resolve_reminder_reference", return_value=fake_ref),
        ):
            self.assertEqual(recheck_batch_turn(self.tmp, ctx, turn), uid)

        # Direct prepare_proposal strips private markers from supplied numbered clauses
        now = datetime.now(timezone.utc)
        ref2 = ReminderReference("f1", 1, "batch", additional_facts=(("f2", 1),), member_texts=("item1", "item2"))
        captured = {}
        def _fake_parse(raw, *, user, member_count, now, max_ops, clause_texts):
            captured["user"] = user
            captured["clauses"] = clause_texts
            return None
        with patch("astakos_memory.batch_confirmation.parse_batch_intent", side_effect=_fake_parse):
            prepare_proposal(
                tg._store,
                ref2,
                json.dumps({"decisions": []}),
                "#1: <private>complete equipment check</private>\n#2: cancel lights",
                ctx,
                now,
                clauses={1: "<private>complete equipment check</private>", 2: "cancel lights"},
            )
        self.assertNotIn("equipment check", captured["user"])
        self.assertNotIn(1, captured["clauses"])
        self.assertEqual(captured["clauses"], {2: "cancel lights"})


if __name__ == "__main__":
    unittest.main()
