"""Focused regression tests for all six Codex P1 findings in astakos-memory."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextvars
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT))

import astakos_memory  # noqa: E402
from astakos_memory import AstakosMemoryProvider  # noqa: E402
from astakos_memory.authz import AccessContext, canonical_profile_id  # noqa: E402
from astakos_memory.curator import AstakosCurator, CuratorConfig  # noqa: E402
from astakos_memory.embedder import HashEmbedder  # noqa: E402
from astakos_memory.store import AstakosStore, SCHEMA_VERSION  # noqa: E402


class CodexP1RegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="astakos_codex_p1_"))
        self.hermes_home = self.tmp / "hermes_home"
        self.hermes_home.mkdir(parents=True, exist_ok=True)
        self.db_path = self.hermes_home / "astakos_memory" / "astakos_memory.db"
        self.embedder = HashEmbedder()
        self.prof_id = canonical_profile_id(self.hermes_home)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # Finding 1: Missing caller identity in a shared provider
    # ------------------------------------------------------------------

    def test_p1_1_shared_provider_clears_missing_identity_and_preserves_single_user(self) -> None:
        store = AstakosStore(self.db_path, self.embedder, profile_id=self.prof_id)
        try:
            alice_ctx = AccessContext(
                profile_id=self.prof_id,
                session_id="shared-room",
                user_id="alice",
                origin_channel="telegram",
            )
            shared_ctx = AccessContext(
                profile_id=self.prof_id,
                session_id="shared-room",
                user_id="",
                origin_channel="telegram",
            )
            store.add_fact(
                "Alice private vault passphrase location is local keychain.",
                ctx=alice_ctx,
                slot_key="alice.vault",
                entity="Vault",
                attribute="location",
                visibility="user_private",
            )
            store.add_fact(
                "Alice owner-restricted global setting for deploy mode is canary.",
                ctx=alice_ctx,
                slot_key="alice.deploy_mode",
                entity="DeployMode",
                attribute="mode",
                visibility="global",
            )
            store.add_fact(
                "Shared workspace linter uses ruff.",
                ctx=shared_ctx,
                slot_key="team.linter",
                entity="Linter",
                attribute="tool",
                visibility="global",
            )
        finally:
            store.close()

        # Shared multiplexed provider initialized with stale/initial alice user_id
        pv_shared = AstakosMemoryProvider()
        try:
            pv_shared.initialize(
                "shared-room",
                hermes_home=str(self.hermes_home),
                db_path=str(self.db_path),
                platform="telegram",
                user_id="alice",
                is_multiplexed=True,
                embedder=self.embedder,
                llm_fn=lambda _s, _u: '{"ops": []}',
            )
            # Even immediately after initialize in multiplexed mode, owner-restricted rows must be denied
            anon_prefetch = pv_shared.prefetch("Alice private vault and DeployMode canary", session_id="shared-room")
            self.assertNotIn("local keychain", anon_prefetch)
            self.assertNotIn("canary", anon_prefetch)

            # Turn 1 with trusted Alice identity can access Alice's owner-restricted records
            pv_shared.on_turn_start(1, "check alice", author_id="alice", platform="telegram")
            alice_prefetch = pv_shared.prefetch("Alice DeployMode mode", session_id="shared-room")
            self.assertIn("canary", alice_prefetch)

            # Turn 2 with missing author_id MUST clear user_id and deny Alice's owner-restricted records
            pv_shared.on_turn_start(2, "check again", author_id=None, platform="telegram")
            missing_prefetch = pv_shared.prefetch("Alice DeployMode mode and Vault location", session_id="shared-room")
            self.assertNotIn("canary", missing_prefetch)
            self.assertNotIn("local keychain", missing_prefetch)
            missing_recall = json.loads(
                pv_shared.handle_tool_call("astakos_recall", {"query": "Alice DeployMode Vault"})
            )
            recalled_contents = " ".join(r["content"] for r in missing_recall["results"])
            self.assertNotIn("canary", recalled_contents)
            self.assertNotIn("local keychain", recalled_contents)

            # Queued sync_turn with turn_author=None must run with empty user_id, never inheriting Alice
            seen_ctxs = []

            def _capturing_curate(_u, _a, **kw):
                seen_ctxs.append(kw["ctx"])
                return {"status": "curated", "ops_applied": 0}

            pv_shared._curator.curate_turn = _capturing_curate  # type: ignore[method-assign]
            pv_shared.on_turn_start(3, "alice", author_id="alice", platform="telegram")
            pv_shared.sync_turn(
                "remember team note",
                "ok",
                session_id="shared-room",
                turn_author=None,
            )
            self.assertEqual(len(seen_ctxs), 1)
            self.assertEqual(seen_ctxs[0].user_id, "")

            # Valid single-user provider preserves initialization-bound identity when author_id/turn_author is omitted
            pv_single = AstakosMemoryProvider()
            try:
                pv_single.initialize(
                    "shared-room",
                    hermes_home=str(self.hermes_home),
                    db_path=str(self.db_path),
                    platform="telegram",
                    user_id="alice",
                    is_multiplexed=False,
                    embedder=self.embedder,
                    llm_fn=lambda _s, _u: '{"ops": []}',
                )
                pv_single.on_turn_start(1, "check alice deploy mode", author_id=None, platform="telegram")
                single_prefetch = pv_single.prefetch("Alice DeployMode mode", session_id="shared-room")
                self.assertIn("canary", single_prefetch)

                single_ctxs = []

                def _single_curate(_u, _a, **kw):
                    single_ctxs.append(kw["ctx"])
                    return {"status": "curated", "ops_applied": 0}

                pv_single._curator.curate_turn = _single_curate  # type: ignore[method-assign]
                pv_single.sync_turn("yes please", "ok", session_id="shared-room", turn_author=None)
                self.assertEqual(single_ctxs[0].user_id, "alice")
            finally:
                pv_single.shutdown()
        finally:
            pv_shared.shutdown()

    # ------------------------------------------------------------------
    # Finding 2: Previous assistant reply crosses user boundaries
    # ------------------------------------------------------------------

    def test_p1_2_previous_assistant_reply_isolated_by_user_and_cleared_on_switch_or_missing(self) -> None:
        captured_prev: list[tuple[str, str]] = []
        pv = AstakosMemoryProvider()
        try:
            pv.initialize(
                "mux-chat",
                hermes_home=str(self.hermes_home),
                db_path=str(self.db_path),
                platform="telegram",
                is_multiplexed=True,
                embedder=self.embedder,
                llm_fn=lambda _s, _u: '{"ops": []}',
            )

            def _capture_curate(_u, _a, **kw):
                captured_prev.append((kw["ctx"].user_id, kw.get("previous_assistant_text", "")))
                return {"status": "curated", "ops_applied": 0}

            pv._curator.curate_turn = _capture_curate  # type: ignore[method-assign]

            # Turn 1 (Alice): produces assistant proposal
            pv.on_turn_start(1, "should we set port 8099?", author_id="alice", platform="telegram")
            pv.sync_turn(
                "should we set port 8099?",
                "Proposal for Alice: change staging port to 8099.",
                session_id="mux-chat",
                turn_author={"id": "alice"},
            )

            # Turn 2 (Alice follow-up): same authenticated user MUST retain Alice's previous assistant reply
            pv.on_turn_start(2, "yes do it", author_id="alice", platform="telegram")
            pv.sync_turn(
                "yes do it",
                "Applied for Alice.",
                session_id="mux-chat",
                turn_author={"id": "alice"},
            )
            self.assertEqual(captured_prev[1][0], "alice")
            self.assertIn("Proposal for Alice", captured_prev[1][1])

            # Turn 3 (Bob): user change MUST clear/bypass Alice's reply from Bob's curator input
            pv.on_turn_start(3, "yes", author_id="bob", platform="telegram")
            pv.sync_turn(
                "yes",
                "Hello Bob.",
                session_id="mux-chat",
                turn_author={"id": "bob"},
            )
            self.assertEqual(captured_prev[2], ("bob", ""))

            # Turn 4 (Bob follow-up then missing identity): missing author clears prior reply and passes ""
            pv.on_turn_start(4, "anon confirm", author_id=None, platform="telegram")
            pv.sync_turn(
                "yes",
                "Anonymous reply",
                session_id="mux-chat",
                turn_author=None,
            )
            self.assertEqual(captured_prev[3], ("", ""))

            # Turn 5 (Bob returns after anonymous turn): prior Bob context was cleared when identity went missing
            pv.on_turn_start(5, "yes", author_id="bob", platform="telegram")
            pv.sync_turn(
                "yes",
                "Bob turn 5",
                session_id="mux-chat",
                turn_author={"id": "bob"},
            )
            self.assertEqual(captured_prev[4], ("bob", ""))
        finally:
            pv.shutdown()

    # ------------------------------------------------------------------
    # Finding 3: Previous assistant reply can carry a secret
    # ------------------------------------------------------------------

    def test_p1_3_previous_assistant_reply_with_late_secret_never_cached_embedded_or_sent(self) -> None:
        # Build synthetic secret markers dynamically (past 800-char cache cutoff & PEM block)
        syn_tok = "sk-" + "proj-" + "SyntheticTailMarker998877665544"
        long_secret_reply = ("Here is the config summary.\n" * 35) + f"Debug token={syn_tok}"
        self.assertGreater(len(long_secret_reply), 900)

        pem_reply = (
            "Summary before key block.\n"
            "-----BEGIN " + "OPENSSH PRIVATE" + " KEY-----\n"
            + ("AAAA" * 300)
            + "\n-----END " + "OPENSSH PRIVATE" + " KEY-----"
        )

        # 3a. Provider path: long secret past char 800 is screened BEFORE truncation/caching
        embedded_queries: list[str] = []
        llm_prompts: list[str] = []
        orig_embed_query = self.embedder.embed_query

        def _spy_embed_query(text: str):
            embedded_queries.append(text)
            return orig_embed_query(text)

        def _spy_llm(sys_p: str, usr_p: str) -> str:
            llm_prompts.append(usr_p)
            return '{"ops": []}'

        self.embedder.embed_query = _spy_embed_query  # type: ignore[method-assign]
        pv = AstakosMemoryProvider()
        try:
            pv.initialize(
                "sec-sess",
                hermes_home=str(self.hermes_home),
                db_path=str(self.db_path),
                platform="telegram",
                user_id="alice",
                is_multiplexed=False,
                embedder=self.embedder,
                llm_fn=_spy_llm,
            )
            pv.sync_turn("check status", long_secret_reply, session_id="sec-sess", turn_author={"id": "alice"})
            self.assertEqual(pv._previous_assistant_by_identity, {})

            # Follow-up short confirmation must NOT see any cached reply with secret
            pv.sync_turn("yes save it", "saved.", session_id="sec-sess", turn_author={"id": "alice"})
            self.assertFalse(any(syn_tok in q for q in embedded_queries))
            self.assertFalse(any(syn_tok in p for p in llm_prompts))

            # Clean follow-up works normally when previous assistant reply has no secrets
            pv.sync_turn(
                "we use port 8443",
                "Proposal: store gateway port 8443.",
                session_id="sec-sess",
                turn_author={"id": "alice"},
            )
            self.assertIn((self.prof_id, "sec-sess", "alice"), pv._previous_assistant_by_identity)
        finally:
            self.embedder.embed_query = orig_embed_query  # type: ignore[method-assign]
            pv.shutdown()

        # 3b. Direct curator defense-in-depth: validate complete previous_assistant_text even if caller skips provider
        store = AstakosStore(self.db_path, self.embedder, profile_id=self.prof_id)
        try:
            ctx = AccessContext(profile_id=self.prof_id, session_id="sec-direct", user_id="alice")
            # Ensure store has an active fact so search_active would embed if not blocked
            store.add_fact("Gateway listens on 8443.", ctx=ctx, slot_key="gw.port", entity="Gateway")

            dir_embeds: list[str] = []
            dir_llm: list[str] = []
            orig_eq = self.embedder.embed_query
            self.embedder.embed_query = lambda t: (dir_embeds.append(t), orig_eq(t))[1]  # type: ignore[method-assign]
            curator = AstakosCurator(
                store,
                llm_fn=lambda _s, u: (dir_llm.append(u), '{"ops": []}')[1],
                config=CuratorConfig(provider="mock", model="mock"),
            )

            # Short confirmation with secret in previous_assistant_text MUST block before embeddings or LLM
            blk_res = curator.curate_turn(
                "ναι",
                "οκ",
                ctx=ctx,
                previous_assistant_text=long_secret_reply,
            )
            self.assertEqual(blk_res["status"], "blocked_secret")
            self.assertEqual(dir_embeds, [])
            self.assertEqual(dir_llm, [])

            blk_pem = curator.curate_turn(
                "yes",
                "done",
                ctx=ctx,
                previous_assistant_text=pem_reply,
            )
            self.assertEqual(blk_pem["status"], "blocked_secret")
            self.assertEqual(dir_embeds, [])
            self.assertEqual(dir_llm, [])

            # Non-confirmation turn strips tainted previous_assistant_text before prompt/embeddings
            res_non_confirm = curator.curate_turn(
                "Please set the Atlas backup schedule to daily at 03:00 UTC.",
                "Noted.",
                ctx=ctx,
                previous_assistant_text=long_secret_reply,
            )
            self.assertEqual(res_non_confirm["status"], "curated")
            self.assertFalse(any(syn_tok in q for q in dir_embeds))
            self.assertFalse(any(syn_tok in p for p in dir_llm))
            self.assertFalse(any("Debug token=" in p for p in dir_llm))

            # Clean confirmation still passes previous_assistant_text normally to curator
            dir_llm.clear()
            ok_confirm = curator.curate_turn(
                "yes",
                "Confirmed and saved the Atlas backup schedule at 03:00.",
                ctx=ctx,
                previous_assistant_text="Should I remember that Atlas backup runs daily at 03:00?",
            )
            self.assertEqual(ok_confirm["status"], "curated")
            self.assertTrue(any("Atlas backup runs daily at 03:00" in p for p in dir_llm))
        finally:
            self.embedder.embed_query = orig_eq  # type: ignore[method-assign]
            store.close()

    # ------------------------------------------------------------------
    # Finding 4: Ambiguous slot update retires unrelated facts
    # ------------------------------------------------------------------

    def test_p1_4_ambiguous_slot_update_rejected_and_explicit_target_or_split_preserved(self) -> None:
        store = AstakosStore(self.db_path, self.embedder, profile_id=self.prof_id)
        try:
            ctx = AccessContext(profile_id=self.prof_id, session_id="s-slot", user_id="alice")
            # Add two active channel-specific canonical facts sharing the same slot_key
            r_tg = store.add_fact(
                "Bot uses model alpha on Telegram.",
                ctx=ctx,
                slot_key="bot.model",
                entity="Bot",
                attribute="model",
                visibility="global",
                applicable_channel="telegram",
            )
            r_wa = store.add_fact(
                "Bot uses model beta on WhatsApp.",
                ctx=ctx,
                slot_key="bot.model",
                entity="Bot",
                attribute="model",
                visibility="global",
                applicable_channel="whatsapp",
            )
            self.assertEqual(r_tg["status"], "added")
            self.assertEqual(r_wa["status"], "added")

            # Slot-only update without channel disambiguation MUST reject without retiring either fact
            amb_res = store.update_fact(
                "Bot uses model gamma.",
                ctx=ctx,
                slot_key="bot.model",
                entity="Bot",
            )
            self.assertEqual(amb_res["status"], "rejected")
            self.assertEqual(amb_res["reason"], "ambiguous_slot_target")
            for channel, fact in (("telegram", r_tg), ("whatsapp", r_wa)):
                channel_ctx = ctx.with_turn(origin_channel=channel, caller_gsk=f"agent:main:{channel}:dm:fixture")
                self.assertIn(fact["id"], {r["id"] for r in store.list_active(ctx=channel_ctx)})

            # Multi-value slot (e.g. preference): slot-only update MUST reject even for 1 or 2 facts
            r_pref1 = store.add_fact(
                "Alice likes espresso in the morning.",
                ctx=ctx,
                slot_key="drinks.pref",
                entity="Alice",
                memory_type="preference",
            )
            self.assertEqual(r_pref1["status"], "added")
            mv_rej = store.update_fact(
                "Alice likes matcha.",
                ctx=ctx,
                slot_key="drinks.pref",
                entity="Alice",
            )
            self.assertEqual(mv_rej["status"], "rejected")
            self.assertEqual(mv_rej["reason"], "non_canonical_slot_requires_replaces_id")
            self.assertTrue(any(f["id"] == r_pref1["id"] for f in store.list_active(ctx=ctx)))

            # Explicit target update supersedes ONLY r_tg, preserves history, and leaves r_wa current
            exp_upd = store.update_fact(
                "Bot uses model gamma on Telegram.",
                ctx=ctx.with_turn(origin_channel="telegram", caller_gsk="agent:main:telegram:dm:fixture"),
                replaces_id=r_tg["id"],
                entity="Bot",
            )
            self.assertEqual(exp_upd["status"], "updated")
            self.assertEqual(exp_upd["superseded_ids"], [r_tg["id"]])
            ctx_tg = ctx.with_turn(origin_channel="telegram", caller_gsk="agent:main:telegram:dm:fixture")
            ctx_wa = ctx.with_turn(origin_channel="whatsapp", caller_gsk="agent:main:whatsapp:dm:fixture")
            active_after = {r["id"] for channel_ctx in (ctx_tg, ctx_wa) for r in store.list_active(ctx=channel_ctx)}
            self.assertNotIn(r_tg["id"], active_after)
            self.assertIn(r_wa["id"], active_after)
            self.assertIn(exp_upd["id"], active_after)
            hist_tg = [h for h in store.history(ctx=ctx_tg, slot_key="bot.model") if h["id"] == r_tg["id"]]
            self.assertEqual(hist_tg[0]["status"], "superseded")
            self.assertEqual(hist_tg[0]["superseded_by"], exp_upd["id"])

            # Unambiguous single canonical slot (separate slot_key) succeeds on slot-only UPDATE
            r_port = store.add_fact(
                "Admin panel port is 9001.",
                ctx=ctx,
                slot_key="admin.port",
                entity="AdminPanel",
                attribute="port",
                visibility="global",
            )
            self.assertEqual(r_port["status"], "added")
            unamb_upd = store.update_fact(
                "Admin panel port is 9002.",
                ctx=ctx,
                slot_key="admin.port",
                entity="AdminPanel",
            )
            self.assertEqual(unamb_upd["status"], "updated")

            # Valid SPLIT_UPDATE preserves untouched fact alongside updated part
            r_combo = store.add_fact(
                "Worker timeout is 30s and queue size is 100.",
                ctx=ctx,
                slot_key="worker.combo",
                entity="Worker",
            )
            self.assertEqual(r_combo["status"], "added")
            split_res = store.split_update_fact(
                r_combo["id"],
                [
                    {"content": "Worker timeout is 60s.", "slot_key": "worker.timeout", "entity": "Worker"},
                    {"content": "Worker queue size is 100.", "slot_key": "worker.queue_size", "entity": "Worker"},
                ],
                ctx=ctx,
            )
            self.assertEqual(split_res["status"], "split_updated")
            split_contents = [f["content"] for f in store.list_active(ctx=ctx)]
            self.assertIn("Worker timeout is 60s.", split_contents)
            self.assertIn("Worker queue size is 100.", split_contents)

            # Curator slot-only UPDATE with >1 matching canonical facts rejects without mutating either row
            curator_slot_upd = AstakosCurator(
                store,
                llm_fn=lambda _s, _u: json.dumps({
                    "ops": [{
                        "action": "UPDATE",
                        "content": "Actually Bot changed to model omega.",
                        "slot_key": "bot.model",
                        "entity": "Bot",
                        "visibility": "global",
                    }]
                }),
                config=CuratorConfig(provider="mock", model="mock"),
            )
            cur_upd_res = curator_slot_upd.curate_turn("Actually Bot changed to model omega.", "Ok.", ctx=ctx_tg)
            self.assertEqual(cur_upd_res["ops_applied"], 0)
            self.assertEqual(cur_upd_res["results"][0]["reason"], "ambiguous_slot_target")
            bot_active_before = [f for channel_ctx in (ctx_tg, ctx_wa) for f in store.list_active(ctx=channel_ctx)
                                 if f.get("slot_key") == "bot.model"]
            self.assertEqual(len(bot_active_before), 2)

            # Curator ADD correction with >1 matching canonical facts promotes to slot-only UPDATE
            # and is rejected atomically in the store (no silent fallback to ADD)
            curator_multi = AstakosCurator(
                store,
                llm_fn=lambda _s, _u: json.dumps({
                    "ops": [{
                        "action": "ADD",
                        "content": "Actually Bot changed to model omega.",
                        "slot_key": "bot.model",
                        "entity": "Bot",
                        "visibility": "global",
                    }]
                }),
                config=CuratorConfig(provider="mock", model="mock"),
            )
            cur_res = curator_multi.curate_turn("Actually Bot changed to model omega.", "Ok.", ctx=ctx_tg)
            self.assertEqual(cur_res["status"], "rejected")
            self.assertEqual(cur_res["ops_applied"], 0)
            self.assertEqual(cur_res["results"][0]["action"], "UPDATE")
            self.assertEqual(cur_res["results"][0]["reason"], "ambiguous_slot_target")
            bot_active_ids = {f["id"] for channel_ctx in (ctx_tg, ctx_wa) for f in store.list_active(ctx=channel_ctx)
                              if f.get("slot_key") == "bot.model"}
            self.assertEqual(bot_active_ids, {exp_upd["id"], r_wa["id"]})
        finally:
            store.close()

    # ------------------------------------------------------------------
    # Finding 5: Canonical slot uniqueness ignores ownership
    # ------------------------------------------------------------------

    def test_p1_5_owner_scoped_canonical_slots_v2_upgrade_repeat_startup_and_rollback(self) -> None:
        # 5a. Fresh Schema v3 store allows independent canonical slots for alice, bob, and profile-shared ""
        store = AstakosStore(self.db_path, self.embedder, profile_id=self.prof_id)
        try:
            ctx_shared = AccessContext(profile_id=self.prof_id, session_id="room-1", user_id="")
            ctx_alice = AccessContext(profile_id=self.prof_id, session_id="room-1", user_id="alice")
            ctx_bob = AccessContext(profile_id=self.prof_id, session_id="room-1", user_id="bob")

            # Global visibility
            s_sh = store.add_fact("Shared default timezone is UTC.", ctx=ctx_shared, slot_key="tz.pref", entity="Timezone", visibility="global")
            s_al = store.add_fact("Alice preferred timezone is EET.", ctx=ctx_alice, slot_key="tz.pref", entity="Timezone", visibility="global")
            s_bo = store.add_fact("Bob preferred timezone is PST.", ctx=ctx_bob, slot_key="tz.pref", entity="Timezone", visibility="global")
            self.assertEqual(s_sh["status"], "added")
            self.assertEqual(s_al["status"], "added")
            self.assertEqual(s_bo["status"], "added")

            # Same owner adding another active fact to same canonical slot MUST still conflict
            s_al_dup = store.add_fact("Alice updated timezone to CET.", ctx=ctx_alice, slot_key="tz.pref", entity="Timezone", visibility="global")
            self.assertEqual(s_al_dup["status"], "conflict_active_slot")

            # Session visibility in SAME session_id also separates distinct owners and profile-shared
            ss_sh = store.add_fact("Room active mode is review.", ctx=ctx_shared, slot_key="room.mode", entity="Room", visibility="session")
            ss_al = store.add_fact("Alice session note status is ready.", ctx=ctx_alice, slot_key="room.mode", entity="Room", visibility="session")
            ss_bo = store.add_fact("Bob session note status is busy.", ctx=ctx_bob, slot_key="room.mode", entity="Room", visibility="session")
            self.assertEqual((ss_sh["status"], ss_al["status"], ss_bo["status"]), ("added", "added", "added"))
        finally:
            store.close()

        # 5b. Genuine Schema v2 DB upgrade, history preservation, repeat startup, & rollback on fault
        v2_db = self.tmp / "upgrade_v2.db"
        self._build_v2_database(v2_db)

        # Inject transactional failure mid-migration using a SQLite trigger on curator_log
        raw = sqlite3.connect(v2_db)
        try:
            raw.execute(
                """
                CREATE TRIGGER _fail_mig_dedup BEFORE INSERT ON curator_log
                WHEN NEW.action = 'MIGRATION_DEDUP_SLOT'
                BEGIN
                    SELECT RAISE(ABORT, 'injected_migration_fault');
                END
                """
            )
            raw.commit()
        finally:
            raw.close()

        with self.assertRaises(sqlite3.IntegrityError):
            AstakosStore(v2_db, self.embedder, profile_id="prof_mig")

        # Verify atomic rollback preserved exact v2 state (version '2', no alias table, duplicate active rows untouched)
        chk = sqlite3.connect(v2_db)
        chk.row_factory = sqlite3.Row
        try:
            ver_after_fail = chk.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()[0]
            self.assertEqual(ver_after_fail, "2")
            has_alias_tbl = chk.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='fact_entity_aliases'"
            ).fetchone()
            self.assertIsNone(has_alias_tbl)
            act_cnt = chk.execute("SELECT COUNT(*) FROM facts WHERE status = 'active'").fetchone()[0]
            self.assertEqual(act_cnt, 4)
            chk.execute("DROP TRIGGER _fail_mig_dedup")
            chk.commit()
        finally:
            chk.close()

        # Real upgrade to Schema v3
        up_store = AstakosStore(v2_db, self.embedder, profile_id="prof_mig")
        try:
            with up_store._lock:
                ver_v3 = up_store._conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()[0]
                self.assertEqual(int(ver_v3), SCHEMA_VERSION)
                idx_sql = up_store._conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='index' AND name='idx_facts_canonical_single_slot'"
                ).fetchone()[0]
                self.assertNotIn("CASE WHEN visibility = 'user_private' THEN owner_user_id", idx_sql)
                self.assertIn("owner_user_id", idx_sql)
                self.assertIn("'relationship'", idx_sql)

                # Prior historical superseded record stays superseded (not revived); older same-owner dup superseded
                rows = {r["id"]: dict(r) for r in up_store._conn.execute("SELECT id, status, superseded_by FROM facts").fetchall()}
                self.assertEqual(rows["hist_superseded"]["status"], "superseded")
                self.assertEqual(rows["v2_alice_old"]["status"], "superseded")
                self.assertEqual(rows["v2_alice_new"]["status"], "active")
                self.assertEqual(rows["v2_alice_private"]["status"], "active")
                self.assertEqual(rows["v2_bob_private"]["status"], "active")

            # After v3 upgrade, Bob and profile-shared "" can now ALSO write global slot 'pref.editor' alongside Alice
            r_bob_global = up_store.add_fact(
                "Bob prefers helix editor.",
                ctx=AccessContext(profile_id="prof_mig", session_id="s1", user_id="bob"),
                slot_key="pref.editor",
                entity="Editor",
                visibility="global",
            )
            r_shared_global = up_store.add_fact(
                "Default team editor is vscode.",
                ctx=AccessContext(profile_id="prof_mig", session_id="s1", user_id=""),
                slot_key="pref.editor",
                entity="Editor",
                visibility="global",
            )
            self.assertEqual(r_bob_global["status"], "added")
            self.assertEqual(r_shared_global["status"], "added")
        finally:
            up_store.close()

        # Repeat startup must remain idempotent and keep all active + history rows intact
        up_store_2 = AstakosStore(v2_db, self.embedder, profile_id="prof_mig")
        try:
            with up_store_2._lock:
                ver_repeat = up_store_2._conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()[0]
                self.assertEqual(int(ver_repeat), SCHEMA_VERSION)
                act_v3 = up_store_2._conn.execute(
                    "SELECT COUNT(*) FROM facts WHERE status = 'active' AND slot_key = 'pref.editor' AND visibility = 'global'"
                ).fetchone()[0]
                self.assertEqual(act_v3, 3)  # v2_alice_new + r_bob_global + r_shared_global
                hist_check = up_store_2._conn.execute(
                    "SELECT status FROM facts WHERE id = 'hist_superseded'"
                ).fetchone()[0]
                self.assertEqual(hist_check, "superseded")
        finally:
            up_store_2.close()

    def _build_v2_database(self, path: Path, *, keep_legacy_index: bool = False) -> None:
        conn = sqlite3.connect(path)
        now = datetime.now(timezone.utc).isoformat()
        older = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        conn.executescript(
            """
            CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO schema_meta(key, value) VALUES ('schema_version', '2');
            INSERT INTO schema_meta(key, value) VALUES ('mutation_seq', '1');
            CREATE TABLE facts (
                id TEXT PRIMARY KEY, profile_id TEXT NOT NULL DEFAULT '', owner_user_id TEXT NOT NULL DEFAULT '',
                visibility TEXT NOT NULL DEFAULT 'global', scope TEXT NOT NULL DEFAULT 'global',
                session_id TEXT NOT NULL DEFAULT '', applicable_channel TEXT, origin_channel TEXT NOT NULL DEFAULT '',
                memory_type TEXT NOT NULL DEFAULT 'fact', slot_key TEXT NOT NULL DEFAULT '',
                entity TEXT NOT NULL DEFAULT '', entity_id TEXT NOT NULL DEFAULT '', attribute TEXT NOT NULL DEFAULT '',
                domain TEXT NOT NULL DEFAULT '', structured_value_json TEXT NOT NULL DEFAULT '{}',
                content TEXT NOT NULL, content_folded TEXT NOT NULL,
                provenance_source TEXT NOT NULL DEFAULT 'curator', provenance_ref TEXT NOT NULL DEFAULT '',
                verification_state TEXT NOT NULL DEFAULT 'user_confirmed',
                confidence REAL NOT NULL DEFAULT 0.9, importance REAL NOT NULL DEFAULT 0.7,
                status TEXT NOT NULL DEFAULT 'active', superseded_by TEXT,
                superseded_by_ids_json TEXT NOT NULL DEFAULT '[]', merged_from_json TEXT NOT NULL DEFAULT '[]',
                revision INTEGER NOT NULL DEFAULT 1, observed_at TEXT NOT NULL DEFAULT '',
                valid_from TEXT NOT NULL, valid_until TEXT, relation_type TEXT NOT NULL DEFAULT '',
                state_markers_json TEXT NOT NULL DEFAULT '[]', embedding BLOB, embed_model TEXT NOT NULL DEFAULT '',
                recall_count INTEGER NOT NULL DEFAULT 0, last_recalled_at TEXT,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE curator_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, profile_id TEXT NOT NULL DEFAULT '',
                session_id TEXT NOT NULL DEFAULT '', action TEXT NOT NULL, target_id TEXT,
                slot_key TEXT, reason TEXT NOT NULL DEFAULT '', source TEXT NOT NULL DEFAULT 'curator'
            );
            CREATE TABLE entities (
                entity_id TEXT NOT NULL, profile_id TEXT NOT NULL, canonical_name TEXT NOT NULL,
                folded_name TEXT NOT NULL, stem_name TEXT NOT NULL, entity_type TEXT NOT NULL DEFAULT '',
                aliases_json TEXT NOT NULL DEFAULT '[]', updated_at TEXT NOT NULL,
                PRIMARY KEY (profile_id, entity_id)
            );
            CREATE UNIQUE INDEX idx_facts_canonical_single_slot ON facts(
                profile_id, visibility,
                CASE WHEN visibility = 'session' THEN session_id ELSE '' END,
                CASE WHEN visibility = 'user_private' THEN owner_user_id ELSE '' END,
                COALESCE(applicable_channel, ''), slot_key
            ) WHERE status = 'active' AND slot_key != ''
                AND memory_type NOT IN ('event', 'preference', 'temporary_state')
                AND relation_type NOT IN ('follow_up', 'state_update', 'temporary_state');
            """
        )
        # Only the malformed duplicate/rollback fixture requires removing the index.
        if not keep_legacy_index:
            conn.execute("DROP INDEX idx_facts_canonical_single_slot")
        rows = [
            ("v2_alice_old", "prof_mig", "alice", "global", "global", "s1", "pref.editor", "Editor", "editor", "Alice uses nano", "alice uses nano", "active", None, older, older),
            ("v2_alice_new", "prof_mig", "alice", "global", "global", "s1", "pref.editor", "Editor", "editor", "Alice uses neovim", "alice uses neovim", "active", None, now, now),
            ("hist_superseded", "prof_mig", "bob", "global", "global", "s1", "pref.shell", "Shell", "shell", "Bob used bash", "bob used bash", "superseded", "later_id", older, older),
            ("v2_alice_private", "prof_mig", "alice", "user_private", "session", "s1", "secret.note", "SecretNote", "secretnote", "Alice priv note", "alice priv note", "active", None, now, now),
            ("v2_bob_private", "prof_mig", "bob", "user_private", "session", "s1", "secret.note", "SecretNote", "secretnote", "Bob priv note", "bob priv note", "active", None, now, now),
        ]
        for fid, pid, oid, vis, scp, sid, sk, ent, eid, c, cf, st, sb, cr, up in rows:
            if keep_legacy_index and fid == "v2_alice_old":
                continue
            vec = self.embedder.embed_documents([c])[0].tobytes()
            conn.execute(
                """
                INSERT INTO facts (
                    id, profile_id, owner_user_id, visibility, scope, session_id,
                    slot_key, entity, entity_id, content, content_folded, status, superseded_by,
                    valid_from, observed_at, embedding, embed_model, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (fid, pid, oid, vis, scp, sid, sk, ent, eid, c, cf, st, sb, cr, cr, vec, self.embedder.model_name, cr, up),
            )
        # Seed unattributed legacy alias in entities.aliases_json as well
        conn.execute(
            "INSERT INTO entities VALUES ('atlas', 'prof_mig', 'Atlas', 'atlas', 'atlas', '', '[\"legacy-unattributed\"]', ?)",
            (now,),
        )
        conn.commit()
        conn.close()

    # ------------------------------------------------------------------
    # Finding 6: Aliases can leak across users or sessions
    # ------------------------------------------------------------------

    def test_p1_6_aliases_scoped_to_authorized_active_facts_only(self) -> None:
        store = AstakosStore(self.db_path, self.embedder, profile_id=self.prof_id)
        try:
            ctx_alice = AccessContext(profile_id=self.prof_id, session_id="s-alice", user_id="alice")
            ctx_bob = AccessContext(profile_id=self.prof_id, session_id="s-alice", user_id="bob")
            ctx_foreign = AccessContext(profile_id=self.prof_id, session_id="s-foreign", user_id="alice")
            now_dt = datetime.now(timezone.utc) - timedelta(seconds=10)

            # Both Alice and Bob use shared entity name "Atlas"
            r_alice = store.add_fact(
                "Atlas production build uses Python 3.12.",
                ctx=ctx_alice,
                slot_key="atlas.py",
                entity="Atlas",
                aliases=("alice-codename",),
                visibility="global",
                now=now_dt,
            )
            self.assertEqual(r_alice["status"], "added")

            # Bob adds user_private fact on same entity "Atlas" with Bob's private alias
            r_bob = store.add_fact(
                "Atlas private staging runs on port 7777.",
                ctx=ctx_bob,
                slot_key="atlas.bob_priv",
                entity="Atlas",
                aliases=("bob-secret-alias",),
                visibility="user_private",
                now=now_dt,
            )
            self.assertEqual(r_bob["status"], "added")

            # Foreign session adds session-scoped fact on "Atlas" with foreign alias
            r_foreign = store.add_fact(
                "Atlas session sandbox debug is enabled.",
                ctx=ctx_foreign,
                slot_key="atlas.foreign",
                entity="Atlas",
                aliases=("foreign-session-alias",),
                visibility="session",
                now=now_dt,
            )
            self.assertEqual(r_foreign["status"], "added")

            # Expired fact on "Atlas" in Alice's scope
            past_vu = (now_dt - timedelta(minutes=5)).isoformat()
            r_expired = store.add_fact(
                "Atlas expired canary endpoint.",
                ctx=ctx_alice,
                slot_key="atlas.expired",
                entity="Atlas",
                aliases=("expired-alias",),
                visibility="global",
                valid_until=past_vu,
                now=now_dt - timedelta(hours=1),
            )
            self.assertEqual(r_expired["status"], "added")

            # Superseded fact on "Atlas" whose old alias should NOT stay active if replaced with new alias
            r_old = store.add_fact(
                "Atlas cache backend is memcached.",
                ctx=ctx_alice,
                slot_key="atlas.cache",
                entity="Atlas",
                aliases=("retired-memcached-alias",),
                visibility="global",
                now=now_dt,
            )
            self.assertEqual(r_old["status"], "added")
            r_new = store.update_fact(
                "Atlas cache backend is valkey.",
                ctx=ctx_alice,
                replaces_id=r_old["id"],
                entity="Atlas",
                aliases=("active-valkey-alias",),
                now=now_dt + timedelta(seconds=1),
            )
            self.assertEqual(r_new["status"], "updated")

            # Seed unattributed legacy alias directly into entities.aliases_json
            with store._lock:
                store._conn.execute(
                    "UPDATE entities SET aliases_json = ? WHERE profile_id = ? AND entity_id = 'atlas'",
                    (json.dumps(["legacy-unknown-alias"]), self.prof_id),
                )
                store._conn.commit()

            ents_alice, aliases_alice = store.active_entities_and_aliases(ctx=ctx_alice, now=now_dt + timedelta(seconds=2))
            self.assertIn("atlas", ents_alice)
            self.assertIn("alice-codename", ents_alice)
            self.assertIn("active-valkey-alias", ents_alice)
            self.assertIn("alice-codename", aliases_alice["atlas"])
            self.assertIn("active-valkey-alias", aliases_alice["atlas"])

            # Verify NO restricted/stale/legacy alias leaks into Alice's scope even on shared entity "Atlas"
            for forbidden in (
                "bob-secret-alias",
                "foreign-session-alias",
                "expired-alias",
                "retired-memcached-alias",
                "legacy-unknown-alias",
            ):
                self.assertNotIn(forbidden, ents_alice)
                self.assertNotIn(forbidden, aliases_alice)
                self.assertNotIn(forbidden, aliases_alice.get("atlas", set()))

            # Authorized alias STILL resolves in provider recall/prefetch, while inherited alias survives content-only update
            r_inh = store.update_fact(
                "Atlas production build uses Python 3.13.",
                ctx=ctx_alice,
                replaces_id=r_alice["id"],
                entity="Atlas",
                # Omit aliases=() to confirm active source alias carries over cleanly
                now=now_dt + timedelta(seconds=3),
            )
            self.assertEqual(r_inh["status"], "updated")
            ents_after_upd, _ = store.active_entities_and_aliases(ctx=ctx_alice, now=now_dt + timedelta(seconds=4))
            self.assertIn("alice-codename", ents_after_upd)

            # Time-based expiry invalidation: expire fact later without new mutation -> cache updates cleanly
            r_ttl = store.add_fact(
                "Atlas short window flag is on.",
                ctx=ctx_alice,
                slot_key="atlas.ttl",
                entity="Atlas",
                aliases=("ttl-window-alias",),
                visibility="global",
                valid_until=(now_dt + timedelta(minutes=10)).isoformat(),
                now=now_dt + timedelta(seconds=5),
            )
            self.assertEqual(r_ttl["status"], "added")
            ents_before_exp, _ = store.active_entities_and_aliases(ctx=ctx_alice, now=now_dt + timedelta(minutes=2))
            self.assertIn("ttl-window-alias", ents_before_exp)
            ents_after_exp, _ = store.active_entities_and_aliases(ctx=ctx_alice, now=now_dt + timedelta(minutes=20))
            self.assertNotIn("ttl-window-alias", ents_after_exp)

            # Bob DOES see his own private alias in his own scope
            ents_bob, aliases_bob = store.active_entities_and_aliases(ctx=ctx_bob, now=now_dt + timedelta(seconds=4))
            self.assertIn("bob-secret-alias", ents_bob)
            self.assertIn("bob-secret-alias", aliases_bob.get("atlas", set()))

            # Authorized alias resolves in provider prefetch, while Bob's secret alias never leaks to Alice
            pv_alice = AstakosMemoryProvider()
            try:
                pv_alice.initialize(
                    "s-alice",
                    hermes_home=str(self.hermes_home),
                    db_path=str(self.db_path),
                    user_id="alice",
                    is_multiplexed=False,
                    embedder=self.embedder,
                    llm_fn=lambda _s, _u: '{"ops": []}',
                )
                # Supply a relevant candidate independently of retrieval scores. The live
                # precision gate must use the authorized alias to identify its entity.
                candidate = next(f for f in store.list_active(ctx=ctx_alice) if "Python 3.13" in f["content"])
                candidate["dense_score"] = 0.9
                query = "alice-codename?"
                provider_store = pv_alice._store
                with patch.object(provider_store, "search_active", return_value=([candidate], query)):
                    self.assertIn("Python 3.13", pv_alice.prefetch(query, session_id="s-alice"))
                    entities, _ = provider_store.active_entities_and_aliases(ctx=ctx_alice)
                    with patch.object(provider_store, "active_entities_and_aliases", return_value=(entities, {})):
                        self.assertEqual(pv_alice.prefetch(query, session_id="s-alice"), "")
                miss_bob_alias = pv_alice.prefetch(
                    "Which staging port is bob-secret-alias running?",
                    session_id="s-alice",
                )
                self.assertNotIn("7777", miss_bob_alias)
            finally:
                pv_alice.shutdown()
        finally:
            store.close()

    # ------------------------------------------------------------------
    # PR #2 Review Finding 1: Restore register(ctx) plugin registration hook
    # ------------------------------------------------------------------

    def test_pr2_1_register_hook_registers_single_provider_without_hermes_workspace(self) -> None:
        registered: list[object] = []

        class _FakeRegisterCtx:
            def register_memory_provider(self, provider: object) -> None:
                registered.append(provider)

        self.assertTrue(callable(getattr(astakos_memory, "register", None)))
        astakos_memory.register(_FakeRegisterCtx())
        self.assertEqual(len(registered), 1)
        self.assertIsInstance(registered[0], AstakosMemoryProvider)

        # Repeated registration calls produce fresh isolated instances (one per call)
        astakos_memory.register(_FakeRegisterCtx())
        self.assertEqual(len(registered), 2)
        self.assertIsInstance(registered[1], AstakosMemoryProvider)
        self.assertIsNot(registered[0], registered[1])

    # ------------------------------------------------------------------
    # PR #2 Review Finding 2: Resolve implicit slot corrections in the store
    # ------------------------------------------------------------------

    def test_pr2_2_implicit_slot_correction_resolves_in_store_beyond_shortlist(self) -> None:
        store = AstakosStore(self.db_path, self.embedder, profile_id=self.prof_id)
        try:
            ctx_alice = AccessContext(profile_id=self.prof_id, session_id="s-slot-store", user_id="alice",
                                      verified_channel="telegram")
            ctx_bob = AccessContext(profile_id=self.prof_id, session_id="s-slot-store", user_id="bob")

            # Seed two compatible active canonical facts sharing the same slot_key (telegram + whatsapp)
            r_ep_tg = store.add_fact(
                "Gateway switched to port 8999 on zeta for telegram.",
                ctx=ctx_alice,
                slot_key="gateway.endpoint",
                entity="Gateway",
                visibility="global",
                applicable_channel="telegram",
                importance=0.98,
            )
            r_ep_wa = store.add_fact(
                "Unrelated channel note for archival reference gamma.",
                ctx=ctx_alice,
                slot_key="gateway.endpoint",
                entity="Gateway",
                visibility="global",
                applicable_channel="whatsapp",
                importance=0.20,
            )
            self.assertEqual(r_ep_tg["status"], "added")
            self.assertEqual(r_ep_wa["status"], "added")

            # Keep r_ep_tg in the top-10; r_ep_wa remains scoped to WhatsApp.
            query_text = "Actually Gateway switched to port 8999 on zeta."
            for idx in range(10):
                fill_res = store.add_fact(
                    f"Gateway switched to zeta shard note {idx} backup.",
                    ctx=ctx_alice,
                    slot_key=f"gateway.filler.{idx}",
                    entity="Filler",
                    visibility="global",
                    importance=0.85,
                )
                self.assertEqual(fill_res["status"], "added")

            shortlist, _ = store.search_active(query_text, ctx=ctx_alice, top_k=10)
            shortlist_slot_hits = [f["id"] for f in shortlist if f.get("slot_key") == "gateway.endpoint"]
            self.assertEqual(len(shortlist_slot_hits), 1)
            self.assertIn(r_ep_tg["id"], shortlist_slot_hits)
            self.assertNotIn(r_ep_wa["id"], shortlist_slot_hits)

            count_before = len(store.list_active(ctx=ctx_alice))

            # Implicit ADD correction omitting replaces_id MUST still be rejected in store (not tricked by top-10 shortlist)
            cur_amb = AstakosCurator(
                store,
                llm_fn=lambda _s, _u: json.dumps({
                    "ops": [{
                        "action": "ADD",
                        "content": "Actually Gateway switched to port 8999 on zeta.",
                        "slot_key": "gateway.endpoint",
                        "entity": "Gateway",
                    }]
                }),
                config=CuratorConfig(provider="mock", model="mock"),
            )
            res_amb = cur_amb.curate_turn(query_text, "Noted.", ctx=ctx_alice)
            self.assertEqual(res_amb["status"], "rejected")
            self.assertEqual(res_amb["ops_applied"], 0)
            self.assertEqual(res_amb["results"][0]["action"], "UPDATE")
            self.assertEqual(res_amb["results"][0]["reason"], "ambiguous_slot_target")

            active_after_amb = {f["id"]: f for f in store.list_active(ctx=ctx_alice)}
            self.assertEqual(len(active_after_amb), count_before)
            self.assertIn(r_ep_tg["id"], active_after_amb)
            ctx_wa = ctx_alice.with_turn(origin_channel="whatsapp", caller_gsk="agent:main:whatsapp:dm:fixture")
            self.assertIn(r_ep_wa["id"], {r["id"] for r in store.list_active(ctx=ctx_wa)})

            # Zero compatible targets -> implicit correction rejects without silently adding a new fact
            cur_zero = AstakosCurator(
                store,
                llm_fn=lambda _s, _u: json.dumps({
                    "ops": [{
                        "action": "ADD",
                        "content": "Actually MissingService switched to port 7000.",
                        "slot_key": "missing.service.port",
                        "entity": "MissingService",
                    }]
                }),
                config=CuratorConfig(provider="mock", model="mock"),
            )
            res_zero = cur_zero.curate_turn("Actually MissingService switched to port 7000.", "Noted.", ctx=ctx_alice)
            self.assertEqual(res_zero["status"], "rejected")
            self.assertEqual(res_zero["ops_applied"], 0)
            self.assertEqual(res_zero["results"][0]["action"], "UPDATE")
            self.assertEqual(res_zero["results"][0]["reason"], "target_not_found_or_unauthorized")
            self.assertEqual(len(store.list_active(ctx=ctx_alice)), count_before)

            # Exactly one compatible active canonical fact for Alice (even with Bob owning same slot_key) succeeds
            r_alice_single = store.add_fact(
                "Service port is 9444.",
                ctx=ctx_alice,
                slot_key="service.port",
                entity="Service",
                visibility="global",
            )
            r_bob_same_slot = store.add_fact(
                "Bob service port is 9111.",
                ctx=ctx_bob,
                slot_key="service.port",
                entity="Service",
                visibility="global",
            )
            self.assertEqual(r_alice_single["status"], "added")
            self.assertEqual(r_bob_same_slot["status"], "added")

            cur_single = AstakosCurator(
                store,
                llm_fn=lambda _s, _u: json.dumps({
                    "ops": [{
                        "action": "ADD",
                        "content": "Actually Service port changed to 9555.",
                        "slot_key": "service.port",
                        "entity": "Service",
                    }]
                }),
                config=CuratorConfig(provider="mock", model="mock"),
            )
            res_single = cur_single.curate_turn("Actually Service port changed to 9555.", "Updated.", ctx=ctx_alice)
            self.assertEqual(res_single["status"], "curated")
            self.assertEqual(res_single["ops_applied"], 1)
            self.assertEqual(res_single["results"][0]["action"], "UPDATE")
            self.assertEqual(res_single["results"][0]["status"], "updated")
            new_single_id = res_single["results"][0]["id"]

            alice_hist = store.history(ctx=ctx_alice, slot_key="service.port")
            by_id = {h["id"]: h for h in alice_hist}
            self.assertEqual(by_id[new_single_id]["status"], "active")
            self.assertIn("9555", by_id[new_single_id]["content"])
            self.assertEqual(by_id[r_alice_single["id"]]["status"], "superseded")
            self.assertEqual(by_id[r_alice_single["id"]]["superseded_by"], new_single_id)

            # Bob's distinct-owner slot remains untouched and active
            bob_active = {f["id"]: f for f in store.list_active(ctx=ctx_bob)}
            self.assertIn(r_bob_same_slot["id"], bob_active)

            # Explicit-ID update on r_ep_tg still succeeds cleanly without disturbing r_ep_wa
            exp_tg = store.update_fact(
                "Gateway endpoint on telegram now uses port 8200.",
                ctx=ctx_alice,
                replaces_id=r_ep_tg["id"],
            )
            self.assertEqual(exp_tg["status"], "updated")
            active_final = {f["id"] for f in store.list_active(ctx=ctx_alice)}
            self.assertIn(exp_tg["id"], active_final)
            self.assertIn(r_ep_wa["id"], {r["id"] for r in store.list_active(ctx=ctx_wa)})
            self.assertNotIn(r_ep_tg["id"], active_final)
        finally:
            store.close()

    def test_pr2_3_overlapping_turns_isolate_caller_identity_and_fail_closed(self) -> None:
        # Seed isolated store with Alice-owned, Bob-owned, and unowned shared facts
        store = AstakosStore(self.db_path, self.embedder, profile_id=self.prof_id)
        try:
            alice_ctx = AccessContext(
                profile_id=self.prof_id,
                session_id="shared-room",
                user_id="alice",
                gateway_session_key="agent:main:telegram:group:room1",
                origin_channel="telegram",
                verified_channel="telegram",
            )
            bob_ctx = AccessContext(
                profile_id=self.prof_id,
                session_id="shared-room",
                user_id="bob",
                gateway_session_key="agent:main:telegram:group:room1",
                origin_channel="telegram",
                verified_channel="telegram",
            )
            shared_ctx = AccessContext(
                profile_id=self.prof_id,
                session_id="shared-room",
                user_id="",
                gateway_session_key="agent:main:telegram:group:room1",
                origin_channel="telegram",
                verified_channel="telegram",
            )
            r_alice_priv = store.add_fact(
                "Alice private vault uses yubikey-slot-1.",
                ctx=alice_ctx,
                slot_key="vault.token",
                entity="Vault",
                attribute="device",
                visibility="user_private",
            )
            r_alice_theme = store.add_fact(
                "Alice workspace theme is solarized-light.",
                ctx=alice_ctx,
                slot_key="pref.theme",
                entity="Theme",
                attribute="color",
                visibility="global",
            )
            r_bob_priv = store.add_fact(
                "Bob private vault uses tpm-enclave-9.",
                ctx=bob_ctx,
                slot_key="vault.token",
                entity="Vault",
                attribute="device",
                visibility="user_private",
            )
            r_bob_theme = store.add_fact(
                "Bob workspace theme is nord-dark.",
                ctx=bob_ctx,
                slot_key="pref.theme",
                entity="Theme",
                attribute="color",
                visibility="global",
            )
            store.add_fact(
                "Shared workspace team cadence is weekly-standup.",
                ctx=shared_ctx,
                slot_key="team.cadence",
                entity="Team",
                attribute="cadence",
                visibility="global",
            )
        finally:
            store.close()

        pv_mux = AstakosMemoryProvider()
        sync_executor = ThreadPoolExecutor(max_workers=1)
        try:
            pv_mux.initialize(
                "shared-room",
                show_recall_notification=True,
                hermes_home=str(self.hermes_home),
                db_path=str(self.db_path),
                platform="telegram",
                gateway_session_key="agent:main:telegram:group:room1",
                is_multiplexed=True,
                embedder=self.embedder,
                llm_fn=lambda _s, _u: '{"ops": []}',
            )

            queued_writes: list[tuple[str, str, str]] = []
            writes_lock = threading.Lock()

            def _capturing_curate(u_msg, _a_msg, **kw):
                with writes_lock:
                    queued_writes.append((u_msg, kw["ctx"].user_id, kw["ctx"].session_id))
                return {"status": "curated", "ops_applied": 0}

            pv_mux._curator.curate_turn = _capturing_curate  # type: ignore[method-assign]

            alice_started = threading.Event()
            bob_started = threading.Event()
            alice_queued = threading.Event()
            alice_out: dict[str, Any] = {}
            bob_out: dict[str, Any] = {}
            sync_futures: list[Any] = []

            def _run_in_copied_ctx(fn):
                ctx = contextvars.copy_context()
                box: dict[str, Any] = {}

                def _target():
                    try:
                        box["res"] = ctx.run(fn)
                    except BaseException as exc:  # pragma: no cover
                        box["err"] = exc

                t = threading.Thread(target=_target)
                t.start()
                t.join(timeout=5)
                if "err" in box:
                    raise box["err"]
                return box["res"]

            def _submit_sync(user_msg: str, asst_msg: str, *, turn_author: Any):
                ctx = contextvars.copy_context()
                return sync_executor.submit(
                    ctx.run,
                    pv_mux.sync_turn,
                    user_msg,
                    asst_msg,
                    session_id="shared-room",
                    turn_author=turn_author,
                )

            def _alice_turn() -> None:
                pv_mux.on_turn_start(1, "alice vault and theme", author_id="alice", platform="telegram")
                alice_started.set()
                # Hold until Bob has run on_turn_start on the SAME multiplexed provider
                self.assertTrue(bob_started.wait(timeout=5))

                # Delayed prefetch via copy_context() worker thread (like spawn_context_thread)
                alice_out["prefetch"] = _run_in_copied_ctx(
                    lambda: (pv_mux.prefetch("Vault yubikey enclave solarized nord", session_id="shared-room"), pv_mux.recall_status())
                )
                # Delayed recall, history & mutation tools via copy_context() worker thread
                alice_out["recall"] = _run_in_copied_ctx(
                    lambda: json.loads(
                        pv_mux.handle_tool_call(
                            "astakos_recall",
                            {"query": "Vault yubikey enclave", "limit": 10},
                            caller_gsk="agent:main:telegram:group:room1",
                        )
                    )
                )
                alice_out["history"] = _run_in_copied_ctx(
                    lambda: json.loads(
                        pv_mux.handle_tool_call(
                            "astakos_history",
                            {"slot_key": "pref.theme", "limit": 10},
                            caller_gsk="agent:main:telegram:group:room1",
                        )
                    )
                )
                alice_out["forget_bob"] = _run_in_copied_ctx(
                    lambda: json.loads(
                        pv_mux.handle_tool_call(
                            "astakos_forget",
                            {"fact_id": r_bob_priv["id"], "reason": "cross_user_attempt"},
                            caller_gsk="agent:main:telegram:group:room1",
                        )
                    )
                )
                alice_out["remember_alice"] = _run_in_copied_ctx(
                    lambda: json.loads(
                        pv_mux.handle_tool_call(
                            "astakos_remember",
                            {
                                "content": "Alice workspace theme is gruvbox-light.",
                                "slot_key": "pref.theme",
                                "entity": "Theme",
                                "attribute": "color",
                                "visibility": "global",
                            },
                            caller_gsk="agent:main:telegram:group:room1",
                        )
                    )
                )
                # Queue Alice's turn sync and an explicit missing-author sync onto the single worker
                sync_futures.append(_submit_sync("alice turn msg", "alice reply", turn_author={"id": "alice"}))
                sync_futures.append(_submit_sync("anon turn msg", "anon reply", turn_author=None))
                alice_queued.set()

            def _bob_turn() -> None:
                self.assertTrue(alice_started.wait(timeout=5))
                pv_mux.on_turn_start(2, "bob vault and theme", author_id="bob", platform="telegram")
                bob_started.set()
                self.assertTrue(alice_queued.wait(timeout=5))

                bob_out["prefetch"] = _run_in_copied_ctx(
                    lambda: (pv_mux.prefetch("Vault yubikey enclave solarized nord", session_id="shared-room"), pv_mux.recall_status())
                )
                bob_out["prefetch_theme"] = _run_in_copied_ctx(
                    lambda: pv_mux.prefetch("Theme workspace color nord-dark gruvbox-light", session_id="shared-room")
                )
                bob_out["recall"] = _run_in_copied_ctx(
                    lambda: json.loads(
                        pv_mux.handle_tool_call(
                            "astakos_recall",
                            {"query": "Vault yubikey enclave", "limit": 10},
                            caller_gsk="agent:main:telegram:group:room1",
                        )
                    )
                )
                sync_futures.append(_submit_sync("bob turn msg", "bob reply", turn_author={"id": "bob"}))

            t_alice = threading.Thread(target=contextvars.copy_context().run, args=(_alice_turn,))
            t_bob = threading.Thread(target=contextvars.copy_context().run, args=(_bob_turn,))
            t_alice.start()
            t_bob.start()
            t_alice.join(timeout=10)
            t_bob.join(timeout=10)
            for fut in sync_futures:
                fut.result(timeout=5)

            # Verify Alice's delayed prefetch/recall/history stayed bound to Alice (never Bob)
            alice_pf_text, alice_pf_status = alice_out["prefetch"]
            self.assertIn("yubikey-slot-1", alice_pf_text)
            self.assertNotIn("tpm-enclave-9", alice_pf_text)
            self.assertNotIn("nord-dark", alice_pf_text)
            self.assertIsNotNone(alice_pf_status)

            alice_recall_txt = " ".join(r["content"] for r in alice_out["recall"]["results"])
            self.assertIn("yubikey-slot-1", alice_recall_txt)
            self.assertNotIn("tpm-enclave-9", alice_recall_txt)

            alice_hist_txt = " ".join(r["content"] for r in alice_out["history"]["history"])
            self.assertIn("solarized-light", alice_hist_txt)
            self.assertNotIn("nord-dark", alice_hist_txt)

            # Alice could NOT forget Bob's private fact, and her slot write updated ONLY Alice's theme
            self.assertFalse(alice_out["forget_bob"]["forgotten"])
            self.assertEqual(alice_out["remember_alice"]["status"], "updated")

            # Verify Bob's turn saw Bob's facts only (including unchanged nord-dark), never Alice's
            bob_pf_text, _ = bob_out["prefetch"]
            self.assertIn("tpm-enclave-9", bob_pf_text)
            self.assertNotIn("yubikey-slot-1", bob_pf_text)
            self.assertNotIn("gruvbox-light", bob_pf_text)
            self.assertIn("nord-dark", bob_out["prefetch_theme"])
            self.assertNotIn("gruvbox-light", bob_out["prefetch_theme"])

            bob_recall_txt = " ".join(r["content"] for r in bob_out["recall"]["results"])
            self.assertIn("tpm-enclave-9", bob_recall_txt)
            self.assertNotIn("yubikey-slot-1", bob_recall_txt)

            # Queued sync_turn attribution preserved Alice, failed closed for turn_author=None, preserved Bob
            by_msg = {m: uid for m, uid, _sid in queued_writes}
            self.assertEqual(by_msg["alice turn msg"], "alice")
            self.assertEqual(by_msg["anon turn msg"], "")
            self.assertEqual(by_msg["bob turn msg"], "bob")

            # Verify directly in store that Bob's private + theme facts remained active and intact
            verify_store = AstakosStore(self.db_path, self.embedder, profile_id=self.prof_id)
            try:
                bob_active_ids = {f["id"]: f for f in verify_store.list_active(ctx=bob_ctx)}
                self.assertIn(r_bob_priv["id"], bob_active_ids)
                self.assertEqual(bob_active_ids[r_bob_theme["id"]]["content"], "Bob workspace theme is nord-dark.")
                alice_active_by_slot = {
                    f["slot_key"]: f["content"] for f in verify_store.list_active(ctx=alice_ctx)
                }
                self.assertEqual(alice_active_by_slot["pref.theme"], "Alice workspace theme is gruvbox-light.")
                self.assertNotIn(r_alice_theme["id"], {f["id"] for f in verify_store.list_active(ctx=alice_ctx)})
                self.assertIn(r_alice_priv["id"], {f["id"] for f in verify_store.list_active(ctx=alice_ctx)})
            finally:
                verify_store.close()

            # Bare thread without propagated turn ContextVar MUST fail closed for owner-restricted records
            bare_res: dict[str, Any] = {}

            def _bare_worker() -> None:
                bare_res["prefetch"] = pv_mux.prefetch("Vault yubikey enclave Team weekly-standup", session_id="shared-room")
                bare_res["recall"] = json.loads(
                    pv_mux.handle_tool_call("astakos_recall", {"query": "Vault yubikey enclave Team weekly-standup", "limit": 10})
                )
                bare_res["history"] = json.loads(
                    pv_mux.handle_tool_call("astakos_history", {"slot_key": "pref.theme", "limit": 10})
                )
                bare_res["forget"] = json.loads(
                    pv_mux.handle_tool_call("astakos_forget", {"fact_id": r_alice_priv["id"], "reason": "no_ctx"})
                )

            t_bare = threading.Thread(target=_bare_worker)
            t_bare.start()
            t_bare.join(timeout=5)
            self.assertNotIn("yubikey-slot-1", bare_res["prefetch"])
            self.assertNotIn("tpm-enclave-9", bare_res["prefetch"])
            self.assertIn("weekly-standup", bare_res["prefetch"])
            bare_recall_txt = " ".join(r["content"] for r in bare_res["recall"]["results"])
            self.assertNotIn("yubikey-slot-1", bare_recall_txt)
            self.assertNotIn("tpm-enclave-9", bare_recall_txt)
            self.assertIn("weekly-standup", bare_recall_txt)
            bare_hist_txt = " ".join(r["content"] for r in bare_res["history"]["history"])
            self.assertNotIn("solarized-light", bare_hist_txt)
            self.assertNotIn("gruvbox-light", bare_hist_txt)
            self.assertNotIn("nord-dark", bare_hist_txt)
            self.assertFalse(bare_res["forget"]["forgotten"])

            # Ambiguous session_id / caller_gsk on a bound turn context in multiplexed mode ALSO fails closed
            ambig_box: dict[str, Any] = {}

            def _ambig_turn() -> None:
                pv_mux.on_turn_start(9, "alice turn", author_id="alice", platform="telegram")
                ambig_box["pf_mismatch"] = pv_mux.prefetch("Vault yubikey enclave Team weekly-standup", session_id="other-room")
                ambig_box["tool_mismatch"] = json.loads(
                    pv_mux.handle_tool_call(
                        "astakos_recall",
                        {"query": "Vault yubikey enclave Team weekly-standup", "limit": 10},
                        caller_gsk="agent:main:telegram:group:other-room",
                    )
                )

            t_ambig = threading.Thread(target=contextvars.copy_context().run, args=(_ambig_turn,))
            t_ambig.start()
            t_ambig.join(timeout=5)
            self.assertNotIn("yubikey-slot-1", ambig_box["pf_mismatch"])
            self.assertIn("weekly-standup", ambig_box["pf_mismatch"])
            ambig_tool_txt = " ".join(r["content"] for r in ambig_box["tool_mismatch"]["results"])
            self.assertNotIn("yubikey-slot-1", ambig_tool_txt)
            self.assertIn("weekly-standup", ambig_tool_txt)

            # Single-user mode preserves initialization-bound identity even across bare threads
            pv_single = AstakosMemoryProvider()
            try:
                pv_single.initialize(
                    "shared-room",
                    hermes_home=str(self.hermes_home),
                    db_path=str(self.db_path),
                    platform="telegram",
                    user_id="alice",
                    is_multiplexed=False,
                    embedder=self.embedder,
                    llm_fn=lambda _s, _u: '{"ops": []}',
                )
                single_writes: list[str] = []
                pv_single._curator.curate_turn = lambda _u, _a, **kw: single_writes.append(kw["ctx"].user_id) or {"status": "curated"}  # type: ignore[method-assign]
                single_box: dict[str, Any] = {}

                def _single_worker() -> None:
                    single_box["prefetch"] = pv_single.prefetch("Vault yubikey-slot-1", session_id="shared-room")
                    single_box["recall"] = json.loads(pv_single.handle_tool_call("astakos_recall", {"query": "yubikey-slot-1"}))
                    pv_single.sync_turn("single confirm", "ok", session_id="shared-room", turn_author=None)

                t_single = threading.Thread(target=_single_worker)
                t_single.start()
                t_single.join(timeout=5)
                self.assertIn("yubikey-slot-1", single_box["prefetch"])
                self.assertIn("yubikey-slot-1", " ".join(r["content"] for r in single_box["recall"]["results"]))
                self.assertEqual(single_writes, ["alice"])
            finally:
                pv_single.shutdown()
        finally:
            sync_executor.shutdown(wait=True)
            pv_mux.shutdown()

    def test_pr2_4_v2_to_v3_migration_preserves_observed_at_and_keeps_v1_backfill(self) -> None:
        v2_db = self.tmp / "preserve_obs_v2.db"
        conn = sqlite3.connect(v2_db)
        conn.executescript(
            """
            CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO schema_meta(key, value) VALUES ('schema_version', '2');
            INSERT INTO schema_meta(key, value) VALUES ('mutation_seq', '1');
            CREATE TABLE facts (
                id TEXT PRIMARY KEY, profile_id TEXT NOT NULL DEFAULT '', owner_user_id TEXT NOT NULL DEFAULT '',
                visibility TEXT NOT NULL DEFAULT 'global', scope TEXT NOT NULL DEFAULT 'global',
                session_id TEXT NOT NULL DEFAULT '', applicable_channel TEXT, origin_channel TEXT NOT NULL DEFAULT '',
                memory_type TEXT NOT NULL DEFAULT 'fact', slot_key TEXT NOT NULL DEFAULT '',
                entity TEXT NOT NULL DEFAULT '', entity_id TEXT NOT NULL DEFAULT '', attribute TEXT NOT NULL DEFAULT '',
                domain TEXT NOT NULL DEFAULT '', structured_value_json TEXT NOT NULL DEFAULT '{}',
                content TEXT NOT NULL, content_folded TEXT NOT NULL,
                provenance_source TEXT NOT NULL DEFAULT 'curator', provenance_ref TEXT NOT NULL DEFAULT '',
                verification_state TEXT NOT NULL DEFAULT 'user_confirmed',
                confidence REAL NOT NULL DEFAULT 0.9, importance REAL NOT NULL DEFAULT 0.7,
                status TEXT NOT NULL DEFAULT 'active', superseded_by TEXT,
                superseded_by_ids_json TEXT NOT NULL DEFAULT '[]', merged_from_json TEXT NOT NULL DEFAULT '[]',
                revision INTEGER NOT NULL DEFAULT 1, observed_at TEXT NOT NULL DEFAULT '',
                valid_from TEXT NOT NULL, valid_until TEXT, relation_type TEXT NOT NULL DEFAULT '',
                state_markers_json TEXT NOT NULL DEFAULT '[]', embedding BLOB, embed_model TEXT NOT NULL DEFAULT '',
                recall_count INTEGER NOT NULL DEFAULT 0, last_recalled_at TEXT,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE UNIQUE INDEX idx_facts_canonical_single_slot ON facts(
                profile_id, visibility,
                CASE WHEN visibility = 'session' THEN session_id ELSE '' END,
                CASE WHEN visibility = 'user_private' THEN owner_user_id ELSE '' END,
                COALESCE(applicable_channel, ''), slot_key
            ) WHERE status = 'active' AND slot_key != ''
                AND memory_type NOT IN ('event', 'preference', 'temporary_state')
                AND relation_type NOT IN ('follow_up', 'state_update', 'temporary_state');
            """
        )
        blank_created = "2026-01-10T09:00:00Z"
        custom_obs = "2025-11-05T14:30:00Z"
        custom_created = "2026-01-12T10:00:00Z"
        rows = [
            ("v2_blank_obs", "prof_obs", "alice", "global", "global", "s1", "obs.blank", "BlankObs", "blankobs", "Fact with intentionally blank observed_at.", "fact with intentionally blank observed_at.", "", blank_created),
            ("v2_custom_obs", "prof_obs", "alice", "global", "global", "s1", "obs.custom", "CustomObs", "customobs", "Fact with distinct historical observed_at.", "fact with distinct historical observed_at.", custom_obs, custom_created),
        ]
        for fid, pid, oid, vis, scp, sid, sk, ent, eid, c, cf, obs_at, cr_at in rows:
            vec = self.embedder.embed_documents([c])[0].tobytes()
            conn.execute(
                """
                INSERT INTO facts (
                    id, profile_id, owner_user_id, visibility, scope, session_id,
                    slot_key, entity, entity_id, content, content_folded, status,
                    valid_from, observed_at, embedding, embed_model, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?)
                """,
                (fid, pid, oid, vis, scp, sid, sk, ent, eid, c, cf, cr_at, obs_at, vec, self.embedder.model_name, cr_at, cr_at),
            )
        conn.commit()
        conn.close()

        # First open: v2 -> v3 upgrade
        st1 = AstakosStore(v2_db, self.embedder, profile_id="prof_obs")
        try:
            ver1 = st1._conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()[0]
            self.assertEqual(int(ver1), SCHEMA_VERSION)
            obs1 = {
                r["id"]: (r["observed_at"], r["created_at"])
                for r in st1._conn.execute("SELECT id, observed_at, created_at FROM facts").fetchall()
            }
            self.assertEqual(obs1["v2_blank_obs"], ("", blank_created))
            self.assertEqual(obs1["v2_custom_obs"], (custom_obs, custom_created))
        finally:
            st1.close()

        # Second open: reopen v3 DB and verify observed_at remains untouched
        st2 = AstakosStore(v2_db, self.embedder, profile_id="prof_obs")
        try:
            ver2 = st2._conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()[0]
            self.assertEqual(int(ver2), SCHEMA_VERSION)
            obs2 = {
                r["id"]: (r["observed_at"], r["created_at"])
                for r in st2._conn.execute("SELECT id, observed_at, created_at FROM facts").fetchall()
            }
            self.assertEqual(obs2["v2_blank_obs"], ("", blank_created))
            self.assertEqual(obs2["v2_custom_obs"], (custom_obs, custom_created))
        finally:
            st2.close()

        # Genuine v1 DB without observed_at column still receives legacy observed_at backfill
        v1_db = self.tmp / "legacy_v1_obs.db"
        v1_conn = sqlite3.connect(v1_db)
        v1_conn.execute(
            """
            CREATE TABLE facts (
                id TEXT PRIMARY KEY, slot_key TEXT NOT NULL DEFAULT '', entity TEXT NOT NULL DEFAULT '',
                attribute TEXT NOT NULL DEFAULT '', domain TEXT NOT NULL DEFAULT '', content TEXT NOT NULL,
                content_folded TEXT NOT NULL, scope TEXT NOT NULL DEFAULT 'global', session_id TEXT NOT NULL DEFAULT '',
                applicable_channel TEXT, origin_channel TEXT NOT NULL DEFAULT '', importance REAL NOT NULL DEFAULT 0.7,
                status TEXT NOT NULL DEFAULT 'active', superseded_by TEXT, valid_from TEXT NOT NULL,
                valid_until TEXT, relation_type TEXT NOT NULL DEFAULT '', state_markers_json TEXT NOT NULL DEFAULT '[]',
                embedding BLOB, embed_model TEXT NOT NULL DEFAULT '', recall_count INTEGER NOT NULL DEFAULT 0,
                last_recalled_at TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            )
            """
        )
        v1_created = "2026-01-01T08:00:00Z"
        v1_conn.execute(
            "INSERT INTO facts VALUES ('v1-obs', 'v1.slot', 'LegacyEnt', 'prop', '', 'Legacy v1 record.', 'legacy v1 record.', "
            "'global', '', NULL, '', 0.8, 'active', NULL, ?, NULL, '', '[]', NULL, '', 0, NULL, ?, ?)",
            (v1_created, v1_created, v1_created),
        )
        v1_conn.commit()
        v1_conn.close()

        st_v1 = AstakosStore(v1_db, self.embedder, profile_id="prof_obs")
        try:
            row_v1 = st_v1._conn.execute(
                "SELECT observed_at, created_at FROM facts WHERE id = 'v1-obs'"
            ).fetchone()
            self.assertEqual(row_v1["observed_at"], v1_created)
            self.assertEqual(row_v1["created_at"], v1_created)
        finally:
            st_v1.close()


    def test_v2_upgrade_replaces_legacy_index_that_is_still_installed(self) -> None:
        db = self.tmp / "indexed_v2.db"
        self._build_v2_database(db, keep_legacy_index=True)
        with sqlite3.connect(db) as raw:
            sql = raw.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'idx_facts_canonical_single_slot'"
            ).fetchone()[0]
            self.assertIn("THEN owner_user_id", sql)
        raw.close()
        store = AstakosStore(db, self.embedder, profile_id="prof_mig")
        self.addCleanup(store.close)
        bob = AccessContext(profile_id="prof_mig", user_id="bob", session_id="s1")
        result = store.add_fact("Bob's editor is Helix.", slot_key="pref.editor", entity="Editor", ctx=bob)
        self.assertEqual(result["status"], "added")

    def test_expired_canonical_slot_can_be_reused_without_changing_history(self) -> None:
        store = AstakosStore(self.db_path, embedder=self.embedder, profile_id=self.prof_id)
        self.addCleanup(store.close)
        ctx = AccessContext(profile_id=self.prof_id, user_id="alice")
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        expires = start + timedelta(days=1)
        slot = "widget.endpoint"
        old = store.add_fact("Widget port is 7001", slot_key=slot, ctx=ctx, now=start,
                             valid_until=expires.isoformat())
        self.assertEqual(old["status"], "added")
        self.assertEqual(store.add_fact("Widget port is 7002", slot_key=slot, ctx=ctx, now=start)["status"],
                         "conflict_active_slot")
        new = store.add_fact("Widget port is 7002", slot_key=slot, ctx=ctx, now=expires)
        self.assertEqual(new["status"], "added")
        self.assertEqual([row["id"] for row in store.list_active(ctx=ctx, now=expires)], [new["id"]])
        prior = next(row for row in store.history(ctx=ctx, slot_key=slot) if row["id"] == old["id"])
        self.assertEqual((prior["status"], prior["valid_until"]), ("archived", expires.isoformat()))

    def test_curator_slot_update_rejects_replacement_committed_during_inference(self) -> None:
        store = AstakosStore(self.db_path, embedder=self.embedder, profile_id=self.prof_id)
        self.addCleanup(store.close)
        ctx = AccessContext(profile_id=self.prof_id, user_id="alice")
        slot = "widget.port"
        first = store.add_fact("Widget port is 7001", slot_key=slot, ctx=ctx)

        def decide(_system, _prompt):
            new = store.update_fact("Widget port is 7002", replaces_id=first["id"], ctx=ctx)
            self.assertEqual(new["status"], "updated")
            return json.dumps({"ops": [{"action": "ADD", "slot_key": slot,
                                        "content": "Actually Widget port changed to 7003."}]})

        res = AstakosCurator(store, llm_fn=decide).curate_turn(
            "Actually Widget port changed to 7003.", "Noted.", ctx=ctx
        )
        self.assertEqual(res["results"][0]["reason"], "stale_slot_target")
        self.assertEqual([row["content"] for row in store.list_active(ctx=ctx)], ["Widget port is 7002"])

    def test_failed_curation_does_not_publish_reply_as_confirmation_context(self) -> None:
        provider = AstakosMemoryProvider()
        self.addCleanup(provider.shutdown)
        provider.initialize("s-alice", hermes_home=str(self.hermes_home), db_path=str(self.db_path),
                            user_id="alice", embedder=self.embedder)
        seen = []

        def curate(_user, assistant, **kw):
            seen.append(kw["previous_assistant_text"])
            if assistant == "reply from failed curation":
                raise RuntimeError("synthetic test failure")
            return {"status": "curated"}

        with patch.object(provider._curator, "curate_turn", side_effect=curate):
            provider.sync_turn("First", "successful reply")
            provider.sync_turn("Second", "reply from failed curation")
            provider.sync_turn("Yes", "confirmation")
        self.assertEqual(seen, ["", "successful reply", ""])


    def test_owner_links_share_private_facts_only_for_attested_direct_accounts(self) -> None:
        config = self.hermes_home / "astakos_memory" / "config.json"
        config.parent.mkdir(parents=True, exist_ok=True)
        links = {"local": {"local-actor": "owner-a"}, "telegram": {"tg-actor": "owner-a"},
                 "whatsapp": {"wa-actor": "owner-a"}}
        links_file = config.with_name("owner-links.json")
        links_file.write_text(json.dumps(links), encoding="utf-8")

        def start(platform, actor, mode="dm", *, bot=False):
            provider = AstakosMemoryProvider()
            self.addCleanup(provider.shutdown)
            key = f"agent:main:{platform}:{mode}:example"
            provider.initialize(f"{platform}-{mode}", hermes_home=str(self.hermes_home),
                                platform=platform, gateway_session_key=key, embedder=self.embedder,
                                is_multiplexed=True)
            provider.on_turn_start(1, "synthetic test", author_id=actor, author_is_bot=bot)
            return provider

        fact = "Ο συνθετικός server Orion ακούει στη θύρα 7443."
        desktop = start("local", "local-actor")
        self.assertEqual(desktop._turn_ctx().user_id, "owner-a")
        self.assertEqual(desktop._turn_ctx().verified_channel, "desktop")
        self.assertEqual(start("local", "other-local")._turn_ctx().verified_channel, None)
        bound = json.loads(desktop.handle_tool_call("astakos_remember", {
            "content": "Στο Desktop ο server Polaris ακούει στη θύρα 9321.",
            "visibility": "user_private", "entity": "Polaris", "applicable_channel": "desktop",
        }))
        self.assertEqual(bound["status"], "added")
        self.assertIn("9321", desktop.prefetch("Ποια θύρα χρησιμοποιεί εδώ ο server Polaris;"))
        bound_query = "Ποια θύρα χρησιμοποιεί ο server Polaris στο Desktop;"
        telegram = start("telegram", "tg-actor")
        self.assertEqual(telegram._turn_ctx().user_id, "owner-a")
        for tool, field, args in (
            ("recall", "results", {"query": bound_query}),
            ("history", "history", {"entity": "Polaris"}),
        ):
            with self.subTest(tool=tool):
                allowed = json.loads(desktop.handle_tool_call(f"astakos_{tool}", args))[field]
                denied = json.loads(telegram.handle_tool_call(f"astakos_{tool}", args))[field]
                self.assertIn(bound["id"], {row["id"] for row in allowed})
                self.assertNotIn(bound["id"], {row["id"] for row in denied})
        with self.subTest(tool="prefetch"):
            self.assertNotIn("9321", telegram.prefetch(bound_query))
        with self.subTest(tool="compression"):
            turns = [{"role": "user", "content": bound_query}]
            self.assertIn("9321", desktop.on_pre_compress(turns))
            self.assertNotIn("9321", telegram.on_pre_compress(turns))
        written = json.loads(desktop.handle_tool_call("astakos_remember", {
            "content": fact, "visibility": "user_private", "entity": "Orion",
        }))
        self.assertEqual(written["status"], "added")
        scoped = json.loads(desktop.handle_tool_call("astakos_remember", {
            "content": "Μόνο στη δοκιμαστική συνεδρία Orion ισχύει η θύρα 8443.",
            "visibility": "session", "entity": "Orion",
        }))
        self.assertEqual(scoped["status"], "added")
        for channel, actor in (("telegram", "tg-actor"), ("whatsapp", "wa-actor")):
            with self.subTest(channel=channel):
                provider = start(channel, actor)
                result = provider.prefetch("Ποια θύρα χρησιμοποιεί ο server Orion;")
                self.assertIn("7443", result)
                self.assertNotIn("8443", result)
                self.assertEqual(provider._turn_ctx(turn_author={"id": actor}).user_id, "owner-a")

        for provider in (start("telegram", "owner-a"), start("telegram", "wrong-actor"),
                         start("telegram", "tg-actor", "group"), start("telegram", None),
                         start("telegram", "tg-actor", bot=True), start("whatsapp", "tg-actor")):
            self.assertNotIn("7443", provider.prefetch("Ποια θύρα χρησιμοποιεί ο server Orion;"))
        self.assertEqual(desktop._turn_ctx(caller_gsk="agent:main:telegram:dm:foreign").user_id, "")
        self.assertEqual(desktop._turn_ctx(turn_author={"id": "local-actor", "is_bot": True}).user_id, "")
        bot = start("telegram", "tg-actor", bot=True)
        self.assertEqual(bot._turn_ctx(author_id="tg-actor").user_id, "")
        self.assertEqual(bot._turn_ctx(turn_author={"id": "tg-actor"}).user_id, "")
        with patch.object(desktop._curator, "curate_turn", return_value={"status": "curated"}) as curate:
            desktop.sync_turn("Trusted turn", "Response")
            self.assertEqual(curate.call_args.kwargs["ctx"].user_id, "owner-a")
            desktop.sync_turn("Explicitly unidentified turn", "Response", turn_author=None)
            self.assertEqual(curate.call_count, 1)
        unidentified = start("telegram", None)
        result = json.loads(unidentified.handle_tool_call("astakos_remember", {"content": "Unidentified write"}))
        self.assertEqual(result["reason"], "missing_trusted_author")
        with patch.object(unidentified._curator, "curate_turn") as curate:
            unidentified.sync_turn("Unidentified message", "Response", turn_author=None)
        curate.assert_not_called()
        revoked = {"local": links["local"], "whatsapp": links["whatsapp"]}
        links_file.write_text(json.dumps(revoked), encoding="utf-8")
        config.write_text("{malformed", encoding="utf-8")
        self.assertNotIn("owner_links", desktop.read_config_fields(str(self.hermes_home))["values"])
        desktop.save_config({"local_files_only": True}, str(self.hermes_home))
        self.assertEqual(json.loads(config.read_text(encoding="utf-8")), {"local_files_only": True})
        self.assertEqual(json.loads(links_file.read_text(encoding="utf-8")), revoked)
        self.assertNotIn("7443", start("telegram", "tg-actor").prefetch("Ποια θύρα χρησιμοποιεί ο server Orion;"))

    def test_desktop_surface_over_local_dm_route_owner_links_and_channel_boundary(self) -> None:
        mem_dir = self.hermes_home / "astakos_memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        links_file = mem_dir / "owner-links.json"
        links_file.write_text(
            json.dumps({
                "desktop": {"desk-actor": "owner-a"},
                "telegram": {"tg-actor": "owner-a"},
            }),
            encoding="utf-8",
        )

        def start(platform: str, gsk: str, actor: str | None) -> AstakosMemoryProvider:
            pv = AstakosMemoryProvider()
            self.addCleanup(pv.shutdown)
            pv.initialize(
                f"{platform}-sess",
                hermes_home=str(self.hermes_home),
                platform=platform,
                gateway_session_key=gsk,
                embedder=self.embedder,
                is_multiplexed=True,
            )
            pv.on_turn_start(1, "synthetic runtime check", author_id=actor)
            return pv

        desktop = start("desktop", "agent:main:local:dm:local-chat-1", "desk-actor")
        self.assertEqual(desktop._turn_ctx().user_id, "owner-a")
        self.assertEqual(desktop._turn_ctx().verified_channel, "desktop")

        bound = json.loads(desktop.handle_tool_call("astakos_remember", {
            "content": "Στο Desktop ο server Rigel ακούει στη θύρα 9411.",
            "visibility": "user_private",
            "entity": "Rigel",
            "applicable_channel": "desktop",
        }))
        neutral = json.loads(desktop.handle_tool_call("astakos_remember", {
            "content": "Ο συνθετικός server Vega ακούει στη θύρα 7411.",
            "visibility": "user_private",
            "entity": "Vega",
        }))
        self.assertEqual(bound["status"], "added")
        self.assertEqual(neutral["status"], "added")

        bound_query = "Ποια θύρα χρησιμοποιεί ο server Rigel στο Desktop;"
        neutral_query = "Ποια θύρα χρησιμοποιεί ο server Vega;"

        # Desktop sees both Desktop-bound and channel-neutral private facts across all retrieval paths
        self.assertIn("9411", desktop.prefetch(bound_query))
        self.assertIn("7411", desktop.prefetch(neutral_query))
        self.assertIn(bound["id"], {r["id"] for r in json.loads(desktop.handle_tool_call("astakos_recall", {"query": bound_query}))["results"]})
        self.assertIn(bound["id"], {r["id"] for r in json.loads(desktop.handle_tool_call("astakos_history", {"entity": "Rigel"}))["history"]})
        self.assertIn("9411", desktop.on_pre_compress([{"role": "user", "content": bound_query}]))

        # Linked Telegram shares channel-neutral fact, but is denied Desktop-bound fact on every path
        telegram = start("telegram", "agent:main:telegram:dm:tg-actor", "tg-actor")
        self.assertEqual(telegram._turn_ctx().user_id, "owner-a")
        self.assertEqual(telegram._turn_ctx().verified_channel, "telegram")
        self.assertIn("7411", telegram.prefetch(neutral_query))
        self.assertNotIn("9411", telegram.prefetch(bound_query))
        self.assertNotIn(bound["id"], {r["id"] for r in json.loads(telegram.handle_tool_call("astakos_recall", {"query": bound_query}))["results"]})
        self.assertNotIn(bound["id"], {r["id"] for r in json.loads(telegram.handle_tool_call("astakos_history", {"entity": "Rigel"}))["history"]})
        self.assertNotIn("9411", telegram.on_pre_compress([{"role": "user", "content": bound_query}]))

        # CLI over a local DM route must NOT inherit Desktop owner-link or desktop verified_channel
        cli_pv = start("cli", "agent:main:local:dm:local-chat-2", "desk-actor")
        self.assertEqual(cli_pv._turn_ctx().user_id, "desk-actor")
        self.assertIsNone(cli_pv._turn_ctx().verified_channel)
        self.assertNotIn("9411", cli_pv.prefetch(bound_query))
        self.assertNotIn("7411", cli_pv.prefetch(neutral_query))
        self.assertEqual(start("cli", "agent:main:local:dm:local-chat-2b", "owner-a")._turn_ctx().user_id, "")

        # Fallback: owner-links stored under "local" also resolves when runtime passes platform="desktop"
        links_file.write_text(
            json.dumps({
                "local": {"desk-actor": "owner-a"},
                "telegram": {"tg-actor": "owner-a"},
            }),
            encoding="utf-8",
        )
        desktop_legacy_key = start("desktop", "agent:main:local:dm:local-chat-3", "desk-actor")
        self.assertEqual(desktop_legacy_key._turn_ctx().user_id, "owner-a")
        self.assertEqual(desktop_legacy_key._turn_ctx().verified_channel, "desktop")
        self.assertIn("9411", desktop_legacy_key.prefetch(bound_query))


if __name__ == "__main__":
    unittest.main()
