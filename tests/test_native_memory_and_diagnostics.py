"""Deterministic regression & performance tests for Phase 1.5 — native memory mirroring & unified diagnostics."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from typing import Any, Dict, List

import numpy as np

from astakos_memory import AstakosMemoryProvider
from astakos_memory.diagnostics import _read_package_manifest_version, collect_unified_diagnostics
from astakos_memory.store import (
    NATIVE_MEMORY_PROVENANCE_SOURCE,
    SCHEMA_VERSION,
    native_memory_provenance_ref,
)
from scripts.install_plugin import PLUGIN_FILES


class _DummyEmbedder:
    model_name = "dummy-p15-embed"
    dim = 64

    def embed_documents(self, texts: List[str]) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for tok in text.lower().split():
                h = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(h[:2], "big") % self.dim
                sign = 1.0 if (h[2] & 1) == 0 else -1.0
                vec[idx] += sign
            norm = float(np.linalg.norm(vec))
            out.append(vec / norm if norm else vec)
        return out

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def cache_stats(self) -> Dict[str, Any]:
        return {"l1_hits": 1, "l2_hits": 2, "misses": 3}

    def close(self) -> None:
        pass


class TestNativeMemoryAndDiagnostics(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        (self.home / "astakos_memory").mkdir(parents=True, exist_ok=True)
        self.embedder = _DummyEmbedder()
        self.llm_calls = 0

    def _make_provider(
        self,
        *,
        user_id: str = "owner-1",
        platform: str = "desktop",
        gsk: str = "agent:main:local:dm:owner-1",
        session_id: str = "sess-1",
        **kwargs: Any,
    ) -> AstakosMemoryProvider:
        def llm(_s: str, _u: str) -> str:
            self.llm_calls += 1
            return '{"ops": []}'

        p = AstakosMemoryProvider()
        p.initialize(
            session_id,
            hermes_home=str(self.home),
            user_id=user_id,
            platform=platform,
            gateway_session_key=gsk,
            embedder=self.embedder,
            llm_fn=llm,
            allow_fallback=False,
            **kwargs,
        )
        self.addCleanup(p.shutdown)
        return p

    @staticmethod
    def _fg_meta(session_id: str = "sess-1", **extra: Any) -> Dict[str, Any]:
        meta: Dict[str, Any] = {
            "write_origin": "assistant_tool",
            "execution_context": "foreground",
            "session_id": session_id,
            "tool_name": "memory",
            "scope_version": "abc123def456",
        }
        meta.update(extra)
        return meta

    def test_installer_includes_diagnostics_module(self) -> None:
        self.assertIn("diagnostics.py", PLUGIN_FILES)

    def test_native_add_replace_remove_and_zero_llm_calls(self) -> None:
        p = self._make_provider()
        p.on_turn_start(1, "Save my preference", session_id="sess-1", author_id="owner-1", platform="desktop")

        # 1. Foreground add (target=user -> preference, user_private, channel-neutral, assistant_inferred)
        p.on_memory_write("add", "user", "Prefers concise Greek answers", metadata=self._fg_meta())
        # Duplicate identical add is idempotent
        p.on_memory_write("add", "user", "Prefers concise Greek answers", metadata=self._fg_meta())
        self.assertEqual(self.llm_calls, 0)

        active = p._store.list_active(ctx=p._ctx)
        self.assertEqual(len(active), 1)
        f1 = active[0]
        self.assertEqual(f1["memory_type"], "preference")
        self.assertEqual(f1["visibility"], "user_private")
        self.assertIsNone(f1["applicable_channel"])
        self.assertEqual(f1["verification_state"], "assistant_inferred")
        self.assertEqual(f1["provenance_source"], NATIVE_MEMORY_PROVENANCE_SOURCE)
        self.assertEqual(f1["provenance_ref"], native_memory_provenance_ref("user", "Prefers concise Greek answers"))

        # 2. Replace without previous_content (old_text only) fails closed
        p.on_memory_write(
            "replace", "user", "Prefers detailed Greek answers",
            metadata=self._fg_meta(old_text="concise"),
        )
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 1)
        self.assertEqual(p._store.list_active(ctx=p._ctx)[0]["content"], "Prefers concise Greek answers")

        # 3. Replace with authoritative previous_content supersedes cleanly
        p.on_memory_write(
            "replace", "user", "Prefers concise Greeklish answers",
            metadata=self._fg_meta(previous_content="Prefers concise Greek answers"),
        )
        active2 = p._store.list_active(ctx=p._ctx)
        self.assertEqual(len(active2), 1)
        self.assertEqual(active2[0]["content"], "Prefers concise Greeklish answers")
        self.assertEqual(active2[0]["revision"], 2)

        # 4. Remove with authoritative previous_content reversibly revokes ONLY the mirrored entry
        p.on_memory_write(
            "remove", "user", "",
            metadata=self._fg_meta(previous_content="Prefers concise Greeklish answers"),
        )
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 0)
        stats = p._store.get_native_mirror_stats()
        self.assertEqual(stats["counters"]["added"], 1)
        self.assertEqual(stats["counters"]["replaced"], 1)
        self.assertEqual(stats["counters"]["removed"], 1)
        self.assertEqual(stats["counters"]["skipped_unmatched"], 1)
        self.assertEqual(stats["scope_versions"]["user"], "abc123def456")
        self.assertEqual(self.llm_calls, 0)

    def test_native_mirror_blocks_circular_sync_turn_add(self) -> None:
        calls = 0

        def llm(_s: str, _u: str) -> str:
            nonlocal calls
            calls += 1
            return json.dumps({"ops": [{
                "action": "ADD",
                "content": "Owner prefers dark mode IDE",
                "memory_type": "preference",
                "verification_state": "assistant_inferred",
                "visibility": "user_private",
            }]})

        p = AstakosMemoryProvider()
        p.initialize(
            "sess-1", hermes_home=str(self.home), user_id="owner-1", platform="desktop",
            gateway_session_key="agent:main:local:dm:owner-1", embedder=self.embedder,
            llm_fn=llm, allow_fallback=False,
        )
        self.addCleanup(p.shutdown)
        p.on_turn_start(1, "Remember I prefer dark mode IDE", session_id="sess-1", author_id="owner-1", platform="desktop")
        p.on_memory_write("add", "user", "Owner prefers dark mode IDE", metadata=self._fg_meta())
        p.sync_turn("Remember I prefer dark mode IDE", "Saved to your profile.", session_id="sess-1", turn_author={"id": "owner-1"})
        self.assertEqual(calls, 1)
        active = p._store.list_active(ctx=p._ctx)
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["provenance_source"], NATIVE_MEMORY_PROVENANCE_SOURCE)

    def test_native_mirror_origin_authz_privacy_and_non_resurrection_gates(self) -> None:
        p = self._make_provider()

        # Non-foreground origins rejected
        for bad_origin, bad_exec in (
            ("background_review", "foreground"),
            ("side_question", "foreground"),
            ("assistant_tool", "background"),
            ("", "foreground"),
        ):
            p.on_memory_write(
                "add", "memory", "Should skip origin",
                metadata=self._fg_meta(write_origin=bad_origin, execution_context=bad_exec),
            )
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 0)

        # Mismatched session rejected
        p.on_memory_write(
            "add", "memory", "Wrong session write",
            metadata=self._fg_meta(session_id="other-sess"),
        )
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 0)

        # Secret and <private> content rejected
        p.on_memory_write(
            "add", "memory", "Token sk-proj-1234567890abcdefghijklmnop",
            metadata=self._fg_meta(),
        )
        p.on_memory_write(
            "add", "memory", "Note <private>secret pin 1234</private>",
            metadata=self._fg_meta(),
        )
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 0)

        # Purely private user turn blocks mirroring even if text itself lacks tags
        p.on_turn_start(1, "<private>Sensitive turn</private>", session_id="sess-1", author_id="owner-1", platform="desktop")
        p.on_memory_write("add", "memory", "Derived from private turn", metadata=self._fg_meta())
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 0)

        # Bot turn blocked
        p.on_turn_start(2, "Bot message", session_id="sess-1", author_id="bot:1", author_is_bot=True, platform="desktop")
        p.on_memory_write("add", "memory", "Derived from bot turn", metadata=self._fg_meta())
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 0)

        # Synthetic notification turn blocked (without verified owner steering)
        p.on_turn_start(
            3,
            "Background process completed payload",
            session_id="sess-1",
            author_id="owner-1",
            platform="desktop",
            turn_origin="process_notification",
        )
        p.on_memory_write("add", "memory", "Derived from process notification", metadata=self._fg_meta())
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 0)

        # Never overwrite or remove a user_confirmed Astakos fact
        p.on_turn_start(4, "Normal turn", session_id="sess-1", author_id="owner-1", platform="desktop")
        confirmed = p._store.add_fact(
            "Production host is eu-west-1",
            ctx=p._ctx, visibility="user_private", memory_type="fact",
            verification_state="user_confirmed", now=datetime.now(timezone.utc),
        )
        self.assertEqual(confirmed["status"], "added")
        p.on_memory_write(
            "remove", "memory", "",
            metadata=self._fg_meta(previous_content="Production host is eu-west-1"),
        )
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 1)

        # Revoked native fact must NOT be resurrected by subsequent add or replace
        p.on_memory_write("add", "memory", "Temporary workspace flag", metadata=self._fg_meta())
        p.on_memory_write("remove", "memory", "", metadata=self._fg_meta(previous_content="Temporary workspace flag"))
        self.assertEqual(len([f for f in p._store.list_active(ctx=p._ctx) if "Temporary workspace" in f["content"]]), 0)
        p.on_memory_write("add", "memory", "Temporary workspace flag", metadata=self._fg_meta())
        self.assertEqual(len([f for f in p._store.list_active(ctx=p._ctx) if "Temporary workspace" in f["content"]]), 0)
        p.on_memory_write(
            "replace", "memory", "Temporary workspace flag",
            metadata=self._fg_meta(previous_content="Unseen old entry"),
        )
        self.assertEqual(len([f for f in p._store.list_active(ctx=p._ctx) if "Temporary workspace" in f["content"]]), 0)

        # Disabled setting skips all writes (including string "false")
        p._native_memory_mirror_enabled = False
        p.on_memory_write("add", "memory", "Disabled mirror note", metadata=self._fg_meta())
        self.assertEqual(len([f for f in p._store.list_active(ctx=p._ctx) if "Disabled mirror" in f["content"]]), 0)

        p_str_disabled = self._make_provider(session_id="sess-disabled", native_memory_mirror_enabled="false")
        self.assertFalse(p_str_disabled._native_memory_mirror_enabled)

        # Check counters
        c = p._store.get_native_mirror_stats()["counters"]
        self.assertEqual(c["skipped_origin"], 5)
        self.assertGreaterEqual(c["skipped_privacy"], 3)
        self.assertGreaterEqual(c["skipped_authz"], 2)
        self.assertGreaterEqual(c["skipped_dedup_or_revoked"], 2)

    def test_native_mirror_linked_owner_requires_active_turn_slot(self) -> None:
        links_file = self.home / "astakos_memory" / "owner-links.json"
        links_file.write_text(json.dumps({"desktop": {"desk-1": "owner-1"}}), encoding="utf-8")
        p = self._make_provider(user_id="desk-1", gsk="agent:main:local:dm:desk-1")
        # Without active turn slot in linked-owner mode -> fail closed
        p.on_memory_write("add", "user", "No turn slot", metadata=self._fg_meta())
        self.assertEqual(p._store.get_native_mirror_stats()["counters"]["skipped_authz"], 1)

        # With attested owner turn slot -> succeeds
        p.on_turn_start(1, "Save note", session_id="sess-1", author_id="desk-1", platform="desktop")
        p.on_memory_write("add", "user", "Linked owner note", metadata=self._fg_meta())
        owner_ctx = p._ctx.with_turn(user_id="owner-1")
        self.assertEqual([f["content"] for f in p._store.list_active(ctx=owner_ctx)], ["Linked owner note"])

    def test_live_hermes_memory_manager_batch_mirror(self) -> None:
        try:
            from agent.memory_manager import MemoryManager
        except ModuleNotFoundError:
            self.skipTest("Hermes runtime not on sys.path")
        p = self._make_provider()
        mm = MemoryManager()
        mm.add_provider(p)
        mm._bound_scope = {"home_key": os.path.normcase(str(self.home.resolve()))}
        p.on_turn_start(1, "Batch update", session_id="sess-1", author_id="owner-1", platform="desktop")
        mm.notify_memory_tool_write(
            json.dumps({
                "success": True,
                "patched_entries_after": {"2": "Updated via patch"},
                "removed_entries": {"3": "Updated via patch"},
            }),
            {
                "target": "memory",
                "operations": [
                    {"action": "add", "content": "Added via batch"},
                    {"action": "patch", "old_text": "Added", "content": "Updated via patch"},
                    {"action": "remove", "old_text": "Updated via patch"},
                ],
            },
            build_metadata=lambda: self._fg_meta(),
            scope_version="batchv1",
        )
        # Note: patched_entry_before absent on op 2 creates new fact via add fallback; op 3 removes it.
        # Verify single-op add + patch with explicit previous_content works end-to-end too.
        mm.notify_memory_tool_write(
            json.dumps({"success": True, "patched_entry_before": "Single A", "patched_entry_after": "Single B"}),
            {"target": "user", "action": "patch", "old_text": "A", "content": "B"},
            build_metadata=lambda: self._fg_meta(),
            scope_version="singlev2",
        )
        stats = p._store.get_native_mirror_stats()
        self.assertGreaterEqual(stats["counters"]["added"], 2)
        self.assertEqual(stats["scope_versions"]["user"], "singlev2")

    def test_unified_diagnostics_zero_pii_readonly_compat_and_perf(self) -> None:
        # Prepare fake installed manifests, Bridge DB (schema v6), config.json, owner-links.json, MEMORY.md
        expected_mem_ver = _read_package_manifest_version()
        self.assertTrue(expected_mem_ver)
        for pname, ver in (("astakos-memory", expected_mem_ver), ("astakos-followup-bridge", "0.1.0-rc.4")):
            pdir = self.home / "plugins" / pname
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / "plugin.yaml").write_text(f'name: {pname}\nversion: "{ver}"\n', encoding="utf-8")

        (self.home / "memories").mkdir(parents=True, exist_ok=True)
        (self.home / "memories" / "MEMORY.md").write_text("TOP_SECRET_MEMORY_MD_CONTENT", encoding="utf-8")
        (self.home / "memories" / "USER.md").write_text("TOP_SECRET_USER_MD_CONTENT", encoding="utf-8")

        (self.home / "astakos_memory" / "config.json").write_text(
            json.dumps({"curator_provider": "openai-codex", "curator_model": "gpt-6.2-sol", "allow_fallback": False}),
            encoding="utf-8",
        )
        (self.home / "astakos_memory" / "owner-links.json").write_text(
            json.dumps({"desktop": {"SECRET_ACTOR_ID_99": "SECRET_OWNER_ID_88"}}),
            encoding="utf-8",
        )

        bridge_dir = self.home / "plugin-data" / "astakos-followup-bridge"
        bridge_dir.mkdir(parents=True, exist_ok=True)
        bridge_db = bridge_dir / "bridge.db"
        bconn = sqlite3.connect(str(bridge_db))
        bconn.execute("CREATE TABLE cursor_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        bconn.execute("INSERT INTO cursor_meta(key, value) VALUES ('schema_version', '6')")
        bconn.commit()
        bconn.close()

        p = self._make_provider(user_id="SECRET_ACTOR_ID_99", gsk="agent:main:local:dm:SECRET_ACTOR_ID_99")
        owner_ctx = p._ctx.with_turn(user_id="SECRET_OWNER_ID_88")
        for i in range(40):
            p._store.add_fact(
                f"TOP_SECRET_FACT_TEXT_{i}",
                ctx=owner_ctx, memory_type="fact", verification_state="user_confirmed",
            )

        db_file = self.home / "astakos_memory" / "astakos_memory.db"
        with closing(sqlite3.connect(str(db_file))) as conn:
            mseq_before = conn.execute("SELECT value FROM schema_meta WHERE key='mutation_seq'").fetchone()[0]

        t0 = time.perf_counter()
        raw_stats = p.handle_tool_call("astakos_stats", {}, caller_gsk="agent:main:local:dm:SECRET_ACTOR_ID_99", user_id="SECRET_ACTOR_ID_99")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        diag = json.loads(raw_stats)

        with closing(sqlite3.connect(str(db_file))) as conn:
            mseq_after = conn.execute("SELECT value FROM schema_meta WHERE key='mutation_seq'").fetchone()[0]
        self.assertEqual(mseq_before, mseq_after)
        self.assertLess(elapsed_ms, 200.0)

        # Verify top-level backward compatibility + unified ecosystem block
        self.assertEqual(diag["schema_version"], SCHEMA_VERSION)
        self.assertIn("curator_recovery", diag)
        eco = diag["ecosystem"]
        self.assertEqual(eco["overall_status"], "healthy")
        self.assertEqual(eco["versions"]["memory_installed"], expected_mem_ver)
        self.assertEqual(eco["versions"]["bridge_installed"], "0.1.0-rc.4")
        self.assertTrue(eco["versions"]["memory_version_match"])
        self.assertEqual(eco["compatibility"]["bridge"]["db_status"], "ok")
        self.assertTrue(eco["compatibility"]["bridge"]["compatible"])
        self.assertTrue(eco["compatibility"]["explorer"]["memory_compatible"])
        self.assertTrue(eco["compatibility"]["explorer"]["bridge_compatible"])
        self.assertEqual(eco["configuration_health"]["owner_links_channels"], ["desktop"])
        self.assertTrue(eco["native_memory_integration"]["builtin_files_present"]["memory_md"])

        # Strict zero-PII verification
        for forbidden in (
            "TOP_SECRET_FACT_TEXT",
            "TOP_SECRET_MEMORY_MD_CONTENT",
            "TOP_SECRET_USER_MD_CONTENT",
            "SECRET_ACTOR_ID_99",
            "SECRET_OWNER_ID_88",
        ):
            self.assertNotIn(forbidden, raw_stats)

        # Standalone CLI read-only check
        proc = subprocess.run(
            [sys.executable, "-m", "astakos_memory.diagnostics", "--hermes-home", str(self.home)],
            capture_output=True, text=True, check=False,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cli_diag = json.loads(proc.stdout)
        self.assertEqual(cli_diag["ecosystem"]["overall_status"], "healthy")

        # Bridge schema mismatch reports incompatible + exit 2
        bconn2 = sqlite3.connect(str(bridge_db))
        bconn2.execute("UPDATE cursor_meta SET value = '5' WHERE key = 'schema_version'")
        bconn2.commit()
        bconn2.close()
        bad = collect_unified_diagnostics(store=p._store, ctx=owner_ctx, hermes_home=self.home)
        self.assertEqual(bad["ecosystem"]["overall_status"], "incompatible")
        self.assertFalse(bad["ecosystem"]["compatibility"]["bridge"]["compatible"])

    def test_standalone_diagnostics_expired_backoff_and_config_redaction(self) -> None:
        p = self._make_provider()
        p.shutdown()
        db_file = self.home / "astakos_memory" / "astakos_memory.db"
        with closing(sqlite3.connect(str(db_file))) as conn:
            conn.execute(
                "INSERT INTO schema_meta(key, value) VALUES ('recovery_backoff_until', '2020-01-01T00:00:00+00:00') "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
            )
            conn.commit()
        diag = collect_unified_diagnostics(
            hermes_home=self.home,
            provider_config={
                "curator_provider": "sk-proj-1234567890abcdefghijklmnop",
                "curator_model": "gpt-6.2-sol",
                "native_memory_mirror_enabled": "false",
            },
            now=datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc),
        )
        self.assertFalse(diag["curator_recovery"]["backoff_active"])
        self.assertNotIn("curator_recovery_backoff_active", diag["ecosystem"]["warnings"])
        self.assertEqual(diag["ecosystem"]["configuration_health"]["curator_provider"], "[REDACTED]")
        self.assertFalse(diag["ecosystem"]["configuration_health"]["native_memory_mirror_enabled"])
        self.assertNotIn("sk-proj-1234567890abcdefghijklmnop", json.dumps(diag))

    def test_native_mirror_respects_grouped_turn_write_fence(self) -> None:
        from astakos_memory.batch_confirmation import BatchTurn
        from astakos_memory.reminder_context import ReminderReference

        p = self._make_provider()
        p.on_turn_start(1, "Reply to grouped reminder", session_id="sess-1", author_id="owner-1", platform="desktop")
        slot = p._turn_slot_var.get()
        self.assertIsNotNone(slot)
        slot.batch_turn = BatchTurn(
            reference=ReminderReference(
                fact_id="f-1",
                revision=1,
                message="grouped reminder",
                additional_facts=(("f-2", 1),),
            ),
            assistant_uid="u-1",
            assistant_id=1,
            user="done",
            actor="owner-1",
        )
        p.on_memory_write("add", "memory", "Should be blocked by grouped fence", metadata=self._fg_meta())
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 0)
        self.assertEqual(p._store.get_native_mirror_stats()["counters"]["skipped_authz"], 1)

    def test_native_mirror_non_resurrection_cross_visibility_and_isolation(self) -> None:
        p = self._make_provider()
        p.on_turn_start(1, "Normal turn", session_id="sess-1", author_id="owner-1", platform="desktop")
        # 1. Owner's global fact is forgotten -> native mirror into user_private must NOT resurrect it
        gf = p._store.add_fact(
            "Do not resurrect global note",
            ctx=p._ctx,
            visibility="global",
            memory_type="fact",
            verification_state="user_confirmed",
            now=datetime.now(timezone.utc),
        )
        self.assertEqual(gf["status"], "added")
        p._store.forget_fact(gf["id"], ctx=p._ctx, reason="owner_forget")
        p.on_memory_write("add", "memory", "Do not resurrect global note", metadata=self._fg_meta())
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 0)

        # 2. Foreign user's deactivated private fact must NOT block owner's native mirror
        other_ctx = p._ctx.with_turn(user_id="other-user", session_id="other-sess")
        of = p._store.add_fact(
            "Shared phrasing note",
            ctx=other_ctx,
            visibility="user_private",
            memory_type="fact",
            verification_state="user_confirmed",
            now=datetime.now(timezone.utc),
        )
        p._store.forget_fact(of["id"], ctx=other_ctx, reason="other_forget")
        p.on_memory_write("add", "memory", "Shared phrasing note", metadata=self._fg_meta())
        self.assertEqual([f["content"] for f in p._store.list_active(ctx=p._ctx)], ["Shared phrasing note"])

        # 3. Deactivated foreign-channel fact must NOT block owner's desktop mirror
        tg_ctx = replace(
            p._ctx,
            origin_channel="telegram",
            verified_channel="telegram",
            gateway_session_key="agent:main:telegram:dm:owner-1",
        )
        tf = p._store.add_fact(
            "Telegram only retired note",
            ctx=tg_ctx,
            visibility="user_private",
            applicable_channel="telegram",
            memory_type="fact",
            verification_state="user_confirmed",
            now=datetime.now(timezone.utc),
        )
        p._store.forget_fact(tf["id"], ctx=tg_ctx, reason="tg_forget")
        p.on_memory_write("add", "memory", "Telegram only retired note", metadata=self._fg_meta())
        self.assertIn("Telegram only retired note", [f["content"] for f in p._store.list_active(ctx=p._ctx)])

    def test_native_mirror_replace_deduplicates_against_existing_active_mirror(self) -> None:
        p = self._make_provider()
        p.on_turn_start(1, "Manage notes", session_id="sess-1", author_id="owner-1", platform="desktop")
        p.on_memory_write("add", "memory", "Native Entry A", metadata=self._fg_meta())
        p.on_memory_write("add", "memory", "Native Entry B", metadata=self._fg_meta())
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 2)

        # Replacing A with already-mirrored B must revoke A rather than duplicate B
        p.on_memory_write(
            "replace",
            "memory",
            "Native Entry B",
            metadata=self._fg_meta(previous_content="Native Entry A"),
        )
        active = p._store.list_active(ctx=p._ctx)
        self.assertEqual([f["content"] for f in active], ["Native Entry B"])

        # Removing B must leave zero active copies
        p.on_memory_write(
            "remove",
            "memory",
            "",
            metadata=self._fg_meta(previous_content="Native Entry B"),
        )
        self.assertEqual(p._store.list_active(ctx=p._ctx), [])


if __name__ == "__main__":
    unittest.main()
