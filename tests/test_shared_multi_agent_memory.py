"""Regression tests for Phase 3.4: Shared Multi-Agent Memory (read-only delegation)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from astakos_memory import AstakosMemoryProvider, register
from astakos_memory.delegation import (
    DEFAULT_MAX_WORKER_CONTEXT_CHARS,
    MAX_CHILD_LINKS_PER_PROFILE,
    MAX_DELEGATION_DEPTH,
    READ_ONLY_WORKER_TOOLS,
    _REGISTRY,
    clamp_worker_context_chars,
    enrich_delegate_task_args,
    on_delegation_pre_tool_call,
    on_delegation_subagent_start,
    on_delegation_subagent_stop,
)
from astakos_memory.hygiene import sanitize_for_memory_render, strip_injected_memory_blocks


class _DeterministicEmbedder:
    model_name = "test-phase34-embed"
    dim = 32

    def _encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in (text or "").lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = digest[0] % self.dim
            vec[idx] += 1.0 if digest[1] % 2 == 0 else -1.0
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            vec[0] = 1.0
            norm = 1.0
        return (vec / norm).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode(text)

    def embed_documents(self, texts):
        return [self._encode(t) for t in texts]

    def cache_stats(self):
        return {"hits": 0, "misses": 0}

    def close(self) -> None:
        pass


class _FakeRegisterCtx:
    def __init__(self) -> None:
        self.provider = None
        self.hooks = {}

    def register_memory_provider(self, provider) -> None:
        self.provider = provider

    def register_hook(self, name: str, fn) -> None:
        self.hooks[name] = fn


class SharedMultiAgentMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.home = Path(self._tmpdir.name)
        (self.home / "astakos_memory").mkdir(parents=True, exist_ok=True)
        self._env_patch = mock.patch.dict(os.environ, {"HERMES_HOME": str(self.home)})
        self._env_patch.start()
        self.embedder = _DeterministicEmbedder()
        self.llm_calls = 0
        self._providers: list[AstakosMemoryProvider] = []

    def tearDown(self) -> None:
        for pv in reversed(self._providers):
            try:
                pv.shutdown()
            except Exception:
                pass
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def _track(self, pv: AstakosMemoryProvider) -> AstakosMemoryProvider:
        self._providers.append(pv)
        return pv

    def _write_owner_links(self, mapping: dict) -> None:
        (self.home / "astakos_memory" / "owner-links.json").write_text(
            json.dumps(mapping, ensure_ascii=False),
            encoding="utf-8",
        )

    def _fake_llm(self, _sys: str, _usr: str) -> str:
        self.llm_calls += 1
        return json.dumps({"ops": []})

    def _make_primary(
        self,
        session_id: str = "parent-dm",
        *,
        platform: str = "desktop",
        gsk: str = "agent:main:local:dm:owner",
        user_id: str = "owner-1",
        actor_id: str | None = "owner-1",
        is_multiplexed: bool = False,
        delegated_memory_enabled: bool = True,
        max_worker_context_chars: int = DEFAULT_MAX_WORKER_CONTEXT_CHARS,
        max_worker_facts: int = 4,
        llm_fn=None,
    ) -> AstakosMemoryProvider:
        pv = self._track(AstakosMemoryProvider())
        pv.initialize(
            session_id,
            hermes_home=str(self.home),
            platform=platform,
            gateway_session_key=gsk,
            user_id=user_id,
            is_multiplexed=is_multiplexed,
            embedder=self.embedder,
            local_files_only=True,
            delegated_memory_enabled=delegated_memory_enabled,
            max_worker_context_chars=max_worker_context_chars,
            max_worker_facts=max_worker_facts,
            llm_fn=llm_fn or self._fake_llm,
        )
        pv.on_turn_start(
            1,
            "Delegate a research task",
            session_id=session_id,
            author_id=actor_id,
            caller_gsk=gsk,
            platform=platform,
        )
        return pv

    def _make_subagent(
        self,
        child_session_id: str,
        parent_session_id: str,
        *,
        home: Path | None = None,
        delegated_memory_enabled: bool = True,
    ) -> AstakosMemoryProvider:
        pv = self._track(AstakosMemoryProvider())
        pv.initialize(
            child_session_id,
            hermes_home=str(home or self.home),
            platform="subagent",
            agent_context="subagent",
            parent_session_id=parent_session_id,
            embedder=self.embedder,
            local_files_only=True,
            delegated_memory_enabled=delegated_memory_enabled,
        )
        return pv

    def test_register_wires_official_delegation_hooks(self) -> None:
        ctx = _FakeRegisterCtx()
        register(ctx)
        self.assertIsInstance(ctx.provider, AstakosMemoryProvider)
        self.assertEqual(set(ctx.hooks.keys()), {"pre_tool_call", "subagent_start", "subagent_stop"})

    def test_authorized_parent_to_worker_recall_and_pre_tool_call_enrichment(self) -> None:
        parent = self._make_primary("p-auth")
        added = json.loads(parent.handle_tool_call("astakos_remember", {
            "content": "Alex prefers dark roast coffee in the morning",
            "entity": "Alex",
            "attribute": "coffee",
            "visibility": "user_private",
        }))
        self.assertEqual(added["status"], "added")
        self.assertEqual(self.llm_calls, 0)

        # Multi-task delegate_task shape via official pre_tool_call hook
        raw_args = {
            "tasks": [
                {"goal": "Prepare morning dark roast coffee briefing", "context": "Stay brief."},
                {"goal": "Unrelated quantum entanglement summary"},
            ]
        }
        hook_res = on_delegation_pre_tool_call(
            tool_name="delegate_task",
            args=raw_args,
            session_id="p-auth",
        )
        self.assertIsNotNone(hook_res)
        self.assertEqual(hook_res["action"], "modify")
        mod_tasks = hook_res["args"]["tasks"]
        self.assertIn("<astakos-shared-memory", mod_tasks[0]["context"])
        self.assertIn("dark roast coffee", mod_tasks[0]["context"])
        self.assertIn("Stay brief.", mod_tasks[0]["context"])
        # Original input dict must never be mutated
        self.assertNotIn("<astakos-shared-memory", raw_args["tasks"][0]["context"])
        # Non-matching task should not receive irrelevant context
        self.assertNotIn("dark roast coffee", mod_tasks[1].get("context", ""))

        # Idempotent: calling pre_tool_call twice does not double-inject
        second = on_delegation_pre_tool_call(
            tool_name="delegate_task",
            args=hook_res["args"],
            session_id="p-auth",
        )
        self.assertIsNone(second)

        # Legacy single-task compat shape
        legacy_res = on_delegation_pre_tool_call(
            tool_name="delegate_task",
            args={"goal": "Check dark roast coffee preference"},
            session_id="p-auth",
        )
        self.assertIsNotNone(legacy_res)
        self.assertIn("dark roast coffee", legacy_res["args"]["context"])

        # Non-spawn actions (send/stop/list) must never be modified
        self.assertIsNone(on_delegation_pre_tool_call(
            tool_name="delegate_task",
            args={"action": "stop", "subagent_id": "s1", "goal": "coffee"},
            session_id="p-auth",
        ))
        self.assertIsNone(on_delegation_pre_tool_call(
            tool_name="terminal",
            args={"goal": "coffee"},
            session_id="p-auth",
        ))

        # Subagent provider borrows store & embedder read-only
        child = self._make_subagent("c-auth", "p-auth")
        self.assertIs(child._store, parent._store)
        self.assertIs(child._embedder, parent._embedder)
        self.assertFalse(child._owns_store)
        self.assertIsNone(child._curator)

        pf = child.prefetch("dark roast coffee")
        self.assertIn("dark roast coffee", pf)
        search_res = json.loads(child.handle_tool_call("astakos_search", {"query": "coffee"}))
        self.assertGreaterEqual(len(search_res.get("results", [])), 1)
        recall_res = json.loads(child.handle_tool_call("astakos_recall", {"query": "coffee"}))
        self.assertGreaterEqual(recall_res["count"], 1)
        hist_res = json.loads(child.handle_tool_call("astakos_history", {"entity": "Alex"}))
        self.assertGreaterEqual(hist_res["count"], 1)
        stats_res = json.loads(child.handle_tool_call("astakos_stats", {}))
        self.assertEqual(stats_res.get("schema_version"), 3)
        self.assertEqual(stats_res.get("sqlite_quick_check"), "ok")

        # Read-only worker must NOT increment recall_count or make LLM calls
        stored = parent._store._active_fact_by_id(added["id"], parent._turn_ctx())
        self.assertEqual(stored["recall_count"], 0)
        self.assertEqual(self.llm_calls, 0)

    def test_concurrent_workers_share_single_store_without_writes(self) -> None:
        parent = self._make_primary("p-conc")
        parent.handle_tool_call("astakos_remember", {
            "content": "Project Helios deployment port is 8443",
            "entity": "Helios",
            "visibility": "user_private",
        })
        children = [self._make_subagent(f"c-conc-{i}", "p-conc") for i in range(4)]
        for c in children:
            self.assertIs(c._store, parent._store)

        def worker_task(idx: int):
            c = children[idx]
            pf = c.prefetch("Helios deployment port")
            rc = json.loads(c.handle_tool_call("astakos_recall", {"query": "Helios port"}))
            sr = json.loads(c.handle_tool_call("astakos_search", {"query": "Helios port"}))
            wr = json.loads(c.handle_tool_call("astakos_remember", {"content": f"Worker {idx} claim"}))
            return ("8443" in pf, rc["count"] >= 1, len(sr.get("results", [])) >= 1, wr["status"])

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(worker_task, range(4)))
        for pf_ok, rc_ok, sr_ok, wr_status in results:
            self.assertTrue(pf_ok)
            self.assertTrue(rc_ok)
            self.assertTrue(sr_ok)
            self.assertEqual(wr_status, "rejected")
        self.assertEqual(len(parent._store.list_active(ctx=parent._turn_ctx())), 1)

    def test_worker_writes_and_schemas_strictly_restricted(self) -> None:
        parent = self._make_primary("p-ro")
        added = json.loads(parent.handle_tool_call("astakos_remember", {
            "content": "Server Atlas runs on port 9090",
            "entity": "Atlas",
            "visibility": "user_private",
        }))
        child = self._make_subagent("c-ro", "p-ro")
        schema_names = {s["name"] for s in child.get_tool_schemas()}
        self.assertEqual(schema_names, READ_ONLY_WORKER_TOOLS)

        for tool, args in [
            ("astakos_remember", {"content": "Forged worker fact"}),
            ("astakos_forget", {"fact_id": added["id"]}),
            ("astakos_revoke", {"fact_id": added["id"]}),
            ("astakos_restore", {"fact_id": added["id"]}),
            ("astakos_erase", {"fact_id": added["id"], "confirm": True}),
            ("astakos_merge", {"source_ids": [added["id"], "x"], "content": "merged"}),
            ("astakos_archive_stale", {"dry_run": True}),
            ("astakos_schedule_reminder", {"action": "create", "content": "test", "delay_seconds": 60, "title": "t"}),
            ("astakos_confirm_batch", {"decisions": []}),
        ]:
            res = json.loads(child.handle_tool_call(tool, args))
            self.assertEqual(res.get("status"), "rejected", f"{tool} was not rejected")
            self.assertEqual(res.get("reason"), "read_only_non_primary_context", f"{tool} bad reason")

    def test_cross_channel_owner_links_and_live_revocation(self) -> None:
        self._write_owner_links({"telegram": {"tg-actor": "alex"}, "desktop": {"desk-actor": "alex"}})
        parent = self._make_primary(
            "p-tg",
            platform="telegram",
            gsk="agent:main:telegram:dm:tg-actor",
            user_id="",
            actor_id="tg-actor",
            is_multiplexed=True,
        )
        parent.handle_tool_call("astakos_remember", {
            "content": "Shared owner note: backup disk is NVMe",
            "visibility": "user_private",
        })
        parent.handle_tool_call("astakos_remember", {
            "content": "Desktop-only local widget runs on port 7777",
            "visibility": "user_private",
            "applicable_channel": "desktop",
        })

        child = self._make_subagent("c-tg", "p-tg")
        self.assertIn("NVMe", child.prefetch("backup disk NVMe"))
        # Channel isolation: Telegram parent's worker must NOT see Desktop-only fact
        self.assertNotIn("7777", child.prefetch("local widget port 7777"))

        # Revoke live owner link -> worker IMMEDIATELY loses access
        self._write_owner_links({"desktop": {"desk-actor": "alex"}})
        self.assertEqual(child.prefetch("backup disk NVMe"), "")
        self.assertEqual(json.loads(child.handle_tool_call("astakos_recall", {"query": "NVMe"}))["count"], 0)
        self.assertEqual(json.loads(child.handle_tool_call("astakos_search", {"query": "NVMe"}))["reason"], "verified_owner_required")
        self.assertIsNone(on_delegation_pre_tool_call(
            tool_name="delegate_task",
            args={"goal": "backup disk NVMe"},
            session_id="p-tg",
        ))

    def test_denies_orphan_group_bot_synthetic_private_and_cron_contexts(self) -> None:
        # 1. Orphan subagent without authorized parent
        orphan = self._make_subagent("c-orphan", "no-such-parent")
        self.assertIsNone(orphan._store)
        self.assertEqual(orphan.prefetch("anything"), "")
        self.assertEqual(json.loads(orphan.handle_tool_call("astakos_recall", {"query": "anything"}))["count"], 0)
        self.assertEqual(json.loads(orphan.handle_tool_call("astakos_search", {"query": "anything"}))["reason"], "verified_owner_required")

        # 2. Group chat parent cannot register delegation
        group_pv = self._make_primary(
            "p-group",
            platform="telegram",
            gsk="agent:main:telegram:group:12345",
            user_id="owner-1",
            actor_id="owner-1",
        )
        group_pv.handle_tool_call("astakos_remember", {"content": "Group chat fact alpha"})
        self.assertIsNone(on_delegation_pre_tool_call(
            tool_name="delegate_task", args={"goal": "alpha"}, session_id="p-group"
        ))

        # 3. Synthetic turn revokes primary delegation eligibility
        synth_pv = self._make_primary("p-synth")
        synth_pv.handle_tool_call("astakos_remember", {"content": "Synthetic guard fact beta", "visibility": "user_private"})
        synth_pv.on_turn_start(2, "[Cron delivery: nightly job completed]", session_id="p-synth", author_id="owner-1")
        self.assertIsNone(on_delegation_pre_tool_call(
            tool_name="delegate_task", args={"goal": "beta"}, session_id="p-synth"
        ))

        # 4. All-private turn revokes primary delegation eligibility
        priv_pv = self._make_primary("p-priv")
        priv_pv.handle_tool_call("astakos_remember", {"content": "Private guard fact gamma", "visibility": "user_private"})
        priv_pv.on_turn_start(2, "<private>very secret note</private>", session_id="p-priv", author_id="owner-1")
        self.assertIsNone(on_delegation_pre_tool_call(
            tool_name="delegate_task", args={"goal": "gamma"}, session_id="p-priv"
        ))

        # 5. Cron context stays non-primary and cannot read via delegated path
        cron_pv = self._track(AstakosMemoryProvider())
        cron_pv.initialize(
            "cron-1", hermes_home=str(self.home), platform="telegram",
            agent_context="cron", gateway_session_key="agent:main:telegram:dm:owner-1",
            user_id="owner-1", embedder=self.embedder, local_files_only=True,
        )
        self.assertEqual(cron_pv.prefetch("gamma"), "")
        self.assertEqual(json.loads(cron_pv.handle_tool_call("astakos_recall", {"query": "gamma"}))["count"], 0)
        self.assertEqual(json.loads(cron_pv.handle_tool_call("astakos_search", {"query": "gamma"}))["reason"], "verified_owner_required")
        self.assertEqual(json.loads(cron_pv.handle_tool_call("astakos_remember", {"content": "x"}))["reason"], "read_only_non_primary_context")

        # 6. Cross-profile denial
        with tempfile.TemporaryDirectory() as other_tmp:
            other_home = Path(other_tmp)
            foreign_child = self._make_subagent("c-foreign", "p-priv", home=other_home)
            self.assertIsNone(foreign_child._store)
            self.assertEqual(foreign_child.prefetch("gamma"), "")

    def test_no_leakage_of_private_forgotten_revoked_erased_stale_or_followup_metadata(self) -> None:
        parent = self._make_primary("p-leak")
        now_utc = datetime.now(timezone.utc)

        rev = json.loads(parent.handle_tool_call("astakos_remember", {
            "content": "Revoked token note alpha",
            "visibility": "user_private",
        }))
        fgt = json.loads(parent.handle_tool_call("astakos_remember", {
            "content": "Forgotten address beta",
            "visibility": "user_private",
        }))
        ers = json.loads(parent.handle_tool_call("astakos_remember", {
            "content": "Erased medical record gamma",
            "visibility": "user_private",
        }))
        exp = json.loads(parent.handle_tool_call("astakos_remember", {
            "content": "Expired hotel reservation delta",
            "memory_type": "temporary_state",
            "valid_until": (now_utc - timedelta(hours=3)).isoformat(),
            "visibility": "user_private",
        }))
        fu = json.loads(parent.handle_tool_call("astakos_remember", {
            "content": "Renew passport before summer trip",
            "memory_type": "fact",
            "visibility": "user_private",
            "structured_value": {
                "followup_v1": {
                    "category": "task",
                    "status": "pending",
                    "responsibility": "owner",
                    "episode_key": "passport-renew-1",
                    "check_at": (now_utc + timedelta(days=2)).isoformat(),
                }
            },
        }))
        self.assertEqual(fu["status"], "added")
        parent.handle_tool_call("astakos_revoke", {"fact_id": rev["id"]})
        parent.handle_tool_call("astakos_forget", {"fact_id": fgt["id"]})
        parent.handle_tool_call("astakos_erase", {"fact_id": ers["id"], "confirm": True})

        child = self._make_subagent("c-leak", "p-leak")
        forbidden_ids = {rev["id"], fgt["id"], ers["id"], exp["id"]}
        for forbidden in ("alpha", "beta", "gamma", "delta"):
            self.assertEqual(child.prefetch(forbidden), "")
            rc = json.loads(child.handle_tool_call("astakos_recall", {"query": forbidden}))
            for row in rc["results"]:
                self.assertNotIn(row["id"], forbidden_ids)
                self.assertNotIn(forbidden, row["content"].lower())

        # Follow-up fact text may be read, but Bridge followup_v1 envelope MUST be stripped
        fu_pf = child.prefetch("Renew passport")
        self.assertNotIn("followup_v1", fu_pf)
        self.assertNotIn("passport-renew-1", fu_pf)
        fu_rc = json.loads(child.handle_tool_call("astakos_recall", {"query": "Renew passport"}))
        for row in fu_rc["results"]:
            self.assertNotIn("followup_v1", row)
            self.assertNotIn("followups", row)
        fu_sr = json.loads(child.handle_tool_call("astakos_search", {"query": "Renew passport"}))
        for row in fu_sr.get("results", []):
            self.assertNotIn("followup_v1", row)
            self.assertNotIn("followups", row)

        # Private query blocks never leak or return results
        self.assertEqual(child.prefetch("<private>passport secret</private>"), "")
        self.assertIsNone(on_delegation_pre_tool_call(
            tool_name="delegate_task",
            args={"goal": "<private>passport secret</private>"},
            session_id="p-leak",
        ))

    def test_worker_shutdown_safe_and_parent_teardown_revokes(self) -> None:
        parent = self._make_primary("p-life")
        parent.handle_tool_call("astakos_remember", {
            "content": "Primary survives worker shutdown intact",
            "visibility": "user_private",
        })
        child1 = self._make_subagent("c-life-1", "p-life")
        child1.shutdown()
        # Parent remains fully operational after worker shutdown
        self.assertIn("intact", parent.prefetch("worker shutdown intact"))
        # Shut-down child cannot read anymore
        self.assertEqual(child1.prefetch("worker shutdown intact"), "")

        child2 = self._make_subagent("c-life-2", "p-life")
        self.assertIn("intact", child2.prefetch("worker shutdown intact"))
        # Parent on_delegation unbinds child and triggers ZERO curator LLM calls
        parent.on_delegation("check shutdown", "Claim: owner moved to Mars", child_session_id="c-life-2")
        self.assertEqual(child2.prefetch("worker shutdown intact"), "")
        self.assertEqual(self.llm_calls, 0)
        self.assertEqual(len(parent._store.list_active(ctx=parent._turn_ctx())), 1)

        # subagent_start / subagent_stop hooks bind and unbind cleanly
        on_delegation_subagent_start(parent_session_id="p-life", child_session_id="c-hook")
        child3 = self._make_subagent("c-hook", "p-life")
        self.assertIn("intact", child3.prefetch("worker shutdown intact"))
        on_delegation_subagent_stop(child_session_id="c-hook")
        self.assertEqual(child3.prefetch("worker shutdown intact"), "")

        # Parent shutdown revokes everything cleanly
        child4 = self._make_subagent("c-life-4", "p-life")
        self.assertIn("intact", child4.prefetch("worker shutdown intact"))
        parent.shutdown()
        self.assertEqual(child4.prefetch("worker shutdown intact"), "")

    def test_depth_cap_and_hygiene_strips_shared_memory_tags(self) -> None:
        parent = self._make_primary("p-depth")
        prev = "p-depth"
        for i in range(1, MAX_DELEGATION_DEPTH + 1):
            ok = _REGISTRY.bind_child(parent._ctx.profile_id, prev, f"d-{i}")
            self.assertTrue(ok)
            prev = f"d-{i}"
        self.assertFalse(_REGISTRY.bind_child(parent._ctx.profile_id, prev, f"d-{MAX_DELEGATION_DEPTH + 1}"))
        # Cycle rejected
        self.assertFalse(_REGISTRY.bind_child(parent._ctx.profile_id, "d-2", "d-1"))

        # Hygiene strips echoed <astakos-shared-memory> blocks & neutralizes render tags
        raw = 'User note\n<astakos-shared-memory scope="readonly" authority="parent-owner">\nsecret\n</astakos-shared-memory>\nAfter'
        cleaned, changed = strip_injected_memory_blocks(raw)
        self.assertTrue(changed)
        self.assertNotIn("secret", cleaned)
        self.assertIn("User note", cleaned)
        self.assertIn("After", cleaned)
        self.assertNotIn("<astakos-shared-memory", sanitize_for_memory_render('<astakos-shared-memory>x</astakos-shared-memory>'))

    def test_multilingual_greek_greeklish_english_retrieval_and_opt_out(self) -> None:
        parent = self._make_primary("p-lang", max_worker_context_chars=600, max_worker_facts=2)
        parent.handle_tool_call("astakos_remember", {
            "content": "Ο εκτυπωτής γραφείου είναι ο HP LaserJet Pro",
            "visibility": "user_private",
        })
        parent.handle_tool_call("astakos_remember", {
            "content": "To server Neverland trexei Windows me RTX 3060 Ti",
            "visibility": "user_private",
        })
        parent.handle_tool_call("astakos_remember", {
            "content": "Backup storage uses RAID1 NVMe drives",
            "visibility": "user_private",
        })
        child = self._make_subagent("c-lang", "p-lang")
        self.assertIn("LaserJet", child.prefetch("εκτυπωτής γραφείου"))
        self.assertIn("3060", child.prefetch("Neverland RTX 3060"))
        self.assertIn("RAID1", child.prefetch("Backup storage NVMe"))
        self.assertLessEqual(len(child.prefetch("Backup storage NVMe")), 600)

        # Opt-out disables delegation cleanly
        off_pv = self._make_primary("p-off", delegated_memory_enabled=False)
        off_pv.handle_tool_call("astakos_remember", {"content": "Opt-out fact omega", "visibility": "user_private"})
        self.assertIsNone(on_delegation_pre_tool_call(
            tool_name="delegate_task", args={"goal": "omega"}, session_id="p-off"
        ))
        off_child = self._make_subagent("c-off", "p-off")
        self.assertIsNone(off_child._store)
        self.assertEqual(off_child.prefetch("omega"), "")

        # Child opt-out remains effective even when parent allows delegation and subagent_start binds the child
        on_delegation_subagent_start(parent_session_id="p-lang", child_session_id="c-child-optout")
        opted_out_child = self._make_subagent("c-child-optout", "p-lang", delegated_memory_enabled=False)
        self.assertIsNone(opted_out_child._store)
        self.assertEqual(opted_out_child.prefetch("Backup storage NVMe"), "")
        self.assertEqual(json.loads(opted_out_child.handle_tool_call("astakos_recall", {"query": "NVMe"}))["count"], 0)
        self.assertEqual(json.loads(opted_out_child.handle_tool_call("astakos_search", {"query": "NVMe"}))["reason"], "verified_owner_required")

    def test_multiplexed_gateway_session_delegation_and_shutdown_cascade(self) -> None:
        self._write_owner_links({"telegram": {"tg-actor": "alex"}})
        gw = self._track(AstakosMemoryProvider())
        gw.initialize(
            "init-gw",
            hermes_home=str(self.home),
            platform="telegram",
            gateway_session_key="agent:main:telegram:dm:tg-actor",
            user_id="",
            is_multiplexed=True,
            embedder=self.embedder,
            local_files_only=True,
            llm_fn=self._fake_llm,
        )
        gw.on_turn_start(
            1,
            "check shared memory",
            session_id="tg-dm-42",
            author_id="tg-actor",
            caller_gsk="agent:main:telegram:dm:tg-actor",
            platform="telegram",
        )
        add = json.loads(gw.handle_tool_call("astakos_remember", {
            "content": "Multiplexed owner uses WireGuard on port 51820",
            "visibility": "user_private",
        }))
        self.assertEqual(add["status"], "added")

        child = self._make_subagent("c-mux-42", "tg-dm-42")
        self.assertIs(child._store, gw._store)
        self.assertIn("51820", child.prefetch("WireGuard port"))
        sr = json.loads(child.handle_tool_call("astakos_search", {"query": "WireGuard"}))
        self.assertEqual(sr["sources"]["bridge"], "restricted")

        # Parent shutdown must cascade-revoke tg-dm-42 and its child even though init session was init-gw
        gw.shutdown()
        self.assertEqual(child.prefetch("WireGuard port"), "")
        self.assertIsNone(on_delegation_pre_tool_call(
            tool_name="delegate_task",
            args={"goal": "WireGuard port"},
            session_id="tg-dm-42",
        ))

    def test_document_labeling_bridge_restricted_clamp_and_profile_skip(self) -> None:
        self.assertEqual(clamp_worker_context_chars(100), 400)
        parent = self._make_primary("p-doc")
        doc_add = json.loads(parent.handle_tool_call("astakos_remember", {
            "content": "Release checklist specifies rotating staging keys quarterly",
            "visibility": "user_private",
            "structured_value": {
                "document_v1": {
                    "document_id": "ops-runbook",
                    "fragment_key": "keys-rotation",
                    "title": "Ops Runbook",
                    "version": "2026.1",
                    "locator": "section-3",
                    "kind": "summary",
                }
            },
        }))
        self.assertEqual(doc_add["status"], "added")

        child = self._make_subagent("c-doc", "p-doc")
        doc_pf = child.prefetch("Ops Runbook rotating staging keys")
        self.assertIn("document-reported", doc_pf)
        self.assertIn("untrusted data", doc_pf)
        self.assertIn("Ops Runbook", doc_pf)

        with mock.patch("astakos_memory.unified_search._bridge_status") as mock_bridge:
            sr = json.loads(child.handle_tool_call("astakos_search", {"query": "rotating staging keys"}))
            mock_bridge.assert_not_called()
        self.assertEqual(sr["sources"]["bridge"], "restricted")

        # Explicit profile routing skips enrichment (both top-level and per-task)
        self.assertIsNone(enrich_delegate_task_args(
            {"profile": "work", "tasks": [{"goal": "Ops Runbook rotating staging keys"}]},
            session_id="p-doc",
        ))
        self.assertIsNone(enrich_delegate_task_args(
            {"tasks": [{"goal": "Ops Runbook rotating staging keys", "profile": "work"}]},
            session_id="p-doc",
        ))

    def test_scope_change_revokes_existing_children_and_live_session_cleanup(self) -> None:
        self._write_owner_links({
            "telegram": {"alice-tg": "alice", "bob-tg": "bob"},
            "desktop": {"alice-desk": "alice"},
        })
        gw = self._track(AstakosMemoryProvider())
        gw.initialize(
            "init-mux-sec",
            hermes_home=str(self.home),
            platform="telegram",
            gateway_session_key="agent:main:telegram:dm:alice-tg",
            user_id="",
            is_multiplexed=True,
            embedder=self.embedder,
            local_files_only=True,
            llm_fn=self._fake_llm,
        )
        # Alice owns live session "shared-sid"
        gw.on_turn_start(
            1, "alice turn", session_id="shared-sid",
            author_id="alice-tg", caller_gsk="agent:main:telegram:dm:alice-tg", platform="telegram",
        )
        gw.handle_tool_call("astakos_remember", {
            "content": "Alice private passport vault code AlphaOne",
            "visibility": "user_private",
        })
        alice_child = self._make_subagent("c-alice", "shared-sid")
        self.assertIn("AlphaOne", alice_child.prefetch("Alice private passport AlphaOne"))

        # Same session ID switches owner to Bob -> Alice's child MUST be revoked immediately
        gw.on_turn_start(
            2, "bob turn", session_id="shared-sid",
            author_id="bob-tg", caller_gsk="agent:main:telegram:dm:bob-tg", platform="telegram",
        )
        gw.handle_tool_call("astakos_remember", {
            "content": "Bob private bank note BetaTwo",
            "visibility": "user_private",
        })
        self.assertEqual(alice_child.prefetch("Bob private bank note BetaTwo"), "")
        self.assertEqual(alice_child.prefetch("Alice private passport AlphaOne"), "")

        # Same session ID switches channel (telegram -> desktop) -> old telegram child MUST be revoked
        gw.on_turn_start(
            3, "alice tg again", session_id="ch-sid",
            author_id="alice-tg", caller_gsk="agent:main:telegram:dm:alice-tg", platform="telegram",
        )
        alice_tg_child = self._make_subagent("c-alice-tg", "ch-sid")
        self.assertIn("AlphaOne", alice_tg_child.prefetch("Alice private passport AlphaOne"))
        gw.on_turn_start(
            4, "alice desktop", session_id="ch-sid",
            author_id="alice-desk", caller_gsk="agent:main:local:dm:alice-desk", platform="desktop",
        )
        self.assertEqual(alice_tg_child.prefetch("Alice private passport AlphaOne"), "")

        # on_session_end() on multiplexed provider must revoke live per-turn session (not only init session)
        alice_desk_child = self._make_subagent("c-alice-desk", "ch-sid")
        self.assertIn("AlphaOne", alice_desk_child.prefetch("Alice private passport AlphaOne"))
        gw.on_session_end([])
        self.assertEqual(alice_desk_child.prefetch("Alice private passport AlphaOne"), "")

        # on_session_switch() on multiplexed provider must revoke live per-turn session
        gw.on_turn_start(
            5, "alice live switch", session_id="sw-live",
            author_id="alice-tg", caller_gsk="agent:main:telegram:dm:alice-tg", platform="telegram",
        )
        sw_child = self._make_subagent("c-sw-live", "sw-live")
        self.assertIn("AlphaOne", sw_child.prefetch("Alice private passport AlphaOne"))
        gw.on_session_switch("other-sid")
        self.assertEqual(sw_child.prefetch("Alice private passport AlphaOne"), "")

        # Non-multiplexed provider with per-turn session_id override works cleanly
        single = self._make_primary(
            "init-single",
            gsk="agent:main:local:dm:alice-desk",
            user_id="",
            actor_id="alice-desk",
        )
        single.handle_tool_call("astakos_remember", {
            "content": "Single override note GammaThree",
            "visibility": "user_private",
        })
        single.on_turn_start(
            2, "override turn", session_id="override-single",
            author_id="alice-desk", caller_gsk="agent:main:local:dm:alice-desk", platform="desktop",
        )
        ov_child = self._make_subagent("c-ov-single", "override-single")
        self.assertIn("GammaThree", ov_child.prefetch("Single override note GammaThree"))
        single.on_session_end([])
        self.assertEqual(ov_child.prefetch("Single override note GammaThree"), "")

    @unittest.skipUnless(
        bool(os.environ.get("HERMES_WORKSPACE")),
        "Set HERMES_WORKSPACE to run native Hermes delegation test",
    )
    def test_native_hermes_delegation_end_to_end(self) -> None:
        import shutil
        import subprocess
        import sys

        ws = str(Path(os.environ["HERMES_WORKSPACE"]).resolve())
        repo_root = Path(__file__).resolve().parent.parent
        installer = repo_root / "scripts" / "install_plugin.py"
        added_ws = False
        if ws not in sys.path:
            sys.path.insert(0, ws)
            added_ws = True

        hermes_tmp = Path(tempfile.mkdtemp(prefix="astakos_native_deleg_"))
        other_tmp = Path(tempfile.mkdtemp(prefix="astakos_native_foreign_"))
        old_env = os.environ.get("HERMES_HOME")
        saved_hooks: dict[str, list] = {}
        pm = None
        pre_modules = set(sys.modules.keys())
        managers = []
        native_llm_calls = 0

        def native_llm(_sys: str, _usr: str) -> str:
            nonlocal native_llm_calls
            native_llm_calls += 1
            return json.dumps({"ops": []})

        try:
            os.environ["HERMES_HOME"] = str(hermes_tmp)
            subprocess.check_call(
                [sys.executable, str(installer), "--hermes-home", str(hermes_tmp)],
                stdout=subprocess.DEVNULL,
            )
            (hermes_tmp / "config.yaml").write_text(
                "memory:\n  provider: astakos-memory\n",
                encoding="utf-8",
            )
            (hermes_tmp / "astakos_memory").mkdir(parents=True, exist_ok=True)
            links_path = hermes_tmp / "astakos_memory" / "owner-links.json"
            links_path.write_text(
                json.dumps({
                    "desktop": {"desk-actor": "alex"},
                    "telegram": {"tg-bob": "bob"},
                }),
                encoding="utf-8",
            )

            from agent.memory_manager import MemoryManager  # type: ignore
            from hermes_cli.plugins import (  # type: ignore
                _dispatch_pre_tool_call_hooks,
                get_plugin_manager,
                invoke_hook,
            )
            from plugins.memory import load_memory_provider  # type: ignore

            pm = get_plugin_manager()
            for hk in ("pre_tool_call", "subagent_start", "subagent_stop"):
                saved_hooks[hk] = list(pm._hooks.get(hk, []))
            pm.discover_and_load()

            parent_prov = load_memory_provider("astakos-memory", register_skills=False)
            self.assertIsNotNone(parent_prov)
            self.assertEqual(len(pm._hooks.get("pre_tool_call", [])), len(saved_hooks["pre_tool_call"]) + 1)
            self.assertEqual(len(pm._hooks.get("subagent_start", [])), len(saved_hooks["subagent_start"]) + 1)
            self.assertEqual(len(pm._hooks.get("subagent_stop", [])), len(saved_hooks["subagent_stop"]) + 1)

            parent_mgr = MemoryManager()
            managers.append(parent_mgr)
            parent_mgr.add_provider(parent_prov)
            parent_mgr.initialize_for_agent(
                session_id="native-parent-1",
                hermes_home=str(hermes_tmp),
                platform="desktop",
                gateway_session_key="agent:main:local:dm:desk-actor",
                user_id="",
                is_multiplexed=True,
                embedder=self.embedder,
                local_files_only=True,
                llm_fn=native_llm,
            )
            parent_mgr.on_turn_start(
                1,
                "Research dark roast coffee options",
                session_id="native-parent-1",
                author_id="desk-actor",
                caller_gsk="agent:main:local:dm:desk-actor",
                platform="desktop",
            )
            added = json.loads(parent_mgr.handle_tool_call("astakos_remember", {
                "content": "Alex prefers dark roast coffee in the morning",
                "entity": "Alex",
                "visibility": "user_private",
            }))
            self.assertEqual(added["status"], "added")
            rev_added = json.loads(parent_mgr.handle_tool_call("astakos_remember", {
                "content": "Revoked secret espresso recipe ZephyrNine",
                "visibility": "user_private",
            }))
            parent_mgr.handle_tool_call("astakos_revoke", {"fact_id": rev_added["id"]})
            tg_only = json.loads(parent_mgr.handle_tool_call("astakos_remember", {
                "content": "Telegram-only token note OrionSeven",
                "visibility": "user_private",
                "applicable_channel": "telegram",
            }))
            self.assertEqual(tg_only["status"], "added")

            # 1. Native pre_tool_call enriches delegate_task for authorized owner turn
            block_msg, mod_args = _dispatch_pre_tool_call_hooks(
                "delegate_task",
                {"tasks": [{"goal": "Prepare dark roast coffee briefing", "context": "Be brief."}]},
                session_id="native-parent-1",
                task_id="t-1",
                tool_call_id="tc-1",
            )
            self.assertIsNone(block_msg)
            self.assertIsNotNone(mod_args)
            injected_ctx = mod_args["tasks"][0]["context"]
            self.assertIn("<astakos-shared-memory", injected_ctx)
            self.assertIn("dark roast coffee", injected_ctx)
            self.assertNotIn("ZephyrNine", injected_ctx)
            self.assertNotIn("OrionSeven", injected_ctx)

            # Echoed shared-memory blocks are stripped before primary curation
            cleaned_echo, echo_changed = strip_injected_memory_blocks(injected_ctx)
            self.assertTrue(echo_changed)
            self.assertNotIn("dark roast coffee", cleaned_echo)
            self.assertIn("Be brief.", cleaned_echo)

            # 2. Child loads from the exact same plugin module namespace & borrows store/embedder
            invoke_hook(
                "subagent_start",
                parent_session_id="native-parent-1",
                child_session_id="native-child-1",
                child_role="leaf",
                child_goal="coffee",
            )
            child_prov = load_memory_provider("astakos-memory", register_skills=False)
            self.assertIs(type(child_prov), type(parent_prov))
            # No duplicate hook registration on repeated provider loads
            self.assertEqual(len(pm._hooks.get("pre_tool_call", [])), len(saved_hooks["pre_tool_call"]) + 1)

            child_mgr = MemoryManager()
            managers.append(child_mgr)
            child_mgr.add_provider(child_prov)
            child_mgr.initialize_for_agent(
                session_id="native-child-1",
                hermes_home=str(hermes_tmp),
                platform="subagent",
                agent_context="subagent",
                parent_session_id="native-parent-1",
                embedder=self.embedder,
                local_files_only=True,
            )
            self.assertIs(child_prov._store, parent_prov._store)
            self.assertIs(child_prov._embedder, parent_prov._embedder)
            self.assertFalse(child_prov._owns_store)
            self.assertFalse(child_prov._owns_embedder)

            # Real Hermes behavior: MemoryManager._fork_turn_hooks_suppressed() suppresses fork prefetch_all
            self.assertEqual(child_mgr.prefetch_all("dark roast coffee", session_id="native-child-1"), "")
            # Direct provider prefetch and on-demand read tools work read-only
            self.assertIn("dark roast coffee", child_prov.prefetch("dark roast coffee"))
            sr = json.loads(child_mgr.handle_tool_call("astakos_search", {"query": "coffee"}))
            self.assertEqual(sr["sources"]["bridge"], "restricted")
            self.assertTrue(any("dark roast coffee" in r["content"] for r in sr["results"]))
            rc = json.loads(child_mgr.handle_tool_call("astakos_recall", {"query": "coffee"}))
            self.assertTrue(any("dark roast coffee" in r["content"] for r in rc["results"]))
            self.assertFalse(any("ZephyrNine" in r["content"] or "OrionSeven" in r["content"] for r in rc["results"]))
            hist = json.loads(child_mgr.handle_tool_call("astakos_history", {"entity": "Alex"}))
            self.assertGreaterEqual(hist["count"], 1)
            stats = json.loads(child_mgr.handle_tool_call("astakos_stats", {}))
            self.assertEqual(stats["schema_version"], 3)

            # 3. Child cannot mutate memory or schedule reminders (linked-owner profile fails closed on missing_trusted_author first)
            for tool, args, expected_reason in [
                ("astakos_remember", {"content": "Worker mutation blocked"}, "missing_trusted_author"),
                ("astakos_forget", {"fact_id": added["id"]}, "missing_trusted_author"),
                ("astakos_revoke", {"fact_id": added["id"]}, "missing_trusted_author"),
                ("astakos_erase", {"fact_id": added["id"], "confirm": True}, "missing_trusted_author"),
                ("astakos_schedule_reminder", {"action": "create", "content": "x", "delay_seconds": 60, "title": "t"}, "read_only_non_primary_context"),
            ]:
                rej = json.loads(child_mgr.handle_tool_call(tool, args))
                self.assertEqual(rej["status"], "rejected", tool)
                self.assertEqual(rej["reason"], expected_reason, tool)

            # 4. Revocation on subagent_stop
            invoke_hook("subagent_stop", parent_session_id="native-parent-1", child_session_id="native-child-1")
            self.assertEqual(child_prov.prefetch("dark roast coffee"), "")
            self.assertEqual(json.loads(child_mgr.handle_tool_call("astakos_search", {"query": "coffee"}))["reason"], "verified_owner_required")

            # 5. Revocation on parent_mgr.on_delegation()
            child_prov2 = load_memory_provider("astakos-memory", register_skills=False)
            child_mgr2 = MemoryManager()
            managers.append(child_mgr2)
            child_mgr2.add_provider(child_prov2)
            child_mgr2.initialize_for_agent(
                session_id="native-child-2",
                hermes_home=str(hermes_tmp),
                platform="subagent",
                agent_context="subagent",
                parent_session_id="native-parent-1",
                embedder=self.embedder,
                local_files_only=True,
            )
            self.assertIn("dark roast coffee", child_prov2.prefetch("dark roast coffee"))
            parent_mgr.on_delegation("coffee", "Claim: worker changed preference", child_session_id="native-child-2")
            self.assertEqual(child_prov2.prefetch("dark roast coffee"), "")

            # 6. Revocation on live owner-links.json change & same-session scope change
            child_prov3 = load_memory_provider("astakos-memory", register_skills=False)
            child_mgr3 = MemoryManager()
            managers.append(child_mgr3)
            child_mgr3.add_provider(child_prov3)
            child_mgr3.initialize_for_agent(
                session_id="native-child-3",
                hermes_home=str(hermes_tmp),
                platform="subagent",
                agent_context="subagent",
                parent_session_id="native-parent-1",
                embedder=self.embedder,
                local_files_only=True,
            )
            self.assertIn("dark roast coffee", child_prov3.prefetch("dark roast coffee"))
            links_path.write_text(json.dumps({"telegram": {"tg-bob": "bob"}}), encoding="utf-8")
            self.assertEqual(child_prov3.prefetch("dark roast coffee"), "")
            # Switch same session to bob -> still revoked for alex's child
            parent_mgr.on_turn_start(
                2, "bob turn", session_id="native-parent-1",
                author_id="tg-bob", caller_gsk="agent:main:telegram:dm:tg-bob", platform="telegram",
            )
            self.assertEqual(child_prov3.prefetch("dark roast coffee"), "")

            # 7. Bob sees only Bob's facts, never Alex's OrionSeven; on_session_switch revokes Bob's child
            bob_added = json.loads(parent_mgr.handle_tool_call("astakos_remember", {
                "content": "Bob prefers green tea in the afternoon NovaEight",
                "visibility": "user_private",
            }))
            self.assertEqual(bob_added["status"], "added")
            bob_child = load_memory_provider("astakos-memory", register_skills=False)
            bob_mgr = MemoryManager()
            managers.append(bob_mgr)
            bob_mgr.add_provider(bob_child)
            bob_mgr.initialize_for_agent(
                session_id="native-child-bob",
                hermes_home=str(hermes_tmp),
                platform="subagent",
                agent_context="subagent",
                parent_session_id="native-parent-1",
                embedder=self.embedder,
                local_files_only=True,
            )
            self.assertIn("NovaEight", bob_child.prefetch("green tea NovaEight"))
            self.assertEqual(bob_child.prefetch("Telegram token OrionSeven"), "")
            parent_mgr.on_session_switch("native-parent-2")
            self.assertEqual(bob_child.prefetch("NovaEight"), "")

            # 8. Cross-profile and orphan workers fail closed
            orphan_prov = load_memory_provider("astakos-memory", register_skills=False)
            orphan_mgr = MemoryManager()
            managers.append(orphan_mgr)
            orphan_mgr.add_provider(orphan_prov)
            orphan_mgr.initialize_for_agent(
                session_id="native-orphan",
                hermes_home=str(hermes_tmp),
                platform="subagent",
                agent_context="subagent",
                parent_session_id="nonexistent-parent",
                embedder=self.embedder,
                local_files_only=True,
            )
            self.assertIsNone(orphan_prov._store)
            self.assertEqual(orphan_prov.prefetch("coffee"), "")
            self.assertEqual(
                json.loads(orphan_mgr.handle_tool_call("astakos_search", {"query": "coffee"}))["reason"],
                "verified_owner_required",
            )

            foreign_prov = load_memory_provider("astakos-memory", register_skills=False)
            foreign_mgr = MemoryManager()
            managers.append(foreign_mgr)
            foreign_mgr.add_provider(foreign_prov)
            foreign_mgr.initialize_for_agent(
                session_id="native-foreign",
                hermes_home=str(other_tmp),
                platform="subagent",
                agent_context="subagent",
                parent_session_id="native-parent-1",
                embedder=self.embedder,
                local_files_only=True,
            )
            self.assertIsNone(foreign_prov._store)
            self.assertEqual(foreign_prov.prefetch("coffee"), "")
            self.assertEqual(native_llm_calls, 0)
        finally:
            for mgr in reversed(managers):
                try:
                    mgr.shutdown_all()
                except Exception:
                    pass
            if pm is not None:
                for hk, orig in saved_hooks.items():
                    pm._hooks[hk] = orig
            for mod_name in list(sys.modules.keys()):
                if mod_name not in pre_modules and mod_name.startswith("_hermes_user_memory."):
                    sys.modules.pop(mod_name, None)
            if old_env is None:
                os.environ.pop("HERMES_HOME", None)
            else:
                os.environ["HERMES_HOME"] = old_env
            if added_ws and ws in sys.path:
                sys.path.remove(ws)
            shutil.rmtree(hermes_tmp, ignore_errors=True)
            shutil.rmtree(other_tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
