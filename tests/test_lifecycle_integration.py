"""Lifecycle regressions through the provider entry points and isolated installer."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from threading import Event
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext, canonical_profile_id
from astakos_memory.curator import CuratorConfig, invoke_hermes_aux_llm
from astakos_memory.lifecycle_review import (
    LifecycleReviewPolicy, LifecycleReviewer, detect_duplicate_candidates,
)
from astakos_memory.store import AstakosStore
from test_lifecycle_stage_a import _FakeEmbedder
from test_lifecycle_stage_c import _write_cron_jobs


INSTALLER = Path(__file__).resolve().parents[1] / "scripts" / "install_plugin.py"
MUTATING_SETTINGS = {
    "lifecycle_auto_archive_enabled": True, "lifecycle_agent_reconciliation_enabled": True,
    "lifecycle_duplicate_detection_enabled": True, "lifecycle_semantic_dedup_enabled": True,
    "dedup_resolution_mode": "flag_only",
}


class TestLifecycleIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.ctx = AccessContext(
            profile_id=canonical_profile_id(self.home), user_id="owner-1", session_id="s1",
        )
        self.db = self.home / "astakos_memory" / "astakos_memory.db"
        self.store = self.open_store()
        self.now = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)

    def open_store(self):
        store = AstakosStore(self.db, _FakeEmbedder(), profile_id=self.ctx.profile_id)
        self.addCleanup(store.close)
        return store

    def add(self, episode, content, *, created=None, entity="", date="2027-01-15", **fields):
        result = self.store.add_fact(
            content, ctx=self.ctx, entity=entity, visibility="user_private",
            verification_state="user_confirmed", now=created or self.now,
            structured_value={"followup_v1": {
                "category": "task", "status": "pending", "episode_key": episode,
                "start_at": date, **fields,
            }},
        )
        self.assertEqual(result["status"], "added")
        return result["id"]

    def config(self, settings):
        (self.db.parent / "config.json").write_text(json.dumps(settings), encoding="utf-8-sig")

    def initialize(self, *, llm=None, **kwargs):
        provider = AstakosMemoryProvider()
        provider._now = lambda: self.now
        self.addCleanup(provider.shutdown)
        provider.initialize(
            "s1", hermes_home=self.home, user_id=self.ctx.user_id, embedder=_FakeEmbedder(),
            llm_fn=llm, **kwargs,
        )
        return provider

    def install(self, *args):
        return subprocess.run(
            [sys.executable, str(INSTALLER), "--hermes-home", str(self.home), *args],
            text=True, capture_output=True, check=False,
        )

    def test_existing_flags_require_pause_then_authorized_turn_applies_them(self):
        stale = self.add("stale", "Inspect controller voltage.", date="2026-12-01",
                         created=self.now - timedelta(days=30), responsibility="agent")
        target = self.home / "plugins" / "astakos-memory"
        self.config({"lifecycle_review_enabled": True, **MUTATING_SETTINGS})
        blocked = self.install("--dry-run")
        self.assertEqual(blocked.returncode, 2, blocked.stderr)
        self.assertEqual(self.install().returncode, 2)
        self.assertFalse(target.exists())

        self.config({**MUTATING_SETTINGS, "lifecycle_review_enabled": False})
        self.assertEqual(self.install("--dry-run").returncode, 0)
        paused = self.initialize(llm=lambda *_: self.fail("unexpected LLM"))
        self.assertIsNone(self.store.get_followup_lifecycle_review(stale))
        paused.shutdown()
        dry = LifecycleReviewer(
            self.store, policy=LifecycleReviewPolicy(enable_auto_archive=True), clock=lambda: self.now,
        ).run_pass(self.ctx, dry_run=True, force=True)
        self.assertEqual(dry.archived_unconfirmed, 1)
        self.assertIsNotNone(self.store._active_fact_by_id(stale, self.ctx, now=self.now))

        # Default startup is diagnostic. Reactivation at the next due owner turn
        # honors both policy and the watermark left by that startup.
        self.config({})
        default = self.initialize(llm=lambda *_: self.fail("unexpected LLM"))
        self.assertIsNotNone(self.store.get_followup_lifecycle_review(stale))
        self.assertIsNotNone(self.store._active_fact_by_id(stale, self.ctx, now=self.now))
        default.shutdown()
        self.config({**MUTATING_SETTINGS, "lifecycle_semantic_dedup_enabled": False})
        active = self.initialize()
        self.assertIsNotNone(self.store._active_fact_by_id(stale, self.ctx, now=self.now))
        self.now += timedelta(hours=7)
        with patch.object(active._curator, "curate_turn", return_value={"status": "curated"}):
            active.sync_turn("Keep the weather note handy.", "Sure.", session_id="s1")
        self.assertIsNone(self.store._active_fact_by_id(stale, self.ctx, now=self.now))
        self.assertEqual(self.store.get_followup_lifecycle_review(stale)["disposition"], "archived_unconfirmed")

    def test_snapshot_preview_reads_original_scope_and_leaves_history_unchanged(self):
        self.now = datetime.now(timezone.utc)
        created = self.now - timedelta(days=60)
        item = self.add("dated", "Inspect controller voltage.", date=created.date().isoformat(),
                        created=created, responsibility="agent")
        with tempfile.TemporaryDirectory() as copied:
            preview = Path(copied)
            data = preview / "astakos_memory"
            data.mkdir()
            (data / "owner-links.json").write_text(
                json.dumps({"desktop": {"desktop-1": self.ctx.user_id}}), encoding="utf-8",
            )
            with closing(sqlite3.connect(self.db)) as original, closing(sqlite3.connect(data / self.db.name)) as clone:
                original.backup(clone)
            result = subprocess.run(
                [sys.executable, "-m", "astakos_memory.lifecycle_review", "--hermes-home", copied,
                 "--snapshot-original-home", str(self.home), "--preview-after-id", "", "--dry-run",
                 "--force", "--enable-auto-archive", "--preview-agent-reconciliation",
                 "--preview-duplicate-detection"],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["items_scanned"], 1)
            self.assertEqual(report["archived_unconfirmed"], 1)
            self.assertEqual(report["semantic_calls"], 0)
            with closing(sqlite3.connect(data / self.db.name)) as clone:
                row = clone.execute("SELECT status FROM facts WHERE id = ?", (item,)).fetchone()
                self.assertEqual(row, ("active",))
            self.assertIsNotNone(self.store._active_fact_by_id(item, self.ctx, now=self.now))

    def test_actual_hook_semantic_opt_in_and_flag_only(self):
        a = self.add("a", "Submit the signed annual membership form.", notification_title="Membership form")
        b = self.add("b", "Send the signed membership form to the registrar.", notification_title="Membership form")
        self.config({**MUTATING_SETTINGS, "lifecycle_semantic_dedup_enabled": True})
        calls = []

        def llm(system, prompt):
            pairs = json.loads(prompt.splitlines()[1])
            calls.append(pairs)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(set(pairs[0]["fact_a"]), {
                "id", "entity", "content", "status", "category", "responsibility", "episode_anchors",
            })
            return json.dumps({"pairs": [{
                "pair_index": 0, "classification": "same_episode_duplicate", "recommended_winner_id": a,
            }]})

        provider = self.initialize(llm=llm, platform="telegram", is_multiplexed=True)
        self.assertEqual(calls, [])
        provider.shutdown()
        disabled = self.initialize(llm=llm, lifecycle_semantic_dedup_enabled=False)
        self.assertEqual(calls, [])
        disabled.shutdown()

        self.now += timedelta(hours=7)
        self.initialize(llm=llm)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.store.get_followup_lifecycle_review(b)["duplicate_classification"], "same_episode_duplicate")
        for fid in (a, b):
            self.assertIsNotNone(self.store._active_fact_by_id(fid, self.ctx, now=self.now))

    def _verified_resolution_fixture(self, *, title="Weekend cleaning shift", date="2026-12-14",
                                     peer_date=None, peer_content=None, original_content=None, prepare=None):
        ancestor = self.add("fixture-shift-b", original_content or "Jordan planned to cover the weekend cleaning shift.",
                            entity="Jordan", date=date, notification_title=title)
        pending = self.add("fixture-shift-a", peer_content or "Jordan will cover the weekend cleaning shift.",
                           entity="Jordan", date=peer_date or date, notification_title=title)
        if prepare is not None:
            prepare(ancestor, pending)
        winner = self.store.update_fact(
            "The facility manager confirmed the work was done.", ctx=self.ctx, replaces_id=ancestor,
            expected_revision=1, entity="Facility manager", now=self.now,
            structured_value={"followup_v1": {
                "category": "task", "status": "completed", "episode_key": "fixture-shift-b",
                "responsibility": "owner", "start_at": "2026-12-30",
            }},
        )["id"]
        # Match the anonymized historical shape before episode anchors were preserved.
        terminal = self.store._active_fact_by_id(winner, self.ctx, now=self.now)
        envelope = terminal["structured_value"]["followup_v1"]
        envelope.pop("episode_anchors")
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("UPDATE facts SET structured_value_json = ? WHERE id = ?",
                         (json.dumps(terminal["structured_value"]), winner))
        return ancestor, pending, winner

    @staticmethod
    def _duplicate_verdict(*_):
        return '{"pairs":[{"pair_index":0,"classification":"same_episode_duplicate"}]}'

    def test_actual_hook_resolves_verified_shift_from_cache_and_preserves_history(self):
        ancestor, pending, winner = self._verified_resolution_fixture()
        initial = self.store._active_fact_by_id(winner, self.ctx, now=self.now)
        self.config(MUTATING_SETTINGS)
        semantic = Mock(side_effect=self._duplicate_verdict)
        self.initialize(llm=semantic).shutdown()
        semantic.assert_called_once()
        self.assertIsNotNone(self.store._active_fact_by_id(pending, self.ctx, now=self.now))

        self.now += timedelta(hours=7)
        self.config({**MUTATING_SETTINGS, "dedup_resolution_mode": "verified_auto"})
        self.initialize(llm=lambda *_: self.fail("cached result must not call a model")).shutdown()
        canonical = self.store._active_fact_by_id(winner, self.ctx, now=self.now)
        self.assertEqual(canonical["content"], initial["content"])
        self.assertEqual(canonical["merged_from"], [ancestor])
        envelope = canonical["structured_value"]["followup_v1"]
        self.assertEqual(envelope["status"], "completed")
        self.assertNotIn("acknowledged", envelope)
        self.assertEqual(set(envelope["dedup_lineage_episode_keys"]), {"fixture-shift-a", "fixture-shift-b"})
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute("SELECT status, superseded_by FROM facts WHERE id=?", (pending,)).fetchone(),
                             ("superseded", winner))
            self.assertEqual(conn.execute("SELECT status, superseded_by FROM facts WHERE id=?", (ancestor,)).fetchone(),
                             ("superseded", winner))
        self.assertEqual(self.store.get_lifecycle_meta()["lifecycle_dedup_daily_calls"], "1")

        result = self.store.erase_fact(pending, ctx=self.ctx, explicit_confirm=True, now=self.now)
        self.assertEqual(result["status"], "erased")
        current = self.store._active_fact_by_id(winner, self.ctx, now=self.now)["structured_value"]["followup_v1"]
        self.assertNotIn("fixture-shift-a", current["dedup_lineage_episode_keys"])
        self.assertTrue(current["notification_suppressed"])
        self.assertNotIn("acknowledged", current)
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM followup_dedup_decisions").fetchone()[0], 0)
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        self.assertEqual(self.install("--check-legacy-lifecycle-rollback").returncode, 2)
        revised = self.store.update_fact(
            "The facility manager confirmed that the work was done.", ctx=self.ctx, replaces_id=winner,
            expected_revision=self.store._active_fact_by_id(winner, self.ctx, now=self.now)["revision"],
            structured_value={"followup_v1": {
                "category": "task", "episode_key": "fixture-shift-b", "status": "completed",
                "notification_suppressed": False, "dedup_lineage_episode_keys": [],
            }},
            now=self.now,
        )
        self.assertEqual(revised["status"], "updated", revised)
        current = self.store._active_fact_by_id(revised["id"], self.ctx, now=self.now)["structured_value"]["followup_v1"]
        self.assertIs(current.get("notification_suppressed"), True)
        self.assertEqual(current["dedup_lineage_episode_keys"], ["fixture-shift-b"])


    @unittest.skipUnless(os.environ.get("ASTAKOS_VERIFIED_DEDUP_BRIDGE_SRC"),
                         "requires paired Bridge with the verified-dedup delivery fence")
    def test_paired_bridge_keeps_both_histories_and_denies_another_delivery(self):
        bridge_src = Path(os.environ["ASTAKOS_VERIFIED_DEDUP_BRIDGE_SRC"])
        sys.path.insert(0, str(bridge_src))
        self.addCleanup(sys.path.remove, str(bridge_src))
        from astakos_followup_bridge.companion import Companion
        from shutil import copy2

        actor = "99887766"
        (self.db.parent / "owner-links.json").write_text(
            json.dumps({"telegram": {actor: self.ctx.user_id}}), encoding="utf-8",
        )
        manifest = self.home / "plugins" / "astakos-followup-bridge" / "plugin.yaml"
        manifest.parent.mkdir(parents=True)
        copy2(bridge_src / "plugin.yaml", manifest)
        caps_src = bridge_src / "astakos_capabilities.json"
        if caps_src.is_file():
            copy2(caps_src, manifest.parent / "astakos_capabilities.json")
        bridge_db = self.home / "plugin-data" / "astakos-followup-bridge" / "bridge.db"
        bridge_db.parent.mkdir(parents=True)
        bridge = Companion.load(self.home, {
            "owner_id": self.ctx.user_id, "channel": "telegram", "recipient": actor, "language": "en",
            "cron_enabled": True, "timezone": "UTC", "quiet_start_hour": 23, "quiet_end_hour": 8,
        }.get)
        bctx = bridge.interactive_context("telegram", "dm", actor, f"agent:main:telegram:dm:{actor}", actor)
        enrollments = []

        def prepare(ancestor, pending):
            for fact in (ancestor, pending):
                item = bstore.create_followup(
                    ctx=bctx, fact_id=fact, title="Cleaning shift", trigger_kind="scheduled_recheck",
                    next_eval_at=self.now.isoformat(), delivery_channel="telegram", max_sends=4, now=self.now,
                )
                self.assertEqual(item["status"], "created", item)
                enrollments.append(item["id"])
                sent_at = (self.now - timedelta(hours=1)).isoformat()
                with bstore._conn:
                    bstore._conn.execute(
                        "UPDATE followups SET sends_count=1, last_sent_at_utc=? WHERE id=?", (sent_at, item["id"]),
                    )
                    bstore._conn.execute(
                        """INSERT INTO delivery_attempts
                           (attempt_id, followup_id, idempotency_key, bound_fact_id, bound_revision,
                            target_channel, status, message_id, created_at_utc, worker_id, lease_generation, target_recipient)
                           VALUES (?, ?, ?, ?, 1, 'telegram', 'sent', '101', ?, 'fixture', 1, ?)""",
                        (fact, item["id"], "idem-" + fact, fact, sent_at, "telegram:" + actor),
                    )

        def paired_pass(llm):
            provider = self.initialize(
                llm=llm, platform="telegram", is_multiplexed=True,
                gateway_session_key=f"agent:main:telegram:dm:{actor}",
            )
            with patch.object(provider._curator, "curate_turn", return_value={"status": "curated"}):
                provider.sync_turn("Check this note.", "Sure.", session_id="s1", turn_author={"id": actor})
            provider.shutdown()

        with bridge.open() as (bstore, reconciler, runner):
            _, pending, winner = self._verified_resolution_fixture(prepare=prepare)
            # One prior independent delivery is quarantined pending receipt verification.
            with bstore._conn:
                bstore._conn.execute("UPDATE followups SET status='uncertain_sent' WHERE id=?", (enrollments[1],))
            # The older installed contract (no capability manifest) must leave all pairs flagged.
            caps_dst = manifest.parent / "astakos_capabilities.json"
            had_caps = caps_dst.is_file()
            if had_caps:
                caps_dst.unlink()
            manifest.write_text('name: astakos-followup-bridge\nversion: "0.1.0-rc.9"\n', encoding="utf-8")
            self.config({**MUTATING_SETTINGS, "dedup_resolution_mode": "verified_auto"})
            paired_pass(self._duplicate_verdict)
            self.assertIsNotNone(self.store._active_fact_by_id(pending, self.ctx, now=self.now))

            # Even with a valid capability contract, quarantined uncertain_sent defers verified_auto.
            self.now += timedelta(hours=7)
            copy2(bridge_src / "plugin.yaml", manifest)
            if had_caps:
                copy2(bridge_src / "astakos_capabilities.json", caps_dst)
                from astakos_memory.diagnostics import inspect_bridge_capabilities
                self.assertEqual(inspect_bridge_capabilities(self.home)["source"], "capability_manifest")
            paired_pass(lambda *_: self.fail("cached result must not call a model"))
            self.assertIsNotNone(self.store._active_fact_by_id(pending, self.ctx, now=self.now))
            self.assertEqual(bstore.get_followup(enrollments[1], ctx=bctx)["status"], "uncertain_sent")

            # Once the quarantined delivery is resolved (no longer uncertain_sent), verified_auto proceeds.
            self.now += timedelta(hours=7)
            with bstore._conn:
                bstore._conn.execute("UPDATE followups SET status='active' WHERE id=?", (enrollments[1],))
            paired_pass(lambda *_: self.fail("cached result must not call a model"))
            self.assertIsNone(self.store._active_fact_by_id(pending, self.ctx, now=self.now))
            current = self.store._active_fact_by_id(winner, self.ctx, now=self.now)
            self.assertTrue(current["structured_value"]["followup_v1"]["notification_suppressed"])
            self.assertNotIn("acknowledged", current["structured_value"]["followup_v1"])

            for item in enrollments:
                reconciler.reconcile_followup(item, ctx=bctx, now=self.now)
                self.assertEqual(bstore.get_followup(item, ctx=bctx)["sends_count"], 1)
            self.assertEqual(runner.run_shadow(ctx=bctx, now=self.now).would_send_followup_ids, ())
            self.assertEqual(bstore._conn.execute(
                "SELECT COUNT(*) FROM delivery_attempts WHERE status='sent'",
            ).fetchone()[0], 2)
            result = bstore.create_followup(
                ctx=bctx, fact_id=winner, title="Do not rearm this episode", trigger_kind="scheduled_recheck",
                next_eval_at=self.now.isoformat(), delivery_channel="telegram", now=self.now,
            )
            self.assertEqual(result, {"status": "rejected", "reason": "source_notification_suppressed"})

    def test_verified_dedup_ready_bridge_version_gate(self):
        from astakos_memory.lifecycle_review import BridgeLifecycleReader

        manifest = self.home / "plugins" / "astakos-followup-bridge" / "plugin.yaml"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        bridge_db = self.home / "plugin-data" / "astakos-followup-bridge" / "bridge.db"
        bridge_db.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(bridge_db)) as conn, conn:
            conn.execute("CREATE TABLE cursor_meta (key TEXT PRIMARY KEY, value TEXT)")
            conn.execute("INSERT INTO cursor_meta VALUES ('schema_version', '6')")
            conn.execute(
                "CREATE TABLE followups (id TEXT PRIMARY KEY, profile_id TEXT, owner_user_id TEXT, "
                "bound_fact_id TEXT, root_fact_id TEXT, status TEXT DEFAULT 'active', "
                "lease_owner TEXT DEFAULT '', lease_until_utc TEXT DEFAULT '')"
            )
            conn.execute(
                "CREATE TABLE delivery_attempts (attempt_id TEXT PRIMARY KEY, followup_id TEXT, status TEXT)"
            )
            conn.execute(
                "CREATE TABLE followup_fact_links (followup_id TEXT, fact_id TEXT)"
            )

        reader = BridgeLifecycleReader(self.home)
        for supported in ("0.1.0-rc.10", "0.1.0-rc.11", "0.1.0-rc.12"):
            with self.subTest(supported=supported):
                manifest.write_text(f'name: astakos-followup-bridge\nversion: "{supported}"\n', encoding="utf-8")
                self.assertTrue(reader.verified_dedup_ready(self.ctx, ("f-1", "f-2")))

        for unsupported in ("0.1.0-rc.8", "0.1.0-rc.9", "0.1.0-rc.13", "0.1.0-rc.99", ""):
            with self.subTest(unsupported=unsupported):
                manifest.write_text(f'name: astakos-followup-bridge\nversion: "{unsupported}"\n', encoding="utf-8")
                self.assertFalse(reader.verified_dedup_ready(self.ctx, ("f-1", "f-2")))

        # Preserve existing safety checks on rc.12: claimed delivery or wrong schema must fail closed.
        manifest.write_text('name: astakos-followup-bridge\nversion: "0.1.0-rc.12"\n', encoding="utf-8")
        with closing(sqlite3.connect(bridge_db)) as conn, conn:
            conn.execute(
                "INSERT INTO followups VALUES ('fu-1', ?, ?, 'f-1', 'f-1', 'active', '', '')",
                (self.ctx.profile_id, self.ctx.user_id),
            )
            conn.execute("INSERT INTO delivery_attempts VALUES ('att-1', 'fu-1', 'claimed')")
        self.assertFalse(reader.verified_dedup_ready(self.ctx, ("f-1", "f-2")))
        with closing(sqlite3.connect(bridge_db)) as conn, conn:
            conn.execute("DELETE FROM delivery_attempts")
            conn.execute("UPDATE cursor_meta SET value = '5' WHERE key = 'schema_version'")
        self.assertFalse(reader.verified_dedup_ready(self.ctx, ("f-1", "f-2")))

    def test_verified_auto_abstains_on_conflict_and_pending_only(self):
        _, conflicted, winner = self._verified_resolution_fixture(
            title="Equipment collection", date="2026-12-14T09:00:00+00:00",
            peer_date="2026-12-14T10:00:00+00:00",
        )
        self.config({**MUTATING_SETTINGS, "dedup_resolution_mode": "verified_auto"})
        self.initialize(llm=self._duplicate_verdict).shutdown()
        self.assertIsNotNone(self.store._active_fact_by_id(conflicted, self.ctx, now=self.now))
        self.assertIsNotNone(self.store._active_fact_by_id(winner, self.ctx, now=self.now))
        self.assertEqual(self.store.get_followup_lifecycle_review(conflicted)["duplicate_classification"],
                         "same_episode_duplicate")

        date = "2026-12-29"
        pickup = self.add("stools-pickup", "Pick up the kitchen stools.", date=date,
                          notification_title="Kitchen stools", entity="Kitchen stools")
        withdrawal = self.add("stools-cash", "Withdraw cash for the kitchen stools.", date=date,
                              notification_title="Kitchen stools", entity="Kitchen stools")
        self.now += timedelta(hours=7)
        self.initialize(llm=self._duplicate_verdict).shutdown()
        for fact_id in (pickup, withdrawal):
            self.assertIsNotNone(self.store._active_fact_by_id(fact_id, self.ctx, now=self.now))

    def test_model_yes_does_not_merge_stools_pickup_and_cash_withdrawal(self):
        _, pickup, withdrawal = self._verified_resolution_fixture(
            title="Kitchen stools", original_content="Withdraw cash for the kitchen stools.",
            peer_content="Pick up the kitchen stools.",
        )
        self.config({**MUTATING_SETTINGS, "dedup_resolution_mode": "verified_auto"})
        verifier = Mock(side_effect=self._duplicate_verdict)
        self.initialize(llm=verifier).shutdown()
        verifier.assert_called_once()
        self.assertIsNotNone(self.store._active_fact_by_id(pickup, self.ctx, now=self.now))
        self.assertIsNotNone(self.store._active_fact_by_id(withdrawal, self.ctx, now=self.now))
        self.assertEqual(self.store.get_followup_lifecycle_review(pickup)["duplicate_classification"],
                         "same_episode_duplicate")

    def test_verified_auto_abstains_on_word_order_inversion_participant_swap_and_negation(self):
        cases = (
            (
                "Delivery handoff",
                "Jordan will deliver the documents to Morgan.",
                "Morgan will deliver the documents to Jordan.",
                True,
            ),
            (
                "Delivery handoff",
                "Jordan will deliver the documents to Morgan.",
                "Jordan will deliver the documents to Taylor.",
                True,
            ),
            (
                "Weekend cleaning shift",
                "Jordan will cover the weekend cleaning shift.",
                "Jordan will not cover the weekend cleaning shift.",
                False,  # Already rejected at Layer-1 before semantic verifier egress.
            ),
        )
        for idx, (title, orig_text, peer_text, expect_verifier_call) in enumerate(cases):
            with self.subTest(case=idx):
                self.tearDown()
                self.setUp()
                _, pending, winner = self._verified_resolution_fixture(
                    title=title,
                    original_content=orig_text,
                    peer_content=peer_text,
                )
                self.config({**MUTATING_SETTINGS, "dedup_resolution_mode": "verified_auto"})
                verifier = Mock(side_effect=self._duplicate_verdict)
                self.initialize(llm=verifier).shutdown()
                if expect_verifier_call:
                    verifier.assert_called_once()
                    self.assertEqual(
                        self.store.get_followup_lifecycle_review(pending)["duplicate_classification"],
                        "same_episode_duplicate",
                    )
                else:
                    verifier.assert_not_called()
                self.assertIsNotNone(self.store._active_fact_by_id(pending, self.ctx, now=self.now))
                self.assertIsNotNone(self.store._active_fact_by_id(winner, self.ctx, now=self.now))
                with closing(sqlite3.connect(self.db)) as conn:
                    self.assertEqual(
                        conn.execute("SELECT COUNT(*) FROM curator_log WHERE action='DEDUP_SUPERSEDE'").fetchone()[0],
                        0,
                    )

    def test_erasing_intermediate_canonical_revisions_preserves_duplicate_alias_cleanup(self):
        # Single intermediate: B -> W -> W2; erase W, then erase B -> W2 drops B's alias and stays suppressed.
        _, pending, winner = self._verified_resolution_fixture()
        self.config({**MUTATING_SETTINGS, "dedup_resolution_mode": "verified_auto"})
        self.initialize(llm=self._duplicate_verdict).shutdown()
        self.assertIsNone(self.store._active_fact_by_id(pending, self.ctx, now=self.now))

        w_rev = self.store._active_fact_by_id(winner, self.ctx, now=self.now)["revision"]
        w2 = self.store.update_fact(
            "The facility manager confirmed completion in writing.", ctx=self.ctx, replaces_id=winner,
            expected_revision=w_rev, now=self.now,
            structured_value={"followup_v1": {
                "category": "task", "episode_key": "fixture-shift-b", "status": "completed",
            }},
        )["id"]
        w2_before = self.store._active_fact_by_id(w2, self.ctx, now=self.now)
        self.assertIn("fixture-shift-a", w2_before["structured_value"]["followup_v1"]["dedup_lineage_episode_keys"])

        self.assertEqual(self.store.erase_fact(winner, ctx=self.ctx, explicit_confirm=True, now=self.now)["status"], "erased")
        self.assertEqual(self.store.erase_fact(pending, ctx=self.ctx, explicit_confirm=True, now=self.now)["status"], "erased")

        w2_after = self.store._active_fact_by_id(w2, self.ctx, now=self.now)
        fv2 = w2_after["structured_value"]["followup_v1"]
        self.assertNotIn("fixture-shift-a", fv2["dedup_lineage_episode_keys"])
        self.assertIs(fv2.get("notification_suppressed"), True)
        self.assertEqual(w2_after["revision"], w2_before["revision"] + 1)

        # Multi-hop intermediate: B -> W -> W1 -> W2; erase W then W1, then erase B.
        self.tearDown()
        self.setUp()
        _, b_id, w_id = self._verified_resolution_fixture()
        self.config({**MUTATING_SETTINGS, "dedup_resolution_mode": "verified_auto"})
        self.initialize(llm=self._duplicate_verdict).shutdown()
        w1_id = self.store.update_fact(
            "Facility manager confirmed the shift (note 1).", ctx=self.ctx, replaces_id=w_id,
            expected_revision=self.store._active_fact_by_id(w_id, self.ctx, now=self.now)["revision"],
            now=self.now,
            structured_value={"followup_v1": {
                "category": "task", "episode_key": "fixture-shift-b", "status": "completed",
            }},
        )["id"]
        w2_id = self.store.update_fact(
            "Facility manager confirmed the shift (note 2).", ctx=self.ctx, replaces_id=w1_id,
            expected_revision=self.store._active_fact_by_id(w1_id, self.ctx, now=self.now)["revision"],
            now=self.now,
            structured_value={"followup_v1": {
                "category": "task", "episode_key": "fixture-shift-b", "status": "completed",
            }},
        )["id"]
        self.assertEqual(self.store.erase_fact(w_id, ctx=self.ctx, explicit_confirm=True, now=self.now)["status"], "erased")
        self.assertEqual(self.store.erase_fact(w1_id, ctx=self.ctx, explicit_confirm=True, now=self.now)["status"], "erased")
        self.assertEqual(self.store.erase_fact(b_id, ctx=self.ctx, explicit_confirm=True, now=self.now)["status"], "erased")
        w2_mh = self.store._active_fact_by_id(w2_id, self.ctx, now=self.now)["structured_value"]["followup_v1"]
        self.assertNotIn("fixture-shift-a", w2_mh["dedup_lineage_episode_keys"])
        self.assertIs(w2_mh.get("notification_suppressed"), True)

    def test_verified_auto_honors_stale_revisions(self):
        _, pending, winner = self._verified_resolution_fixture()
        self.config({**MUTATING_SETTINGS, "dedup_resolution_mode": "verified_auto"})

        def concurrent_edit(*_):
            edited = self.store.update_fact(
                "Jordan is covering a different shift.", ctx=self.ctx, replaces_id=pending,
                expected_revision=1, now=self.now,
                structured_value={"followup_v1": {
                    "category": "task", "episode_key": "fixture-shift-a",
                    "status": "pending", "start_at": "2027-01-03",
                }},
            )
            self.assertEqual(edited["status"], "updated")
            return self._duplicate_verdict()

        self.initialize(llm=concurrent_edit).shutdown()
        self.assertIsNotNone(self.store._active_fact_by_id(winner, self.ctx, now=self.now))
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM followup_dedup_decisions").fetchone()[0], 0)
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM curator_log WHERE action='DEDUP_SUPERSEDE'",
            ).fetchone()[0], 0)

    def test_actual_hook_reconciles_verified_agent_receipt_only_when_enabled(self):
        item = self.add(
            "agent", "Generate the monthly health report.", created=self.now - timedelta(hours=2),
            responsibility="agent", status="scheduled", agent_execution_ref={
                "kind": "hermes_cron", "job_id": "job-fixture", "schedule_kind": "once",
                "completion_verifiable_by_job_ok": True,
            },
        )
        _write_cron_jobs(self.home, [{
            "id": "job-fixture", "state": "completed", "last_status": "ok",
            "last_run_at": (self.now - timedelta(minutes=10)).isoformat(),
        }])
        self.config({"lifecycle_agent_reconciliation_enabled": False})
        provider = self.initialize()
        fact = self.store._active_fact_by_id(item, self.ctx, now=self.now)
        self.assertEqual(fact["structured_value"]["followup_v1"]["status"], "scheduled")
        provider.shutdown()

        self.now += timedelta(hours=7)
        self.config({"lifecycle_agent_reconciliation_enabled": True})
        self.initialize()
        fact = self.store._active_fact_by_id(item, self.ctx, now=self.now)
        self.assertEqual(fact["structured_value"]["followup_v1"]["status"], "completed")
        self.assertEqual(fact["provenance_source"], "cron_receipt")

    def test_linked_turn_rechecks_owner_after_semantic_dispatch(self):
        a = self.add("a", "Reserve the training venue.", notification_title="Training venue")
        self.add("b", "Book the room for the training.", notification_title="Training venue")
        self.config(MUTATING_SETTINGS)
        links = self.db.parent / "owner-links.json"
        actor = "99887766"
        links.write_text(json.dumps({"telegram": {actor: self.ctx.user_id}}), encoding="utf-8")
        calls = []

        def llm(*_):
            calls.append(1)
            links.write_text(json.dumps({"telegram": {actor: "other-owner"}}), encoding="utf-8")
            return '{"pairs":[{"pair_index":0,"classification":"same_episode_duplicate"}]}'

        provider = self.initialize(
            llm=llm, platform="telegram", is_multiplexed=True,
            gateway_session_key=f"agent:main:telegram:dm:{actor}",
        )
        with patch.object(provider._curator, "curate_turn", return_value={"status": "curated"}):
            provider.sync_turn("Check this note.", "Sure.", session_id="s1", turn_author={"id": "11223344"})
            self.assertEqual(len(calls), 0)
            provider.sync_turn("Check this note.", "Sure.", session_id="s1", turn_author={"id": actor})
        self.assertEqual(len(calls), 1)
        self.assertIsNone(self.store.get_followup_lifecycle_review(a))
        self.assertEqual(self.store.get_lifecycle_meta()["lifecycle_dedup_daily_calls"], "1")

    def test_revision_lineage_recovers_anonymized_shift_ignores_completion_date(self):
        # Shape of the historical case: two dated assertions match, then one
        # terminal revision changes the entity/content and drops all scheduling.
        old = self.now - timedelta(days=18)
        pending = self.add("shift-a", "Jordan will cover the weekend cleaning shift.",
                           created=old, date="2026-12-14", notification_title="Weekend cleaning shift")
        ancestor = self.add("shift-b", "Jordan plans to cover a weekend cleaning shift.",
                            created=old, date="2026-12-14", notification_title="Weekend cleaning shift")
        next_shift = self.add("shift-next", "Jordan will cover the following weekend cleaning shift.",
                              date="2026-12-21", notification_title="Weekend cleaning shift")
        result = self.store.update_fact(
            "The facility manager confirmed the work was done.", ctx=self.ctx, replaces_id=ancestor,
            expected_revision=1, entity="Facility manager", now=self.now,
            structured_value={"followup_v1": {
                "category": "task", "status": "completed", "episode_key": "shift-b",
                "responsibility": "owner", "start_at": "2026-12-30",
             }},
        )
        self.assertEqual(result["status"], "updated", result)
        terminal = self.store._active_fact_by_id(result["id"], self.ctx, now=self.now)
        envelope = terminal["structured_value"]["followup_v1"]
        self.assertEqual(envelope["episode_anchors"], {"start_at": "2026-12-14"})
        self.assertNotIn("start_at", envelope)
        policy = LifecycleReviewPolicy(enable_duplicate_detection=True)

        def peers():
            source = self.store._active_fact_by_id(pending, self.ctx, now=self.now)
            return {
                pair.fact_b["id"]: pair for pair in detect_duplicate_candidates(self.store, self.ctx, [source], policy=policy)
            }

        self.assertEqual(peers()[terminal["id"]].origin_b["id"], ancestor)
        self.assertNotIn(next_shift, peers())
        # Reproduce the legacy terminal envelope, then a conflicting retained date.
        for saved in (None, {"start_at": "2026-12-30"}):
            if saved is None:
                envelope.pop("episode_anchors")
            else:
                envelope["episode_anchors"] = saved
            with closing(sqlite3.connect(self.db)) as conn:
                conn.execute("UPDATE facts SET structured_value_json = ? WHERE id = ?",
                             (json.dumps(terminal["structured_value"]), terminal["id"]))
                conn.commit()
            self.assertEqual(terminal["id"] in peers(), saved is None)
        with closing(sqlite3.connect(self.db)) as conn:
            envelope.pop("episode_anchors")
            conn.execute("UPDATE facts SET structured_value_json = ?, merged_from_json = ? WHERE id = ?",
                         (json.dumps(terminal["structured_value"]), json.dumps([ancestor, pending]), terminal["id"]))
            conn.commit()
        self.assertNotIn(terminal["id"], peers())
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute("UPDATE facts SET merged_from_json = ? WHERE id = ?", (json.dumps([ancestor]), terminal["id"]))
            conn.execute("UPDATE facts SET status = 'revoked' WHERE id = ?", (ancestor,))
            conn.commit()
        self.assertNotIn(terminal["id"], peers())

    def test_duplicate_detection_keeps_older_paginated_targets(self):
        older = self.add("older", "Schedule service for the generator.",
                         created=self.now - timedelta(days=1), notification_title="Generator service")
        peer = self.add("recent", "Arrange the generator service.", notification_title="Generator service")
        for index in range(250):
            self.add(f"other-{index}", f"Record routine task {index}.",
                     created=self.now - timedelta(hours=1), date="2027-01-30")
        target = self.store._active_fact_by_id(older, self.ctx, now=self.now)
        pairs = detect_duplicate_candidates(
            self.store, self.ctx, [target], policy=LifecycleReviewPolicy(enable_duplicate_detection=True),
        )
        self.assertIn(peer, {pair.fact_b["id"] for pair in pairs})

    def test_semantic_egress_does_not_lock_writes_and_stale_result_is_discarded(self):
        first = self.add("a", "Book the annual service visit.", notification_title="Annual service")
        second = self.add("b", "Arrange the annual service visit.", notification_title="Annual service")
        started, released = Event(), Event()
        other_store = self.open_store()

        def llm(*_):
            started.set()
            self.assertTrue(released.wait(5))
            return '{"pairs":[{"pair_index":0,"classification":"same_episode_duplicate"}]}'

        def run(store, *, dry_run=False):
            return LifecycleReviewer(
                store, policy=LifecycleReviewPolicy(enable_duplicate_detection=True, semantic_dedup_enabled=True),
                dedup_llm_fn=llm, clock=lambda: self.now,
            ).run_pass(self.ctx, force=True, dry_run=dry_run)

        self.assertEqual(run(self.store, dry_run=True).semantic_calls, 0)
        self.assertFalse(started.is_set())
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run, self.store)
            try:
                self.assertTrue(started.wait(5))
                self.assertTrue(run(other_store).skipped_not_due)
                result = other_store.update_fact(
                    "The annual service visit is cancelled.", ctx=self.ctx, replaces_id=second,
                    expected_revision=1, now=self.now, structured_value={"followup_v1": {"status": "cancelled"}},
                )
                self.assertEqual(result["status"], "updated", result)
            finally:
                released.set()
            self.assertEqual(future.result(timeout=5).semantic_calls, 1)
        self.assertFalse(self.store.get_followup_lifecycle_review(first)["duplicate_classification"])
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM followup_dedup_decisions").fetchone()[0], 0)
        self.assertEqual(self.store.get_lifecycle_meta()["lifecycle_dedup_daily_calls"], "1")

    def test_verified_distinct_pair_clears_previous_flags_after_unchanged_review(self):
        a = self.add("a", "Check the annual intake classification.", notification_title="Intake review")
        b = self.add("b", "Check the annual intake schedule.", notification_title="Intake review")
        policy = LifecycleReviewPolicy(enable_duplicate_detection=True, semantic_dedup_enabled=True)
        LifecycleReviewer(self.store, policy=policy, clock=lambda: self.now).run_pass(self.ctx, force=True)
        first = self.store.get_followup_lifecycle_review(a)
        self.assertEqual(first["duplicate_peer_id"], b)
        report = LifecycleReviewer(
            self.store, policy=policy, clock=lambda: self.now,
            dedup_llm_fn=lambda *_: '{"pairs":[{"pair_index":0,"classification":"distinct_actions"}]}',
        ).run_pass(self.ctx, force=True)
        self.assertEqual(report.semantic_calls, 1)
        for fid in (a, b):
            self.assertFalse(self.store.get_followup_lifecycle_review(fid)["duplicate_peer_id"])

    def test_budget_persists_across_reopened_stores_and_provider_failures(self):
        hourly = self.now
        probes = []

        def fail(*_):
            probes.append(1)
            raise TimeoutError

        for index in range(5):
            self.now = hourly + timedelta(hours=index if index < 4 else 24)
            due = f"2027-01-{index + 10:02d}"
            self.add(f"a-{index}", f"First intake record {index}.", date=due, notification_title="Intake")
            self.add(f"b-{index}", f"Second intake record {index}.", date=due, notification_title="Intake")
            other = self.open_store()
            try:
                result = LifecycleReviewer(
                    other, policy=LifecycleReviewPolicy(enable_duplicate_detection=True, semantic_dedup_enabled=True),
                    dedup_llm_fn=fail, clock=lambda: self.now,
                ).run_pass(self.ctx, force=True)
            finally:
                other.close()
            self.assertEqual(result.semantic_calls, 0 if index == 3 else 1)
        self.assertEqual(len(probes), 4)

    def test_legacy_rollback_gate_does_not_modify_database(self):
        self.add("ordinary", "Check the workshop.", acknowledged=True)
        self.store.close()
        allowed = self.install("--check-legacy-lifecycle-rollback")
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.store = self.open_store()
        self.add("held", "Check the studio.", notification_suppressed=True)
        self.add("lineage", "Check the shop.", dedup_lineage_episode_keys=["old-episode"])
        self.store.close()

        before = hashlib.sha256(self.db.read_bytes()).digest()
        blocked = self.install("--check-legacy-lifecycle-rollback")
        self.assertEqual(blocked.returncode, 2, blocked.stderr)
        self.assertEqual(json.loads(blocked.stdout), {"legacy_rollback_allowed": False, "blocking_records": 2})
        self.assertEqual(hashlib.sha256(self.db.read_bytes()).digest(), before)

    def test_single_dispatch_fallback_is_pre_egress_only(self):
        attempts = []

        def dispatch(**kwargs):
            attempts.append(kwargs)
            raise TimeoutError

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=dispatch)),
            _hermes_aux_effective_provider="fixture-provider",
        )
        config = CuratorConfig(provider="preferred-provider", model="preferred-model", allow_fallback=True)
        auxiliary = ModuleType("agent.auxiliary_client")
        auxiliary.call_llm = Mock()
        auxiliary.extract_content_or_reasoning = Mock()
        auxiliary.resolve_provider_client = Mock(side_effect=[(None, None), (client, "fixture-model")])
        with patch.dict(sys.modules, {"agent.auxiliary_client": auxiliary}):
            text, meta = invoke_hermes_aux_llm("test", "synthetic input", config=config, single_dispatch=True)
        self.assertIsNone(text)
        self.assertEqual(meta["provider"], "fixture-provider")
        self.assertEqual([call.args[0] for call in auxiliary.resolve_provider_client.call_args_list], ["preferred-provider", "auto"])
        self.assertEqual(len(attempts), 1)
        auxiliary.call_llm.assert_not_called()

    def test_single_dispatch_auto_passes_explicit_model_to_hermes(self):
        dispatch = Mock(return_value=object())
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=dispatch)),
            _hermes_aux_effective_provider="fixture-provider",
        )
        auxiliary = ModuleType("agent.auxiliary_client")
        auxiliary.call_llm = Mock()
        auxiliary.extract_content_or_reasoning = Mock(return_value="fixture result")
        auxiliary.resolve_provider_client = Mock(return_value=(client, "configured-model"))
        config = CuratorConfig(provider="auto", model="configured-model", allow_fallback=True)
        with patch.dict(sys.modules, {"agent.auxiliary_client": auxiliary}):
            text, meta = invoke_hermes_aux_llm("test", "synthetic input", config=config, single_dispatch=True)
        auxiliary.resolve_provider_client.assert_called_once_with("auto", model="configured-model", task="compression")
        dispatch.assert_called_once()
        self.assertEqual(dispatch.call_args.kwargs["model"], "configured-model")
        self.assertEqual(text, "fixture result")
        self.assertEqual(meta["provider"], "fixture-provider")
        auxiliary.call_llm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
