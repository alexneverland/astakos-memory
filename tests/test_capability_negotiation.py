"""Regression tests for capability-based Bridge compatibility negotiation in Memory."""

from contextlib import closing
import copy
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from astakos_memory.authz import AccessContext
from astakos_memory.diagnostics import (
    EXPECTED_BRIDGE_SCHEMA,
    EXPECTED_MEMORY_SCHEMA,
    collect_unified_diagnostics,
    inspect_bridge_capabilities,
)
from astakos_memory.lifecycle_review import BridgeLifecycleReader


def _valid_capabilities() -> dict:
    return {
        "contract_version": 1,
        "plugin": "astakos-followup-bridge",
        "schema": {
            "bridge_db": EXPECTED_BRIDGE_SCHEMA,
            "memory_db": EXPECTED_MEMORY_SCHEMA,
        },
        "capabilities": {
            "verified_dedup_safety": {
                "version": 1,
                "suppression_enforcement": True,
                "final_send_fencing": True,
                "lineage_budget_preservation": True,
            },
            "authoritative_policy_status": {
                "version": 1,
                "companion_entry": "astakos_followup_bridge.companion:Companion",
                "live_status_method": "live_status",
                "auto_signature_entry": "astakos_followup_bridge.candidates:_signature",
                "readonly_safe": True,
            },
        },
    }


def _create_bridge_db(db_path: Path, *, schema_version: str = "6") -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("CREATE TABLE cursor_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO cursor_meta VALUES ('schema_version', ?)", (schema_version,))
        conn.execute(
            "CREATE TABLE followups ("
            "id TEXT PRIMARY KEY, profile_id TEXT, owner_user_id TEXT, "
            "bound_fact_id TEXT, root_fact_id TEXT, status TEXT, "
            "lease_owner TEXT, lease_until_utc TEXT)"
        )
        conn.execute(
            "CREATE TABLE delivery_attempts (attempt_id TEXT PRIMARY KEY, followup_id TEXT, status TEXT)"
        )
        conn.execute(
            "CREATE TABLE followup_fact_links (followup_id TEXT, fact_id TEXT)"
        )
        conn.execute(
            "CREATE TABLE owner_delivery_reservations ("
            "profile_id TEXT, owner_user_id TEXT, status TEXT, "
            "lease_until_utc TEXT, followup_ids_json TEXT)"
        )


class TestBridgeCapabilityNegotiation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.plugin_dir = self.home / "plugins" / "astakos-followup-bridge"
        self.plugin_dir.mkdir(parents=True)
        self.manifest = self.plugin_dir / "plugin.yaml"
        self.caps_file = self.plugin_dir / "astakos_capabilities.json"
        self.bridge_db = self.home / "plugin-data" / "astakos-followup-bridge" / "bridge.db"
        _create_bridge_db(self.bridge_db)
        self.ctx = AccessContext(
            profile_id="prof-cap-test",
            user_id="owner-cap-test",
            origin_channel="desktop",
            verified_channel=True,
            is_profile_admin=True,
        )
        self.now = datetime(2027, 1, 2, 10, 0, tzinfo=timezone.utc)
        self.reader = BridgeLifecycleReader(self.home)

    def _write_plugin(self, version: str, *, caps: object = None, raw_caps: str | None = None, name: str = "astakos-followup-bridge") -> None:
        self.manifest.write_text(f'name: {name}\nversion: "{version}"\n', encoding="utf-8")
        if self.caps_file.is_symlink() or self.caps_file.exists():
            self.caps_file.unlink()
        if raw_caps is not None:
            self.caps_file.write_text(raw_caps, encoding="utf-8")
        elif caps is not None:
            self.caps_file.write_text(json.dumps(caps), encoding="utf-8")

    def test_future_bridge_releases_work_via_capability_contract(self):
        for future_ver in ("0.1.0-rc.13", "0.1.0-rc.99", "0.2.0"):
            with self.subTest(version=future_ver):
                self._write_plugin(future_ver, caps=_valid_capabilities())
                info = inspect_bridge_capabilities(self.home)
                self.assertTrue(info["compatible"], info)
                self.assertEqual(info["source"], "capability_manifest")
                self.assertEqual(info["reason"], "ok")
                self.assertEqual(info["contract_version"], 1)
                self.assertEqual(info["verified_dedup_safety_version"], 1)
                self.assertTrue(self.reader.verified_dedup_ready(self.ctx, ("f-1", "f-2"), now=self.now))

    def test_legacy_allowlist_fallback_applies_only_when_manifest_absent(self):
        for legacy_ok in ("0.1.0-rc.10", "0.1.0-rc.11", "0.1.0-rc.12"):
            with self.subTest(legacy_ok=legacy_ok):
                self._write_plugin(legacy_ok)
                info = inspect_bridge_capabilities(self.home)
                self.assertTrue(info["compatible"])
                self.assertEqual(info["source"], "legacy_version_allowlist")
                self.assertTrue(self.reader.verified_dedup_ready(self.ctx, ("f-1", "f-2"), now=self.now))

        for legacy_no in ("0.1.0-rc.8", "0.1.0-rc.9", "0.1.0-rc.13", "0.2.0", ""):
            with self.subTest(legacy_no=legacy_no):
                self._write_plugin(legacy_no)
                info = inspect_bridge_capabilities(self.home)
                self.assertFalse(info["compatible"])
                self.assertEqual(info["source"], "legacy_version_allowlist")
                self.assertFalse(self.reader.verified_dedup_ready(self.ctx, ("f-1", "f-2"), now=self.now))

    def test_malformed_or_incompatible_manifest_never_falls_back_to_legacy_allowlist(self):
        valid = _valid_capabilities()
        cases = [
            ("contract_v2", {**copy.deepcopy(valid), "contract_version": 2}),
            ("contract_bool", {**copy.deepcopy(valid), "contract_version": True}),
            ("wrong_plugin", {**copy.deepcopy(valid), "plugin": "other"}),
            ("bridge_schema_7", {**copy.deepcopy(valid), "schema": {"bridge_db": 7, "memory_db": 3}}),
            ("memory_schema_4", {**copy.deepcopy(valid), "schema": {"bridge_db": 6, "memory_db": 4}}),
            ("schema_bool", {**copy.deepcopy(valid), "schema": {"bridge_db": True, "memory_db": 3}}),
            ("missing_vd", {"contract_version": 1, "plugin": "astakos-followup-bridge", "schema": {"bridge_db": 6, "memory_db": 3}, "capabilities": {}}),
            ("vd_v2", {"contract_version": 1, "plugin": "astakos-followup-bridge", "schema": {"bridge_db": 6, "memory_db": 3}, "capabilities": {"verified_dedup_safety": {**valid["capabilities"]["verified_dedup_safety"], "version": 2}}}),
            ("vd_version_bool", {"contract_version": 1, "plugin": "astakos-followup-bridge", "schema": {"bridge_db": 6, "memory_db": 3}, "capabilities": {"verified_dedup_safety": {**valid["capabilities"]["verified_dedup_safety"], "version": True}}}),
            ("suppression_false", {"contract_version": 1, "plugin": "astakos-followup-bridge", "schema": {"bridge_db": 6, "memory_db": 3}, "capabilities": {"verified_dedup_safety": {**valid["capabilities"]["verified_dedup_safety"], "suppression_enforcement": False}}}),
            ("fencing_false", {"contract_version": 1, "plugin": "astakos-followup-bridge", "schema": {"bridge_db": 6, "memory_db": 3}, "capabilities": {"verified_dedup_safety": {**valid["capabilities"]["verified_dedup_safety"], "final_send_fencing": False}}}),
            ("lineage_false", {"contract_version": 1, "plugin": "astakos-followup-bridge", "schema": {"bridge_db": 6, "memory_db": 3}, "capabilities": {"verified_dedup_safety": {**valid["capabilities"]["verified_dedup_safety"], "lineage_budget_preservation": False}}}),
            ("list_payload", []),
        ]
        # Even when plugin.yaml declares legacy-compatible 0.1.0-rc.12, bad manifest MUST fail closed!
        for label, payload in cases:
            with self.subTest(case=label):
                self._write_plugin("0.1.0-rc.12", caps=payload)
                info = inspect_bridge_capabilities(self.home)
                self.assertFalse(info["compatible"], f"{label} bypassed validation: {info}")
                self.assertEqual(info["source"], "capability_manifest")
                self.assertFalse(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))

        for label, raw, expected_reasons in [
            ("invalid_json", "{not-json", {"malformed_capability_manifest"}),
            ("duplicate_keys", '{"contract_version": 1, "contract_version": 1}', {"malformed_capability_manifest"}),
            ("oversized", " " * 66000, {"capability_oversized"}),
            ("nan_const", '{"contract_version": NaN}', {"malformed_capability_manifest"}),
            ("deeply_nested_dict", ('{"a":' * 10000) + "1" + ("}" * 10000), {"malformed_capability_manifest"}),
            ("deeply_nested_list", ("[" * 10000) + ("]" * 10000), {"malformed_capability_manifest", "invalid_capability_payload"}),
        ]:
            with self.subTest(raw_case=label):
                self._write_plugin("0.1.0-rc.12", raw_caps=raw)
                info = inspect_bridge_capabilities(self.home)
                self.assertFalse(info["compatible"], f"{label} bypassed validation: {info}")
                self.assertEqual(info["source"], "capability_manifest")
                self.assertIn(info["reason"], expected_reasons, f"{label}: {info}")
                self.assertFalse(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))

    def test_symlinked_capabilities_manifest_fails_closed(self):
        outside = self.home / "outside.json"
        outside.write_text(json.dumps(_valid_capabilities()), encoding="utf-8")
        self._write_plugin("0.1.0-rc.12")
        try:
            os.symlink(outside, self.caps_file)
        except OSError:
            self.skipTest("symlink creation not permitted in this environment")
        info = inspect_bridge_capabilities(self.home)
        self.assertFalse(info["compatible"])
        self.assertEqual(info["reason"], "unsafe_capability_path")
        self.assertFalse(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))

    def test_capability_contract_never_bypasses_runtime_delivery_and_lease_checks(self):
        self._write_plugin("0.1.0-rc.13", caps=_valid_capabilities())
        self.assertFalse(self.reader.verified_dedup_ready(self.ctx, (), now=self.now))
        self.assertTrue(self.reader.verified_dedup_ready(self.ctx, ("f-1", "f-2"), now=self.now))

        # 1. Claimed attempt blocks
        with closing(sqlite3.connect(self.bridge_db)) as conn, conn:
            conn.execute(
                "INSERT INTO followups VALUES ('fu-1', ?, ?, 'f-1', 'f-1', 'active', '', '')",
                (self.ctx.profile_id, self.ctx.user_id),
            )
            conn.execute("INSERT INTO delivery_attempts VALUES ('att-1', 'fu-1', 'claimed')")
        self.assertFalse(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))

        # 2. Uncertain attempt blocks
        with closing(sqlite3.connect(self.bridge_db)) as conn, conn:
            conn.execute("UPDATE delivery_attempts SET status='uncertain' WHERE attempt_id='att-1'")
        self.assertFalse(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))

        # 3. Finalized 'sent' attempt with no lease allows
        with closing(sqlite3.connect(self.bridge_db)) as conn, conn:
            conn.execute("UPDATE delivery_attempts SET status='sent' WHERE attempt_id='att-1'")
        self.assertTrue(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))

        # 4. uncertain_sent follow-up status blocks
        with closing(sqlite3.connect(self.bridge_db)) as conn, conn:
            conn.execute("UPDATE followups SET status='uncertain_sent' WHERE id='fu-1'")
        self.assertFalse(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))

        # 5. Active lease blocks; expired lease allows; corrupt lease blocks
        future = (self.now + timedelta(minutes=5)).isoformat()
        past = (self.now - timedelta(minutes=5)).isoformat()
        with closing(sqlite3.connect(self.bridge_db)) as conn, conn:
            conn.execute("UPDATE followups SET status='active', lease_owner='w1', lease_until_utc=? WHERE id='fu-1'", (future,))
        self.assertFalse(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))
        with closing(sqlite3.connect(self.bridge_db)) as conn, conn:
            conn.execute("UPDATE followups SET lease_until_utc='not-a-timestamp' WHERE id='fu-1'")
        self.assertFalse(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))
        with closing(sqlite3.connect(self.bridge_db)) as conn, conn:
            conn.execute("UPDATE followups SET lease_until_utc=? WHERE id='fu-1'", (past,))
        self.assertTrue(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))

        # 6. Overlapping active/quarantined owner_delivery_reservations block; unrelated/expired allow
        with closing(sqlite3.connect(self.bridge_db)) as conn, conn:
            conn.execute(
                "INSERT INTO owner_delivery_reservations VALUES (?, ?, 'active', ?, ?)",
                (self.ctx.profile_id, self.ctx.user_id, future, json.dumps(["fu-other"])),
            )
        self.assertTrue(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))
        with closing(sqlite3.connect(self.bridge_db)) as conn, conn:
            conn.execute(
                "UPDATE owner_delivery_reservations SET followup_ids_json=?",
                (json.dumps(["fu-1"]),),
            )
        self.assertFalse(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))
        with closing(sqlite3.connect(self.bridge_db)) as conn, conn:
            conn.execute(
                "UPDATE owner_delivery_reservations SET status='quarantined', lease_until_utc=?",
                (past,),
            )
        self.assertFalse(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))
        with closing(sqlite3.connect(self.bridge_db)) as conn, conn:
            conn.execute("UPDATE owner_delivery_reservations SET status='active', lease_until_utc=?", (past,))
        self.assertTrue(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))

        # 7. Corrupt reservation JSON fails closed
        with closing(sqlite3.connect(self.bridge_db)) as conn, conn:
            conn.execute(
                "UPDATE owner_delivery_reservations SET status='quarantined', followup_ids_json='{bad'",
            )
        self.assertFalse(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))

        # 8. Unsupported DB schema fails closed
        with closing(sqlite3.connect(self.bridge_db)) as conn, conn:
            conn.execute("DELETE FROM owner_delivery_reservations")
            conn.execute("UPDATE cursor_meta SET value='5' WHERE key='schema_version'")
        self.assertFalse(self.reader.verified_dedup_ready(self.ctx, ("f-1",), now=self.now))

    def test_unified_diagnostics_exposes_capability_negotiation_without_pii(self):
        self._write_plugin("0.1.0-rc.13", caps=_valid_capabilities())
        diag = collect_unified_diagnostics(hermes_home=self.home)
        cap_info = diag["ecosystem"]["compatibility"]["bridge"]["capability_negotiation"]
        self.assertTrue(cap_info["compatible"])
        self.assertEqual(cap_info["source"], "capability_manifest")
        self.assertEqual(cap_info["bridge_version"], "0.1.0-rc.13")


if __name__ == "__main__":
    unittest.main()
