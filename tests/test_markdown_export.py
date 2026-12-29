"""Offline regression and security tests for Phase 3.2 Markdown / Obsidian export."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import unittest
from unittest.mock import patch
import tempfile

from astakos_memory.authz import AccessContext, canonical_profile_id
from astakos_memory.markdown_export import (
    ExportAuthorizationError,
    ExportDestinationError,
    _note_stem,
    _safe_slug,
    _win_current_user_sid,
    _win_read_dacl_sddl,
    _win_set_private_dacl,
    _win_verify_private_dacl_sddl,
    export_markdown,
    main as export_main,
    resolve_export_scope,
)
from astakos_memory.store import AstakosStore
from scripts.install_plugin import PLUGIN_FILES


class _DetEmbedder:
    model_name = "synthetic-det-v1"
    dim = 16

    def __init__(self) -> None:
        self._vectors: dict[str, list[float]] = {}

    def embed(self, text: str) -> list[float]:
        key = str(text or "")
        if key not in self._vectors:
            idx = len(self._vectors) % self.dim
            vec = [0.0] * self.dim
            vec[idx] = 1.0
            self._vectors[key] = vec
        return list(self._vectors[key])

    def embed_documents(self, texts):
        return [self.embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed(text)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = _sha256_file(p)
    return out


class MarkdownExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="astakos_md_exp_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.home = self.root / "hermes_home"
        self.data_dir = self.home / "astakos_memory"
        self.data_dir.mkdir(parents=True)
        self.db_path = self.data_dir / "astakos_memory.db"
        self.profile_id = canonical_profile_id(self.home)
        self.owner = "owner-alpha-1"
        self.foreign_owner = "owner-beta-9"
        self.as_of = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
        self._write_links({
            "desktop": {"local": self.owner},
            "telegram": {"tg-100": self.owner},
        })
        self._seed_db()

    def _write_links(self, payload: object) -> Path:
        path = self.data_dir / "owner-links.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def _seed_db(self) -> None:
        store = AstakosStore(self.db_path, _DetEmbedder(), profile_id=self.profile_id)
        try:
            ctx_desktop = AccessContext(
                profile_id=self.profile_id, user_id=self.owner, verified_channel="desktop", session_id="s1"
            )
            ctx_tg = AccessContext(
                profile_id=self.profile_id, user_id=self.owner, verified_channel="telegram", session_id="s2"
            )
            ctx_foreign = AccessContext(
                profile_id=self.profile_id, user_id=self.foreign_owner, verified_channel="desktop", session_id="s3"
            )

            # 1. Active channel-neutral Greek + emoji + relationship
            r1 = store.add_fact(
                "Το σύστημα Vortex φιλοξενείται στον Atlas στην Αθήνα 🚀.",
                ctx=ctx_desktop,
                entity="Vortex",
                attribute="host",
                slot_key="vortex.host",
                domain="infrastructure",
                now=datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc),
            )
            self.assertEqual(r1["status"], "added", r1)
            self.f_active_el = r1["id"]

            # 2. Active Greeklish + negated relationship
            r2 = store.add_fact(
                "To Juniper den trexei pia sto Elm.",
                ctx=ctx_desktop,
                entity="Juniper",
                attribute="runtime",
                memory_type="relationship",
                domain="deployments",
                now=datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc),
            )
            self.assertEqual(r2["status"], "added", r2)
            self.f_active_grl = r2["id"]

            # 3. Telegram channel-restricted fact (same owner)
            r_tg = store.add_fact(
                "TELEGRAM_ONLY_NOTE_FOR_ALPHA",
                ctx=ctx_tg,
                entity="TgBox",
                attribute="note",
                domain="messaging",
                applicable_channel="telegram",
                now=datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc),
            )
            self.f_tg = r_tg["id"]

            # 4. Session-private fact -> MUST NEVER EXPORT
            r_sess = store.add_fact(
                "SESSION_PRIVATE_SENTINEL_NEVER_EXPORT",
                ctx=ctx_desktop,
                visibility="session",
                session_id="s1",
                entity="SessEnt",
                now=datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc),
            )
            self.f_sess = r_sess["id"]

            # 5. Foreign owner fact -> MUST NEVER EXPORT
            r_for = store.add_fact(
                "FOREIGN_OWNER_SENTINEL_NEVER_EXPORT",
                ctx=ctx_foreign,
                entity="ForeignEnt",
                now=datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc),
            )
            self.f_foreign = r_for["id"]

            # 6. Expired fact (excluded by default, included with --include-historical)
            r_exp = store.add_fact(
                "EXPIRED_MAINTENANCE_WINDOW_NOTE",
                ctx=ctx_desktop,
                entity="Beacon",
                attribute="maintenance",
                memory_type="temporary_state",
                domain="ops",
                valid_until="2026-12-25T10:00:00+00:00",
                now=datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc),
            )
            self.f_expired = r_exp["id"]

            # 7. Future-valid fact
            r_fut = store.add_fact(
                "FUTURE_MIGRATION_WINDOW_NOTE",
                ctx=ctx_desktop,
                entity="Aurora",
                attribute="migration",
                memory_type="event",
                domain="ops",
                now=datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc),
            )
            self.f_future = r_fut["id"]

            # 8. Superseded + active replacement chain
            r_old = store.add_fact(
                "SUPERSEDED_VORTEX_OLD_HOST_ORION",
                ctx=ctx_desktop,
                entity="VortexOld",
                attribute="host",
                domain="infrastructure",
                now=datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc),
            )
            self.f_sup = r_old["id"]

            # 9. Forgotten fact -> MUST NEVER EXPORT even with --include-historical
            r_forg = store.add_fact(
                "FORGOTTEN_SECRET_SENTINEL_NEVER_EXPORT",
                ctx=ctx_desktop,
                entity="ForgEnt",
                now=datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc),
            )
            self.assertEqual(r_forg["status"], "added", r_forg)
            self.f_forgotten = r_forg["id"]
            f_res = store.forget_fact(self.f_forgotten, ctx=ctx_desktop, now=self.as_of)
            self.assertTrue(f_res)

            # 10. Revoked fact -> MUST NEVER EXPORT even with --include-historical
            r_rev = store.add_fact(
                "REVOKED_SECRET_SENTINEL_NEVER_EXPORT",
                ctx=ctx_desktop,
                entity="RevEnt",
                now=datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc),
            )
            self.assertEqual(r_rev["status"], "added", r_rev)
            self.f_revoked = r_rev["id"]
            rv_res = store.revoke_fact(self.f_revoked, ctx=ctx_desktop, now=self.as_of)
            self.assertEqual(rv_res["status"], "revoked", rv_res)

            # Direct DB rows for edge-case testing (other profile, secret/private in DB,
            # structured followup_v1 scheduling data, malicious entity/content, slug collision,
            # invalid timestamp, superseded/merged links to hidden rows, forgotten/expired rels).
            now_iso = "2026-12-20T10:00:00+00:00"
            conn = store._conn
            conn.execute(
                "UPDATE facts SET valid_from = ? WHERE id = ?",
                ("2027-01-05T10:00:00+00:00", self.f_future),
            )
            conn.execute(
                "UPDATE facts SET status = 'superseded', superseded_by = ?, "
                "superseded_by_ids_json = ?, merged_from_json = ? WHERE id = ?",
                (
                    self.f_active_el,
                    json.dumps([self.f_active_el, self.f_forgotten, self.f_tg]),
                    json.dumps([self.f_expired, self.f_foreign]),
                    self.f_sup,
                ),
            )
            # Bridge followup_v1 scheduling data inside structured_value_json MUST NOT leak.
            conn.execute(
                "UPDATE facts SET structured_value_json = ? WHERE id = ?",
                (json.dumps({"followup_v1": {"episode_key": "BRIDGE_EPISODE_SENTINEL", "check_at": "2027-01-01T10:00:00+00:00"}}), self.f_active_el),
            )
            # Other profile fact
            conn.execute(
                "INSERT INTO facts (id,profile_id,owner_user_id,visibility,scope,session_id,"
                "entity,content,content_folded,status,valid_from,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("f-other-profile", "other-profile-id", self.owner, "user_private", "global", "",
                 "OtherProf", "OTHER_PROFILE_SENTINEL", "other_profile_sentinel", "active", now_iso, now_iso, now_iso),
            )
            # Secret leaked directly in DB row -> export must screen & exclude fail-closed.
            conn.execute(
                "INSERT INTO facts (id,profile_id,owner_user_id,visibility,scope,session_id,"
                "entity,content,content_folded,status,valid_from,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("f-db-secret", self.profile_id, self.owner, "user_private", "global", "",
                 "LeakEnt", "api_key = sk-proj-1234567890abcdefghijklmnop", "leak", "active", now_iso, now_iso, now_iso),
            )
            # Private marker leaked directly in DB row -> export must screen & exclude fail-closed.
            conn.execute(
                "INSERT INTO facts (id,profile_id,owner_user_id,visibility,scope,session_id,"
                "entity,content,content_folded,status,valid_from,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("f-db-private", self.profile_id, self.owner, "user_private", "global", "",
                 "PrivEnt", "Normal text <private>PRIVATE_MARKER_SENTINEL</private>", "priv", "active", now_iso, now_iso, now_iso),
            )
            # Invalid timestamp row
            conn.execute(
                "INSERT INTO facts (id,profile_id,owner_user_id,visibility,scope,session_id,"
                "entity,content,content_folded,status,valid_from,valid_until,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("f-invalid-ts", self.profile_id, self.owner, "user_private", "global", "",
                 "BadTs", "INVALID_TS_NOTE_SENTINEL", "badts", "active", now_iso, "not-a-date", now_iso, now_iso),
            )
            # Malicious filename / Markdown / YAML injection fact
            conn.execute(
                "INSERT INTO facts (id,profile_id,owner_user_id,visibility,scope,session_id,"
                "entity,attribute,domain,content,content_folded,status,valid_from,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("f-malicious", self.profile_id, self.owner, "user_private", "global", "",
                 "../../etc/passwd", "CON", "a/b", "Text with [[Injected|Link]] and\n---\nfake: true\n# Heading",
                 "malicious", "active", now_iso, now_iso, now_iso),
            )
            # Collision pair: "Atlas" vs "atlas"
            conn.execute(
                "INSERT INTO facts (id,profile_id,owner_user_id,visibility,scope,session_id,"
                "entity,attribute,domain,content,content_folded,status,valid_from,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("f-coll-1", self.profile_id, self.owner, "user_private", "global", "",
                 "a/b", "key", "ops", "Collision note one.", "collision note one", "active", now_iso, now_iso, now_iso),
            )
            conn.execute(
                "INSERT INTO facts (id,profile_id,owner_user_id,visibility,scope,session_id,"
                "entity,attribute,domain,content,content_folded,status,valid_from,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("f-coll-2", self.profile_id, self.owner, "user_private", "global", "",
                 "a:b", "key", "ops", "Collision note two.", "collision note two", "active", now_iso, now_iso, now_iso),
            )
            # Authorized positive & negated relationships + forbidden / expired relationships
            rel_rows = [
                ("r-pos", self.profile_id, "e-vortex", "Vortex", "hosted_on", "e-atlas", "Atlas",
                 self.f_active_el, 0.95, "positive", "active", now_iso, None,
                 "user_private", "", self.owner, None, now_iso, now_iso),
                ("r-neg", self.profile_id, "e-juniper", "Juniper", "runs_on", "e-elm", "Elm",
                 self.f_active_grl, 0.91, "negated", "active", now_iso, None,
                 "user_private", "", self.owner, None, now_iso, now_iso),
                ("r-forg", self.profile_id, "e-f", "ForgEnt", "knows", "e-a", "Atlas",
                 self.f_forgotten, 0.9, "positive", "active", now_iso, None,
                 "user_private", "", self.owner, None, now_iso, now_iso),
                ("r-exp", self.profile_id, "e-b", "Beacon", "uses", "e-a", "Atlas",
                 self.f_expired, 0.8, "positive", "active", "2026-12-18T10:00:00+00:00", "2026-12-25T10:00:00+00:00",
                 "user_private", "", self.owner, None, now_iso, now_iso),
            ]
            conn.executemany(
                "INSERT INTO entity_relationships (id,profile_id,subject_entity_id,subject_name,predicate,"
                "object_entity_id,object_name,source_fact_id,confidence,polarity,status,valid_from,valid_until,"
                "visibility,session_id,owner_user_id,applicable_channel,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                rel_rows,
            )
            # Fact feedback with last_feedback_by that MUST NEVER appear anywhere
            conn.execute(
                "INSERT INTO fact_feedback (fact_id,profile_id,helpful_count,irrelevant_count,"
                "last_feedback_kind,last_feedback_at,last_feedback_by) VALUES (?,?,?,?,?,?,?)",
                (self.f_active_el, self.profile_id, 2, 0, "helpful", now_iso, "FEEDBACK_ACTOR_SENTINEL"),
            )
            conn.commit()
        finally:
            store.close()

    def test_installer_includes_markdown_export_module(self) -> None:
        self.assertIn("markdown_export.py", PLUGIN_FILES)

    def test_default_neutral_export_isolation_redaction_and_db_hash_unchanged(self) -> None:
        out = self.root / "export_neutral"
        db_before = _sha256_file(self.db_path)

        report = export_markdown(
            hermes_home=self.home,
            output_dir=out,
            owner_id=self.owner,
            channel_scope="neutral",
            include_historical=False,
            as_of=self.as_of,
        )
        self.assertEqual(_sha256_file(self.db_path), db_before)
        self.assertFalse(report.dry_run)
        self.assertEqual(report.excluded_secret_or_private, 2)
        self.assertGreaterEqual(report.skipped_historical_or_non_current, 3)

        all_text = "\n".join(p.read_text(encoding="utf-8") for p in out.rglob("*.md"))
        # Allowed multilingual content & links present
        self.assertIn("Το σύστημα Vortex φιλοξενείται στον Atlas στην Αθήνα 🚀.", all_text)
        self.assertIn("To Juniper den trexei pia sto Elm.", all_text)
        self.assertIn("hosted_on", all_text)
        self.assertIn("[negated]", all_text)
        self.assertIn("static external copy", all_text.lower())
        self.assertIn("unset (does not imply permanent validity)", all_text)

        # Strictly forbidden content & metadata absent
        for sentinel in (
            "TELEGRAM_ONLY_NOTE_FOR_ALPHA",
            "SESSION_PRIVATE_SENTINEL_NEVER_EXPORT",
            "FOREIGN_OWNER_SENTINEL_NEVER_EXPORT",
            "EXPIRED_MAINTENANCE_WINDOW_NOTE",
            "FUTURE_MIGRATION_WINDOW_NOTE",
            "SUPERSEDED_VORTEX_OLD_HOST_ORION",
            "FORGOTTEN_SECRET_SENTINEL_NEVER_EXPORT",
            "REVOKED_SECRET_SENTINEL_NEVER_EXPORT",
            "OTHER_PROFILE_SENTINEL",
            "sk-proj-1234567890abcdefghijklmnop",
            "PRIVATE_MARKER_SENTINEL",
            "INVALID_TS_NOTE_SENTINEL",
            "BRIDGE_EPISODE_SENTINEL",
            "FEEDBACK_ACTOR_SENTINEL",
            self.owner,
            self.foreign_owner,
        ):
            self.assertNotIn(sentinel, all_text, f"Forbidden text leaked: {sentinel}")

        # Relationship to forgotten fact must not appear; collision pair must yield distinct files.
        self.assertNotIn("ForgEnt", all_text)
        self.assertIn("Collision note one.", all_text)
        self.assertIn("Collision note two.", all_text)
        mem_files = list((out / "memories").glob("*.md"))
        self.assertEqual(len(mem_files), report.facts_exported)
        self.assertTrue((out / "README.md").is_file())
        self.assertTrue((out / "entities").is_dir())
        self.assertTrue((out / "categories").is_dir())

        # Verify filenames are safe and no path traversal escaped `out`.
        for p in out.rglob("*"):
            self.assertTrue(p.resolve().is_relative_to(out.resolve()))
            self.assertNotIn("..", p.name)
            self.assertFalse(p.stem.upper() in {"CON", "PRN", "AUX", "NUL"})

    def test_channel_scopes_and_historical_opt_in(self) -> None:
        # Verified telegram channel includes telegram-scoped fact.
        out_tg = self.root / "export_tg"
        rep_tg = export_markdown(
            hermes_home=self.home, output_dir=out_tg, channel_scope="telegram", as_of=self.as_of
        )
        tg_text = "\n".join(p.read_text(encoding="utf-8") for p in out_tg.rglob("*.md"))
        self.assertIn("TELEGRAM_ONLY_NOTE_FOR_ALPHA", tg_text)
        self.assertNotIn("FOREIGN_OWNER_SENTINEL_NEVER_EXPORT", tg_text)
        self.assertNotIn("SESSION_PRIVATE_SENTINEL_NEVER_EXPORT", tg_text)
        self.assertGreater(rep_tg.facts_exported, 0)

        # Unverified whatsapp channel fails closed.
        with self.assertRaises(ExportAuthorizationError):
            export_markdown(
                hermes_home=self.home, output_dir=self.root / "export_wa", channel_scope="whatsapp", as_of=self.as_of
            )

        # Historical opt-in includes expired/future/superseded, still excludes forgotten/revoked/session/foreign.
        out_hist = self.root / "export_hist"
        export_markdown(
            hermes_home=self.home,
            output_dir=out_hist,
            channel_scope="all-verified",
            include_historical=True,
            as_of=self.as_of,
        )
        hist_text = "\n".join(p.read_text(encoding="utf-8") for p in out_hist.rglob("*.md"))
        self.assertIn("EXPIRED_MAINTENANCE_WINDOW_NOTE", hist_text)
        self.assertIn("FUTURE_MIGRATION_WINDOW_NOTE", hist_text)
        self.assertIn("SUPERSEDED_VORTEX_OLD_HOST_ORION", hist_text)
        self.assertIn("TELEGRAM_ONLY_NOTE_FOR_ALPHA", hist_text)
        for forbidden in (
            "FORGOTTEN_SECRET_SENTINEL_NEVER_EXPORT",
            "REVOKED_SECRET_SENTINEL_NEVER_EXPORT",
            "SESSION_PRIVATE_SENTINEL_NEVER_EXPORT",
            "FOREIGN_OWNER_SENTINEL_NEVER_EXPORT",
            "sk-proj-1234567890abcdefghijklmnop",
            "PRIVATE_MARKER_SENTINEL",
        ):
            self.assertNotIn(forbidden, hist_text)

        # Superseded lineage links must only point to exported facts (no forgotten IDs).
        sup_note = next(
            p.read_text(encoding="utf-8") for p in (out_hist / "memories").glob("*.md")
            if "SUPERSEDED_VORTEX_OLD_HOST_ORION" in p.read_text(encoding="utf-8")
        )
        self.assertIn(self.f_active_el, sup_note)
        self.assertNotIn(self.f_forgotten, sup_note)
        self.assertNotIn(self.f_foreign, sup_note)

    def test_owner_authorization_failures_fail_closed(self) -> None:
        # Wrong explicit owner ID
        with self.assertRaises(ExportAuthorizationError):
            resolve_export_scope(self.home, owner_id="wrong-owner")

        # Ambiguous multiple desktop owners
        self._write_links({"desktop": {"a": "o1", "b": "o2"}})
        with self.assertRaises(ExportAuthorizationError):
            resolve_export_scope(self.home)

        # Conflicting desktop vs local owner
        self._write_links({"desktop": {"local": "o1"}, "local": {"local": "o2"}})
        with self.assertRaises(ExportAuthorizationError):
            resolve_export_scope(self.home)

        # Bot actor entry rejected
        self._write_links({"desktop": {"bot:evil": "o1"}})
        with self.assertRaises(ExportAuthorizationError):
            resolve_export_scope(self.home)

        # Missing owner-links.json
        (self.data_dir / "owner-links.json").unlink()
        with self.assertRaises(ExportAuthorizationError):
            resolve_export_scope(self.home)

    def test_slug_collision_safety_and_reserved_names(self) -> None:
        self.assertTrue(_safe_slug("CON").startswith("note-"))
        self.assertTrue(_safe_slug("NUL").startswith("note-"))
        self.assertNotIn("..", _safe_slug("../../etc/passwd"))
        self.assertNotEqual(_note_stem("Atlas", "entity:1"), _note_stem("atlas", "entity:2"))

    def test_deterministic_dry_run_overwrite_and_atomic_cleanup(self) -> None:
        # Dry run writes zero files/directories.
        dry_out = self.root / "dry_dest"
        rep_dry = export_markdown(
            hermes_home=self.home, output_dir=dry_out, dry_run=True, as_of=self.as_of
        )
        self.assertTrue(rep_dry.dry_run)
        self.assertFalse(dry_out.exists())
        self.assertGreater(rep_dry.files_planned, 0)
        self.assertEqual(rep_dry.files_written, 0)

        # Two consecutive runs produce byte-for-byte identical trees.
        out_a = self.root / "export_a"
        out_b = self.root / "export_b"
        export_markdown(hermes_home=self.home, output_dir=out_a, as_of=self.as_of)
        export_markdown(hermes_home=self.home, output_dir=out_b, as_of=self.as_of)
        self.assertEqual(_tree_hashes(out_a), _tree_hashes(out_b))

        # Non-empty directory rejected (overwrite prevention).
        with self.assertRaises(ExportDestinationError):
            export_markdown(hermes_home=self.home, output_dir=out_a, as_of=self.as_of)

        # Regular file rejected.
        file_dest = self.root / "a_file.txt"
        file_dest.write_text("do not touch", encoding="utf-8")
        with self.assertRaises(ExportDestinationError):
            export_markdown(hermes_home=self.home, output_dir=file_dest, as_of=self.as_of)

        # Output inside hermes_home rejected.
        with self.assertRaises(ExportDestinationError):
            export_markdown(hermes_home=self.home, output_dir=self.home / "export_inside", as_of=self.as_of)

        # Path traversal segment rejected.
        with self.assertRaises(ExportDestinationError):
            export_markdown(hermes_home=self.home, output_dir=Path(str(self.root) + "/x/../y"), as_of=self.as_of)

        # Mid-write failure leaves no partial export or staging directory.
        fail_out = self.root / "fail_export"
        real_os_open = os.open
        calls = {"n": 0}

        def flaky_os_open(path, flags, *args, **kwargs):
            if ".astakos-md-export-" in str(path) and (flags & os.O_CREAT):
                calls["n"] += 1
                if calls["n"] >= 2:
                    raise OSError("simulated disk full")
            return real_os_open(path, flags, *args, **kwargs)

        with patch("os.open", side_effect=flaky_os_open):
            with self.assertRaises(OSError):
                export_markdown(hermes_home=self.home, output_dir=fail_out, as_of=self.as_of)
        self.assertFalse(fail_out.exists())
        leftover_staging = [p for p in self.root.iterdir() if p.name.startswith(".astakos-md-export-")]
        self.assertEqual(leftover_staging, [])

    def test_owner_only_permissions_enforced_on_export_and_replace(self) -> None:
        import stat as _stat

        priv_dest = self.root / "priv_out"
        priv_dest.mkdir(mode=0o700)
        if os.name == "posix":
            os.chmod(priv_dest, 0o700)
        seen_file_modes: list[int] = []
        seen_dir_chmods: list[int] = []
        real_os_open = os.open
        real_chmod = os.chmod

        def spy_open(path, flags, mode=0o777, *args, **kwargs):
            if ".astakos-md-export-" in str(path) and (flags & os.O_CREAT):
                seen_file_modes.append(mode)
            return real_os_open(path, flags, mode, *args, **kwargs)

        def spy_chmod(path, mode, *args, **kwargs):
            if ".astakos-md-export-" in str(path):
                seen_dir_chmods.append(mode)
            return real_chmod(path, mode, *args, **kwargs)

        with patch("os.open", side_effect=spy_open), patch("os.chmod", side_effect=spy_chmod):
            export_markdown(hermes_home=self.home, output_dir=priv_dest, as_of=self.as_of)

        self.assertTrue(seen_file_modes)
        self.assertTrue(all(m == 0o600 for m in seen_file_modes), seen_file_modes)
        if os.name == "posix":
            self.assertIn(0o700, seen_dir_chmods)
            self.assertEqual(_stat.S_IMODE(priv_dest.lstat().st_mode), 0o700)
            for md_file in priv_dest.rglob("*.md"):
                self.assertEqual(_stat.S_IMODE(md_file.lstat().st_mode), 0o600)
            for sub_dir in priv_dest.rglob("*"):
                if sub_dir.is_dir():
                    self.assertEqual(_stat.S_IMODE(sub_dir.lstat().st_mode), 0o700)
        else:
            # Windows must not claim or depend on POSIX chmod for NTFS ACL enforcement.
            self.assertEqual(seen_dir_chmods, [])
            user_sid = _win_current_user_sid()
            for p in [priv_dest, *priv_dest.rglob("*")]:
                sddl = _win_read_dacl_sddl(p)
                _win_verify_private_dacl_sddl(sddl, user_sid)

    @unittest.skipUnless(os.name == "nt", "Windows NTFS ACL test")
    def test_windows_ntfs_acls_enforced_on_staging_notes_new_and_replaced_targets(self) -> None:
        user_sid = _win_current_user_sid()
        shared_parent = self.root / "shared_parent"
        shared_parent.mkdir()
        subprocess.check_call(
            ["icacls", str(shared_parent), "/grant", "BUILTIN\\Users:(OI)(CI)(RX)"],
            stdout=subprocess.DEVNULL,
        )
        parent_sddl = _win_read_dacl_sddl(shared_parent)
        with self.assertRaises(ExportDestinationError):
            _win_verify_private_dacl_sddl(parent_sddl, user_sid)

        # Simulate older Windows Python (3.11/3.12) where os.mkdir(mode=0o700) inherits broad ACLs,
        # and verify _win_set_private_dacl tightens and protects it.
        legacy_dir = shared_parent / "sim_legacy_py311_dir"
        legacy_dir.mkdir()
        with self.assertRaises(ExportDestinationError):
            _win_verify_private_dacl_sddl(_win_read_dacl_sddl(legacy_dir), user_sid)
        _win_set_private_dacl(legacy_dir, is_dir=True, user_sid=user_sid)
        _win_verify_private_dacl_sddl(_win_read_dacl_sddl(legacy_dir), user_sid)

        # Capture staging directory ACLs while files are being written (before atomic rename).
        captured_staging_sddls: list[str] = []
        real_os_open = os.open

        def spy_open(path, flags, mode=0o777, *args, **kwargs):
            p = Path(path)
            if (flags & os.O_CREAT) and any(part.startswith(".astakos-md-export-") for part in p.parts):
                staging_root = next(
                    parent for parent in [p, *p.parents] if parent.name.startswith(".astakos-md-export-")
                )
                captured_staging_sddls.append(_win_read_dacl_sddl(staging_root))
            return real_os_open(path, flags, mode, *args, **kwargs)

        new_dest = shared_parent / "new_export"
        with patch("os.open", side_effect=spy_open):
            export_markdown(hermes_home=self.home, output_dir=new_dest, as_of=self.as_of)

        self.assertTrue(captured_staging_sddls)
        for sddl in captured_staging_sddls:
            _win_verify_private_dacl_sddl(sddl, user_sid)

        # Replacement of a pre-existing empty directory that currently inherits BUILTIN\Users:(OI)(CI)(RX).
        replace_dest = shared_parent / "replace_export"
        replace_dest.mkdir()
        with self.assertRaises(ExportDestinationError):
            _win_verify_private_dacl_sddl(_win_read_dacl_sddl(replace_dest), user_sid)
        export_markdown(hermes_home=self.home, output_dir=replace_dest, as_of=self.as_of)

        for target in (new_dest, replace_dest):
            for p in [target, *target.rglob("*")]:
                sddl = _win_read_dacl_sddl(p)
                _win_verify_private_dacl_sddl(sddl, user_sid)
                icacls_out = subprocess.check_output(["icacls", str(p)], text=True)
                self.assertNotIn("BUILTIN\\Users", icacls_out, icacls_out)
                self.assertNotIn("Everyone", icacls_out, icacls_out)
            self.assertTrue((target / "memories").is_dir())
            self.assertTrue((target / "entities").is_dir())
            self.assertTrue((target / "categories").is_dir())
            self.assertTrue(list((target / "memories").glob("*.md")))

    def test_windows_acl_sddl_validator_and_fail_closed_guards(self) -> None:
        sid = "S-1-5-21-1000-2000-3000-1001"
        # Valid protected owner-only SDDLs.
        _win_verify_private_dacl_sddl(
            f"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{sid})", sid
        )
        _win_verify_private_dacl_sddl(
            f"D:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;FA;;;{sid})", sid
        )
        _win_verify_private_dacl_sddl(
            "D:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;FA;;;OW)", sid
        )
        _win_verify_private_dacl_sddl(
            "D:P(A;;FA;;;SY)(A;;FA;;;BA)", "S-1-5-18"
        )
        _win_verify_private_dacl_sddl(
            "D:P(A;;FA;;;SY)(A;;FA;;;BA)", "S-1-5-32-544"
        )

        # Invalid or overly broad SDDLs must fail closed.
        bad_sddls = [
            "",
            "S:P(A;;FA;;;SY)",
            f"D:AI(A;;FA;;;SY)(A;;FA;;;BA)(A;;FA;;;{sid})",
            f"D:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;FA;;;{sid})(A;;0x1200a9;;;BU)",
            f"D:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;FA;;;{sid})(A;;FA;;;WD)",
            f"D:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;FA;;;{sid})(A;;FA;;;AU)",
            f"D:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;FA;;;{sid})(A;;FA;;;S-1-5-21-9-9-9-9999)",
            "D:P(A;;FA;;;SY)(A;;FA;;;BA)",
            "D:P",
            "D:P(malformed)",
            f"D:P(ZA;;FA;;;{sid})",
        ]
        for sddl in bad_sddls:
            with self.assertRaises(ExportDestinationError, msg=sddl):
                _win_verify_private_dacl_sddl(sddl, sid)

        if os.name == "nt":
            # Non-ACL filesystem (e.g. FAT32/exFAT) fails closed for BOTH dry-run and real export.
            no_acl_dest = self.root / "no_acl_export"
            with patch("astakos_memory.markdown_export._win_supports_persistent_acls", return_value=False):
                with self.assertRaises(ExportDestinationError):
                    export_markdown(hermes_home=self.home, output_dir=no_acl_dest, dry_run=True, as_of=self.as_of)
                with self.assertRaises(ExportDestinationError):
                    export_markdown(hermes_home=self.home, output_dir=no_acl_dest, dry_run=False, as_of=self.as_of)
            self.assertFalse(no_acl_dest.exists())

            # Broad/unprotected DACL observed during staging fails closed and cleans up staging.
            bad_stage = self.root / "bad_stage_acl"
            broad_sddl = f"D:AI(A;OICI;0x1200a9;;;BU)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_win_current_user_sid()})"
            with patch("astakos_memory.markdown_export._win_read_dacl_sddl", return_value=broad_sddl):
                with self.assertRaises(ExportDestinationError):
                    export_markdown(hermes_home=self.home, output_dir=bad_stage, as_of=self.as_of)
            self.assertFalse(bad_stage.exists())
            self.assertEqual([p for p in self.root.iterdir() if p.name.startswith(".astakos-md-export-")], [])

            # Broad DACL observed after swap cleans up written output and fails closed.
            bad_post = self.root / "bad_post_swap_acl"
            real_read = _win_read_dacl_sddl

            def post_swap_broad(path: Path) -> str:
                if path == bad_post:
                    return broad_sddl
                return real_read(path)

            with patch("astakos_memory.markdown_export._win_read_dacl_sddl", side_effect=post_swap_broad):
                with self.assertRaises(ExportDestinationError):
                    export_markdown(hermes_home=self.home, output_dir=bad_post, as_of=self.as_of)
            self.assertFalse(bad_post.exists())
            self.assertEqual([p for p in self.root.iterdir() if p.name.startswith(".astakos-md-export-")], [])

    @unittest.skipUnless(os.name == "posix", "POSIX permission fail-closed test")
    def test_posix_permission_fail_closed(self) -> None:
        fail_chmod_dest = self.root / "posix_chmod_fail"
        with patch("os.chmod", side_effect=OSError("chmod denied")):
            with self.assertRaises(ExportDestinationError):
                export_markdown(hermes_home=self.home, output_dir=fail_chmod_dest, as_of=self.as_of)
        self.assertFalse(fail_chmod_dest.exists())
        self.assertEqual([p for p in self.root.iterdir() if p.name.startswith(".astakos-md-export-")], [])

        wide_mode_dest = self.root / "posix_wide_mode"
        real_lstat = Path.lstat

        class _FakeStat:
            def __init__(self, orig, mode):
                self._orig = orig
                self.st_mode = mode

            def __getattr__(self, name):
                return getattr(self._orig, name)

        def fake_lstat(self_path, *args, **kwargs):
            st = real_lstat(self_path, *args, **kwargs)
            if ".astakos-md-export-" in self_path.name:
                return _FakeStat(st, (st.st_mode & ~0o777) | 0o755)
            return st

        with patch.object(Path, "lstat", fake_lstat):
            with self.assertRaises(ExportDestinationError):
                export_markdown(hermes_home=self.home, output_dir=wide_mode_dest, as_of=self.as_of)
        self.assertFalse(wide_mode_dest.exists())
        self.assertEqual([p for p in self.root.iterdir() if p.name.startswith(".astakos-md-export-")], [])

    def test_symlink_destination_rejected_when_supported(self) -> None:
        real_dir = self.root / "real_target"
        real_dir.mkdir()
        link_dir = self.root / "link_target"
        try:
            os.symlink(real_dir, link_dir, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("OS/privilege does not allow creating symlinks")
        with self.assertRaises(ExportDestinationError):
            export_markdown(hermes_home=self.home, output_dir=link_dir, as_of=self.as_of)

    def test_cli_dry_run_and_export_preserve_db_hash(self) -> None:
        out_cli = self.root / "cli_out"
        db_before = _sha256_file(self.db_path)

        proc_dry = subprocess.run(
            [
                sys.executable, "-m", "astakos_memory.markdown_export",
                "--hermes-home", str(self.home),
                "--output", str(out_cli),
                "--dry-run",
                "--as-of", "2026-12-29T12:00:00+00:00",
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc_dry.returncode, 0, proc_dry.stderr)
        data_dry = json.loads(proc_dry.stdout)
        self.assertTrue(data_dry["dry_run"])
        self.assertFalse(out_cli.exists())
        self.assertNotIn(self.owner, proc_dry.stdout)

        rc = export_main([
            "--hermes-home", str(self.home),
            "--output", str(out_cli),
            "--as-of", "2026-12-29T12:00:00+00:00",
        ])
        self.assertEqual(rc, 0)
        self.assertTrue((out_cli / "README.md").is_file())
        self.assertEqual(_sha256_file(self.db_path), db_before)


if __name__ == "__main__":
    unittest.main()
