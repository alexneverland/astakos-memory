"""Offline unit & Hermes MemoryManager integration tests for astakos_memory."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT))
HERMES_WS = os.environ.get("HERMES_WORKSPACE", "").strip()
if HERMES_WS and Path(HERMES_WS).is_dir():
    sys.path.insert(1, HERMES_WS)
    from agent.memory_manager import MemoryManager  # noqa: E402
    from agent.turn_context import _memory_turn_start_and_prefetch, compose_user_api_content  # noqa: E402
    HAS_HERMES_HOST = True
else:
    MemoryManager = None  # type: ignore
    _memory_turn_start_and_prefetch = None  # type: ignore
    compose_user_api_content = None  # type: ignore
    HAS_HERMES_HOST = False
from astakos_memory import AstakosMemoryProvider  # noqa: E402
from astakos_memory.curator import AstakosCurator  # noqa: E402
from astakos_memory.embedder import HashEmbedder  # noqa: E402
from astakos_memory.store import AstakosStore  # noqa: E402
from types import SimpleNamespace  # noqa: E402


class AstakosMemoryUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="astakos_mem_unit_"))
        self.db_path = self.tmp / "astakos_memory.db"
        self.embedder = HashEmbedder()
        self.store = AstakosStore(self.db_path, self.embedder)

    def tearDown(self) -> None:
        self.store.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_add_dedup_and_secret_scrubber(self) -> None:
        r1 = self.store.add_fact(
            "Το νυχτερινό backup του Synology NAS τρέχει με Restic.",
            slot_key="synology.backup",
            entity="Synology NAS",
            attribute="backup_tool",
        )
        self.assertEqual(r1["status"], "added")

        # Exact or same-slot semantic duplicate -> NOOP
        r2 = self.store.add_fact(
            "Το νυχτερινό backup του Synology NAS τρέχει με Restic.",
            slot_key="synology.backup",
            entity="Synology NAS",
            attribute="backup_tool",
        )
        self.assertEqual(r2["status"], "noop_duplicate")

        # Secret must NEVER be stored
        synth_key = "sk-" + "proj-" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890"
        r_sec = self.store.add_fact(
            f"Το API κλειδί είναι {synth_key}",
            slot_key="openai.key",
        )
        self.assertEqual(r_sec["status"], "rejected")
        self.assertEqual(r_sec["reason"], "secret_detected")
        self.assertEqual(len(self.store.list_active()), 1)

    def test_update_supersession_and_explicit_history(self) -> None:
        r1 = self.store.add_fact(
            "Για το fallback του Codex έχει οριστεί το gemini-pro-orchestrator-neon.",
            slot_key="codex.fallback_model",
            entity="Codex",
            attribute="fallback_model",
            importance=0.9,
        )
        r2 = self.store.update_fact(
            "Το fallback του Codex έχει πλέον μοντέλο gemini-4-neon-medium.",
            replaces_id=r1["id"],
            slot_key="codex.fallback_model",
            entity="Codex",
            attribute="fallback_model",
            importance=0.9,
        )
        self.assertEqual(r2["status"], "updated")
        self.assertEqual(r2["superseded_ids"], [r1["id"]])

        active = self.store.list_active()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["id"], r2["id"])

        hist = self.store.history(slot_key="codex.fallback_model")
        statuses = {h["id"]: h["status"] for h in hist}
        self.assertEqual(statuses[r1["id"]], "superseded")
        self.assertEqual(statuses[r2["id"]], "active")

    def test_episodic_preservation(self) -> None:
        e1 = self.store.add_fact(
            "Στις 2026-06-13, ο Νικόλαος πήγε κατασκήνωση στο βουνό.",
            slot_key="trip.alpha",
            entity="Νικόλαος",
            relation_type="temporary_state",
            state_markers=["away"],
            now=datetime(2026, 6, 13, tzinfo=timezone.utc),
        )
        e2 = self.store.add_fact(
            "Στις 2026-06-17, πήγαμε να πάρουμε τον Νικόλαο από την κατασκήνωση.",
            slot_key="trip.alpha",
            entity="Νικόλαος",
            relation_type="follow_up",
            state_markers=["returned"],
            now=datetime(2026, 6, 17, tzinfo=timezone.utc),
        )
        self.assertEqual(e1["status"], "added")
        self.assertEqual(e2["status"], "added")
        after_trip = datetime(2026, 6, 20, tzinfo=timezone.utc)
        self.assertEqual({row["id"] for row in self.store.list_active(now=after_trip)}, {e2["id"]})
        self.assertEqual({row["id"] for row in self.store.history(slot_key="trip.alpha")}, {e1["id"], e2["id"]})

    def test_day_bound_curated_state_expires_at_local_midnight_only(self) -> None:
        now = datetime(2026, 12, 10, 20, tzinfo=timezone(timedelta(hours=2)))
        cutoff = datetime(2026, 12, 10, 22, tzinfo=timezone.utc)
        ctx = self.store._ctx(user_id="synthetic-owner")
        state = "Ο Νικόλαος είναι μόνος στο σπίτι."
        preference = "Ο Νικόλαος προτιμά το πράσινο τσάι."
        ops = [{"action": "ADD", "content": state},
               {"action": "ADD", "content": preference, "memory_type": "preference"}]
        curator = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps({"ops": ops}))
        result = curator.curate_turn(
            "Σήμερα ο Νικόλαος είναι μόνος στο σπίτι. Ο Νικόλαος προτιμά το πράσινο τσάι.",
            "Το σημείωσα.", ctx=ctx, now=now,
        )
        self.assertEqual(result["ops_applied"], 2)
        rows = {r["content"]: r for r in self.store.list_active(ctx=ctx, now=cutoff - timedelta(seconds=1))}
        self.assertEqual(rows[state]["memory_type"], "temporary_state")
        self.assertEqual(rows[state]["valid_until"], cutoff.isoformat())
        self.assertIsNone(rows[preference]["valid_until"])
        current, _ = self.store.search_active(state, ctx=ctx, now=cutoff)
        self.assertNotIn(rows[state]["id"], {r["id"] for r in current})
        history = {r["id"]: r for r in self.store.history(ctx=ctx)}
        self.assertEqual(history[rows[state]["id"]]["valid_until"], cutoff.isoformat())
        self.assertIn(rows[preference]["id"], {r["id"] for r in current})

    def test_curator_resolves_host_offset_at_expiry_on_dst_transition_days(self) -> None:
        cases = ((3, 29, 2, 3), (10, 25, 3, 2))
        ctx = self.store._ctx(user_id="synthetic-owner")
        for month, day, observation_offset, boundary_offset in cases:
            with self.subTest(month=month):
                observed = datetime(2026, month, day, 0, 30, tzinfo=timezone(timedelta(hours=observation_offset)))
                boundary = datetime(2026, month, day + 1, tzinfo=timezone(timedelta(hours=boundary_offset)))
                expiry = boundary.astimezone(timezone.utc)
                content = f"Σήμερα ο κόμβος Atlas{month} είναι offline."
                ops = [{"action": "ADD", "content": content}]
                curator = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps({"ops": ops}))

                class HostDatetime(datetime):
                    def astimezone(self, tz=None):
                        if self.tzinfo is None:
                            return self.replace(tzinfo=boundary.tzinfo).astimezone(tz)
                        return super().astimezone(tz)

                with patch("astakos_memory.curator.datetime", wraps=datetime) as clock, \
                     patch("astakos_memory.text_norm.datetime", HostDatetime):
                    clock.now.return_value = SimpleNamespace(astimezone=lambda: observed)
                    result = curator.curate_turn(content, ctx=ctx)
                self.assertEqual(result["ops_applied"], 1)
                row = next(r for r in self.store.history(ctx=ctx) if r["content"] == content)
                self.assertEqual(row["valid_until"], expiry.isoformat())
                self.assertIn(row["id"], {r["id"] for r in self.store.list_active(ctx=ctx, now=expiry - timedelta(seconds=1))})
                self.assertNotIn(row["id"], {r["id"] for r in self.store.list_active(ctx=ctx, now=expiry)})

    def test_greeklish_early_cutoff_and_dated_past_event(self) -> None:
        from astakos_memory.text_norm import memory_validity

        now = datetime(2026, 12, 10, 13, tzinfo=timezone(timedelta(hours=2)))
        expected = "2026-12-10T14:00:00+00:00"
        state = "Simera einai monoi sto spiti."
        self.assertEqual(memory_validity(state, "fact", "2026-12-10T16:00:00+02:00", now=now),
                         ("temporary_state", expected))
        self.assertEqual(memory_validity(state, "fact", "2026-12-11T16:00:00+02:00", now=now),
                         ("temporary_state", "2026-12-10T22:00:00+00:00"))
        self.store.date_order = "dmy"
        event = self.store.add_fact("Η συνάντηση 09/12/2026 ακυρώθηκε.", memory_type="event", now=now)
        self.assertEqual(event["status"], "added")
        self.assertEqual(self.store.list_active(now=now), [])
        self.assertEqual(self.store.history()[0]["valid_until"], "2026-12-09T22:00:00+00:00")

    def test_update_and_split_do_not_turn_temporary_facts_into_permanent_facts(self) -> None:
        now = datetime(2026, 12, 10, 15, tzinfo=timezone.utc)
        end = "2026-12-10T18:00:00+00:00"
        original = self.store.add_fact("Ο συνθετικός κόμβος Atlas είναι offline.",
                                       memory_type="temporary_state", valid_until=end, now=now)
        corrected = self.store.update_fact(
            "Ο κόμβος Atlas είναι εκτός λειτουργίας.", replaces_id=original["id"],
            valid_until="2026-12-11T00:00:00+00:00", now=now,
        )
        self.assertEqual(corrected["status"], "updated")
        rejected = self.store.split_update_fact(corrected["id"], [{"content": "Μη έγκυρο.", "valid_until": "later"}], now=now)
        self.assertEqual(rejected["reason"], "invalid_valid_until")
        self.assertEqual(self.store.list_active(now=now)[0]["id"], corrected["id"])
        split = self.store.split_update_fact(
            corrected["id"], [{"content": "Ο κόμβος Atlas είναι offline.", "valid_until": None}], now=now,
        )
        self.assertEqual(split["status"], "split_updated")
        self.assertEqual(self.store.list_active(now=now)[0]["valid_until"], end)
        self.assertEqual(self.store.list_active(now=datetime.fromisoformat(end)), [])

    def test_expiry_tightens_exact_match_and_dated_retry_is_idempotent(self) -> None:
        now = datetime(2026, 12, 10, 15, tzinfo=timezone.utc)
        content = "Ο κόμβος Atlas είναι offline."
        original = self.store.add_fact(content, now=now)
        cutoff = "2026-12-10T18:00:00+00:00"
        result = self.store.add_fact(content, memory_type="temporary_state", valid_until=cutoff, now=now)
        self.assertEqual(result, {"status": "updated", "id": original["id"]})
        self.assertEqual(self.store.list_active(now=now)[0]["memory_type"], "temporary_state")
        ctx = self.store._ctx()
        retry = self.store.add_fact(content, valid_until=cutoff, now=now + timedelta(days=1), ctx=ctx)
        self.assertEqual(retry, {"status": "noop_duplicate", "id": original["id"]})
        self.assertEqual(len(self.store.history(ctx=ctx)), 1)

    def test_legacy_offset_expiry_excluded_from_current_recall_and_diagnostics(self) -> None:
        fact = self.store.add_fact("Συνθετικό σημείωμα Atlas για έλεγχο λήξης.",
                                   now=datetime(2020, 12, 10, 12, tzinfo=timezone.utc))
        with self.store._conn:
            self.store._conn.execute(
                "UPDATE facts SET valid_until = ? WHERE id = ?", ("2020-12-10T18:00:00+02:00", fact["id"]),
            )
        cutoff = datetime(2020, 12, 10, 16, tzinfo=timezone.utc)
        self.assertEqual(len(self.store.list_active(now=cutoff - timedelta(microseconds=1))), 1)
        self.assertEqual(self.store.list_active(now=cutoff), [])
        self.assertEqual(self.store.get_diagnostics()["fact_counts_by_status"], {"expired": 1})
        self.assertEqual(self.store.get_diagnostics()["active_facts_by_type"], {})

    def test_merge_cannot_create_permanent_memory_from_day_bound_output(self) -> None:
        now = datetime(2026, 12, 10, 15, tzinfo=timezone.utc)
        first = self.store.add_fact("Ο κόμβος Atlas χρησιμοποιεί SSD.", now=now)
        second = self.store.add_fact("Ο κόμβος Atlas έχει 16 GB RAM.", now=now)
        result = self.store.merge_facts(
            [first["id"], second["id"]], "Σήμερα το εργαστήριο είναι κλειστό.", now=now,
        )
        self.assertEqual(result["reason"], "cannot_merge_into_time_limited_fact")
        self.assertEqual(len(self.store.list_active(now=now)), 2)

    def test_expired_state_stays_in_history_and_out_of_first_turn_prefetch(self) -> None:
        provider = AstakosMemoryProvider()
        provider.initialize("dry-run", hermes_home=str(self.tmp), db_path=str(self.tmp / "provider.db"),
                            user_id="synthetic-owner", embedder=self.embedder)
        try:
            record = json.loads(provider.handle_tool_call("astakos_remember", {
                "content": "Στις 2020-12-10 ο συνθετικός κόμβος Atlas ήταν offline.",
                "entity": "Atlas", "slot_key": "atlas.offline", "memory_type": "event",
                "visibility": "user_private", "valid_until": "2020-12-10T10:00:00+02:00",
            }))
            self.assertEqual(record["status"], "added")
            query = "Ο συνθετικός κόμβος Atlas ήταν offline;"
            self.assertEqual(provider.prefetch(query, session_id="dry-run"), "")
            manual = json.loads(provider.handle_tool_call("astakos_recall", {"query": query}))
            self.assertEqual(manual["count"], 0)
            history = json.loads(provider.handle_tool_call("astakos_history", {"slot_key": "atlas.offline"}))["history"]
            self.assertEqual(history[0]["id"], record["id"])
            self.assertEqual(history[0]["status"], "expired")
            self.assertEqual(history[0]["label"], "[ΙΣΤΟΡΙΚΟ]")
            self.assertEqual(history[0]["valid_until"], "2020-12-10T08:00:00+00:00")
        finally:
            provider.shutdown()

    def test_recall_exposes_only_authorized_followup_projection(self) -> None:
        provider = AstakosMemoryProvider()
        provider.initialize("dry-run", hermes_home=str(self.tmp), db_path=str(self.tmp / "provider.db"),
                            user_id="synthetic-owner", embedder=self.embedder)
        try:
            envelope = {"category": "reply", "status": "pending", "episode_key": "supplier_reply"}
            record = json.loads(provider.handle_tool_call("astakos_remember", {
                "content": "Waiting for a reply from Atlas supplier.",
                "visibility": "user_private", "structured_value": {"followup_v1": envelope, "other": "unrelated"},
            }))
            self.assertEqual(record["status"], "added", record)
            response = json.loads(provider.handle_tool_call("astakos_recall", {"query": "Atlas supplier reply"}))
            row = next(r for r in response["results"] if r["id"] == record["id"])
            self.assertEqual(row["followup_v1"], envelope)
            self.assertEqual(row["revision"], 1)
            self.assertNotIn("other", row)
            self.assertNotIn("structured_value", row)
        finally:
            provider.shutdown()

    def test_soft_archive_protects_vip_and_recalled_facts(self) -> None:
        old_dt = datetime.now(timezone.utc) - timedelta(days=45)
        low_unrecalled = self.store.add_fact(
            "Προσωρινή δοκιμή script buffer 128.",
            slot_key="temp.note",
            importance=0.3,
            now=old_dt,
        )
        low_recalled = self.store.add_fact(
            "Η δοκιμαστική πόρτα είναι 8181.",
            slot_key="temp.port",
            importance=0.35,
            now=old_dt,
        )
        self.store.mark_recalled([low_recalled["id"]])
        vip = self.store.add_fact(
            "Το προφίλ γραφείου χρησιμοποιεί nginx στην πόρτα 8443.",
            slot_key="nginx.port",
            importance=0.9,
            now=old_dt,
        )

        res = self.store.archive_stale_facts(older_than_days=30, max_importance=0.5, vip_floor=0.8)
        self.assertEqual(res["archived_count"], 1)
        self.assertEqual(res["archived_ids"], [low_unrecalled["id"]])

        active_ids = {f["id"] for f in self.store.list_active()}
        self.assertNotIn(low_unrecalled["id"], active_ids)
        self.assertIn(low_recalled["id"], active_ids)
        self.assertIn(vip["id"], active_ids)

        hist = self.store.history(query="buffer 128")
        self.assertEqual(hist[0]["status"], "archived")

    def test_forget_and_audit_log(self) -> None:
        r = self.store.add_fact("Λάθος σημείωση για διαγραφή.", slot_key="bad.note")
        ok = self.store.forget_fact(r["id"], reason="wrong")
        self.assertTrue(ok)
        self.assertEqual(self.store.list_active(), [])
        actions = [e["action"] for e in self.store.curator_log_entries()]
        self.assertIn("FORGET", actions)

    def test_curator_with_mock_llm_json_and_correction_promotion(self) -> None:
        def mock_llm(_sys_p: str, user_p: str) -> str:
            if "άλλαξε" in user_p:
                return json.dumps({
                    "ops": [{
                        "action": "UPDATE",
                        "slot_key": "nginx.port",
                        "entity": "Nginx",
                        "attribute": "port",
                        "content": "Ο reverse proxy Nginx ακούει πλέον στην πόρτα 9443.",
                        "scope": "global",
                        "importance": 0.9,
                    }]
                })
            if "καλημέρα" in user_p.lower():
                return json.dumps({"ops": [{"action": "NOOP"}]})
            return json.dumps({
                "ops": [{
                    "action": "ADD",
                    "slot_key": "nginx.port",
                    "entity": "Nginx",
                    "attribute": "port",
                    "content": "Ο reverse proxy Nginx ακούει στην πόρτα 8443.",
                    "scope": "global",
                    "importance": 0.9,
                }]
            })

        curator = AstakosCurator(self.store, llm_fn=mock_llm)
        c1 = curator.curate_turn("Ο reverse proxy Nginx ακούει στην 8443.", "Εντάξει.", origin_channel="telegram")
        self.assertEqual(c1["results"][0]["status"], "added")
        self.assertEqual(len(self.store.list_active()), 1)

        c2 = curator.curate_turn("Αυτό άλλαξε, ο Nginx ακούει πλέον στην πόρτα 9443.", "Το ενημέρωσα.")
        self.assertEqual(c2["results"][0]["status"], "updated")
        active = self.store.list_active()
        self.assertEqual(len(active), 1)
        self.assertIn("9443", active[0]["content"])

    def test_hermes_provider_prefetch_channels_precision_and_multiplexing(self) -> None:
        prof_home = str(self.tmp / "hermes_profile")
        p_tg = AstakosMemoryProvider()
        p_tg.initialize(
            "sess-tg",
            show_recall_notification=True,
            hermes_home=prof_home,
            db_path=str(self.db_path),
            embedder=self.embedder,
            gateway_session_key="agent:main:telegram:dm:1",
            platform="telegram",
        )
        p_pc = AstakosMemoryProvider()
        p_pc.initialize(
            "sess-pc",
            hermes_home=prof_home,
            db_path=str(self.db_path),
            embedder=self.embedder,
            gateway_session_key="holdout_pc",
            platform="local",
        )
        p_wa = AstakosMemoryProvider()
        p_wa.initialize(
            "sess-wa",
            hermes_home=prof_home,
            db_path=str(self.db_path),
            embedder=self.embedder,
            gateway_session_key="agent:main:whatsapp:dm:1",
            platform="whatsapp",
        )

        # Seed facts across tools
        p_tg.handle_tool_call("astakos_remember", {
            "content": "Για το κανάλι WhatsApp, το Kestrel uploader έχει μέγιστο όριο αρχείου 5MB.",
            "slot_key": "kestrel.max_upload.whatsapp",
            "entity": "Kestrel uploader",
            "attribute": "size_limit",
            "applicable_channel": "whatsapp",
            "importance": 0.9,
        })
        p_tg.handle_tool_call("astakos_remember", {
            "content": "Για το κανάλι Telegram, το Kestrel uploader έχει μέγιστο όριο αρχείου 20MB.",
            "slot_key": "kestrel.max_upload.telegram",
            "entity": "Kestrel uploader",
            "attribute": "size_limit",
            "applicable_channel": "telegram",
            "importance": 0.9,
        })
        p_tg.handle_tool_call("astakos_remember", {
            "content": "Ο διακομιστής Helios χρησιμοποιεί τη θύρα 9443 για το metrics endpoint.",
            "slot_key": "helios.port",
            "entity": "Helios",
            "attribute": "port",
            "importance": 0.9,
        })
        p_pc.handle_tool_call("astakos_remember", {
            "content": "Το ιδιωτικό WireGuard προφίλ γραφείου ονομάζεται office-tunnel και διαχειρίζεται μέσω Bitwarden.",
            "slot_key": "wg.profile",
            "entity": "WireGuard",
            "attribute": "location_path",
            "visibility": "session",
            "importance": 0.9,
        })
        self.store.add_fact(
            "Το deploy script του Vortex είναι D:\\Builds\\Vortex\\deploy_worker.ps1.",
            ctx=p_pc._turn_ctx(),
            slot_key="vortex.script",
            entity="Vortex",
            attribute="location_path",
            importance=0.9,
        )
        self.store.add_fact(
            "Το ληγμένο token EXP-771.",
            ctx=p_pc._turn_ctx(),
            slot_key="exp.tok",
            valid_until=(datetime.now(timezone.utc) - timedelta(days=2)).isoformat(),
        )

        # 1. A neutral query cannot widen the verified Telegram channel scope
        ctx_neutral = p_tg.prefetch("Ποιο είναι το μέγιστο όριο αρχείου του Kestrel uploader;")
        self.assertIn("20MB", ctx_neutral)
        self.assertNotIn("5MB", ctx_neutral)

        # 2. Deictic query on TG gets ONLY 20MB; on local (absent) abstains; on WA gets ONLY 5MB
        ctx_deictic_tg = p_tg.prefetch("Ποιο είναι το μέγιστο όριο αρχείου του Kestrel uploader εδώ;")
        self.assertIn("20MB", ctx_deictic_tg)
        self.assertNotIn("5MB", ctx_deictic_tg)

        ctx_deictic_pc = p_pc.prefetch("Ποιο είναι το μέγιστο όριο αρχείου του Kestrel uploader σε αυτό το κανάλι;")
        self.assertEqual(ctx_deictic_pc, "")

        # 3. Neutral fact saved from Telegram works in WhatsApp (origin_channel NEVER filters!)
        ctx_helios = p_wa.prefetch("Σε ποια θύρα τρέχει ο διακομιστής Helios εδώ;")
        self.assertIn("9443", ctx_helios)

        # 4. Wrong attribute -> abstains
        self.assertEqual(p_pc.prefetch("Τι έκδοση firmware έχει ο διακομιστής Helios;"), "")
        self.assertEqual(p_pc.prefetch("Πόσο κοστίζει το Vortex deploy_worker.ps1;"), "")

        # 5. Session scope isolation & expired filtering (non-secret private session note)
        self.assertIn("office-tunnel", p_pc.prefetch("Πού βρίσκεται το ιδιωτικό WireGuard προφίλ γραφείου;"))
        self.assertEqual(p_tg.prefetch("Πού βρίσκεται το ιδιωτικό WireGuard προφίλ γραφείου;"), "")
        self.assertEqual(p_pc.prefetch("Τι δίνει το token EXP-771;"), "")

        # 6. Exact path + Greeklish support
        self.assertIn("deploy_worker.ps1", p_pc.prefetch(r"Πού είναι το D:\Builds\Vortex\deploy_worker.ps1;"))
        self.assertIn("5MB", p_wa.prefetch("Poio einai to megisto orio arxeiou tou Kestrel uploader edw;"))

        # 7. Real Hermes MemoryManager turn integration (when HERMES_WORKSPACE is provided)
        if HAS_HERMES_HOST:
            mgr = MemoryManager()
            mgr.add_provider(p_tg)
            agent = SimpleNamespace(_memory_manager=mgr, _user_turn_count=1, session_id="t-unit", _emit_status=lambda _s: None)
            raw_ctx = _memory_turn_start_and_prefetch(agent, "Ποιο είναι το μέγιστο όριο αρχείου του Kestrel uploader εδώ;", None, "")
            api = compose_user_api_content("Ποιο είναι το μέγιστο όριο αρχείου του Kestrel uploader εδώ;", raw_ctx, "") or ""
            self.assertIn("20MB", api)
            self.assertNotIn("5MB", api)
            self.assertIsNotNone(p_tg.recall_status())
            self.assertEqual(p_tg.recall_status().count, 1)

        p_tg.shutdown()
        p_pc.shutdown()
        p_wa.shutdown()

    def test_partial_correction_split_update_preserves_untouched_parts(self) -> None:
        parent = self.store.add_fact(
            "Για το Cedar NAS το backup τρέχει με Borg στις 02:30, αποθηκεύει στο /mnt/vault και κρατάει retention 30 ημέρες.",
            slot_key="cedar.backup.summary",
            entity="Cedar NAS",
            attribute="schedule",
            domain="database_analytics",
            applicable_channel=None,
            origin_channel="telegram",
            importance=0.9,
        )
        res = self.store.split_update_fact(
            parent["id"],
            [
                {
                    "content": "Το backup του Cedar NAS τρέχει στις 03:45.",
                    "slot_key": "cedar.backup.time",
                    "entity": "Cedar NAS",
                    "attribute": "schedule",
                    "domain": "database_analytics",
                    "importance": 0.9,
                },
                {
                    "content": "Το backup του Cedar NAS χρησιμοποιεί Borg, αποθηκεύει στο /mnt/vault και κρατάει retention 30 ημέρες.",
                    "slot_key": "cedar.backup.config",
                    "entity": "Cedar NAS",
                    "attribute": "backup_tool",
                    "domain": "database_analytics",
                    "importance": 0.9,
                },
            ],
        )
        self.assertEqual(res["status"], "split_updated")
        self.assertEqual(len(res["new_ids"]), 2)

        active = self.store.list_active()
        active_text = " ".join(f["content"] for f in active)
        self.assertIn("03:45", active_text)
        self.assertNotIn("02:30", active_text)
        self.assertIn("Borg", active_text)
        self.assertIn("/mnt/vault", active_text)
        self.assertIn("30 ημέρες", active_text)
        self.assertTrue(all(f["merged_from"] == [parent["id"]] for f in active))

        hist = self.store.history(entity="Cedar NAS")
        statuses = {h["id"]: h["status"] for h in hist}
        self.assertEqual(statuses[parent["id"]], "superseded")

    def test_merge_facts_and_cross_channel_merge_guard(self) -> None:
        p1 = self.store.add_fact(
            "Ο reverse proxy Polaris ακούει στη θύρα 7443.",
            slot_key="polaris.port",
            entity="Polaris",
            attribute="port",
            importance=0.85,
        )
        p2 = self.store.add_fact(
            "Ο Polaris έχει ενεργό TLS auto-reload.",
            slot_key="polaris.tls",
            entity="Polaris",
            attribute="config",
            importance=0.85,
        )
        merged = self.store.merge_facts(
            [p1["id"], p2["id"]],
            "Ο reverse proxy Polaris ακούει στη θύρα 7443 με ενεργό TLS auto-reload.",
            slot_key="polaris.unified",
            entity="Polaris",
            attribute="port",
            importance=0.9,
        )
        self.assertEqual(merged["status"], "merged")
        active = self.store.list_active()
        self.assertEqual(len(active), 1)
        self.assertIn("7443", active[0]["content"])
        self.assertIn("TLS auto-reload", active[0]["content"])
        self.assertEqual(set(active[0]["merged_from"]), {p1["id"], p2["id"]})

        # Safety guard: conflicting channels MUST be rejected without superseding
        c_tg = self.store.add_fact(
            "Για το Telegram το όριο του Kestrel είναι 20MB.",
            entity="Kestrel",
            applicable_channel="telegram",
        )
        c_wa = self.store.add_fact(
            "Για το WhatsApp το όριο του Kestrel είναι 5MB.",
            entity="Kestrel",
            applicable_channel="whatsapp",
        )
        rej = self.store.merge_facts(
            [c_tg["id"], c_wa["id"]],
            "Το όριο του Kestrel είναι 5MB ή 20MB.",
            entity="Kestrel",
        )
        self.assertEqual(rej["status"], "rejected")
        self.assertEqual(rej["reason"], "source_channel_denied")
        from astakos_memory.authz import AccessContext

        for channel, fact in (("telegram", c_tg), ("whatsapp", c_wa)):
            ctx = AccessContext(profile_id=self.store.profile_id, verified_channel=channel)
            self.assertIn(fact["id"], {f["id"] for f in self.store.list_active(ctx=ctx)})

    def test_read_side_one_hop_entity_bridge_synthesis_and_negative_safety(self) -> None:
        pv = AstakosMemoryProvider()
        pv.initialize(
            "sess-bridge",
            hermes_home=str(self.tmp / "home_bridge"),
            db_path=str(self.db_path),
            embedder=self.embedder,
            gateway_session_key="bridge_pc",
            platform="local",
        )
        tctx = pv._turn_ctx()
        self.store.add_fact(
            "Το project Vortex φιλοξενείται στον server Atlas.",
            ctx=tctx,
            slot_key="vortex.host",
            entity="Vortex",
            attribute="host",
            relationships=[{"subject": "Vortex", "predicate": "hosted_on", "object": "Atlas", "polarity": "positive"}],
            importance=0.9,
        )
        self.store.add_fact(
            "Ο server Atlas τρέχει Ubuntu 24.04 και έχει SSH στη θύρα 2222.",
            ctx=tctx,
            slot_key="atlas.ssh",
            entity="Atlas",
            attribute="port",
            importance=0.9,
        )
        # Mere mention WITHOUT relationship must NOT bridge!
        self.store.add_fact(
            "Το project MentionOnly συζητήθηκε δίπλα στον server Atlas.",
            ctx=tctx,
            slot_key="mention.only",
            entity="MentionOnly",
            attribute="note",
            importance=0.7,
        )

        # Compositional 1-hop structured relationship: Vortex -> Atlas -> SSH port 2222
        ctx_bridge = pv.prefetch("Σε ποια θύρα συνδέομαι με SSH για το project Vortex;")
        self.assertIn("Atlas", ctx_bridge)
        self.assertIn("2222", ctx_bridge)

        # Negative wrong-attribute query & mention-only entity MUST abstain cleanly
        self.assertEqual(pv.prefetch("Πόσο κοστίζει η συνδρομή για το project Vortex;"), "")
        self.assertEqual(pv.prefetch("Σε ποια θύρα συνδέομαι με SSH για το project MentionOnly;"), "")
        pv.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
