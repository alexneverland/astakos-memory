"""Deterministic regression tests for Phase 1.4 — bounded curator outage recovery."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from typing import Any, Dict, List, Optional

import numpy as np

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext
from astakos_memory.recovery import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MAX_QUEUE_ITEMS,
    DEFAULT_TTL_HOURS,
    build_recovery_payload,
    compute_backoff_seconds,
    is_delayed_followup_overdue,
)
from astakos_memory.reminder_context import ReminderReference
from astakos_memory.store import SCHEMA_VERSION


class _DummyEmbedder:
    model_name = "dummy-recovery-embed"
    dim = 64

    def embed_documents(self, texts: List[str]) -> List[np.ndarray]:
        import hashlib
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
        return {"hits": 0, "misses": 0}

    def close(self) -> None:
        pass


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: Any) -> datetime:
        self.now = self.now + timedelta(**kwargs)
        return self.now


class TestCuratorOutageRecovery(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.mem_dir = self.home / "astakos_memory"
        self.mem_dir.mkdir(parents=True, exist_ok=True)
        self.clock = _Clock(datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc))
        self.embedder = _DummyEmbedder()

    @staticmethod
    def _user_msg(prompt: str) -> str:
        start = prompt.find("<untrusted_user_message>")
        end = prompt.find("</untrusted_user_message>")
        if start >= 0 and end > start:
            return prompt[start:end]
        return prompt

    def _write_owner_links(self, links: Dict[str, Dict[str, str]]) -> None:
        (self.mem_dir / "owner-links.json").write_text(json.dumps(links), encoding="utf-8")

    def _make_provider(
        self,
        llm_fn: Any,
        *,
        user_id: str = "owner-1",
        platform: str = "desktop",
        gsk: str = "agent:main:local:dm:owner-1",
        session_id: str = "sess-1",
        **kwargs: Any,
    ) -> AstakosMemoryProvider:
        p = AstakosMemoryProvider()
        p.initialize(
            session_id,
            hermes_home=str(self.home),
            user_id=user_id,
            platform=platform,
            gateway_session_key=gsk,
            embedder=self.embedder,
            llm_fn=llm_fn,
            allow_fallback=False,
            clock=self.clock,
            **kwargs,
        )
        self.addCleanup(p.shutdown)
        return p

    def _db_path(self) -> Path:
        return self.mem_dir / "astakos_memory.db"

    def _queue_rows(self) -> List[sqlite3.Row]:
        conn = sqlite3.connect(str(self._db_path()))
        conn.row_factory = sqlite3.Row
        try:
            return conn.execute("SELECT * FROM curator_recovery_queue ORDER BY id ASC").fetchall()
        finally:
            conn.close()

    def _run_turn(
        self,
        p: AstakosMemoryProvider,
        turn_no: int,
        user_text: str,
        assistant_text: str = "Εντάξει, σημειώθηκε.",
        *,
        user_id: str = "owner-1",
        session_id: str = "sess-1",
        platform: str = "desktop",
        messages: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        p.on_turn_start(
            turn_no,
            user_text,
            session_id=session_id,
            author_id=user_id,
            platform=platform,
        )
        p.sync_turn(
            user_text,
            assistant_text,
            session_id=session_id,
            turn_author={"id": user_id},
            messages=messages,
        )

    def test_transient_outages_enqueue_and_recover_preserving_observed_at(self) -> None:
        calls: List[str] = []
        state = {"mode": "quota_exhausted"}

        def llm(_sys: str, usr: str) -> str:
            calls.append(state["mode"])
            if state["mode"] == "quota_exhausted":
                raise RuntimeError("insufficient_quota: usage limit reached")
            if state["mode"] == "timeout":
                raise TimeoutError("request timeout")
            if state["mode"] == "provider_unavailable":
                raise RuntimeError("503 service temporarily unavailable")
            umsg = self._user_msg(usr)
            if "σκούρο καφέ" in umsg:
                return json.dumps({"ops": [{
                    "action": "ADD",
                    "content": "Ο ιδιοκτήτης προτιμά σκούρο καφέ",
                    "slot_key": "prefs.coffee",
                    "memory_type": "preference",
                    "verification_state": "user_confirmed",
                }]})
            if "μαύρο τσάι" in umsg:
                return json.dumps({"ops": [{
                    "action": "ADD",
                    "content": "Ο ιδιοκτήτης προτιμά μαύρο τσάι",
                    "slot_key": "prefs.tea",
                    "memory_type": "preference",
                    "verification_state": "user_confirmed",
                }]})
            if "φυστικέλαιο" in umsg:
                return json.dumps({"ops": [{
                    "action": "ADD",
                    "content": "Ο ιδιοκτήτης αποφεύγει φυστικέλαιο",
                    "slot_key": "prefs.oil",
                    "memory_type": "preference",
                    "verification_state": "user_confirmed",
                }]})
            return '{"ops": []}'

        p = self._make_provider(llm)
        t0 = self.clock.now
        self._run_turn(p, 1, "Προτιμώ σκούρο καφέ τα πρωινά")
        self.assertEqual(len(self._queue_rows()), 1)
        self.assertTrue(p._store.recovery_backoff_state(now=self.clock.now)["active"])

        # Advance past quota backoff (300s), hit timeout
        self.clock.advance(seconds=301)
        state["mode"] = "timeout"
        self._run_turn(p, 2, "Προτιμώ μαύρο τσάι το απόγευμα")
        self.assertEqual(len(self._queue_rows()), 2)

        # Advance past backoff, hit provider_unavailable
        self.clock.advance(seconds=200)
        state["mode"] = "provider_unavailable"
        self._run_turn(p, 3, "Αποφεύγω το φυστικέλαιο στη μαγειρική")
        self.assertEqual(len(self._queue_rows()), 3)

        # Provider recovers; normal turn triggers bounded drain (default max 2 per turn)
        self.clock.advance(seconds=1000)
        state["mode"] = "ok"
        self._run_turn(p, 4, "Ωραία, όλα καλά σήμερα με τη δουλειά")
        self.assertEqual(len(self._queue_rows()), 1)

        # Next live turn drains the 3rd queued item
        self._run_turn(p, 5, "Ετοιμάζω τη λίστα για την εβδομάδα")
        self.assertEqual(len(self._queue_rows()), 0)

        active = p._store.list_active(ctx=p._ctx)
        contents = {f["content"] for f in active}
        self.assertIn("Ο ιδιοκτήτης προτιμά σκούρο καφέ", contents)
        self.assertIn("Ο ιδιοκτήτης προτιμά μαύρο τσάι", contents)
        self.assertIn("Ο ιδιοκτήτης αποφεύγει φυστικέλαιο", contents)
        coffee = next(f for f in active if f["slot_key"] == "prefs.coffee")
        self.assertEqual(coffee["observed_at"], t0.isoformat())

        diag = p._store.get_diagnostics(ctx=p._ctx)
        self.assertEqual(diag["schema_version"], SCHEMA_VERSION)
        rec = diag["curator_recovery"]
        self.assertEqual(rec["pending"], 0)
        self.assertEqual(rec["recovered"], 3)
        self.assertEqual(rec["expired"], 0)
        self.assertEqual(rec["rejected"], 0)
        self.assertFalse(rec["backoff_active"])
        p.shutdown()

    def test_non_transient_failures_are_not_enqueued_and_normal_path_has_zero_overhead(self) -> None:
        calls = 0
        mode = {"val": "auth_rejected"}

        def llm(_sys: str, _usr: str) -> str:
            nonlocal calls
            calls += 1
            if mode["val"] == "auth_rejected":
                raise RuntimeError("401 unauthorized invalid api key")
            if mode["val"] == "invalid_json":
                return "NOT_JSON_AT_ALL"
            return '{"ops": []}'

        p = self._make_provider(llm)
        self._run_turn(p, 1, "Ο αγαπημένος μου editor είναι ο neovim")
        self.assertEqual(len(self._queue_rows()), 0)
        self.assertFalse(p._store.recovery_backoff_state(now=self.clock.now)["active"])

        mode["val"] = "invalid_json"
        self._run_turn(p, 2, "Χρησιμοποιώ linux σε σταθερό υπολογιστή")
        self.assertEqual(len(self._queue_rows()), 0)

        mode["val"] = "ok"
        before = calls
        self._run_turn(p, 3, "Το γραφείο μου έχει δύο οθόνες")
        self.assertEqual(calls - before, 1)
        self.assertEqual(p._store.get_diagnostics(ctx=p._ctx)["curator_recovery"]["pending"], 0)
        p.shutdown()

    def test_no_retry_storms_during_backoff_and_exponential_probe_backoff(self) -> None:
        calls = 0

        def llm(_sys: str, _usr: str) -> str:
            nonlocal calls
            calls += 1
            raise RuntimeError("insufficient_quota")

        p = self._make_provider(llm)
        self._run_turn(p, 1, "Κάποια σημαντική πληροφορία για το έργο Άλφα")
        self.assertEqual(calls, 1)
        self.assertEqual(len(self._queue_rows()), 1)

        # During 300s quota cooldown, additional turns enqueue with ZERO LLM calls
        self.clock.advance(seconds=30)
        self._run_turn(p, 2, "Δεύτερη πληροφορία για το έργο Βήτα")
        self.clock.advance(seconds=30)
        self._run_turn(p, 3, "Τρίτη πληροφορία για το έργο Γάμμα")
        self.assertEqual(calls, 1)
        self.assertEqual(len(self._queue_rows()), 3)

        # After cooldown expires, one probe fires; failure doubles backoff to 600s and runs 0 replays
        self.clock.advance(seconds=250)
        self._run_turn(p, 4, "Τέταρτη πληροφορία για το έργο Δέλτα")
        self.assertEqual(calls, 2)
        bstate = p._store.recovery_backoff_state(now=self.clock.now)
        self.assertTrue(bstate["active"])
        self.assertEqual(bstate["consecutive_failures"], 2)
        self.assertEqual(compute_backoff_seconds("quota_exhausted", 2), 600)
        p.shutdown()

    def test_chronological_guards_protect_newer_slots_and_unslotted_facts(self) -> None:
        state = {"mode": "fail"}

        def llm(_sys: str, usr: str) -> str:
            if state["mode"] == "fail":
                raise RuntimeError("503 temporarily unavailable")
            umsg = self._user_msg(usr)
            if "Python 3.11" in umsg:
                return json.dumps({"ops": [{
                    "action": "ADD",
                    "content": "Το repo χρησιμοποιεί Python 3.11",
                    "slot_key": "repo.python_version",
                    "memory_type": "fact",
                    "verification_state": "user_confirmed",
                }]})
            if "λιμάνι" in umsg:
                return json.dumps({"ops": [{
                    "action": "ADD",
                    "content": "Η υπηρεσία τρέχει στο λιμάνι 8080",
                    "entity": "myapi",
                    "attribute": "port",
                    "memory_type": "fact",
                    "verification_state": "user_confirmed",
                }]})
            if "μαρούλι" in umsg:
                return json.dumps({"ops": [{
                    "action": "ADD",
                    "content": "Ο ιδιοκτήτης προτιμά σαλάτα με μαρούλι",
                    "memory_type": "preference",
                    "verification_state": "user_confirmed",
                }]})
            return '{"ops": []}'

        p = self._make_provider(llm)
        t0 = self.clock.now
        self._run_turn(p, 1, "Το repo χρησιμοποιεί Python 3.11")
        self.clock.advance(seconds=10)
        self._run_turn(p, 2, "Η υπηρεσία τρέχει στο λιμάνι 8080")
        self.clock.advance(seconds=10)
        self._run_turn(p, 3, "Μου αρέσει η σαλάτα με μαρούλι")

        # Newer live writes arrive at t1 > t0
        self.clock.advance(minutes=5)
        t1 = self.clock.now
        p._store.add_fact(
            "Το repo χρησιμοποιεί Python 3.14",
            ctx=p._ctx, slot_key="repo.python_version", memory_type="fact",
            verification_state="user_confirmed", now=t1,
        )
        p._store.add_fact(
            "Η υπηρεσία τρέχει στο λιμάνι 9090",
            ctx=p._ctx, entity="myapi", attribute="port", memory_type="fact",
            verification_state="user_confirmed", now=t1,
        )

        # Replay queued t0 turns
        self.clock.advance(minutes=10)
        state["mode"] = "ok"
        res = p.recover_pending_turns(max_items=5, now=self.clock.now)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(len(self._queue_rows()), 0)

        active = p._store.list_active(ctx=p._ctx)
        contents = [f["content"] for f in active]
        self.assertIn("Το repo χρησιμοποιεί Python 3.14", contents)
        self.assertNotIn("Το repo χρησιμοποιεί Python 3.11", contents)
        self.assertIn("Η υπηρεσία τρέχει στο λιμάνι 9090", contents)
        self.assertNotIn("Η υπηρεσία τρέχει στο λιμάνι 8080", contents)
        self.assertIn("Ο ιδιοκτήτης προτιμά σαλάτα με μαρούλι", contents)
        salad = next(f for f in active if "μαρούλι" in f["content"])
        self.assertEqual(salad["observed_at"], (t0 + timedelta(seconds=20)).isoformat())
        p.shutdown()

    def test_revoked_forgotten_and_erased_content_cannot_be_resurrected(self) -> None:
        state = {"mode": "fail"}

        def llm(_sys: str, usr: str) -> str:
            if state["mode"] == "fail":
                raise RuntimeError("503 temporarily unavailable")
            if "μυστική συνταγή" in usr:
                return json.dumps({"ops": [{
                    "action": "ADD",
                    "content": "Η μυστική συνταγή για κέικ έχει κανέλα",
                    "memory_type": "fact",
                    "verification_state": "user_confirmed",
                }]})
            return '{"ops": []}'

        p = self._make_provider(llm)
        t0 = self.clock.now
        # First verify revoke/forget blocks delayed unslotted add
        self._run_turn(p, 1, "Η μυστική συνταγή για κέικ έχει κανέλα")
        self.clock.advance(minutes=1)
        t1 = self.clock.now
        added = p._store.add_fact(
            "Η μυστική συνταγή για κέικ έχει κανέλα",
            ctx=p._ctx, memory_type="fact", verification_state="user_confirmed", now=t1,
        )
        self.assertEqual(added["status"], "added")
        self.assertEqual(p._store.revoke_fact(added["id"], ctx=p._ctx, now=t1 + timedelta(seconds=5))["status"], "revoked")

        self.clock.advance(minutes=5)
        state["mode"] = "ok"
        p.recover_pending_turns(max_items=2, now=self.clock.now)
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 0)

        # Now verify erase_fact immediately purges owner's pending queued items while sparing foreign owner
        state["mode"] = "fail"
        self.clock.advance(minutes=5)
        self._run_turn(p, 2, "Κείμενο owner-1 που πρέπει να διαγραφεί οριστικά")
        foreign_ctx = AccessContext(
            profile_id=p._ctx.profile_id, user_id="owner-2", session_id="sess-2",
            gateway_session_key="agent:main:local:dm:owner-2", origin_channel="desktop", verified_channel="desktop",
        )
        f_payload, err = build_recovery_payload(
            turn_id="foreign-turn-1", profile_id=foreign_ctx.profile_id, owner_user_id="owner-2",
            session_id="sess-2", gateway_session_key=foreign_ctx.gateway_session_key,
            origin_channel="desktop", verified_channel="desktop",
            user_text="Κείμενο owner-2 που μένει άθικτο", observed_at=self.clock.now, last_error="timeout",
        )
        self.assertEqual(err, "")
        self.assertEqual(p._store.enqueue_recovery_turn(f_payload, ctx=foreign_ctx, now=self.clock.now)["status"], "enqueued")

        other = p._store.add_fact("Προσωρινό δεδομένο owner-1", ctx=p._ctx, now=self.clock.now)
        er = p._store.erase_fact(other["id"], ctx=p._ctx, explicit_confirm=True, now=self.clock.now + timedelta(seconds=1))
        self.assertEqual(er["status"], "erased")

        rows = self._queue_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["owner_user_id"], "owner-2")
        self.assertNotIn("owner-1 που πρέπει", rows[0]["user_text"])
        # Confirm content-free recovery_seen_turns
        conn = sqlite3.connect(str(self._db_path()))
        try:
            seen = conn.execute("SELECT * FROM recovery_seen_turns WHERE terminal_status = 'erased_purged'").fetchall()
            self.assertEqual(len(seen), 1)
            raw_dump = json.dumps(seen)
            self.assertNotIn("owner-1", raw_dump)
        finally:
            conn.close()
        self.assertGreaterEqual(p._store.get_diagnostics(ctx=p._ctx)["curator_recovery"]["rejected"], 1)
        self.assertGreater(t1, t0)
        p.shutdown()

    def test_private_blocks_secrets_synthetic_and_no_raw_transcript_persisted(self) -> None:
        def llm(_sys: str, _usr: str) -> str:
            raise RuntimeError("503 temporarily unavailable")

        p = self._make_provider(llm)
        # 1. Mixed <private> turn: private stripped, assistant reply suppressed
        self._run_turn(
            p, 1,
            "Το email εργασίας μου είναι a@b.gr <private>κωδικός 99887766</private>",
            "Έλαβα το κωδικός 99887766 και το email a@b.gr",
            messages=[{"role": "user", "content": "RAW_TRANSCRIPT_SHOULD_NOT_BE_SAVED"}],
        )
        rows = self._queue_rows()
        self.assertEqual(len(rows), 1)
        self.assertNotIn("99887766", rows[0]["user_text"])
        self.assertEqual(rows[0]["assistant_text"], "")
        self.assertNotIn("RAW_TRANSCRIPT_SHOULD_NOT_BE_SAVED", json.dumps(dict(rows[0])))

        # 2. Private-only turn: never enqueued
        self.clock.advance(seconds=10)
        self._run_turn(p, 2, "<private>Μόνο ιδιωτικό περιεχόμενο</private>")
        self.assertEqual(len(self._queue_rows()), 1)

        # 3. Secret turn: never enqueued (including Unicode fullwidth prefix obfuscation)
        self.clock.advance(seconds=10)
        self._run_turn(p, 3, "Το token μου είναι sk-proj-1234567890abcdefghijklmnop")
        self.assertEqual(len(self._queue_rows()), 1)
        self.clock.advance(seconds=10)
        self._run_turn(p, 4, "Κλειδί \uff53\uff4b-proj-1234567890abcdefghijklmnop")
        self.assertEqual(len(self._queue_rows()), 1)

        # 4. Synthetic Hermes notification: never enqueued
        self.clock.advance(seconds=10)
        self._run_turn(
            p, 5,
            "[IMPORTANT: Background process proc-1 completed with exit code 0.]",
        )
        self.assertEqual(len(self._queue_rows()), 1)
        p.shutdown()

    def test_live_owner_links_revalidation_and_shared_owner_downgrade(self) -> None:
        self._write_owner_links({"desktop": {"desk-1": "owner-1"}})
        (self.mem_dir / "config.json").write_text(json.dumps({"shared_owner_channels": True}), encoding="utf-8")
        calls = 0
        state = {"mode": "fail"}

        def llm(_sys: str, _usr: str) -> str:
            nonlocal calls
            calls += 1
            if state["mode"] == "fail":
                raise RuntimeError("503 unavailable")
            return '{"ops": []}'

        p = self._make_provider(llm, user_id="desk-1", gsk="agent:main:local:dm:desk-1")
        self._run_turn(p, 1, "Ο ιδιοκτήτης προτιμά πράσινο τσάι", user_id="desk-1")
        self.assertEqual(len(self._queue_rows()), 1)

        # Revoke actor link before replay -> rejected with ZERO LLM calls
        self._write_owner_links({"desktop": {"other-actor": "owner-1"}})
        self.clock.advance(seconds=120)
        state["mode"] = "ok"
        before = calls
        res = p.recover_pending_turns(max_items=2, now=self.clock.now)
        self.assertEqual(calls, before)
        self.assertEqual(res["rejected"], 1)
        self.assertEqual(len(self._queue_rows()), 0)
        p.shutdown()

    def test_duplicate_enqueue_crash_lease_reclaim_graceful_shutdown_and_max_attempts(self) -> None:
        state = {"mode": "fail"}

        def llm(_sys: str, usr: str) -> str:
            if state["mode"] == "fail":
                raise RuntimeError("503 unavailable")
            if "vim" in usr.lower():
                return json.dumps({"ops": [{
                    "action": "ADD",
                    "content": "Ο ιδιοκτήτης χρησιμοποιεί Vim",
                    "slot_key": "prefs.editor",
                    "memory_type": "preference",
                    "verification_state": "user_confirmed",
                }]})
            return '{"ops": []}'

        p = self._make_provider(llm, recovery_max_attempts=2)
        self._run_turn(p, 1, "Χρησιμοποιώ Vim κάθε μέρα")
        rows = self._queue_rows()
        self.assertEqual(len(rows), 1)
        tid = rows[0]["turn_id"]

        # Duplicate enqueue is an idempotent no-op
        dup_payload, _ = build_recovery_payload(
            turn_id=tid, profile_id=p._ctx.profile_id, owner_user_id="owner-1",
            session_id="sess-1", gateway_session_key="agent:main:local:dm:owner-1",
            origin_channel="desktop", verified_channel="desktop",
            user_text="Χρησιμοποιώ Vim κάθε μέρα", observed_at=self.clock.now, last_error="503",
        )
        dup_res = p._store.enqueue_recovery_turn(dup_payload, ctx=p._ctx, now=self.clock.now)
        self.assertEqual(dup_res["status"], "duplicate")

        # Simulate crashed worker holding an expired lease
        conn = sqlite3.connect(str(self._db_path()))
        try:
            expired_lease = (self.clock.now - timedelta(seconds=10)).isoformat()
            conn.execute(
                "UPDATE curator_recovery_queue SET status='in_flight', attempts=1, lease_token='dead', lease_expires_at=?",
                (expired_lease,),
            )
            conn.commit()
        finally:
            conn.close()
        # Close without releasing lease (crash) and restart fresh provider on same DB
        p._store.close()
        p._closed = True

        self.clock.advance(minutes=5)
        state["mode"] = "ok"
        p2 = self._make_provider(llm, recovery_max_attempts=2)
        res = p2.recover_pending_turns(max_items=2, now=self.clock.now)
        self.assertEqual(res["recovered"], 1)
        self.assertIn("Ο ιδιοκτήτης χρησιμοποιεί Vim", [f["content"] for f in p2._store.list_active(ctx=p2._ctx)])

        # Graceful shutdown releases lease without burning attempt count
        state["mode"] = "fail"
        self._run_turn(p2, 2, "Αγαπημένο βιβλίο είναι το Dune")
        item = p2._store.claim_next_recovery_item(now=self.clock.now + timedelta(minutes=5))
        self.assertIsNotNone(item)
        p2._active_recovery_leases.add(item["lease_token"])
        p2.shutdown()
        rows_after = self._queue_rows()
        self.assertEqual(len(rows_after), 1)
        self.assertEqual(rows_after[0]["status"], "pending")
        self.assertEqual(rows_after[0]["attempts"], 0)

        # Max attempts exhausted -> item purged and counted as rejected
        p3 = self._make_provider(llm, recovery_max_attempts=2)
        self.clock.advance(minutes=10)
        p3.recover_pending_turns(max_items=2, now=self.clock.now)
        self.clock.advance(minutes=30)
        p3.recover_pending_turns(max_items=2, now=self.clock.now)
        self.assertEqual(len(self._queue_rows()), 0)
        self.assertGreaterEqual(p3._store.get_diagnostics(ctx=p3._ctx)["curator_recovery"]["rejected"], 1)
        p3.shutdown()

    def test_concurrent_erase_during_replay_triggers_stale_abort(self) -> None:
        entered = threading.Event()
        proceed = threading.Event()
        state = {"mode": "fail"}

        def llm(_sys: str, usr: str) -> str:
            if state["mode"] == "fail":
                raise RuntimeError("503 unavailable")
            entered.set()
            proceed.wait(timeout=3.0)
            return json.dumps({"ops": [{
                "action": "ADD",
                "content": "Μην αναστηθεί μετά από erasure",
                "memory_type": "fact",
                "verification_state": "user_confirmed",
            }]})

        p = self._make_provider(llm)
        self._run_turn(p, 1, "Μην αναστηθεί μετά από erasure")
        seed = p._store.add_fact("Εγγραφή προς διαγραφή", ctx=p._ctx, now=self.clock.now)
        self.clock.advance(minutes=5)
        state["mode"] = "ok"

        result_box: Dict[str, Any] = {}

        def _worker() -> None:
            result_box["res"] = p.recover_pending_turns(max_items=1, now=self.clock.now)

        th = threading.Thread(target=_worker)
        th.start()
        self.assertTrue(entered.wait(timeout=2.0))
        er = p._store.erase_fact(seed["id"], ctx=p._ctx, explicit_confirm=True, now=self.clock.now + timedelta(seconds=1))
        self.assertEqual(er["status"], "erased")
        proceed.set()
        th.join(timeout=3.0)

        self.assertEqual(result_box["res"]["stale"], 1)
        self.assertEqual(len(self._queue_rows()), 0)
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 0)
        p.shutdown()

    def test_queue_limits_and_ttl_expiration(self) -> None:
        def llm(_sys: str, _usr: str) -> str:
            raise RuntimeError("503 unavailable")

        p = self._make_provider(llm, recovery_max_items=2, recovery_ttl_hours=1)
        self._run_turn(p, 1, "Πρώτη εγγραφή στην ουρά")
        self.clock.advance(seconds=1)
        self._run_turn(p, 2, "Δεύτερη εγγραφή στην ουρά")
        self.clock.advance(seconds=1)
        self._run_turn(p, 3, "Τρίτη εγγραφή που θα απορριφθεί λόγω ορίου")

        self.assertEqual(len(self._queue_rows()), 2)
        self.assertEqual(p._store.get_diagnostics(ctx=p._ctx)["curator_recovery"]["rejected"], 1)

        # Advance past 1h TTL -> expired items purged, freeing space for new turn
        self.clock.advance(hours=2)
        self._run_turn(p, 4, "Νέα εγγραφή μετά τη λήξη TTL")
        self.assertEqual(len(self._queue_rows()), 1)
        diag = p._store.get_diagnostics(ctx=p._ctx)["curator_recovery"]
        self.assertEqual(diag["expired"], 2)
        self.assertEqual(diag["pending"], 1)
        p.shutdown()

    def test_bridge_followup_overdue_future_completed_and_handled_guards(self) -> None:
        t0 = self.clock.now
        elapsed_check = (t0 + timedelta(minutes=30)).isoformat()
        future_check = (t0 + timedelta(days=2)).isoformat()
        replay_now = t0 + timedelta(hours=3)

        # Unit check on overdue detector
        ov1, r1 = is_delayed_followup_overdue(
            {"followup_v1": {"category": "task", "status": "scheduled", "responsibility": "owner", "episode_key": "ep1", "check_at": elapsed_check}},
            None, replay_observed_at=t0, replay_now=replay_now,
        )
        self.assertTrue(ov1)
        self.assertEqual(r1, "delayed_replay_followup_overdue")

        ov2, _ = is_delayed_followup_overdue(
            {"followup_v1": {"category": "task", "status": "scheduled", "responsibility": "owner", "episode_key": "ep2", "check_at": future_check}},
            None, replay_observed_at=t0, replay_now=replay_now,
        )
        self.assertFalse(ov2)

        # Unscheduled policy-recheck window elapsed (commitment default 24h)
        ov3, _ = is_delayed_followup_overdue(
            {"followup_v1": {"category": "commitment", "status": "pending", "responsibility": "owner", "episode_key": "ep3"}},
            None, replay_observed_at=t0, replay_now=t0 + timedelta(hours=25),
        )
        self.assertTrue(ov3)

        # End-to-end replay checks
        state = {"mode": "fail"}

        def llm(_sys: str, usr: str) -> str:
            if state["mode"] == "fail":
                raise RuntimeError("503 unavailable")
            umsg = self._user_msg(usr)
            if "ληγμένο" in umsg:
                return json.dumps({"ops": [{
                    "action": "ADD",
                    "content": "Να καλέσω τον τεχνικό",
                    "memory_type": "fact",
                    "verification_state": "user_confirmed",
                    "structured_value": {"followup_v1": {
                        "category": "task", "status": "scheduled", "responsibility": "owner",
                        "episode_key": "call-tech-expired", "check_at": elapsed_check,
                    }},
                }]})
            if "μελλοντικό" in umsg:
                return json.dumps({"ops": [{
                    "action": "ADD",
                    "content": "Να στείλω το τιμολόγιο",
                    "memory_type": "fact",
                    "verification_state": "user_confirmed",
                    "structured_value": {"followup_v1": {
                        "category": "task", "status": "scheduled", "responsibility": "owner",
                        "episode_key": "send-invoice-future", "check_at": future_check,
                    }},
                }]})
            if "ολοκληρωμένο" in umsg:
                return json.dumps({"ops": [{
                    "action": "ADD",
                    "content": "Πληρωμή λογαριασμού ρεύματος",
                    "memory_type": "fact",
                    "verification_state": "user_confirmed",
                    "structured_value": {"followup_v1": {
                        "category": "task", "status": "scheduled", "responsibility": "owner",
                        "episode_key": "bill-done", "check_at": future_check,
                    }},
                }]})
            return '{"ops": []}'

        p = self._make_provider(llm)
        self._run_turn(p, 1, "Υπενθύμιση ληγμένο ραντεβού τεχνικού")
        self.clock.advance(seconds=1)
        self._run_turn(p, 2, "Υπενθύμιση μελλοντικό τιμολόγιο")
        self.clock.advance(seconds=1)
        self._run_turn(p, 3, "Υπενθύμιση ολοκληρωμένο ρεύμα")

        # Mark bill-done as completed at t1 before replay
        t1 = t0 + timedelta(minutes=5)
        p._store.add_fact(
            "Πληρωμή λογαριασμού ρεύματος ολοκληρώθηκε",
            ctx=p._ctx, memory_type="fact", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "completed", "responsibility": "owner", "episode_key": "bill-done",
            }},
            now=t1,
        )

        # Replay at t0 + 3h
        self.clock.now = replay_now
        state["mode"] = "ok"
        p.recover_pending_turns(max_items=5, now=replay_now)

        active = p._store.list_active(ctx=p._ctx)
        eps = {(f.get("structured_value") or {}).get("followup_v1", {}).get("episode_key"): f for f in active}
        self.assertNotIn("call-tech-expired", eps)
        self.assertIn("send-invoice-future", eps)
        self.assertEqual(eps["send-invoice-future"]["observed_at"], (t0 + timedelta(seconds=1)).isoformat())
        self.assertEqual(eps["bill-done"]["structured_value"]["followup_v1"]["status"], "completed")

        # Stale reminder_reference bound to revision 1 fails closed after revision moves to 2
        f_inv = eps["send-invoice-future"]
        upd = p._store.update_fact(
            "Να στείλω το τιμολόγιο ανανεωμένο",
            ctx=p._ctx, replaces_id=f_inv["id"], expected_revision=f_inv["revision"],
            structured_value={"followup_v1": {"category": "task", "status": "completed", "episode_key": "send-invoice-future"}},
            now=replay_now + timedelta(minutes=1),
        )
        self.assertEqual(upd["status"], "updated")
        rem_res = p._curator.curate_turn(
            "Ακύρωσε το",
            ctx=p._ctx,
            reminder_reference=ReminderReference(f_inv["id"], f_inv["revision"], "Astakos · invoice"),
            replay_observed_at=t0,
            now=replay_now + timedelta(minutes=2),
        )
        self.assertEqual(rem_res["status"], "skipped")
        self.assertEqual(rem_res["outcome"], "reminder_unresolved")

        # Check defaults exported cleanly
        self.assertEqual(DEFAULT_MAX_QUEUE_ITEMS, 64)
        self.assertEqual(DEFAULT_TTL_HOURS, 72)
        self.assertEqual(DEFAULT_MAX_ATTEMPTS, 5)
        p.shutdown()

    def test_linked_owner_omitted_turn_author_and_deleted_links_on_restart(self) -> None:
        self._write_owner_links({"desktop": {"desk-1": "owner-1"}})
        calls = 0
        state = {"mode": "fail"}

        def llm(_sys: str, usr: str) -> str:
            nonlocal calls
            calls += 1
            if state["mode"] == "fail":
                raise RuntimeError("503 unavailable")
            if "εσπρέσο" in self._user_msg(usr):
                return json.dumps({"ops": [{
                    "action": "ADD",
                    "content": "Ο ιδιοκτήτης πίνει διπλό εσπρέσο",
                    "slot_key": "prefs.espresso",
                    "memory_type": "preference",
                    "verification_state": "user_confirmed",
                }]})
            return '{"ops": []}'

        p = self._make_provider(llm, user_id="desk-1", gsk="agent:main:local:dm:desk-1")
        p.on_turn_start(1, "Πίνω διπλό εσπρέσο κάθε πρωί", session_id="sess-1", author_id="desk-1", platform="desktop")
        # Omit turn_author on sync_turn; relies on slot.ctx.user_id bound in on_turn_start
        p.sync_turn("Πίνω διπλό εσπρέσο κάθε πρωί", "Σημειώθηκε.", session_id="sess-1")
        rows = self._queue_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["actor_id"], "desk-1")
        self.assertEqual(rows[0]["owner_user_id"], "owner-1")

        # While still linked, replay succeeds
        self.clock.advance(minutes=5)
        state["mode"] = "ok"
        res = p.recover_pending_turns(max_items=1, now=self.clock.now)
        self.assertEqual(res["recovered"], 1)
        owner_ctx = p._ctx.with_turn(user_id="owner-1")
        self.assertIn("Ο ιδιοκτήτης πίνει διπλό εσπρέσο", [f["content"] for f in p._store.list_active(ctx=owner_ctx)])

        # Enqueue a second turn, then DELETE owner-links.json and restart provider -> fails closed with 0 LLM calls
        state["mode"] = "fail"
        p.on_turn_start(2, "Ο ιδιοκτήτης πίνει καπουτσίνο", session_id="sess-1", author_id="desk-1", platform="desktop")
        p.sync_turn("Ο ιδιοκτήτης πίνει καπουτσίνο", "Σημειώθηκε.", session_id="sess-1")
        self.assertEqual(len(self._queue_rows()), 1)
        p.shutdown()

        (self.mem_dir / "owner-links.json").unlink()
        self.clock.advance(minutes=5)
        state["mode"] = "ok"
        p2 = self._make_provider(llm, user_id="desk-1", gsk="agent:main:local:dm:desk-1")
        before_calls = calls
        res2 = p2.recover_pending_turns(max_items=1, now=self.clock.now)
        self.assertEqual(calls, before_calls)
        self.assertEqual(res2["rejected"], 1)
        self.assertEqual(len(self._queue_rows()), 0)
        p2.shutdown()

    def test_delayed_replay_scheduling_handled_prevents_duplicate_followup(self) -> None:
        t0 = self.clock.now
        future_check = (t0 + timedelta(days=2)).isoformat()
        state = {"mode": "fail"}

        def llm(_sys: str, usr: str) -> str:
            if state["mode"] == "fail":
                raise RuntimeError("503 unavailable")
            return json.dumps({"ops": [{
                "action": "ADD",
                "content": "Να επιβεβαιώσω την παραγγελία",
                "memory_type": "fact",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "task", "status": "scheduled", "responsibility": "owner",
                    "episode_key": "confirm-order-dup", "check_at": future_check,
                }},
            }]})

        p = self._make_provider(llm)
        p.on_turn_start(1, "Θύμισέ μου να επιβεβαιώσω την παραγγελία", session_id="sess-1", author_id="owner-1", platform="desktop")
        slot = p._turn_slot_var.get()
        assert slot is not None
        slot.schedule_attempted = True
        p.sync_turn("Θύμισέ μου να επιβεβαιώσω την παραγγελία", "Έγινε.", session_id="sess-1", turn_author={"id": "owner-1"})
        rows = self._queue_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["scheduling_handled"], 1)

        self.clock.advance(minutes=5)
        state["mode"] = "ok"
        p.recover_pending_turns(max_items=1, now=self.clock.now)
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 0)
        p.shutdown()

    def test_queued_sequence_add_update_forget_replays_in_chronological_order(self) -> None:
        """Codex P1 #5062863831: replay persistence time must not shadow logical evidence time."""
        t0 = self.clock.now
        t1 = t0 + timedelta(minutes=1)
        t2 = t0 + timedelta(minutes=2)
        t_replay = t0 + timedelta(hours=2)
        state = {"mode": "fail"}

        def llm(_sys: str, usr: str) -> str:
            if state["mode"] == "fail":
                raise RuntimeError("503 unavailable")
            umsg = self._user_msg(usr)
            if "dark theme" in umsg:
                return json.dumps({"ops": [{
                    "action": "ADD",
                    "content": "Owner prefers dark theme",
                    "slot_key": "ui.theme",
                    "memory_type": "fact",
                    "verification_state": "user_confirmed",
                }]})
            if "light theme" in umsg:
                existing_id = ""
                if "<untrusted_existing_memories>" in usr:
                    s = usr.find("[{")
                    e = usr.find("</untrusted_existing_memories>")
                    if s >= 0 and e > s:
                        parsed = json.loads(usr[s:e].strip())
                        for item in parsed:
                            if item.get("slot_key") == "ui.theme":
                                existing_id = item["id"]
                return json.dumps({"ops": [{
                    "action": "UPDATE",
                    "replaces_id": existing_id,
                    "content": "Owner prefers light theme",
                    "slot_key": "ui.theme",
                    "memory_type": "fact",
                    "verification_state": "user_confirmed",
                }]})
            if "forget theme" in umsg:
                existing_id = ""
                if "<untrusted_existing_memories>" in usr:
                    s = usr.find("[{")
                    e = usr.find("</untrusted_existing_memories>")
                    if s >= 0 and e > s:
                        parsed = json.loads(usr[s:e].strip())
                        for item in parsed:
                            if item.get("slot_key") == "ui.theme":
                                existing_id = item["id"]
                return json.dumps({"ops": [{
                    "action": "UPDATE",
                    "replaces_id": existing_id,
                    "content": "Owner prefers solarized theme",
                    "slot_key": "ui.theme",
                    "memory_type": "fact",
                    "verification_state": "user_confirmed",
                }]})
            return '{"ops": []}'

        p = self._make_provider(llm)
        self._run_turn(p, 1, "I prefer dark theme")
        self.clock.now = t1
        self._run_turn(p, 2, "Actually I switched to light theme")
        self.clock.now = t2
        self._run_turn(p, 3, "Actually forget theme and use solarized theme")
        self.assertEqual(len(self._queue_rows()), 3)

        # Replay all 3 at t_replay (+2h): 10:00 ADD, 10:01 UPDATE, 10:02 UPDATE must all succeed!
        self.clock.now = t_replay
        state["mode"] = "ok"
        res = p.recover_pending_turns(max_items=5, now=t_replay)
        self.assertEqual(res["recovered"], 3)
        self.assertEqual(res["rejected"], 0)
        active = p._store.list_active(ctx=p._ctx)
        self.assertEqual([f["content"] for f in active], ["Owner prefers solarized theme"])
        self.assertEqual(active[0]["observed_at"], t2.isoformat())
        self.assertEqual(active[0]["revision"], 3)

        # Now prove a LIVE revoke at t_replay + 5m clears replay chronology and blocks an older delayed update
        t_live_revoke = t_replay + timedelta(minutes=5)
        f_sol = active[0]
        self.assertEqual(p._store.revoke_fact(f_sol["id"], ctx=p._ctx, now=t_live_revoke)["status"], "revoked")
        upd_old = p._store.update_fact(
            "Old delayed override",
            ctx=p._ctx, replaces_id=f_sol["id"],
            memory_type="fact", verification_state="user_confirmed",
            now=t_live_revoke + timedelta(minutes=1),
            replay_observed_at=t2 + timedelta(minutes=1),
        )
        self.assertEqual(upd_old["status"], "rejected")

        # Also prove sequential replay of queued 10:00 ADD followed by 10:01 FORGET works
        f_tmp = p._store.add_fact(
            "Temporary note to forget",
            ctx=p._ctx, slot_key="tmp.note", memory_type="fact",
            verification_state="user_confirmed", now=t_replay + timedelta(minutes=10),
            replay_observed_at=t0,
        )
        self.assertEqual(f_tmp["status"], "added")
        self.assertTrue(p._store.forget_fact(
            f_tmp["id"], ctx=p._ctx, now=t_replay + timedelta(minutes=10),
            replay_observed_at=t1,
        ))
        # While a stale 09:59 forget on a 10:00 fact stays rejected
        f_keep = p._store.add_fact(
            "Keep this note",
            ctx=p._ctx, slot_key="tmp.keep", memory_type="fact",
            verification_state="user_confirmed", now=t_replay + timedelta(minutes=10),
            replay_observed_at=t0,
        )
        self.assertFalse(p._store.forget_fact(
            f_keep["id"], ctx=p._ctx, now=t_replay + timedelta(minutes=10),
            replay_observed_at=t0 - timedelta(minutes=1),
        ))
        p.shutdown()

    def test_delayed_replay_preserves_independent_episodic_facts_same_entity_attr(self) -> None:
        """Codex P2 #5062885635: independent episodic/followup facts sharing (entity, attribute) coexist."""
        t0 = self.clock.now
        t1 = t0 + timedelta(minutes=5)
        t_replay = t0 + timedelta(minutes=15)
        p = self._make_provider(lambda _s, _u: '{"ops": []}')

        # Newer live appointment on (doctor, appointment)
        live_appt = p._store.add_fact(
            "Οδοντίατρος 2026-12-30 στις 11:00",
            ctx=p._ctx, entity="doctor", attribute="appointment",
            memory_type="event", slot_key="appt.dec30",
            verification_state="user_confirmed", now=t1,
        )
        self.assertEqual(live_appt["status"], "added")

        # Older delayed event on same (doctor, appointment) with distinct slot_key -> allowed
        old_ev = p._store.add_fact(
            "Καρδιολόγος 2026-12-28 στις 09:00",
            ctx=p._ctx, entity="doctor", attribute="appointment",
            memory_type="event", slot_key="appt.dec28",
            verification_state="user_confirmed", now=t_replay, replay_observed_at=t0,
        )
        self.assertEqual(old_ev["status"], "added")
        self.assertEqual(old_ev["revision"], 1)

        # Older delayed followup_v1 appointment on same (doctor, appointment) with distinct episode_key -> allowed
        old_fu = p._store.add_fact(
            "Οφθαλμίατρος 2026-12-29 στις 16:00",
            ctx=p._ctx, entity="doctor", attribute="appointment",
            memory_type="fact",
            structured_value={"followup_v1": {
                "category": "appointment", "status": "scheduled", "responsibility": "owner",
                "episode_key": "eye-check-dec29",
                "start_at": (t0 + timedelta(days=3)).isoformat(),
            }},
            verification_state="user_confirmed", now=t_replay, replay_observed_at=t0,
        )
        self.assertEqual(old_fu["status"], "added")

        # Single-value fact conflict on same (entity, attribute) stays rejected
        live_sv = p._store.add_fact(
            "Η πόρτα του server είναι 9000",
            ctx=p._ctx, entity="gateway", attribute="port",
            memory_type="fact", verification_state="user_confirmed", now=t1,
        )
        self.assertEqual(live_sv["status"], "added")
        old_sv = p._store.add_fact(
            "Η πόρτα του server είναι 8000",
            ctx=p._ctx, entity="gateway", attribute="port",
            memory_type="fact", verification_state="user_confirmed",
            now=t_replay, replay_observed_at=t0,
        )
        self.assertEqual(old_sv["status"], "rejected")
        self.assertEqual(old_sv["reason"], "stale_delayed_replay_newer_fact_exists")
        p.shutdown()

    def test_delayed_replay_slot_conflict_respects_session_and_channel_scope(self) -> None:
        """Codex P2 #5062911263: match full scoped slot identity (visibility, session, channel)."""
        t0 = self.clock.now
        t1 = t0 + timedelta(minutes=5)
        t_replay = t0 + timedelta(minutes=15)
        p = self._make_provider(lambda _s, _u: '{"ops": []}')

        ctx_sess_b = AccessContext(
            profile_id=p._ctx.profile_id, user_id="owner-1", session_id="sess-b",
            gateway_session_key="agent:main:local:dm:owner-1", origin_channel="desktop", verified_channel="desktop",
        )
        ctx_sess_a = AccessContext(
            profile_id=p._ctx.profile_id, user_id="owner-1", session_id="sess-a",
            gateway_session_key="agent:main:local:dm:owner-1", origin_channel="desktop", verified_channel="desktop",
        )
        # Newer session-private fact in sess-b on slot draft.status
        self.assertEqual(
            p._store.add_fact(
                "Session B draft ready",
                ctx=ctx_sess_b, slot_key="draft.status", visibility="session",
                memory_type="fact", verification_state="user_confirmed", now=t1,
            )["status"],
            "added",
        )
        # Older delayed session-private fact in sess-a on same slot -> must coexist
        self.assertEqual(
            p._store.add_fact(
                "Session A draft started",
                ctx=ctx_sess_a, slot_key="draft.status", visibility="session",
                memory_type="fact", verification_state="user_confirmed",
                now=t_replay, replay_observed_at=t0,
            )["status"],
            "added",
        )
        # Same-scope newer fact in sess-b -> must still reject older replay
        same_scope_rej = p._store.add_fact(
            "Session B old draft",
            ctx=ctx_sess_b, slot_key="draft.status", visibility="session",
            memory_type="fact", verification_state="user_confirmed",
            now=t_replay, replay_observed_at=t0,
        )
        self.assertEqual(same_scope_rej["status"], "rejected")
        self.assertEqual(same_scope_rej["reason"], "stale_delayed_replay_slot")

        # Distinct applicable_channel values must not collide either
        ctx_tg = AccessContext(
            profile_id=p._ctx.profile_id, user_id="owner-1", session_id="sess-1",
            gateway_session_key="agent:main:telegram:dm:owner-1", origin_channel="telegram", verified_channel="telegram",
        )
        self.assertEqual(
            p._store.add_fact(
                "Telegram alert mode enabled",
                ctx=ctx_tg, slot_key="ui.alert_mode", visibility="user_private",
                applicable_channel="telegram", memory_type="fact",
                verification_state="user_confirmed", now=t1,
            )["status"],
            "added",
        )
        self.assertEqual(
            p._store.add_fact(
                "Desktop alert mode quiet",
                ctx=p._ctx, slot_key="ui.alert_mode", visibility="user_private",
                applicable_channel="desktop", memory_type="fact",
                verification_state="user_confirmed", now=t_replay, replay_observed_at=t0,
            )["status"],
            "added",
        )
        p.shutdown()

    def test_delayed_replay_infers_relative_expiry_from_observed_at(self) -> None:
        """Codex P2 #5062911267: relative expiry uses observation time, not recovery time."""
        t_obs = datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc)
        t_replay = datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc)
        p = self._make_provider(lambda _s, _u: '{"ops": []}')

        res = p._store.add_fact(
            "I am at home today",
            ctx=p._ctx, memory_type="temporary_state",
            verification_state="user_confirmed",
            now=t_replay, replay_observed_at=t_obs,
        )
        self.assertEqual(res["status"], "rejected")
        self.assertEqual(res["reason"], "delayed_replay_expired_fact")
        self.assertEqual(len(p._store.list_active(ctx=p._ctx, now=t_replay)), 0)

        # Same observation replayed while still valid (same day) succeeds and keeps Dec 27 expiry
        t_same_day = datetime(2026, 12, 26, 14, 0, tzinfo=timezone.utc)
        ok_res = p._store.add_fact(
            "I am at home today",
            ctx=p._ctx, memory_type="temporary_state",
            verification_state="user_confirmed",
            now=t_same_day, replay_observed_at=t_obs,
        )
        self.assertEqual(ok_res["status"], "added")
        active = p._store.list_active(ctx=p._ctx, now=t_same_day)
        self.assertEqual(len(active), 1)
        self.assertTrue(str(active[0]["valid_until"]).startswith("2026-12-27"))
        p.shutdown()

    def test_cross_connection_erase_before_fence_aborts_replay_without_llm(self) -> None:
        """Codex P1 #5062988445: revalidate claimed lease atomically when opening replay fence."""
        calls = 0
        state = {"mode": "fail"}

        def llm(_sys: str, _usr: str) -> str:
            nonlocal calls
            calls += 1
            if state["mode"] == "fail":
                raise RuntimeError("503 unavailable")
            return json.dumps({"ops": [{
                "action": "ADD",
                "content": "Should never recreate after cross-connection erase",
                "memory_type": "fact",
                "verification_state": "user_confirmed",
            }]})

        p = self._make_provider(llm)
        self._run_turn(p, 1, "Turn to purge before fence")
        seed = p._store.add_fact("Owner-1 erase target", ctx=p._ctx, now=self.clock.now)
        self.clock.advance(minutes=5)
        state["mode"] = "ok"

        orig_reval = p._revalidate_recovery_item

        def _erase_then_reval(item: Any) -> Any:
            p2 = self._make_provider(lambda _s, _u: '{"ops": []}')
            try:
                er = p2._store.erase_fact(
                    seed["id"], ctx=p._ctx, explicit_confirm=True,
                    now=self.clock.now + timedelta(seconds=1),
                )
                self.assertEqual(er["status"], "erased")
            finally:
                p2.shutdown()
            return orig_reval(item)

        p._revalidate_recovery_item = _erase_then_reval  # type: ignore[method-assign]
        before = calls
        res = p.recover_pending_turns(max_items=1, now=self.clock.now)
        self.assertEqual(calls, before)
        self.assertEqual(res["stale"], 1)
        self.assertEqual(len(self._queue_rows()), 0)
        self.assertEqual(len(p._store.list_active(ctx=p._ctx)), 0)
        p.shutdown()

    def test_delayed_replay_followup_episode_respects_session_and_channel_scope(self) -> None:
        """Codex P1 #5062988447: scope follow-up episode replay guard to visibility/session/channel."""
        t0 = self.clock.now
        t1 = t0 + timedelta(minutes=5)
        t_replay = t0 + timedelta(minutes=15)
        future_start = (t0 + timedelta(days=3)).isoformat()
        p = self._make_provider(lambda _s, _u: '{"ops": []}')

        ctx_b = AccessContext(
            profile_id=p._ctx.profile_id, user_id="owner-1", session_id="sess-b",
            gateway_session_key="agent:main:local:dm:owner-1", origin_channel="desktop", verified_channel="desktop",
        )
        ctx_a = AccessContext(
            profile_id=p._ctx.profile_id, user_id="owner-1", session_id="sess-a",
            gateway_session_key="agent:main:local:dm:owner-1", origin_channel="desktop", verified_channel="desktop",
        )
        # Closed follow-up episode "shared-ep" in session B
        self.assertEqual(
            p._store.add_fact(
                "Session B follow-up closed",
                ctx=ctx_b, visibility="session", memory_type="fact",
                verification_state="user_confirmed",
                structured_value={"followup_v1": {
                    "category": "task", "status": "completed", "responsibility": "owner",
                    "episode_key": "shared-ep",
                }},
                now=t1,
            )["status"],
            "added",
        )
        # Delayed pending follow-up with same episode_key in session A -> must succeed
        res_a = p._store.add_fact(
            "Session A follow-up scheduled",
            ctx=ctx_a, visibility="session", memory_type="fact",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "scheduled", "responsibility": "owner",
                "episode_key": "shared-ep", "check_at": future_start,
            }},
            now=t_replay, replay_observed_at=t0,
        )
        self.assertEqual(res_a["status"], "added")

        # Same-scope closed episode in session B -> must stay rejected
        res_b = p._store.add_fact(
            "Session B old delayed follow-up",
            ctx=ctx_b, visibility="session", memory_type="fact",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "scheduled", "responsibility": "owner",
                "episode_key": "shared-ep", "check_at": future_start,
            }},
            now=t_replay, replay_observed_at=t0,
        )
        self.assertEqual(res_b["status"], "rejected")
        self.assertEqual(res_b["reason"], "stale_delayed_replay_followup_episode")
        p.shutdown()


if __name__ == "__main__":
    unittest.main()
