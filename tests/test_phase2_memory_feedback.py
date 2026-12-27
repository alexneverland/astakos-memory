"""Phase 2.3 Memory Feedback regression tests.

Covers explicit EN/EL/Greeklish corrections (clean declarative ADD->UPDATE),
distinguishing helpful / incorrect / outdated / irrelevant feedback, preserving
historical records and as_of accuracy, per-fact irrelevance suppression without
affecting unrelated facts, silence immunity, circular recall_count immunity,
trust downgrade guards (uncertain/assistant_inferred cannot overwrite
user_confirmed/verified), bot/assistant/foreign/channel feedback rejection,
and recall trace signal/reason attribution while keeping schema v3 and
TRACE_SCHEMA_VERSION = "2" unchanged.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from astakos_memory import AstakosMemoryProvider
from astakos_memory.curator import validate_curator_op
from astakos_memory.recall_trace import set_recall_tracing_authorized
from astakos_memory.text_norm import FEEDBACK_KINDS, looks_like_feedback_request


class _DeterministicEmbedder:
    model_name = "det-feedback-v1"
    dim = 32

    def _vec(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in (text or "").lower().split():
            h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]


class TestPhase2FeedbackHelpers(unittest.TestCase):
    def test_feedback_intent_multilingual_and_silence_safe(self) -> None:
        self.assertEqual(FEEDBACK_KINDS, frozenset({"helpful", "irrelevant", "outdated", "incorrect"}))
        self.assertTrue(looks_like_feedback_request("Yes, that's right, confirm it.", "helpful"))
        self.assertTrue(looks_like_feedback_request("Σωστά, αυτό ισχύει.", "helpful"))
        self.assertTrue(looks_like_feedback_request("Swsta, krata to.", "helpful"))

        self.assertTrue(looks_like_feedback_request("That's wrong, actually port is 2222.", "incorrect"))
        self.assertTrue(looks_like_feedback_request("Λάθος, δεν είναι σωστό.", "incorrect"))
        self.assertTrue(looks_like_feedback_request("Lathos, den einai swsto.", "incorrect"))

        self.assertTrue(looks_like_feedback_request("That is outdated and no longer valid.", "outdated"))
        self.assertTrue(looks_like_feedback_request("Αυτό δεν ισχύει πια, παλιωσε.", "outdated"))
        self.assertTrue(looks_like_feedback_request("Den isxyei pia, paliwse.", "outdated"))

        self.assertTrue(looks_like_feedback_request("Not relevant to this question.", "irrelevant"))
        self.assertTrue(looks_like_feedback_request("Άσχετο με αυτό που ρώτησα.", "irrelevant"))
        self.assertTrue(looks_like_feedback_request("Asxeto, min to ferneis.", "irrelevant"))

        # Silence / unrelated prose must NEVER match any feedback kind
        for quiet in ("", "Thanks, got it.", "What port does Cedar use?", "Καλημέρα", "ok"):
            for k in FEEDBACK_KINDS:
                self.assertFalse(looks_like_feedback_request(quiet, k), msg=(quiet, k))

    def test_validate_curator_op_feedback_guard(self) -> None:
        allowed = {"f1"}
        op, err = validate_curator_op(
            {"action": "FEEDBACK", "replaces_id": "f1", "feedback_kind": "irrelevant"},
            allowed_ids=allowed,
            user_text="Άσχετο με αυτό που ρώτησα.",
            allow_forget=False,
        )
        self.assertIsNotNone(op, msg=err)
        self.assertEqual(op["action"], "FEEDBACK")
        self.assertEqual(op["feedback_kind"], "irrelevant")

        # Silence rejected fail-closed
        op_silent, err_silent = validate_curator_op(
            {"action": "FEEDBACK", "replaces_id": "f1", "feedback_kind": "incorrect"},
            allowed_ids=allowed,
            user_text="Thanks!",
            allow_forget=False,
        )
        self.assertIsNone(op_silent)
        self.assertEqual(err_silent, "feedback_requires_explicit_user_intent")

        # Unknown target rejected
        op_bad, _ = validate_curator_op(
            {"action": "FEEDBACK", "replaces_id": "foreign", "feedback_kind": "helpful"},
            allowed_ids=allowed,
            user_text="Yes, confirm that.",
            allow_forget=False,
        )
        self.assertIsNone(op_bad)


class TestPhase2MemoryFeedbackStoreAndCurator(unittest.TestCase):
    def _make_provider(self, td: str, clock_dt: datetime, *, llm_fn=None, trace: bool = False) -> AstakosMemoryProvider:
        home = Path(td)
        p = AstakosMemoryProvider()
        p.initialize(
            "fb-sess",
            hermes_home=str(home),
            user_id="owner-fb",
            platform="desktop",
            gateway_session_key="agent:main:local:dm:owner-fb",
            embedder=_DeterministicEmbedder(),
            llm_fn=llm_fn or (lambda _s, _u: '{"ops":[]}'),
            allow_fallback=False,
            clock=lambda: clock_dt,
        )
        if trace:
            set_recall_tracing_authorized(home, True)
            p.shutdown()
            p = AstakosMemoryProvider()
            p.initialize(
                "fb-sess",
                hermes_home=str(home),
                user_id="owner-fb",
                platform="desktop",
                gateway_session_key="agent:main:local:dm:owner-fb",
                embedder=_DeterministicEmbedder(),
                llm_fn=llm_fn or (lambda _s, _u: '{"ops":[]}'),
                allow_fallback=False,
                clock=lambda: clock_dt,
            )
        return p

    def test_clean_declarative_correction_supersedes_without_destroying_history(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
        resp = json.dumps({
            "ops": [{
                "action": "ADD",
                "slot_key": "cedar.ssh_port",
                "entity": "Cedar",
                "attribute": "port",
                "memory_type": "fact",
                "content": "Cedar SSH port is 2222.",
                "verification_state": "user_confirmed",
            }]
        })
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now, llm_fn=lambda _s, _u: resp)
            try:
                old = p._store.add_fact(
                    "Cedar SSH port is 2201.",
                    entity="Cedar",
                    attribute="port",
                    slot_key="cedar.ssh_port",
                    ctx=p._ctx,
                    now=now - timedelta(days=20),
                )
                p._curator.curate_turn(
                    "Λάθος, η θύρα SSH του Cedar είναι 2222.",
                    "Καταγράφηκε.",
                    ctx=p._ctx,
                    now=now,
                )
                active = p._store.list_active(ctx=p._ctx, now=now)
                self.assertEqual(len(active), 1)
                self.assertIn("2222", active[0]["content"])
                hist = p._store.history(ctx=p._ctx, slot_key="cedar.ssh_port", limit=10)
                self.assertEqual(len(hist), 2)
                self.assertTrue(any(h["id"] == old["id"] and h["status"] == "superseded" for h in hist))
            finally:
                p.shutdown()

    def test_feedback_kinds_helpful_incorrect_outdated_irrelevant(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now, trace=True)
            try:
                # 1. helpful promotes assistant_inferred -> user_confirmed
                f_help = p._store.add_fact("Cedar SSH port is 2222.", entity="Cedar", attribute="port", verification_state="assistant_inferred", ctx=p._ctx, now=now - timedelta(days=5))
                r_help = p._store.record_feedback(f_help["id"], "helpful", ctx=p._ctx, now=now)
                self.assertEqual(r_help["status"], "updated")
                self.assertEqual(r_help["verification_state"], "user_confirmed")

                # 2. incorrect with replacement supersedes and preserves history
                f_inc = p._store.add_fact("Atlas region is us-east-1.", entity="Atlas", slot_key="atlas.region", ctx=p._ctx, now=now - timedelta(days=10))
                r_inc = p._store.record_feedback(f_inc["id"], "incorrect", replacement_content="Atlas region is eu-west-1.", ctx=p._ctx, now=now)
                self.assertEqual(r_inc["status"], "updated")
                hist_inc = p._store.history(ctx=p._ctx, slot_key="atlas.region", limit=10)
                self.assertEqual(len(hist_inc), 2)
                self.assertTrue(any(h["id"] == f_inc["id"] and h["status"] == "superseded" for h in hist_inc))

                # 3. incorrect without replacement reversibly revokes
                f_rev = p._store.add_fact("Legacy wrong note.", entity="Harbor", ctx=p._ctx, now=now - timedelta(days=10))
                r_rev = p._store.record_feedback(f_rev["id"], "incorrect", ctx=p._ctx, now=now)
                self.assertEqual(r_rev["status"], "revoked")

                # 4. outdated without replacement archives with valid_until=now, preserving as_of prior to now
                f_out = p._store.add_fact("Old office address is 1 Main St.", entity="Owner", ctx=p._ctx, now=now - timedelta(days=30))
                r_out = p._store.record_feedback(f_out["id"], "outdated", ctx=p._ctx, now=now)
                self.assertEqual(r_out["status"], "archived")
                before = json.loads(p.handle_tool_call("astakos_history", {"query": "Old office address", "as_of": (now - timedelta(days=5)).isoformat()}))
                self.assertEqual(before["count"], 1)
                after = json.loads(p.handle_tool_call("astakos_history", {"query": "Old office address", "as_of": (now + timedelta(days=1)).isoformat()}))
                self.assertEqual(after["count"], 0)

                # 5. irrelevant suppresses only targeted fact after 2 marks, keeps unrelated fact & explicit recall
                f_irr = p._store.add_fact("Cedar SSH port is 2201.", entity="Cedar", attribute="port", ctx=p._ctx, now=now)
                p._store.record_feedback(f_irr["id"], "irrelevant", ctx=p._ctx, now=now)
                p._store.record_feedback(f_irr["id"], "irrelevant", ctx=p._ctx, now=now)
                out = p.prefetch("What SSH port does Cedar use?", session_id=p._ctx.session_id)
                self.assertIn("2222", out)
                self.assertNotIn("2201", out)
                explicit, _ = p._store.search_active("Cedar SSH port 2201", ctx=p._ctx, now=now)
                self.assertTrue(any(x["id"] == f_irr["id"] for x in explicit))

                # Trace records feedback signals & suppression reason
                db_path = Path(td) / "astakos_memory" / "astakos_memory.db"
                with closing(sqlite3.connect(str(db_path))) as conn:
                    row = conn.execute("SELECT candidates_json, rejections_json FROM recall_traces ORDER BY seq DESC LIMIT 1").fetchone()
                    self.assertIsNotNone(row)
                    cands = json.loads(row[0])
                    rejs = json.loads(row[1])
                    all_sigs = {s for c in cands for s in (c.get("signals") or [])}
                    self.assertIn("owner_verified", all_sigs)
                    self.assertIn("feedback_helpful", all_sigs)
                    self.assertTrue(any(r.get("reason_code") == "feedback_irrelevant_suppressed" for r in rejs))
            finally:
                p.shutdown()

    def test_trust_downgrade_blocked_and_circular_reinforcement_ignored(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now)
            try:
                f_conf = p._store.add_fact("Atlas backup target is /mnt/vault.", entity="Atlas", verification_state="user_confirmed", ctx=p._ctx, now=now)
                f_ver = p._store.add_fact("Atlas DR target is /mnt/dr.", entity="Atlas", verification_state="verified", ctx=p._ctx, now=now)
                self.assertEqual(p._store.update_fact("Maybe changed.", replaces_id=f_conf["id"], verification_state="uncertain", ctx=p._ctx, now=now)["status"], "rejected")
                self.assertEqual(p._store.update_fact("Probably changed.", replaces_id=f_ver["id"], verification_state="assistant_inferred", ctx=p._ctx, now=now)["status"], "rejected")

                # Inflating recall_count cannot boost assistant_inferred over user_confirmed
                f_inf = p._store.add_fact("Atlas backup target is /mnt/archive.", entity="Atlas", verification_state="assistant_inferred", ctx=p._ctx, now=now)
                with p._store._lock:
                    p._store._conn.execute("UPDATE facts SET recall_count = 999 WHERE id = ?", (f_inf["id"],))
                    p._store._conn.commit()
                cands, _ = p._store.search_active("Atlas backup target", ctx=p._ctx, now=now)
                self.assertIn("/mnt/vault", cands[0]["content"])
            finally:
                p.shutdown()

    def test_bot_foreign_channel_and_pending_followup_guards(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now)
            try:
                f = p._store.add_fact("Cedar SSH port is 2222.", entity="Cedar", visibility="user_private", ctx=p._ctx, now=now)
                bot_ctx = p._ctx.with_turn(user_id="bot:assistant")
                no_user = p._ctx.with_turn(user_id="")
                foreign = p._ctx.with_turn(user_id="other", session_id="other-s")
                tg_ctx = p._ctx.with_turn(origin_channel="telegram", caller_gsk="agent:main:telegram:dm:owner-fb")
                f_tg = p._store.add_fact("Cedar TG port is 7777.", entity="Cedar", applicable_channel="telegram", ctx=tg_ctx, now=now)

                self.assertEqual(p._store.record_feedback(f["id"], "incorrect", ctx=bot_ctx, now=now)["status"], "rejected")
                self.assertEqual(p._store.record_feedback(f["id"], "helpful", ctx=no_user, now=now)["status"], "rejected")
                self.assertEqual(p._store.record_feedback(f["id"], "irrelevant", ctx=foreign, now=now)["status"], "rejected")
                self.assertEqual(p._store.record_feedback(f_tg["id"], "incorrect", ctx=p._ctx, now=now)["status"], "rejected")

                # Outdated feedback without replacement refuses silent close of pending tracked followup_v1
                f_fu = p._store.add_fact(
                    "Waiting for Alex reply on invoice INV-77.",
                    entity="Alex",
                    memory_type="fact",
                    verification_state="user_confirmed",
                    ctx=p._ctx,
                    now=now,
                    structured_value={"followup_v1": {"category": "waiting_for_reply", "status": "pending", "responsibility": "owner", "episode_key": "inv-77"}},
                )
                r_fu = p._store.record_feedback(f_fu["id"], "outdated", ctx=p._ctx, now=now)
                self.assertEqual(r_fu["status"], "rejected")
                self.assertEqual(r_fu["reason"], "tracked_followup_requires_explicit_resolution")
            finally:
                p.shutdown()

    def test_forget_and_erase_clean_fact_feedback_and_keep_schema_v3(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now)
            try:
                f1 = p._store.add_fact("Temp note one.", entity="One", ctx=p._ctx, now=now)
                f2 = p._store.add_fact("Temp note two.", entity="Two", ctx=p._ctx, now=now)
                p._store.record_feedback(f1["id"], "irrelevant", ctx=p._ctx, now=now)
                p._store.record_feedback(f2["id"], "irrelevant", ctx=p._ctx, now=now)
                self.assertTrue(p._store.forget_fact(f1["id"], ctx=p._ctx, now=now))
                self.assertEqual(p._store.erase_fact(f2["id"], ctx=p._ctx, explicit_confirm=True, now=now)["status"], "erased")
                with p._store._lock:
                    cnt = p._store._conn.execute("SELECT COUNT(*) FROM fact_feedback").fetchone()[0]
                    ver = p._store._conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()[0]
                self.assertEqual(cnt, 0)
                self.assertEqual(ver, "3")
            finally:
                p.shutdown()

    def test_irrelevant_feedback_suppresses_1hop_bridge_and_replay_chronology_enforced(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now)
            try:
                # 1. Repeatedly irrelevant 1-hop bridge target must stay suppressed in prefetch
                tgt_bad = p._store.add_fact("Server Atlas SSH port is 2201.", entity="Atlas", attribute="port", ctx=p._ctx, now=now)
                p._store.add_fact(
                    "Project Vortex is hosted on server Atlas.",
                    entity="Vortex",
                    ctx=p._ctx,
                    now=now,
                    relationships=[{"predicate": "hosted_on", "object": "Atlas"}],
                )
                p._store.record_feedback(tgt_bad["id"], "irrelevant", ctx=p._ctx, now=now)
                p._store.record_feedback(tgt_bad["id"], "irrelevant", ctx=p._ctx, now=now)
                out = p.prefetch("What SSH port is used for project Vortex?", session_id=p._ctx.session_id)
                self.assertNotIn("2201", out)

                # 2. Delayed replay feedback cannot revoke, archive, or overwrite newer owner state/feedback
                fresh = p._store.add_fact("Cedar SSH port is 2222.", entity="Cedar", attribute="port", ctx=p._ctx, now=now)
                p._store.record_feedback(fresh["id"], "helpful", ctx=p._ctx, now=now + timedelta(hours=2))
                older_obs = now - timedelta(days=2)
                for kind in ("incorrect", "outdated", "irrelevant", "helpful"):
                    r = p._store.record_feedback(
                        fresh["id"],
                        kind,
                        ctx=p._ctx,
                        now=now + timedelta(hours=3),
                        replay_observed_at=older_obs,
                    )
                    self.assertEqual(r["status"], "rejected", msg=kind)
                    self.assertEqual(r["reason"], "stale_delayed_replay", msg=kind)
                # Delayed replacement feedback must ALSO be blocked by newer helpful feedback
                r_repl = p._store.record_feedback(
                    fresh["id"],
                    "incorrect",
                    replacement_content="Cedar SSH port is 9999.",
                    ctx=p._ctx,
                    now=now + timedelta(hours=3),
                    replay_observed_at=older_obs,
                )
                self.assertEqual(r_repl["status"], "rejected")
                self.assertEqual(r_repl["reason"], "stale_delayed_replay")
                self.assertIsNotNone(p._store._active_fact_by_id(fresh["id"], p._ctx, now=now + timedelta(hours=3)))

                # Sequential replay (day-1 helpful then day-2 irrelevant, both replayed on day-10) succeeds
                seq_f = p._store.add_fact("Harbor DNS TTL is 60s.", entity="Harbor", verification_state="assistant_inferred", ctx=p._ctx, now=now)
                r_d1 = p._store.record_feedback(seq_f["id"], "helpful", ctx=p._ctx, now=now + timedelta(days=10), replay_observed_at=now + timedelta(days=1))
                self.assertEqual(r_d1["status"], "updated")
                r_d2 = p._store.record_feedback(seq_f["id"], "irrelevant", ctx=p._ctx, now=now + timedelta(days=10), replay_observed_at=now + timedelta(days=2))
                self.assertEqual(r_d2["status"], "recorded")
                self.assertEqual(r_d2["irrelevant_count"], 1)
            finally:
                p.shutdown()

    def test_irrelevant_in_one_context_recalled_when_genuinely_relevant_later(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now)
            try:
                f_tennis = p._store.add_fact(
                    "Owner plays tennis every Saturday morning.",
                    entity="Owner",
                    memory_type="fact",
                    ctx=p._ctx,
                    now=now,
                )
                p._store.add_fact("Cedar SSH port is 2222.", entity="Cedar", attribute="port", ctx=p._ctx, now=now)
                p._store.record_feedback(f_tennis["id"], "irrelevant", ctx=p._ctx, now=now)
                p._store.record_feedback(f_tennis["id"], "irrelevant", ctx=p._ctx, now=now)

                # Suppressed for unrelated/competing query
                out_other = p.prefetch("What SSH port does Cedar use?", session_id=p._ctx.session_id)
                self.assertNotIn("tennis", out_other.lower())

                # Recalled cleanly when owner later asks directly about tennis
                out_direct = p.prefetch("Owner plays tennis every Saturday morning?", session_id=p._ctx.session_id)
                self.assertIn("tennis", out_direct.lower())
            finally:
                p.shutdown()

    def test_fact_feedback_additive_schema_v3_backup_restore_and_privacy_deletion(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            db_path = home / "astakos_memory" / "astakos_memory.db"
            backup_path = home / "backup.db"
            p = self._make_provider(td, now)
            try:
                f_rev = p._store.add_fact("Alpha backup schedule on Monday.", entity="Alpha", ctx=p._ctx, now=now)
                f_fgt = p._store.add_fact("Bravo firewall rule on Tuesday.", entity="Bravo", ctx=p._ctx, now=now - timedelta(days=40))
                f_ers = p._store.add_fact("Charlie DNS zone on Wednesday.", entity="Charlie", ctx=p._ctx, now=now)
                f_prg = p._store.add_fact("Delta monitor alert on Thursday.", entity="Delta", ctx=p._ctx, now=now - timedelta(days=40))
                for fx in (f_rev, f_fgt, f_ers, f_prg):
                    res_fb = p._store.record_feedback(fx["id"], "irrelevant", ctx=p._ctx, now=now)
                    self.assertEqual(res_fb["status"], "recorded")

                # SQLite backup preserves fact_feedback and schema_version == '3'
                with p._store._lock, closing(sqlite3.connect(str(backup_path))) as bk_conn:
                    p._store._conn.backup(bk_conn)
                with closing(sqlite3.connect(str(backup_path))) as bk_conn:
                    ver = bk_conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()[0]
                    fb_cnt = bk_conn.execute("SELECT COUNT(*) FROM fact_feedback").fetchone()[0]
                self.assertEqual(ver, "3")
                self.assertEqual(fb_cnt, 4)

                # Revoke preserves feedback across restore; forget/erase/purge leave 0 rows
                self.assertEqual(p._store.revoke_fact(f_rev["id"], ctx=p._ctx, now=now)["status"], "revoked")
                self.assertEqual(p._store.restore_fact(f_rev["id"], ctx=p._ctx, now=now)["status"], "restored")
                self.assertTrue(p._store.forget_fact(f_fgt["id"], ctx=p._ctx, now=now))
                self.assertEqual(p._store.erase_fact(f_ers["id"], ctx=p._ctx, explicit_confirm=True, now=now)["status"], "erased")
                self.assertTrue(p._store.forget_fact(f_prg["id"], ctx=p._ctx, now=now - timedelta(days=35)))
                purge_res = p._store.purge_forgotten_facts(ctx=p._ctx, older_than_days=30, explicit_confirm=True, now=now)
                self.assertEqual(purge_res["purged_count"], 1)

                with p._store._lock:
                    rem = [r[0] for r in p._store._conn.execute("SELECT fact_id FROM fact_feedback").fetchall()]
                self.assertEqual(rem, [f_rev["id"]])
            finally:
                p.shutdown()

            # Simulate pre-2.3 schema_version == '3' DB without fact_feedback -> additive creation on reopen
            with closing(sqlite3.connect(str(db_path))) as conn:
                conn.execute("DROP TABLE fact_feedback")
                conn.execute("COMMIT" if conn.in_transaction else "SELECT 1")
                ver_before = conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()[0]
                self.assertEqual(ver_before, "3")

            p2 = self._make_provider(td, now)
            try:
                with p2._store._lock:
                    tbl = p2._store._conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='fact_feedback'"
                    ).fetchone()
                    ver_after = p2._store._conn.execute(
                        "SELECT value FROM schema_meta WHERE key='schema_version'"
                    ).fetchone()[0]
                self.assertIsNotNone(tbl)
                self.assertEqual(ver_after, "3")
            finally:
                p2.shutdown()

    def test_plain_text_feedback_and_slot_only_update_reject_stale_followup_clone(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now)
            try:
                old_sv = {
                    "followup_v1": {
                        "category": "appointment",
                        "status": "scheduled",
                        "responsibility": "owner",
                        "episode_key": "dentist-tue",
                        "start_at": "2026-12-22T10:00:00+02:00",
                    }
                }
                fu = p._store.add_fact(
                    "Dentist appointment on Tuesday Dec 22 at 10:00.",
                    entity="Dentist",
                    slot_key="followup.dentist",
                    structured_value=old_sv,
                    memory_type="fact",
                    verification_state="user_confirmed",
                    ctx=p._ctx,
                    now=now,
                )
                self.assertEqual(fu["status"], "added")

                # 1. Plain-text record_feedback replacement without followup_v1 must not clone stale schedule
                r_fb = p._store.record_feedback(
                    fu["id"],
                    "incorrect",
                    replacement_content="Dentist moved to Friday Dec 25 at 14:00.",
                    source="curator",
                    ctx=p._ctx,
                    now=now + timedelta(minutes=5),
                )
                self.assertEqual(r_fb["status"], "rejected")
                self.assertEqual(r_fb["reason"], "tracked_followup_requires_revision_and_envelope")

                # 2. Slot-only update (replaces_id=None) without followup_v1 must not clone stale schedule
                r_slot = p._store.update_fact(
                    "Dentist moved to Friday Dec 25 at 14:00.",
                    slot_key="followup.dentist",
                    source="curator",
                    ctx=p._ctx,
                    now=now + timedelta(minutes=5),
                )
                self.assertEqual(r_slot["status"], "rejected")
                self.assertEqual(r_slot["reason"], "tracked_followup_requires_revision_and_envelope")

                # Positive control: explicit replaces_id with updated followup_v1 succeeds
                new_sv = {
                    "followup_v1": {
                        "category": "appointment",
                        "status": "scheduled",
                        "responsibility": "owner",
                        "episode_key": "dentist-tue",
                        "start_at": "2026-12-25T14:00:00+02:00",
                    }
                }
                r_ok = p._store.update_fact(
                    "Dentist moved to Friday Dec 25 at 14:00.",
                    replaces_id=fu["id"],
                    expected_revision=fu["revision"],
                    slot_key="followup.dentist",
                    structured_value=new_sv,
                    source="curator",
                    ctx=p._ctx,
                    now=now + timedelta(minutes=6),
                )
                self.assertEqual(r_ok["status"], "updated")

                # Positive control: record_feedback("incorrect") without replacement still revokes cleanly
                r_rev = p._store.record_feedback(
                    r_ok["id"],
                    "incorrect",
                    source="curator",
                    ctx=p._ctx,
                    now=now + timedelta(minutes=7),
                )
                self.assertEqual(r_rev["status"], "revoked")
            finally:
                p.shutdown()


if __name__ == "__main__":
    unittest.main()
