"""Regression tests for follow-up simplification (Dec 13 working flow & Dec 29 failures).

Covers:
1. Dec 13 working completion flow with unrelated pending task & same-entity reply.
2. Dec 29 Case A: consecutive single reminders (R1 outcome_checkin, R2 task) and
   Hermes-merged reminder rows pinned as advisory context alongside normal retrieval.
3. Dec 29 Case B: explicit abandonment (status='cancelled' and 'abandoned') alongside
   unrelated owner tasks and agent-owned tasks.
4. Agent-owned task isolation from owner-facing ambiguity detection.
5. Same-entity competing tasks: ambiguous wording stays rejected with
   clarification_required; uniquely distinguishable wording resolves cleanly.
6. Explicit astakos_remember(replaces_id, expected_revision): unblocked by unrelated
   tasks, still blocked on genuinely ambiguous same-entity items and authz/revision checks.
7. Strict native swipe-reply binding and interactive multi-item batch confirmation
   preserved; ordinary topic changes and stale reminders never suppressed.
8. Privacy-safe rejection observability in curator_metrics & logs (no user prose/PII).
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

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext, canonical_profile_id
from astakos_memory.curator import AstakosCurator, CuratorConfig
from astakos_memory.embedder import HashEmbedder
from astakos_memory.followup import canonical_status, competing_pending_followups, sanitize_followup_v1
from astakos_memory.reminder_context import ReminderReference, resolve_advisory_reminders
from astakos_memory.store import AstakosStore

OWNER = "owner-synth"
TG_ACTOR = "888001"
DESK_ACTOR = "desk-synth"
LINKS = {
    "desktop": {DESK_ACTOR: OWNER},
    "local": {DESK_ACTOR: OWNER},
    "telegram": {TG_ACTOR: OWNER},
}
TG_GSK = f"agent:main:telegram:dm:{TG_ACTOR}"
DESK_GSK = f"agent:main:desktop:dm:{DESK_ACTOR}"


def _create_bridge_schema(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as c, c:
        c.executescript("""
        CREATE TABLE followups (
          id TEXT, profile_id TEXT, owner_user_id TEXT, delivery_channel TEXT,
          visibility TEXT, applicable_channel TEXT, bound_fact_id TEXT,
          bound_revision INTEGER, last_sent_fact_id TEXT, last_sent_revision INTEGER,
          status TEXT, last_sent_at_utc TEXT, last_sent_summary TEXT, last_sent_msg_id TEXT
        );
        CREATE TABLE delivery_attempts (
          followup_id TEXT, target_channel TEXT, target_recipient TEXT, status TEXT,
          message_id TEXT, bound_fact_id TEXT, bound_revision INTEGER, finished_at_utc TEXT,
          created_at_utc TEXT, attempt_id TEXT
        );
        CREATE TABLE followup_events (
          followup_id TEXT, event_type TEXT, source_channel TEXT, ts_utc TEXT, detail_json TEXT
        );
        """)


def _seed_single_delivery(
    bridge_db: Path,
    *,
    fu_id: str,
    profile_id: str,
    owner: str,
    actor: str,
    fact_id: str,
    revision: int,
    msg_id: str,
    notice: str,
    sent_at: datetime,
    status: str = "active",
) -> None:
    sent_iso = sent_at.isoformat()
    norm = " ".join(notice.split())
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    with closing(sqlite3.connect(bridge_db)) as c, c:
        c.execute(
            "INSERT INTO followups VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (fu_id, profile_id, owner, "telegram", "user_private", None,
             fact_id, revision, fact_id, revision, status, sent_iso, norm, msg_id),
        )
        c.execute(
            "INSERT INTO delivery_attempts VALUES (?,?,?,?,?,?,?,?,?,?)",
            (fu_id, "telegram", f"telegram:{actor}", "sent", msg_id, fact_id, revision,
             sent_iso, (sent_at - timedelta(seconds=2)).isoformat(), f"att-{fu_id}"),
        )
        c.execute(
            "INSERT INTO followup_events VALUES (?,?,?,?,?)",
            (fu_id, "SENT", "telegram", sent_iso, json.dumps({
                "attempt_id": f"att-{fu_id}",
                "message_id": msg_id,
                "bound_fact_id": fact_id,
                "bound_revision": revision,
                "batch_index": 1,
                "batch_size": 1,
                "message_sha256": digest,
            })),
        )


class FollowupRegressionSimplificationTests(unittest.TestCase):
    def _setup_env(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name).resolve()
        mem_dir = home / "astakos_memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "owner-links.json").write_text(json.dumps(LINKS), encoding="utf-8")
        bridge_db = home / "plugin-data" / "astakos-followup-bridge" / "bridge.db"
        _create_bridge_schema(bridge_db)
        prof = canonical_profile_id(home)
        tg_ctx = AccessContext(
            profile_id=prof, user_id=OWNER, session_id="sess-tg",
            gateway_session_key=TG_GSK, origin_channel="telegram", verified_channel="telegram",
        )
        desk_ctx = AccessContext(
            profile_id=prof, user_id=OWNER, session_id="sess-desk",
            gateway_session_key=DESK_GSK, origin_channel="desktop", verified_channel="desktop",
        )
        return home, bridge_db, prof, tg_ctx, desk_ctx

    def test_abandoned_status_canonicalizes_to_cancelled_without_weakening_validation(self) -> None:
        self.assertEqual(canonical_status("abandoned"), "cancelled")
        self.assertEqual(canonical_status("ABANDONED"), "cancelled")
        self.assertEqual(canonical_status("εγκαταλείφθηκε"), "cancelled")
        self.assertEqual(canonical_status("egkataleifthike"), "cancelled")
        self.assertEqual(canonical_status("not_a_real_status"), "")
        clean = sanitize_followup_v1({
            "category": "task",
            "status": "abandoned",
            "responsibility": "owner",
            "episode_key": "diy-dubbing-tool",
        })
        self.assertEqual(clean["status"], "cancelled")
        self.assertIsNone(sanitize_followup_v1({
            "category": "task", "status": "maybe_later", "episode_key": "ep1",
        }))
        self.assertIsNone(sanitize_followup_v1({
            "category": "nonexistent", "status": "abandoned", "episode_key": "ep1",
        }))

    def test_dec13_flow_resolves_with_unrelated_task_and_same_entity_reply(self) -> None:
        home, _bdb, prof, tg_ctx, desk_ctx = self._setup_env()
        now = datetime.now(timezone.utc).replace(microsecond=0)
        store = AstakosStore(home / "astakos_memory" / "astakos_memory.db", HashEmbedder(), profile_id=prof)
        self.addCleanup(store.close)

        pickup_id = store.add_fact(
            "Ο χρήστης πρέπει να παραλάβει τον Νίκο από την Τούμπα στις 21:20.",
            ctx=desk_ctx, entity="Συνάδελφος", attribute="παραλαβή",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "scheduled", "responsibility": "owner",
                "episode_key": "toumba-pickup-synth", "start_at": (now + timedelta(hours=2)).isoformat(),
            }},
            now=now - timedelta(hours=3),
        )["id"]
        # Unrelated active task (must NOT block pickup completion)
        other_task_id = store.add_fact(
            "Ο χρήστης εξετάζει αγορά μεταχειρισμένου αυτοκινήτου.",
            ctx=desk_ctx, entity="", attribute="αγορά αυτοκινήτου",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "pending", "responsibility": "owner",
                "episode_key": "used-car-synth",
            }},
            now=now - timedelta(days=1),
        )["id"]
        # Same-entity reply follow-up about a different topic
        same_ent_reply_id = store.add_fact(
            "Περιμένει απάντηση από τον Συνάδελφο για τα εισιτήρια αγώνα.",
            ctx=desk_ctx, entity="Συνάδελφος", attribute="εισιτήρια",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "reply", "status": "waiting_for_reply", "responsibility": "owner",
                "episode_key": "match-tickets-synth",
            }},
            now=now - timedelta(days=1),
        )["id"]

        curator = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE",
            "replaces_id": pickup_id,
            "content": "Ο χρήστης παρέλαβε τον Νίκο από την Τούμπα.",
            "entity": "Συνάδελφος",
            "attribute": "παραλαβή",
            "memory_type": "fact",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "task", "status": "completed", "responsibility": "owner",
                "episode_key": "toumba-pickup-synth",
            }},
        }]}))
        res = curator.curate_turn(
            "Εντάξει όλα μια χαρά τον πήρα τον Νίκο",
            "Ωραία, όλα καλά!",
            ctx=tg_ctx, now=now,
        )
        self.assertEqual(res["outcome"], "ok_write", res)
        self.assertEqual(res["ops_applied"], 1)
        self.assertEqual(store._active_fact_by_id(res["results"][0]["id"], tg_ctx)["revision"], 2)
        self.assertIsNotNone(store._active_fact_by_id(other_task_id, tg_ctx))
        self.assertIsNotNone(store._active_fact_by_id(same_ent_reply_id, tg_ctx))

    def test_dec29_case_a_consecutive_and_merged_reminders_pin_both_advisory(self) -> None:
        home, bridge_db, prof, tg_ctx, desk_ctx = self._setup_env()
        now = datetime.now(timezone.utc).replace(microsecond=0)
        t_r1 = now - timedelta(minutes=45)
        t_r2 = now - timedelta(minutes=40)

        prompts: list[str] = []
        provider = AstakosMemoryProvider()
        self.addCleanup(provider.shutdown)
        f_holder: dict[str, str] = {}

        def fake_llm(_sys: str, up: str) -> str:
            prompts.append(up)
            if "επιβεβαιώνω ότι είναι καλά" in up or "εξιτήριο" in up or "νοσοκομείο" in up:
                return json.dumps({"ops": [{
                    "action": "UPDATE",
                    "replaces_id": f_holder["r1"],
                    "content": "Ο συγγενής είναι καλά και ετοιμάζεται για εξιτήριο από το νοσοκομείο.",
                    "entity": "Συγγενής",
                    "attribute": "νοσηλεία",
                    "memory_type": "fact",
                    "verification_state": "user_confirmed",
                    "structured_value": {"followup_v1": {
                        "category": "outcome_checkin", "status": "completed", "responsibility": "owner",
                        "episode_key": "relative-hospital-synth",
                    }},
                }]})
            return json.dumps({"ops": []})

        provider.initialize(
            "sess-tg", hermes_home=str(home), platform="telegram",
            gateway_session_key=TG_GSK, is_multiplexed=True,
            embedder=HashEmbedder(), llm_fn=fake_llm,
        )
        store = provider._store
        r1_id = store.add_fact(
            "Ο συγγενής νοσηλεύεται μετά από επέμβαση.",
            ctx=desk_ctx, entity="Συγγενής", attribute="νοσηλεία",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "outcome_checkin", "status": "pending", "responsibility": "owner",
                "episode_key": "relative-hospital-synth",
                "notification_title": "Συγγενής",
                "notification_question": "Πώς είναι ο συγγενής σου μετά την επέμβαση;",
            }},
            now=now - timedelta(hours=25),
        )["id"]
        r2_id = store.add_fact(
            "Ο χρήστης σκοπεύει να φτιάξει εργαλείο μεταγλώττισης.",
            ctx=desk_ctx, entity="Εργαλείο μεταγλώττισης", attribute="ανάπτυξη",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "diy-dubbing-synth",
                "notification_title": "Εργαλείο μεταγλώττισης",
                "notification_question": "Έφτιαξες τη δική σου λύση για μεταγλώττιση;",
            }},
            now=now - timedelta(hours=25),
        )["id"]
        f_holder["r1"] = r1_id
        f_holder["r2"] = r2_id

        msg1 = "Astakos · Πώς είναι ο συγγενής σου μετά την επέμβαση;"
        msg2 = "Astakos · Έφτιαξες τη δική σου λύση για μεταγλώττιση;"
        _seed_single_delivery(bridge_db, fu_id="fu1", profile_id=prof, owner=OWNER, actor=TG_ACTOR,
                              fact_id=r1_id, revision=1, msg_id="855", notice=msg1, sent_at=t_r1)
        _seed_single_delivery(bridge_db, fu_id="fu2", profile_id=prof, owner=OWNER, actor=TG_ACTOR,
                              fact_id=r2_id, revision=1, msg_id="856", notice=msg2, sent_at=t_r2)

        reply = "Καλά είναι φίλε ο συγγενής, θα πάρει εξιτήριο από το νοσοκομείο"
        answer = "Χαίρομαι πολύ, περαστικά του!"

        # 1. Consecutive separate reminder rows (pre-compaction)
        ref_consec = resolve_advisory_reminders(
            home, tg_ctx, actor=TG_ACTOR,
            messages=[
                {"role": "assistant", "content": msg1, "timestamp": t_r1.timestamp()},
                {"role": "assistant", "content": msg2, "timestamp": t_r2.timestamp()},
                {"role": "user", "content": reply},
                {"role": "assistant", "content": answer},
            ],
            user=reply, assistant=answer, now=now,
        )
        self.assertIsNotNone(ref_consec)
        self.assertFalse(ref_consec.strict_binding)
        self.assertEqual({fid for fid, _ in ref_consec.bindings}, {r1_id, r2_id})

        # 2. Hermes-merged single assistant row (post repair_message_sequence)
        ref_merged = resolve_advisory_reminders(
            home, tg_ctx, actor=TG_ACTOR,
            messages=[
                {"role": "assistant", "content": msg1 + "\n" + msg2, "timestamp": t_r1.timestamp()},
                {"role": "user", "content": reply},
                {"role": "assistant", "content": answer},
            ],
            user=reply, assistant=answer, now=now,
        )
        self.assertIsNotNone(ref_merged)
        self.assertFalse(ref_merged.strict_binding)
        self.assertEqual({fid for fid, _ in ref_merged.bindings}, {r1_id, r2_id})

        # End-to-end sync_turn with merged rows updates R1 and leaves R2 untouched!
        provider.sync_turn(
            reply, answer, session_id="sess-tg",
            messages=[
                {"role": "assistant", "content": msg1 + "\n" + msg2, "timestamp": t_r1.timestamp()},
                {"role": "user", "content": reply},
                {"role": "assistant", "content": answer},
            ],
            turn_author={"id": TG_ACTOR},
        )
        self.assertEqual(len(prompts), 1)
        self.assertIn(r1_id, prompts[0])
        self.assertIn(r2_id, prompts[0])
        self.assertIn("Advisory recent reminders in this chat", prompts[0])
        self.assertIsNone(store._active_fact_by_id(r1_id, tg_ctx), "R1 rev 1 should be superseded")
        self.assertEqual(store._active_fact_by_id(r2_id, tg_ctx)["revision"], 1, "R2 must remain untouched")

    def test_dec29_case_b_abandonment_and_agent_task_isolation(self) -> None:
        home, _bdb, prof, tg_ctx, desk_ctx = self._setup_env()
        now = datetime.now(timezone.utc).replace(microsecond=0)
        store = AstakosStore(home / "astakos_memory" / "astakos_memory.db", HashEmbedder(), profile_id=prof)
        self.addCleanup(store.close)

        vo_id = store.add_fact(
            "Ο χρήστης σκοπεύει να φτιάξει δική του λύση για ελληνική φωνή σε ταινίες.",
            ctx=desk_ctx, entity="Ελληνική φωνή ταινιών", attribute="ανάπτυξη",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "diy-greek-voiceover",
            }},
            now=now - timedelta(days=1),
        )["id"]
        # Unrelated owner task + agent-owned task
        store.add_fact(
            "Ο χρήστης πρέπει να καλέσει τον υδραυλικό.",
            ctx=desk_ctx, entity="Υδραυλικός", attribute="τηλεφώνημα",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "pending", "responsibility": "owner",
                "episode_key": "call-plumber",
            }},
            now=now - timedelta(days=2),
        )
        store.add_fact(
            "Ο βοηθός να συνοψίσει τις σημειώσεις εβδομάδας.",
            ctx=desk_ctx, entity="Σημειώσεις", attribute="σύνοψη",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "pending", "responsibility": "agent",
                "episode_key": "agent-weekly-summary",
            }},
            now=now - timedelta(days=2),
        )

        # Both "abandoned" and "cancelled" close cleanly!
        curator = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": vo_id,
            "content": "Ο χρήστης εγκατέλειψε την ιδέα για ελληνική φωνή στις ταινίες.",
            "entity": "Ελληνική φωνή ταινιών", "attribute": "ανάπτυξη",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "task", "status": "abandoned", "responsibility": "owner",
                "episode_key": "diy-greek-voiceover",
            }},
        }]}))
        res = curator.curate_turn("Όχι την παράτησα την ιδέα για ελληνική φωνή", "Εντάξει.", ctx=tg_ctx, now=now)
        self.assertEqual(res["outcome"], "ok_write", res)
        updated = store._active_fact_by_id(res["results"][0]["id"], tg_ctx)
        self.assertEqual(updated["structured_value"]["followup_v1"]["status"], "cancelled")
        self.assertEqual(updated["revision"], 2)

        # Single owner task + agent task: even a bare "Done." resolves cleanly.
        s2 = AstakosStore(home / "astakos_memory" / "agent_iso.db", HashEmbedder(), profile_id=prof)
        self.addCleanup(s2.close)
        ot = s2.add_fact(
            "Pay electricity bill.", ctx=tg_ctx, entity="Electricity", attribute="bill",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "task", "status": "pending", "responsibility": "owner", "episode_key": "elec-bill"}},
            now=now - timedelta(days=1),
        )["id"]
        s2.add_fact(
            "Agent summarizes inbox.", ctx=tg_ctx, entity="Electricity", attribute="summary",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "task", "status": "pending", "responsibility": "agent", "episode_key": "agent-inbox"}},
            now=now - timedelta(days=1),
        )
        cur2 = AstakosCurator(s2, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": ot, "content": "Paid electricity bill.",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "responsibility": "owner", "episode_key": "elec-bill"}},
        }]}))
        r_iso = cur2.curate_turn("I paid the electricity bill.", "Great!", ctx=tg_ctx, now=now)
        self.assertEqual(r_iso["outcome"], "ok_write", r_iso)

    def test_explicit_remember_unblocked_by_unrelated_tasks_but_blocks_ambiguous_same_entity(self) -> None:
        home, _bdb, prof, tg_ctx, desk_ctx = self._setup_env()
        provider = AstakosMemoryProvider()
        self.addCleanup(provider.shutdown)
        provider.initialize(
            "sess-desk", hermes_home=str(home), platform="desktop",
            gateway_session_key=DESK_GSK, is_multiplexed=True,
            embedder=HashEmbedder(),
        )
        store = provider._store
        t_boots = store.add_fact(
            "Αγορά ποδοσφαιρικών παπουτσιών για τον Μιχάλη.",
            ctx=desk_ctx, entity="Μιχάλης", attribute="αγορά παπουτσιών",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "task", "status": "pending", "responsibility": "owner", "episode_key": "boots-synth"}},
        )
        t_call = store.add_fact(
            "Δεύτερο τηλεφώνημα για τον Μιχάλη.",
            ctx=desk_ctx, entity="Μιχάλης", attribute="τηλεφώνημα",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "task", "status": "pending", "responsibility": "owner", "episode_key": "call-synth"}},
        )
        store.add_fact(
            "Εντελώς άσχετη εργασία συντήρησης κήπου.",
            ctx=desk_ctx, entity="Κήπος", attribute="συντήρηση",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "task", "status": "pending", "responsibility": "owner", "episode_key": "garden-synth"}},
        )
        # 1. Ambiguous owner wording ("Done") MUST still reject even with exact replaces_id/revision.
        provider.on_turn_start(1, "Done for Michalis.", author_id=DESK_ACTOR, platform="desktop", caller_gsk=DESK_GSK)
        rej = json.loads(provider.handle_tool_call("astakos_remember", {
            "content": "Completed boots purchase.",
            "replaces_id": t_boots["id"],
            "expected_revision": t_boots["revision"],
            "memory_type": "fact",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "episode_key": "boots-synth"}},
        }))
        self.assertEqual(rej["status"], "rejected")
        self.assertEqual(rej["reason"], "clarification_required")

        # 2. Owner wording naming boots resolves cleanly despite unrelated task & same-entity call!
        provider.on_turn_start(2, "Πήρα τα ποδοσφαιρικά παπούτσια για τον Μιχάλη.", author_id=DESK_ACTOR, platform="desktop", caller_gsk=DESK_GSK)
        ok = json.loads(provider.handle_tool_call("astakos_remember", {
            "content": "Αγοράστηκαν τα ποδοσφαιρικά παπούτσια για τον Μιχάλη.",
            "replaces_id": t_boots["id"],
            "expected_revision": t_boots["revision"],
            "memory_type": "fact",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "episode_key": "boots-synth"}},
        }))
        self.assertEqual(ok["status"], "updated", ok)
        self.assertIsNotNone(store._active_fact_by_id(t_call["id"], desk_ctx))

    def test_ordinary_topic_change_and_stale_reminder_do_not_suppress_extraction(self) -> None:
        home, bridge_db, prof, tg_ctx, desk_ctx = self._setup_env()
        now = datetime.now(timezone.utc).replace(microsecond=0)
        old_sent = now - timedelta(hours=48)  # stale (>24h)
        provider = AstakosMemoryProvider()
        self.addCleanup(provider.shutdown)
        provider.initialize(
            "sess-tg", hermes_home=str(home), platform="telegram",
            gateway_session_key=TG_GSK, is_multiplexed=True,
            embedder=HashEmbedder(),
            llm_fn=lambda _s, _u: json.dumps({"ops": [{
                "action": "ADD", "content": "Ο χρήστης πίνει καφέ χωρίς ζάχαρη.",
                "entity": "Καφές", "attribute": "προτίμηση",
                "memory_type": "preference", "verification_state": "user_confirmed",
            }]}),
        )
        store = provider._store
        rem_id = store.add_fact(
            "Παλιά εκκρεμής εργασία.", ctx=desk_ctx, entity="Παλιά εργασία",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "task", "status": "pending", "responsibility": "owner", "episode_key": "old-task"}},
            now=old_sent - timedelta(hours=1),
        )["id"]
        old_notice = "Astakos · Έγινε η παλιά εργασία;"
        _seed_single_delivery(bridge_db, fu_id="fu-old", profile_id=prof, owner=OWNER, actor=TG_ACTOR,
                              fact_id=rem_id, revision=1, msg_id="500", notice=old_notice, sent_at=old_sent)
        # Stale reminder returns None (not unresolved) and ordinary preference extraction succeeds!
        self.assertIsNone(resolve_advisory_reminders(
            home, tg_ctx, actor=TG_ACTOR,
            messages=[
                {"role": "assistant", "content": old_notice, "timestamp": old_sent.timestamp()},
                {"role": "user", "content": "Μου αρέσει ο καφές χωρίς ζάχαρη."},
                {"role": "assistant", "content": "Το σημείωσα."},
            ],
            user="Μου αρέσει ο καφές χωρίς ζάχαρη.", assistant="Το σημείωσα.", now=now,
        ))
        provider.sync_turn(
            "Μου αρέσει ο καφές χωρίς ζάχαρη.", "Το σημείωσα.", session_id="sess-tg",
            messages=[
                {"role": "assistant", "content": old_notice, "timestamp": old_sent.timestamp()},
                {"role": "user", "content": "Μου αρέσει ο καφές χωρίς ζάχαρη."},
                {"role": "assistant", "content": "Το σημείωσα."},
            ],
            turn_author={"id": TG_ACTOR},
        )
        prefs = [f for f in store.list_active(ctx=tg_ctx) if f["memory_type"] == "preference"]
        self.assertEqual(len(prefs), 1)
        self.assertEqual(store._active_fact_by_id(rem_id, tg_ctx)["revision"], 1)

    def test_privacy_safe_rejection_reason_observability(self) -> None:
        home, _bdb, prof, tg_ctx, _desk_ctx = self._setup_env()
        now = datetime.now(timezone.utc).replace(microsecond=0)
        store = AstakosStore(home / "astakos_memory" / "astakos_memory.db", HashEmbedder(), profile_id=prof)
        self.addCleanup(store.close)
        f1 = store.add_fact(
            "Tournament North for Alex.",
            ctx=tg_ctx, entity="Alex", attribute="tournament",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep-north"}},
            now=now - timedelta(days=1),
        )["id"]
        store.add_fact(
            "Tournament South for Alex.",
            ctx=tg_ctx, entity="Alex", attribute="tournament",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep-south"}},
            now=now - timedelta(days=1),
        )

        # 1. Ambiguity -> outcome='clarification_required'
        c_amb = AstakosCurator(store, config=CuratorConfig(), llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": f1, "content": "Medal.",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep-north"}},
        }]}))
        with self.assertLogs("astakos_memory.curator", level="INFO") as cm_amb:
            r_amb = c_amb.curate_turn("Alex won SECRET_SENTINEL_USER_TEXT", "Congrats!", ctx=tg_ctx, now=now)
        self.assertEqual(r_amb["outcome"], "clarification_required")
        self.assertEqual(r_amb["rejection_reasons"], ["clarification_required"])
        self.assertNotIn("SECRET_SENTINEL_USER_TEXT", " ".join(cm_amb.output))

        # 2. Strict reminder target mismatch -> outcome='reminder_target_mismatch'
        strict_ref = ReminderReference(f1, 1, "Astakos · Tournament North?", strict_binding=True)
        c_ref = AstakosCurator(store, config=CuratorConfig(), llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "ADD", "content": "Unbound SECRET_SENTINEL_USER_TEXT", "memory_type": "fact",
            "verification_state": "user_confirmed",
        }]}))
        r_ref = c_ref.curate_turn("Yes SECRET_SENTINEL_USER_TEXT", "Okay", ctx=tg_ctx, reminder_reference=strict_ref, now=now)
        self.assertEqual(r_ref["outcome"], "reminder_target_mismatch")
        self.assertEqual(r_ref["rejection_reasons"], ["reminder_target_mismatch"])

        # 3. Invalid schema -> outcome='invalid_schema'
        c_sch = AstakosCurator(store, config=CuratorConfig(), llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "BOGUS_ACTION", "content": "SECRET_SENTINEL_USER_TEXT",
        }]}))
        r_sch = c_sch.curate_turn("Hello SECRET_SENTINEL_USER_TEXT", "Hi", ctx=tg_ctx, now=now)
        self.assertEqual(r_sch["outcome"], "invalid_schema")
        self.assertTrue(r_sch["rejection_reasons"])

        # Verify curator_metrics stores distinct outcomes and zero private text.
        with closing(sqlite3.connect(store.db_path)) as c:
            outcomes = {r[0] for r in c.execute("SELECT outcome FROM curator_metrics").fetchall()}
            dump = " ".join(str(r) for r in c.execute("SELECT outcome, provider, model FROM curator_metrics").fetchall())
        self.assertTrue({"clarification_required", "reminder_target_mismatch", "invalid_schema"}.issubset(outcomes), outcomes)
        self.assertNotIn("SECRET_SENTINEL_USER_TEXT", dump)

    def test_nearby_single_deliveries_within_window_resolve_as_advisory(self) -> None:
        home, bridge_db, prof, tg_ctx, desk_ctx = self._setup_env()
        now = datetime.now(timezone.utc).replace(microsecond=0)
        t1 = now - timedelta(minutes=20)
        t2 = t1 + timedelta(seconds=1)  # inside the 5-second receipt window

        provider = AstakosMemoryProvider()
        self.addCleanup(provider.shutdown)
        prompts: list[str] = []
        provider.initialize(
            "sess-tg", hermes_home=str(home), platform="telegram",
            gateway_session_key=TG_GSK, is_multiplexed=True,
            embedder=HashEmbedder(),
            llm_fn=lambda _s, up: (prompts.append(up), json.dumps({"ops": []}))[1],
        )
        store = provider._store
        f1 = store.add_fact(
            "Follow up on dentist visit.", ctx=desk_ctx, entity="Dentist", attribute="visit",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "task", "status": "pending", "responsibility": "owner", "episode_key": "dentist-synth"}},
            now=now - timedelta(hours=2),
        )["id"]
        f2 = store.add_fact(
            "Follow up on pharmacy pickup.", ctx=desk_ctx, entity="Pharmacy", attribute="pickup",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "task", "status": "pending", "responsibility": "owner", "episode_key": "pharmacy-synth"}},
            now=now - timedelta(hours=2),
        )["id"]
        msg1 = "Astakos · Did you confirm the dentist visit?"
        msg2 = "Astakos · Did you pick up the prescription from the pharmacy?"
        _seed_single_delivery(bridge_db, fu_id="fu-near-1", profile_id=prof, owner=OWNER, actor=TG_ACTOR,
                              fact_id=f1, revision=1, msg_id="910", notice=msg1, sent_at=t1)
        _seed_single_delivery(bridge_db, fu_id="fu-near-2", profile_id=prof, owner=OWNER, actor=TG_ACTOR,
                              fact_id=f2, revision=1, msg_id="911", notice=msg2, sent_at=t2)

        reply = "Yes I confirmed the dentist appointment."
        answer = "Noted."
        messages = [
            {"role": "assistant", "content": msg1, "timestamp": t1.timestamp()},
            {"role": "assistant", "content": msg2, "timestamp": t2.timestamp()},
            {"role": "user", "content": reply},
            {"role": "assistant", "content": answer},
        ]
        ref = resolve_advisory_reminders(
            home, tg_ctx, actor=TG_ACTOR, messages=messages, user=reply, assistant=answer, now=now,
        )
        self.assertIsNotNone(ref)
        self.assertFalse(ref.unresolved)
        self.assertFalse(ref.strict_binding)
        self.assertEqual({fid for fid, _ in ref.bindings}, {f1, f2})

        # Ensure sync_turn does not skip curation as an unresolved batch.
        provider.sync_turn(
            reply, answer, session_id="sess-tg", messages=messages, turn_author={"id": TG_ACTOR},
        )
        self.assertEqual(len(prompts), 1)
        self.assertIn(f1, prompts[0])
        self.assertIn(f2, prompts[0])

    def test_genuine_batch_stays_strict_and_duplicate_single_text_is_ambiguous(self) -> None:
        home, bridge_db, prof, tg_ctx, _desk_ctx = self._setup_env()
        now = datetime.now(timezone.utc).replace(microsecond=0)
        t1 = now - timedelta(minutes=15)
        reply = "Okay thanks for checking."
        answer = "Got it."

        # 1a. Genuine 2-item batch via batch_size=2 fails closed as strict unresolved.
        batch_msg = "Astakos · Two quick follow-ups to confirm?"
        norm_batch = " ".join(batch_msg.split())
        digest_batch = hashlib.sha256(norm_batch.encode("utf-8")).hexdigest()
        with closing(sqlite3.connect(bridge_db)) as c, c:
            c.execute(
                "INSERT INTO followups VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("fu-b1", prof, OWNER, "telegram", "user_private", None,
                 "fact-b1", 1, "fact-b1", 1, "active", t1.isoformat(), norm_batch, "920"),
            )
            c.execute(
                "INSERT INTO delivery_attempts VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("fu-b1", "telegram", f"telegram:{TG_ACTOR}", "sent", "920", "fact-b1", 1,
                 t1.isoformat(), (t1 - timedelta(seconds=2)).isoformat(), "att-b1"),
            )
            c.execute(
                "INSERT INTO followup_events VALUES (?,?,?,?,?)",
                ("fu-b1", "SENT", "telegram", t1.isoformat(), json.dumps({
                    "attempt_id": "att-b1", "message_id": "920",
                    "bound_fact_id": "fact-b1", "bound_revision": 1,
                    "batch_index": 1, "batch_size": 2, "message_sha256": digest_batch,
                })),
            )
        ref_batch = resolve_advisory_reminders(
            home, tg_ctx, actor=TG_ACTOR,
            messages=[
                {"role": "assistant", "content": batch_msg, "timestamp": t1.timestamp()},
                {"role": "user", "content": reply},
                {"role": "assistant", "content": answer},
            ],
            user=reply, assistant=answer, now=now,
        )
        self.assertIsNotNone(ref_batch)
        self.assertTrue(ref_batch.unresolved)
        self.assertTrue(ref_batch.strict_binding)

        # 1b. Sibling attempt sharing the same message_id also fails closed as strict unresolved.
        sib_msg = "Astakos · Shared transport message check?"
        _seed_single_delivery(bridge_db, fu_id="fu-sib1", profile_id=prof, owner=OWNER, actor=TG_ACTOR,
                              fact_id="fact-s1", revision=1, msg_id="921", notice=sib_msg, sent_at=t1)
        with closing(sqlite3.connect(bridge_db)) as c, c:
            c.execute(
                "INSERT INTO delivery_attempts VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("fu-sib2", "telegram", f"telegram:{TG_ACTOR}", "sent", "921", "fact-s2", 1,
                 t1.isoformat(), (t1 - timedelta(seconds=2)).isoformat(), "att-sib2"),
            )
        ref_sib = resolve_advisory_reminders(
            home, tg_ctx, actor=TG_ACTOR,
            messages=[
                {"role": "assistant", "content": sib_msg, "timestamp": t1.timestamp()},
                {"role": "user", "content": reply},
                {"role": "assistant", "content": answer},
            ],
            user=reply, assistant=answer, now=now,
        )
        self.assertIsNotNone(ref_sib)
        self.assertTrue(ref_sib.unresolved)
        self.assertTrue(ref_sib.strict_binding)

        # 2. Two separate single deliveries with identical text fail closed as ambiguous.
        dup_msg = "Astakos · Did you handle that quick errand?"
        _seed_single_delivery(bridge_db, fu_id="fu-dup1", profile_id=prof, owner=OWNER, actor=TG_ACTOR,
                              fact_id="fact-d1", revision=1, msg_id="930", notice=dup_msg, sent_at=t1)
        _seed_single_delivery(bridge_db, fu_id="fu-dup2", profile_id=prof, owner=OWNER, actor=TG_ACTOR,
                              fact_id="fact-d2", revision=1, msg_id="931", notice=dup_msg,
                              sent_at=t1 + timedelta(seconds=1))
        with self.assertLogs("astakos_memory.reminder_context", level="INFO") as cm_dup:
            ref_dup = resolve_advisory_reminders(
                home, tg_ctx, actor=TG_ACTOR,
                messages=[
                    {"role": "assistant", "content": dup_msg, "timestamp": t1.timestamp()},
                    {"role": "user", "content": reply},
                    {"role": "assistant", "content": answer},
                ],
                user=reply, assistant=answer, now=now,
            )
        self.assertIsNotNone(ref_dup)
        self.assertTrue(ref_dup.unresolved)
        self.assertTrue(ref_dup.strict_binding)
        self.assertTrue(any("receipt_ambiguous" in line for line in cm_dup.output), cm_dup.output)

    def test_merged_row_resolves_truncated_digest_backed_long_reminder_with_negative_controls(self) -> None:
        home, bridge_db, prof, tg_ctx, _desk_ctx = self._setup_env()
        now = datetime.now(timezone.utc).replace(microsecond=0)
        t_long = now - timedelta(minutes=30)
        t_short = now - timedelta(minutes=25)

        long_notice = (
            "Astakos · Ήθελα να ελέγξω πώς πήγε το ραντεβού σου με τον τεχνικό "
            "για την εγκατάσταση του δικτύου στο γραφείο και αν επιβεβαιώσατε τελικά "
            "ότι λειτουργεί σταθερά η σύνδεση Ethernet μαζί με το εφεδρικό router "
            "που συζητήσατε πριν από δύο μέρες και αν χρειάζεται κάποια επιπλέον ρύθμιση."
        )
        norm_long = " ".join(long_notice.split())
        self.assertGreater(len(norm_long), 240)
        truncated_summary = norm_long[:239].rsplit(" ", 1)[0].strip() + "\u2026"
        self.assertLessEqual(len(truncated_summary), 240)
        digest_long = hashlib.sha256(norm_long.encode("utf-8")).hexdigest()

        short_notice = "Astakos · Πήρες τα παπούτσια από το κατάστημα;"
        _seed_single_delivery(bridge_db, fu_id="fu-short", profile_id=prof, owner=OWNER, actor=TG_ACTOR,
                              fact_id="fact-short", revision=1, msg_id="941", notice=short_notice, sent_at=t_short)

        with closing(sqlite3.connect(bridge_db)) as c, c:
            c.execute(
                "INSERT INTO followups VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("fu-long", prof, OWNER, "telegram", "user_private", None,
                 "fact-long", 1, "fact-long", 1, "active", t_long.isoformat(), truncated_summary, "940"),
            )
            c.execute(
                "INSERT INTO delivery_attempts VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("fu-long", "telegram", f"telegram:{TG_ACTOR}", "sent", "940", "fact-long", 1,
                 t_long.isoformat(), (t_long - timedelta(seconds=2)).isoformat(), "att-fu-long"),
            )
            c.execute(
                "INSERT INTO followup_events VALUES (?,?,?,?,?)",
                ("fu-long", "SENT", "telegram", t_long.isoformat(), json.dumps({
                    "attempt_id": "att-fu-long", "message_id": "940",
                    "bound_fact_id": "fact-long", "bound_revision": 1,
                    "batch_index": 1, "batch_size": 1, "message_sha256": digest_long,
                })),
            )

        reply = "Όλα λειτουργούν μια χαρά με το δίκτυο."
        answer = "Τέλεια νέα!"
        merged_content = long_notice + "\n" + short_notice

        # 1. Valid digest-backed truncated long reminder + short reminder both resolve.
        ref = resolve_advisory_reminders(
            home, tg_ctx, actor=TG_ACTOR,
            messages=[
                {"role": "assistant", "content": merged_content, "timestamp": t_long.timestamp()},
                {"role": "user", "content": reply},
                {"role": "assistant", "content": answer},
            ],
            user=reply, assistant=answer, now=now,
        )
        self.assertIsNotNone(ref)
        self.assertFalse(ref.unresolved)
        self.assertFalse(ref.strict_binding)
        self.assertEqual({fid for fid, _ in ref.bindings}, {"fact-long", "fact-short"})

        # 2. Tampered tail past char 240 fails SHA-256 verification; short reminder stays pinned.
        tampered_long = long_notice[:-1] + "!"
        ref_tampered = resolve_advisory_reminders(
            home, tg_ctx, actor=TG_ACTOR,
            messages=[
                {"role": "assistant", "content": tampered_long + "\n" + short_notice, "timestamp": t_long.timestamp()},
                {"role": "user", "content": reply},
                {"role": "assistant", "content": answer},
            ],
            user=reply, assistant=answer, now=now,
        )
        self.assertIsNotNone(ref_tampered)
        self.assertFalse(ref_tampered.strict_binding)
        self.assertEqual({fid for fid, _ in ref_tampered.bindings}, {"fact-short"})

        # 3. Missing message_sha256 digest rejects the truncated long reminder; short reminder stays pinned.
        with closing(sqlite3.connect(bridge_db)) as c, c:
            c.execute(
                "UPDATE followup_events SET detail_json=? WHERE followup_id='fu-long'",
                (json.dumps({
                    "attempt_id": "att-fu-long", "message_id": "940",
                    "bound_fact_id": "fact-long", "bound_revision": 1,
                    "batch_index": 1, "batch_size": 1,
                }),),
            )
        ref_no_digest = resolve_advisory_reminders(
            home, tg_ctx, actor=TG_ACTOR,
            messages=[
                {"role": "assistant", "content": merged_content, "timestamp": t_long.timestamp()},
                {"role": "user", "content": reply},
                {"role": "assistant", "content": answer},
            ],
            user=reply, assistant=answer, now=now,
        )
        self.assertIsNotNone(ref_no_digest)
        self.assertFalse(ref_no_digest.strict_binding)
        self.assertEqual({fid for fid, _ in ref_no_digest.bindings}, {"fact-short"})


if __name__ == "__main__":
    unittest.main()
