"""Crowded-context follow-up resolution regression tests (100% synthetic data).

Models a realistic 18-fact pending population matching production complexity:
unrelated stale obligations, empty-entity legacy rows, multiple same-entity
items across different categories/topics, older sports events with incidental
overlapping Greek/English words, agent-owned tasks, and underway commitments.

Covers 10 positive scenarios and 10 negative scenarios, asserting on every
test that unrelated pending facts keep their exact revision and status.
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
from astakos_memory.curator import AstakosCurator
from astakos_memory.embedder import HashEmbedder
from astakos_memory.followup import (
    _AMBIGUITY_STOPWORDS,
    _has_conflicting_date,
    competing_pending_followups,
    is_pending_tracked_followup,
)
from astakos_memory.reminder_context import ReminderReference, resolve_advisory_reminders
from astakos_memory.store import AstakosStore
from astakos_memory.text_norm import fold_greek

OWNER = "owner-crowded-synth"
TG_ACTOR = "901234"
DESK_ACTOR = "desk-crowded"
OTHER_OWNER = "owner-other-synth"
OTHER_ACTOR = "909999"
TG_GSK = f"agent:main:telegram:dm:{TG_ACTOR}"
DESK_GSK = f"agent:main:desktop:dm:{DESK_ACTOR}"
LINKS = {
    "desktop": {DESK_ACTOR: OWNER, "other-desk": OTHER_OWNER},
    "local": {DESK_ACTOR: OWNER},
    "telegram": {TG_ACTOR: OWNER, OTHER_ACTOR: OTHER_OWNER},
}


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
    fact_id: str,
    revision: int,
    msg_id: str,
    notice: str,
    sent_at: datetime,
    summary_override: str | None = None,
) -> None:
    sent_iso = sent_at.isoformat()
    norm = " ".join(notice.split())
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    summary = summary_override if summary_override is not None else norm
    with closing(sqlite3.connect(bridge_db)) as c, c:
        c.execute(
            "INSERT INTO followups VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (fu_id, profile_id, OWNER, "telegram", "user_private", None,
             fact_id, revision, fact_id, revision, "active", sent_iso, summary, msg_id),
        )
        c.execute(
            "INSERT INTO delivery_attempts VALUES (?,?,?,?,?,?,?,?,?,?)",
            (fu_id, "telegram", f"telegram:{TG_ACTOR}", "sent", msg_id, fact_id, revision,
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


def _snapshot_states(store: AstakosStore, ctx: AccessContext) -> dict[str, tuple[int, str]]:
    out: dict[str, tuple[int, str]] = {}
    for f in store.list_active(ctx=ctx):
        fu = (f.get("structured_value") or {}).get("followup_v1") or {}
        out[f["id"]] = (int(f["revision"]), str(fu.get("status") or ""))
    return out


class CrowdedContextFollowupResolutionTests(unittest.TestCase):
    NOW = datetime(2026, 12, 30, 8, 0, 0, tzinfo=timezone.utc)

    def _seed_crowded_env(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        home = Path(td.name).resolve()
        mem_dir = home / "astakos_memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "owner-links.json").write_text(json.dumps(LINKS), encoding="utf-8")
        bridge_db = home / "plugin-data" / "astakos-followup-bridge" / "bridge.db"
        _create_bridge_schema(bridge_db)
        prof = canonical_profile_id(home)
        tg_ctx = AccessContext(
            profile_id=prof, user_id=OWNER, session_id="s-tg",
            gateway_session_key=TG_GSK, origin_channel="telegram", verified_channel="telegram",
        )
        desk_ctx = AccessContext(
            profile_id=prof, user_id=OWNER, session_id="s-desk",
            gateway_session_key=DESK_GSK, origin_channel="desktop", verified_channel="desktop",
        )
        store = AstakosStore(mem_dir / "astakos_memory.db", HashEmbedder(), profile_id=prof, date_order="dmy")
        self.addCleanup(store.close)

        ids: dict[str, str] = {}

        def add(key: str, content: str, *, entity: str = "", attr: str = "", cat: str = "task",
                st: str = "pending", resp: str = "owner", ep: str, start_at: str | None = None,
                due_at: str | None = None, ack: bool = False, days_ago: int = 3,
                vis: str = "user_private", ctx: AccessContext = desk_ctx) -> str:
            fv: dict = {"category": cat, "status": st, "responsibility": resp, "episode_key": ep}
            if start_at:
                fv["start_at"] = start_at
            if due_at:
                fv["due_at"] = due_at
            if ack:
                fv["acknowledged"] = True
            res = store.add_fact(
                content, ctx=ctx, entity=entity, attribute=attr,
                memory_type="fact", visibility=vis, verification_state="user_confirmed",
                structured_value={"followup_v1": fv},
                now=self.NOW - timedelta(days=days_ago),
            )
            ids[key] = res["id"]
            return res["id"]

        # 18 realistic pending episodes mirroring crowded production structure:
        # Target 1: Telephone call (task, committed, entity=Petros, date 16/12 in content)
        add("call", "Στις 16/12/2026 ο χρήστης είπε ότι θα ξαναπάρει τηλέφωνο τον Πέτρο.",
            entity="Πέτρος", attr="", cat="task", st="committed", ep="petros-second-call-16", days_ago=14)
        # Target 2: Football practice/match (appointment, scheduled, entity=Petros, date 29/12)
        add("football", "Ο χρήστης και ο Πέτρος θα πάνε ποδόσφαιρο το απόγευμα της 2026-12-29.",
            entity="Πέτρος", attr="ποδόσφαιρο", cat="appointment", st="scheduled",
            ep="petros-football-29", start_at="2026-12-29", days_ago=2)
        # Unrelated task containing incidental tokens "κανει", "στισ"
        add("stools_cash", "Ο χρήστης πρέπει να κάνει ανάληψη μετρητών στις 2026-12-23 για τα τραπεζάκια.",
            entity="Τραπεζάκια κουζίνας", attr="ανάληψη μετρητών", cat="task", st="pending",
            ep="tables-cash-23", start_at="2026-12-23", due_at="2026-12-24", days_ago=7)
        add("stools_pickup", "Παραλαβή τραπεζακίων στις 2026-12-24.",
            entity="Τραπεζάκια κουζίνας", attr="παραλαβή", cat="task", st="scheduled",
            ep="tables-pickup-24", start_at="2026-12-24", days_ago=7)
        # Unrelated reply containing incidental tokens "εκειν", "τηλεφωνημα"
        add("old_reply", "Περιμένει τηλεφώνημα από τον γείτονα αν θα πάει κι εκείνος στον αγώνα.",
            entity="Νίκος", attr="", cat="reply", st="waiting_for_reply",
            ep="neighbor-reply-13", start_at="2026-12-13", days_ago=17)
        # Older sports tournament (entity=Νίκος) with overlapping words "πατερ", "παιδια"
        add("old_tourn_1", "Το τουρνουά έχει αγώνα παιδιά εναντίον πατέρες στις 2026-12-21.",
            entity="Νίκος", attr="μετακίνηση στο τουρνουά", cat="appointment", st="scheduled",
            ep="old-tourn-21", start_at="2026-12-21", days_ago=9)
        # Empty-entity older sports tournament containing "εναντιον"
        add("old_tourn_2", "Τουρνουά στις 2026-12-19 εναντίον ομάδας Αμπελοκήπων.",
            entity="", attr="", cat="appointment", st="scheduled",
            ep="old-tourn-19", start_at="2026-12-19", days_ago=11)
        # Empty-entity unrelated tasks
        add("art_supplies", "Στη λίστα αγορών του Πέτρου για ζωγραφική: μπλοκ και πινέλα.",
            entity="", attr="", cat="task", st="pending", ep="art-supplies", days_ago=16)
        add("used_car", "Αναζήτηση μεταχειρισμένου οικογενειακού αυτοκινήτου στη Θεσσαλονίκη.",
            entity="", attr="", cat="task", st="pending", ep="used-car", days_ago=14)
        # Unrelated owner commitments/rechecks
        add("shift_1", "Στις 2026-12-14 η Ελένη θα πάει για βάρδια.",
            entity="", attr="", cat="commitment", st="scheduled", ep="shift-14a", start_at="2026-12-14", days_ago=16)
        add("shift_2", "Στις 2026-12-14 η Ελένη θα πάει για καθαρισμό.",
            entity="", attr="", cat="commitment", st="scheduled", ep="shift-14b", start_at="2026-12-14", days_ago=16)
        add("shift_active_ack", "Στις 2026-12-26 η Ελένη έφυγε για τη βάρδια της 14:00-22:00.",
            entity="Ελένη", attr="βάρδια", cat="commitment", st="in_progress", ack=True,
            ep="shift-26", start_at="2026-12-26T14:00:00+02:00", days_ago=4)
        add("recheck_desktop", "Έλεγχος ρυθμίσεων εφαρμογής Desktop.",
            entity="Desktop App", attr="", cat="recheck", st="pending", ep="desk-recheck", days_ago=18, vis="global")
        # Agent-owned tasks (must never interfere with owner completion checks)
        add("agent_ac_1", "Ο βοηθός να ελέγξει το κλιματιστικό.",
            entity="AirCon", attr="", cat="recheck", st="scheduled", resp="agent", ep="agent-ac-1", days_ago=15, vis="global")
        add("agent_ac_2", "Ο βοηθός να στείλει ειδοποίηση για το κλιματιστικό στις 2026-12-18.",
            entity="AirCon", attr="", cat="task", st="scheduled", resp="agent", ep="agent-ac-2",
            start_at="2026-12-18T14:00:00+02:00", days_ago=12, vis="global")
        add("agent_msg", "Ο βοηθός να στείλει μήνυμα στην Ελένη.",
            entity="Ελένη", attr="αποστολή μηνύματος", cat="task", st="pending", resp="agent", ep="agent-msg", days_ago=1)
        add("agent_backup", "Ανανέωση εξουσιοδότησης αντιγράφων ασφαλείας.",
            entity="BackupJob", attr="oauth", cat="repair", st="pending", resp="agent", ep="agent-backup", days_ago=2, vis="global")
        # Explicit project cancellation target (different entity & topic)
        add("side_project", "Ο χρήστης σκοπεύει να φτιάξει εργαλείο υποτιτλισμού.",
            entity="Εργαλείο υποτιτλισμού", attr="ανάπτυξη", cat="task", st="committed",
            ep="diy-subtitles-synth", days_ago=2)

        return home, bridge_db, prof, tg_ctx, desk_ctx, store, ids

    def _assert_unrelated_unchanged(self, before: dict[str, tuple[int, str]], after: dict[str, tuple[int, str]], allowed_old_ids: set[str], allowed_new_count: int) -> None:
        for fid, snap in before.items():
            if fid in allowed_old_ids:
                self.assertNotIn(fid, after, f"Expected {fid} to be superseded")
            else:
                self.assertEqual(after.get(fid), snap, f"Unrelated fact {fid} changed: {snap} -> {after.get(fid)}")
        new_ids = set(after) - set(before)
        self.assertEqual(len(new_ids), allowed_new_count, f"Unexpected new active facts: {new_ids}")

    def test_greek_stopwords_folded_correctly_without_domain_words(self) -> None:
        # Final sigma folding bug fixed: στις -> στισ, της -> τησ, αυτός -> αυτοσ
        self.assertIn(fold_greek("στις"), _AMBIGUITY_STOPWORDS)
        self.assertIn(fold_greek("της"), _AMBIGUITY_STOPWORDS)
        self.assertIn(fold_greek("αυτός"), _AMBIGUITY_STOPWORDS)
        # Domain words MUST NOT be added to stopwords
        for domain_word in ("κανει", "εκειν", "πατερ", "εναντιον"):
            self.assertNotIn(domain_word, _AMBIGUITY_STOPWORDS)

    # ---- POSITIVE 1: Explicit telephone completion with incidental overlap ----
    def test_pos_1_telephone_completion_ignores_incidental_lexical_collisions(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        before = _snapshot_states(store, tg_ctx)
        msg = "Ναι ρε φίλε το έκανα εκείνο το τηλεφώνημα στον Πέτρο στις 16/12 που κάνει"
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": ids["call"],
            "evidence_span": "το έκανα εκείνο το τηλεφώνημα στον Πέτρο στις 16/12",
            "content": "Στις 16/12/2026 ο χρήστης πήρε τηλέφωνο τον Πέτρο.",
            "entity": "Πέτρος", "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "responsibility": "owner", "episode_key": "petros-second-call-16"}},
        }]}))
        res = cur.curate_turn(msg, "Ωραία!", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(res["outcome"], "ok_write", res)
        self.assertEqual(res["ops_applied"], 1)
        after = _snapshot_states(store, tg_ctx)
        self._assert_unrelated_unchanged(before, after, {ids["call"]}, 1)
        self.assertEqual(after[res["results"][0]["id"]], (2, "completed"))

    # ---- POSITIVE 2: Football attendance with overlapping older sports words ----
    def test_pos_2_football_completion_ignores_older_sports_overlap(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        before = _snapshot_states(store, tg_ctx)
        msg = "Πήγαμε χθες στο ποδόσφαιρο με τον Πέτρο, παίξαμε παιδιά εναντίον πατέρες!"
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": ids["football"],
            "evidence_span": "Πήγαμε χθες στο ποδόσφαιρο με τον Πέτρο",
            "content": "Ο χρήστης και ο Πέτρος πήγαν στο ποδόσφαιρο στις 2026-12-29.",
            "entity": "Πέτρος", "attribute": "ποδόσφαιρο", "memory_type": "fact",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "responsibility": "owner", "episode_key": "petros-football-29"}},
        }]}))
        res = cur.curate_turn(msg, "Μπράβο!", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(res["outcome"], "ok_write", res)
        self.assertEqual(res["ops_applied"], 1)
        after = _snapshot_states(store, tg_ctx)
        self._assert_unrelated_unchanged(before, after, {ids["football"]}, 1)
        self.assertEqual(after[res["results"][0]["id"]], (2, "completed"))

    # ---- POSITIVE 3: Two distinguishable completions in one message ----
    def test_pos_3_two_completions_in_one_message_with_disjoint_evidence_spans(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        # Add a second same-category appointment sibling to verify peer_resolved_ids too!
        before = _snapshot_states(store, tg_ctx)
        msg = (
            "Τον πήρα τηλέφωνο τον Πέτρο στις 16/12 και τακτοποιήθηκε, "
            "και χθες πήγαμε και στο ποδόσφαιρο με τα παιδιά!"
        )
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [
            {
                "action": "UPDATE", "replaces_id": ids["call"],
                "evidence_span": "Τον πήρα τηλέφωνο τον Πέτρο στις 16/12",
                "content": "Ο χρήστης πήρε τηλέφωνο τον Πέτρο στις 16/12.",
                "entity": "Πέτρος", "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "task", "status": "completed", "responsibility": "owner", "episode_key": "petros-second-call-16"}},
            },
            {
                "action": "UPDATE", "replaces_id": ids["football"],
                "evidence_span": "χθες πήγαμε και στο ποδόσφαιρο με τα παιδιά",
                "content": "Ο χρήστης και ο Πέτρος πήγαν στο ποδόσφαιρο στις 2026-12-29.",
                "entity": "Πέτρος", "attribute": "ποδόσφαιρο", "memory_type": "fact",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "responsibility": "owner", "episode_key": "petros-football-29"}},
            },
        ]}))
        res = cur.curate_turn(msg, "Τέλεια!", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(res["outcome"], "ok_write", res)
        self.assertEqual(res["ops_applied"], 2, res)
        after = _snapshot_states(store, tg_ctx)
        self._assert_unrelated_unchanged(before, after, {ids["call"], ids["football"]}, 2)

        # Also test two SAME-category close siblings in ONE message with disjoint spans!
        s2_id = store.add_fact(
            "Ο χρήστης έχει ραντεβού με τον Πέτρο στον οδοντίατρο στις 2026-12-27.",
            ctx=tg_ctx, entity="Πέτρος", attribute="οδοντίατρος", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "petros-dentist-27", "start_at": "2026-12-27"}},
            now=self.NOW - timedelta(days=3),
        )["id"]
        # Reopen football for the same-category peer check
        fb_new = [r["id"] for r in res["results"] if r.get("status") == "updated"][1]
        fb_re = store.update_fact(
            "Ο χρήστης και ο Πέτρος θα πάνε ποδόσφαιρο στις 2026-12-29.",
            replaces_id=fb_new, expected_revision=2, ctx=tg_ctx, memory_type="fact",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "petros-football-29", "start_at": "2026-12-29"}},
            now=self.NOW,
        )["id"]
        before_peer = _snapshot_states(store, tg_ctx)
        msg_peer = "Πήγαμε στον οδοντίατρο στις 27/12 και πήγαμε και στο ποδόσφαιρο στις 29/12."
        cur_peer = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [
            {
                "action": "UPDATE", "replaces_id": s2_id,
                "evidence_span": "Πήγαμε στον οδοντίατρο στις 27/12",
                "content": "Έγινε ο οδοντίατρος στις 27/12.", "entity": "Πέτρος", "attribute": "οδοντίατρος",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "responsibility": "owner", "episode_key": "petros-dentist-27"}},
            },
            {
                "action": "UPDATE", "replaces_id": fb_re,
                "evidence_span": "πήγαμε και στο ποδόσφαιρο στις 29/12",
                "content": "Έγινε το ποδόσφαιρο στις 29/12.", "entity": "Πέτρος", "attribute": "ποδόσφαιρο",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "responsibility": "owner", "episode_key": "petros-football-29"}},
            },
        ]}))
        res_peer = cur_peer.curate_turn(msg_peer, "Ωραία!", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(res_peer["ops_applied"], 2, res_peer)
        self._assert_unrelated_unchanged(before_peer, _snapshot_states(store, tg_ctx), {s2_id, fb_re}, 2)

        # Also test two different-category completions in ONE message when evidence_span is
        # omitted and Op 1's date (16/12) appears in the shared message (must NOT falsely
        # reject Op 2 with conflicting_completion_date).
        c_id2 = store.add_fact(
            "Στις 16/12/2026 ο χρήστης θα πάρει τηλέφωνο τον Μάριο.",
            ctx=tg_ctx, entity="Μάριος", attribute="", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "task", "status": "committed", "responsibility": "owner", "episode_key": "marios-call-16"}},
            now=self.NOW - timedelta(days=14),
        )["id"]
        f_id2 = store.add_fact(
            "Ο χρήστης και ο Μάριος θα πάνε ποδόσφαιρο στις 2026-12-29.",
            ctx=tg_ctx, entity="Μάριος", attribute="ποδόσφαιρο", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "marios-football-29", "start_at": "2026-12-29"}},
            now=self.NOW - timedelta(days=2),
        )["id"]
        before_nospan = _snapshot_states(store, tg_ctx)
        cur_nospan = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [
            {
                "action": "UPDATE", "replaces_id": c_id2,
                "content": "Πήρε τηλέφωνο τον Μάριο στις 16/12.", "entity": "Μάριος",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "task", "status": "completed", "responsibility": "owner", "episode_key": "marios-call-16"}},
            },
            {
                "action": "UPDATE", "replaces_id": f_id2,
                "content": "Πήγαν ποδόσφαιρο στις 29/12.", "entity": "Μάριος", "attribute": "ποδόσφαιρο",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "responsibility": "owner", "episode_key": "marios-football-29"}},
            },
        ]}))
        r_nospan = cur_nospan.curate_turn(
            "Το έκανα το τηλεφώνημα στον Μάριο στις 16/12 και χθες πήγαμε και στο ποδόσφαιρο!",
            "Τέλεια!", ctx=tg_ctx, now=self.NOW,
        )
        self.assertEqual(r_nospan["ops_applied"], 2, r_nospan)
        self._assert_unrelated_unchanged(before_nospan, _snapshot_states(store, tg_ctx), {c_id2, f_id2}, 2)

    # ---- POSITIVE 4: Same two completions sent separately ----
    def test_pos_4_two_completions_sent_separately(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        before = _snapshot_states(store, tg_ctx)
        c1 = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": ids["call"],
            "content": "Πήρε τηλέφωνο τον Πέτρο στις 16/12.", "entity": "Πέτρος",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "responsibility": "owner", "episode_key": "petros-second-call-16"}},
        }]}))
        r1 = c1.curate_turn("Το τηλεφώνημα στον Πέτρο στις 16/12 έγινε.", "ΟΚ", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(r1["ops_applied"], 1, r1)
        c2 = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": ids["football"],
            "content": "Πήγαν ποδόσφαιρο στις 29/12.", "entity": "Πέτρος", "attribute": "ποδόσφαιρο",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "responsibility": "owner", "episode_key": "petros-football-29"}},
        }]}))
        r2 = c2.curate_turn("Στο ποδόσφαιρο πήγαμε χθες κανονικά.", "Μπράβο", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(r2["ops_applied"], 1, r2)
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), {ids["call"], ids["football"]}, 2)

    # ---- POSITIVE 5: Explicit cancellation with unrelated owner & agent tasks ----
    def test_pos_5_explicit_cancellation_in_crowded_context(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        before = _snapshot_states(store, tg_ctx)
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": ids["side_project"],
            "evidence_span": "παράτησα το εργαλείο υποτιτλισμού",
            "content": "Ο χρήστης εγκατέλειψε το εργαλείο υποτιτλισμού.",
            "entity": "Εργαλείο υποτιτλισμού", "attribute": "ανάπτυξη",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "task", "status": "abandoned", "responsibility": "owner", "episode_key": "diy-subtitles-synth"}},
        }]}))
        res = cur.curate_turn("Όχι, το παράτησα το εργαλείο υποτιτλισμού.", "Εντάξει.", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(res["ops_applied"], 1, res)
        after = _snapshot_states(store, tg_ctx)
        self._assert_unrelated_unchanged(before, after, {ids["side_project"]}, 1)
        self.assertEqual(after[res["results"][0]["id"]], (2, "cancelled"))

    # ---- POSITIVE 6: Implicit strongly supported completion ----
    def test_pos_6_implicit_strongly_supported_completion(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, _ids = self._seed_crowded_env()
        delivery_id = store.add_fact(
            "Αναμένεται παράδοση νέας οθόνης γραφείου.",
            ctx=tg_ctx, entity="Οθόνη γραφείου", attribute="παράδοση",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "delivery", "status": "in_transit", "responsibility": "owner", "episode_key": "desk-monitor-delivery"}},
            now=self.NOW - timedelta(days=2),
        )["id"]
        before = _snapshot_states(store, tg_ctx)
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": delivery_id,
            "evidence_span": "η νέα οθόνη γραφείου είναι τέλεια πάνω στο γραφείο",
            "content": "Η νέα οθόνη γραφείου παρελήφθη και χρησιμοποιείται.",
            "entity": "Οθόνη γραφείου", "attribute": "παράδοση",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "delivery", "status": "delivered", "responsibility": "owner", "episode_key": "desk-monitor-delivery"}},
        }]}))
        res = cur.curate_turn("Φίλε η νέα οθόνη γραφείου είναι τέλεια πάνω στο γραφείο!", "Καλοδούλευτη!", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(res["ops_applied"], 1, res)
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), {delivery_id}, 1)

    # ---- POSITIVE 7: Dec 13 pattern inside crowded DB ----
    def test_pos_7_dec13_pickup_pattern_in_crowded_context(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, _ids = self._seed_crowded_env()
        pickup = store.add_fact(
            "Παραλαβή του Σταύρου από το γήπεδο στις 21:20.",
            ctx=tg_ctx, entity="Σταύρος", attribute="παραλαβή",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "task", "status": "scheduled", "responsibility": "owner", "episode_key": "stavros-pickup"}},
            now=self.NOW - timedelta(hours=4),
        )["id"]
        before = _snapshot_states(store, tg_ctx)
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": pickup,
            "content": "Ο χρήστης παρέλαβε τον Σταύρο από το γήπεδο.",
            "entity": "Σταύρος", "attribute": "παραλαβή",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "responsibility": "owner", "episode_key": "stavros-pickup"}},
        }]}))
        res = cur.curate_turn("Εντάξει όλα μια χαρά τον πήρα τον Σταύρο.", "Ωραία!", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(res["ops_applied"], 1, res)
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), {pickup}, 1)

    # ---- POSITIVE 8: Consecutive & Hermes-merged reminders in crowded DB ----
    def test_pos_8_consecutive_and_merged_reminders_in_crowded_context(self) -> None:
        home, bdb, prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        t1 = self.NOW - timedelta(minutes=30)
        t2 = t1 + timedelta(seconds=1)
        m1 = "Astakos · Μίλησες με τον Πέτρο στο τηλέφωνο;"
        m2 = "Astakos · Προχώρησες με το εργαλείο υποτιτλισμού;"
        _seed_single_delivery(bdb, fu_id="fu-c1", profile_id=prof, fact_id=ids["call"], revision=1, msg_id="1001", notice=m1, sent_at=t1)
        _seed_single_delivery(bdb, fu_id="fu-c2", profile_id=prof, fact_id=ids["side_project"], revision=1, msg_id="1002", notice=m2, sent_at=t2)
        reply = "Ναι μίλησα με τον Πέτρο στο τηλέφωνο στις 16/12."
        answer = "Ωραία!"
        msgs_merged = [
            {"role": "assistant", "content": m1 + "\n" + m2, "timestamp": t1.timestamp()},
            {"role": "user", "content": reply},
            {"role": "assistant", "content": answer},
        ]
        ref = resolve_advisory_reminders(home, tg_ctx, actor=TG_ACTOR, messages=msgs_merged, user=reply, assistant=answer, now=self.NOW)
        self.assertIsNotNone(ref)
        self.assertFalse(ref.strict_binding)
        self.assertEqual({fid for fid, _ in ref.bindings}, {ids["call"], ids["side_project"]})
        before = _snapshot_states(store, tg_ctx)
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": ids["call"],
            "evidence_span": "μίλησα με τον Πέτρο στο τηλέφωνο στις 16/12",
            "content": "Μίλησε με τον Πέτρο στις 16/12.", "entity": "Πέτρος",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "responsibility": "owner", "episode_key": "petros-second-call-16"}},
        }]}))
        res = cur.curate_turn(reply, answer, ctx=tg_ctx, reminder_reference=ref, now=self.NOW)
        self.assertEqual(res["ops_applied"], 1, res)
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), {ids["call"]}, 1)

    # ---- POSITIVE 9: Ordinary topic change after notification in crowded DB ----
    def test_pos_9_ordinary_topic_change_after_reminder_in_crowded_context(self) -> None:
        home, bdb, prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        t1 = self.NOW - timedelta(minutes=15)
        m1 = "Astakos · Προχώρησες με το εργαλείο υποτιτλισμού;"
        _seed_single_delivery(bdb, fu_id="fu-tc", profile_id=prof, fact_id=ids["side_project"], revision=1, msg_id="1003", notice=m1, sent_at=t1)
        reply = "Μου αρέσει ο ελληνικός καφές μέτριος."
        answer = "Το σημείωσα."
        ref = resolve_advisory_reminders(
            home, tg_ctx, actor=TG_ACTOR,
            messages=[{"role": "assistant", "content": m1, "timestamp": t1.timestamp()}, {"role": "user", "content": reply}, {"role": "assistant", "content": answer}],
            user=reply, assistant=answer, now=self.NOW,
        )
        before = _snapshot_states(store, tg_ctx)
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "ADD", "content": "Ο χρήστης πίνει ελληνικό καφέ μέτριο.",
            "entity": "Καφές", "attribute": "προτίμηση",
            "memory_type": "preference", "verification_state": "user_confirmed",
        }]}))
        res = cur.curate_turn(reply, answer, ctx=tg_ctx, reminder_reference=ref, now=self.NOW)
        self.assertEqual(res["ops_applied"], 1, res)
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), set(), 1)

    # ---- POSITIVE 10: Explicit astakos_remember update in crowded DB ----
    def test_pos_10_explicit_remember_tool_update_in_crowded_context(self) -> None:
        home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        p = AstakosMemoryProvider()
        self.addCleanup(p.shutdown)
        p.initialize("s-desk-tool", hermes_home=str(home), platform="desktop", gateway_session_key=DESK_GSK, is_multiplexed=True, embedder=HashEmbedder())
        before = _snapshot_states(store, tg_ctx)
        p.on_turn_start(1, "Έκανα το τηλεφώνημα στον Πέτρο στις 16/12.", author_id=DESK_ACTOR, platform="desktop", caller_gsk=DESK_GSK)
        out = json.loads(p.handle_tool_call("astakos_remember", {
            "content": "Έγινε το τηλεφώνημα στον Πέτρο στις 16/12.",
            "replaces_id": ids["call"],
            "expected_revision": 1,
            "memory_type": "fact",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "episode_key": "petros-second-call-16"}},
        }))
        self.assertEqual(out["status"], "updated", out)
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), {ids["call"]}, 1)

    # ---- NEGATIVE 1: Genuine ambiguity (bare "done" + East vs West Hall) ----
    def test_neg_1_genuine_ambiguity_blocks_completion(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        before = _snapshot_states(store, tg_ctx)
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": ids["call"],
            "content": "Done.", "entity": "Πέτρος", "memory_type": "fact",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "responsibility": "owner", "episode_key": "petros-second-call-16"}},
        }]}))
        res = cur.curate_turn("Έγινε, τελείωσε!", "ΟΚ", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(res["outcome"], "clarification_required", res)
        self.assertEqual(res["ops_applied"], 0)
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), set(), 0)

    # ---- NEGATIVE 2: Conflicting explicit calendar date ----
    def test_neg_2_conflicting_completion_date_rejected(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        before = _snapshot_states(store, tg_ctx)
        call_fact = store._active_fact_by_id(ids["call"], tg_ctx)
        fb_fact = store._active_fact_by_id(ids["football"], tg_ctx)
        # Fixed-date appointment always rejects a different calendar date
        self.assertTrue(_has_conflicting_date(fb_fact, "Ολοκληρώθηκε στις 25/12.", now=self.NOW))
        # Wrong year always rejects even for a non-appointment task
        self.assertTrue(_has_conflicting_date(call_fact, "Ολοκληρώθηκε στις 16/12/2025.", now=self.NOW))
        # Pre-creation and future dates reject even for a unique task
        self.assertTrue(_has_conflicting_date(call_fact, "Ολοκληρώθηκε στις 10/12/2026.", now=self.NOW))
        self.assertTrue(_has_conflicting_date(call_fact, "Ολοκληρώθηκε στις 05/01/2027.", now=self.NOW))
        # Competing sibling prevents accepting a non-anchor date on a task
        self.assertTrue(_has_conflicting_date(
            call_fact, "Ολοκληρώθηκε στις 25/12.", now=self.NOW, has_competing_sibling=True,
        ))
        self.assertFalse(_has_conflicting_date(call_fact, "Στις 30/12 θυμάμαι ότι έγινε το τηλεφώνημα της 16/12.", now=self.NOW))
        # Curator rejects conflicting date on fixed-date appointment (football 29/12 vs 25/12)
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": ids["football"],
            "evidence_span": "πήγαμε στο ποδόσφαιρο με τον Πέτρο στις 25/12",
            "content": "Πήγε ποδόσφαιρο στις 25/12.", "entity": "Πέτρος", "attribute": "ποδόσφαιρο",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "responsibility": "owner", "episode_key": "petros-football-29"}},
        }]}))
        res = cur.curate_turn("Ναι πήγαμε στο ποδόσφαιρο με τον Πέτρο στις 25/12.", "ΟΚ", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(res["ops_applied"], 0, res)
        self.assertEqual(res["results"][0]["reason"], "conflicting_completion_date")
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), set(), 0)

    # ---- NEGATIVE 3: Hallucinated / mismatched target ID ----
    def test_neg_3_hallucinated_target_id_rejected(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, _ids = self._seed_crowded_env()
        before = _snapshot_states(store, tg_ctx)
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": "f" * 32,
            "content": "Done.", "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "episode_key": "fake"}},
        }]}))
        res = cur.curate_turn("Τελείωσε.", "ΟΚ", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(res["ops_applied"], 0)
        self.assertEqual(res["results"][0]["reason"], "unauthorized_or_unknown_target_id")
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), set(), 0)

    # ---- NEGATIVE 4: Fabricated evidence_span not in owner message ----
    def test_neg_4_fabricated_evidence_span_rejected(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        before = _snapshot_states(store, tg_ctx)
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": ids["call"],
            "evidence_span": "τηλεφώνημα στον Πέτρο στις 16/12",  # NOT in user message!
            "content": "Done.", "entity": "Πέτρος", "memory_type": "fact",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "episode_key": "petros-second-call-16"}},
        }]}))
        res = cur.curate_turn("Ναι μια χαρά όλα σήμερα.", "ΟΚ", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(res["ops_applied"], 0)
        self.assertEqual(res["results"][0]["reason"], "ungrounded_evidence_span")
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), set(), 0)

    # ---- NEGATIVE 5: Stale revision ----
    def test_neg_5_stale_revision_rejected(self) -> None:
        home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        p = AstakosMemoryProvider()
        self.addCleanup(p.shutdown)
        p.initialize("s-stale", hermes_home=str(home), platform="desktop", gateway_session_key=DESK_GSK, is_multiplexed=True, embedder=HashEmbedder())
        before = _snapshot_states(store, tg_ctx)
        p.on_turn_start(1, "Έκανα το τηλεφώνημα στον Πέτρο στις 16/12.", author_id=DESK_ACTOR, platform="desktop", caller_gsk=DESK_GSK)
        out = json.loads(p.handle_tool_call("astakos_remember", {
            "content": "Completed.", "replaces_id": ids["call"], "expected_revision": 9,
            "memory_type": "fact",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "episode_key": "petros-second-call-16"}},
        }))
        self.assertEqual(out["reason"], "stale_revision")
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), set(), 0)

    # ---- NEGATIVE 6: Unauthorized owner / channel ----
    def test_neg_6_unauthorized_owner_rejected(self) -> None:
        _home, _bdb, prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        before = _snapshot_states(store, tg_ctx)
        other_ctx = AccessContext(profile_id=prof, user_id=OTHER_OWNER, session_id="s-other",
                                  gateway_session_key=f"agent:main:telegram:dm:{OTHER_ACTOR}",
                                  origin_channel="telegram", verified_channel="telegram")
        res = store.update_fact(
            "Hacked.", replaces_id=ids["call"], expected_revision=1, ctx=other_ctx,
            memory_type="fact", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "task", "status": "completed", "episode_key": "petros-second-call-16"}},
        )
        self.assertEqual(res["status"], "rejected")
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), set(), 0)

    # ---- NEGATIVE 7: Wrong native Telegram reply target ----
    def test_neg_7_wrong_native_reply_target_rejected(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        before = _snapshot_states(store, tg_ctx)
        strict_ref = ReminderReference(ids["side_project"], 1, "Astakos · Υποτιτλισμός;", strict_binding=True)
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": ids["call"],
            "content": "Completed call.", "entity": "Πέτρος", "memory_type": "fact",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "episode_key": "petros-second-call-16"}},
        }]}))
        res = cur.curate_turn("Ναι έγινε.", "ΟΚ", ctx=tg_ctx, reminder_reference=strict_ref, now=self.NOW)
        self.assertIn(res["outcome"], {"reminder_target_mismatch", "auth_rejected"}, res)
        self.assertEqual(res["ops_applied"], 0)
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), set(), 0)

    # ---- NEGATIVE 8: Evidence belongs to a different episode ----
    def test_neg_8_unrelated_episode_evidence_rejected(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        before = _snapshot_states(store, tg_ctx)
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": ids["football"],
            "evidence_span": "τηλεφώνημα στον Πέτρο στις 16/12",  # points to call, NOT football!
            "content": "Done football.", "entity": "Πέτρος", "attribute": "ποδόσφαιρο",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "petros-football-29"}},
        }]}))
        res = cur.curate_turn("Έγινε το τηλεφώνημα στον Πέτρο στις 16/12.", "ΟΚ", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(res["ops_applied"], 0, res)
        self.assertIn(res["results"][0]["reason"], {"clarification_required", "conflicting_completion_date"})
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), set(), 0)

    # ---- NEGATIVE 9: Duplicate / replayed completion rejected cleanly ----
    def test_neg_9_replayed_completion_cannot_double_update_old_id(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": ids["call"],
            "evidence_span": "τηλεφώνημα στον Πέτρο στις 16/12",
            "content": "Πήρε τηλέφωνο τον Πέτρο στις 16/12.", "entity": "Πέτρος",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "episode_key": "petros-second-call-16"}},
        }]}))
        r1 = cur.curate_turn("Έγινε το τηλεφώνημα στον Πέτρο στις 16/12.", "ΟΚ", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(r1["ops_applied"], 1)
        after_1 = _snapshot_states(store, tg_ctx)
        r2 = cur.curate_turn("Έγινε το τηλεφώνημα στον Πέτρο στις 16/12.", "ΟΚ", ctx=tg_ctx, now=self.NOW + timedelta(minutes=1))
        self.assertEqual(r2["ops_applied"], 0)
        self.assertEqual(_snapshot_states(store, tg_ctx), after_1)

    # ---- NEGATIVE 10: Contradictory multi-op statuses & non-distinguishable spans ----
    def test_neg_10_contradictory_multi_op_and_overlapping_spans_rejected(self) -> None:
        _home, _bdb, _prof, tg_ctx, _dk, store, ids = self._seed_crowded_env()
        before = _snapshot_states(store, tg_ctx)
        # 10a. Same replaces_id proposed as both completed AND cancelled -> conflicting_followup_ops
        cur_conflict = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [
            {
                "action": "UPDATE", "replaces_id": ids["call"],
                "content": "Done.", "entity": "Πέτρος", "memory_type": "fact",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "task", "status": "completed", "episode_key": "petros-second-call-16"}},
            },
            {
                "action": "UPDATE", "replaces_id": ids["call"],
                "content": "Cancelled.", "entity": "Πέτρος", "memory_type": "fact",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "task", "status": "cancelled", "episode_key": "petros-second-call-16"}},
            },
        ]}))
        r_conf = cur_conflict.curate_turn("Τελικά με το τηλεφώνημα στον Πέτρο στις 16/12 τι έγινε;", "ΟΚ", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(r_conf["ops_applied"], 0, r_conf)
        self.assertEqual(r_conf["rejection_reasons"], ["conflicting_followup_ops"])
        self._assert_unrelated_unchanged(before, _snapshot_states(store, tg_ctx), set(), 0)

        # 10b. Two same-category close siblings sharing the same overlapping evidence_span -> rejected!
        s2_id = store.add_fact(
            "Ο χρήστης έχει ραντεβού με τον Πέτρο στον οδοντίατρο στις 2026-12-27.",
            ctx=tg_ctx, entity="Πέτρος", attribute="", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "petros-dentist-27", "start_at": "2026-12-27"}},
            now=self.NOW - timedelta(days=3),
        )["id"]
        before_ov = _snapshot_states(store, tg_ctx)
        span_both = "πήγαμε στον οδοντίατρο και στο ποδόσφαιρο"
        cur_ov = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [
            {
                "action": "UPDATE", "replaces_id": s2_id, "evidence_span": span_both,
                "content": "Έγινε ο οδοντίατρος.", "entity": "Πέτρος", "attribute": "",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "petros-dentist-27"}},
            },
            {
                "action": "UPDATE", "replaces_id": ids["football"], "evidence_span": span_both,
                "content": "Έγινε το ποδόσφαιρο.", "entity": "Πέτρος", "attribute": "ποδόσφαιρο",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "petros-football-29"}},
            },
        ]}))
        r_ov = cur_ov.curate_turn(f"Όλα καλά, {span_both}.", "ΟΚ", ctx=tg_ctx, now=self.NOW)
        self.assertEqual(r_ov["ops_applied"], 0, r_ov)
        self.assertEqual(r_ov["outcome"], "clarification_required")
        self._assert_unrelated_unchanged(before_ov, _snapshot_states(store, tg_ctx), set(), 0)

    # ---- REGRESSION: Configured date_order in completion date & sibling checks ----
    def _make_date_order_env(self, date_order: str | None, *, with_june_sibling: bool = False):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        home = Path(td.name)
        mem_dir = home / "astakos_memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        cfg = {"owner_links": LINKS}
        if date_order is not None:
            cfg["date_order"] = date_order
        (mem_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (mem_dir / "owner-links.json").write_text(json.dumps(LINKS), encoding="utf-8")
        prof = canonical_profile_id(home)
        desk_ctx = AccessContext(
            profile_id=prof, user_id=OWNER, session_id="s-date-order",
            origin_channel="desktop", verified_channel="desktop", gateway_session_key=DESK_GSK,
        )
        store = AstakosStore(mem_dir / "astakos_memory.db", HashEmbedder(), profile_id=prof, date_order=date_order)
        self.addCleanup(store.close)
        may_id = store.add_fact(
            "Dentist appointment scheduled for 2026-05-06.",
            ctx=desk_ctx, entity="Dentist", attribute="appointment", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "appointment", "status": "scheduled", "responsibility": "owner",
                "episode_key": "dentist-may-06", "start_at": "2026-05-06",
            }},
            now=self.NOW - timedelta(days=5),
        )["id"]
        june_id = None
        if with_june_sibling:
            june_id = store.add_fact(
                "Dentist appointment scheduled for 2026-06-05.",
                ctx=desk_ctx, entity="Dentist", attribute="appointment", memory_type="fact",
                visibility="user_private", verification_state="user_confirmed",
                structured_value={"followup_v1": {
                    "category": "appointment", "status": "scheduled", "responsibility": "owner",
                    "episode_key": "dentist-jun-05", "start_at": "2026-06-05",
                }},
                now=self.NOW - timedelta(days=4),
            )["id"]
        return home, desk_ctx, store, may_id, june_id

    def test_date_order_mdy_curator_and_tool_completion(self) -> None:
        home, desk_ctx, store, may_id, _ = self._make_date_order_env("mdy")
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": may_id,
            "evidence_span": "dentist appointment on 05/06/2026",
            "content": "Attended dentist appointment on 2026-05-06.",
            "entity": "Dentist", "attribute": "appointment",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "responsibility": "owner",
                "episode_key": "dentist-may-06",
            }},
        }]}))
        res = cur.curate_turn("I attended the dentist appointment on 05/06/2026.", "Great!", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(res["ops_applied"], 1, res)
        self.assertEqual(store._active_fact_by_id(may_id, desk_ctx), None)

        # Explicit astakos_remember tool path with date_order="mdy"
        home2, desk_ctx2, store2, may_id2, _ = self._make_date_order_env("mdy")
        p = AstakosMemoryProvider()
        self.addCleanup(p.shutdown)
        p.initialize("s-mdy-tool", hermes_home=str(home2), platform="desktop", gateway_session_key=DESK_GSK, is_multiplexed=True, embedder=HashEmbedder())
        p.on_turn_start(1, "I attended the dentist appointment on 05/06/2026.", author_id=DESK_ACTOR, platform="desktop", caller_gsk=DESK_GSK)
        out = json.loads(p.handle_tool_call("astakos_remember", {
            "content": "Attended dentist appointment on 2026-05-06.",
            "replaces_id": may_id2, "expected_revision": 1,
            "memory_type": "fact",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "episode_key": "dentist-may-06",
            }},
        }))
        self.assertEqual(out["status"], "updated", out)

        # Competing siblings 2026-05-06 vs 2026-06-05 under mdy
        _h3, desk_ctx3, store3, may_id3, june_id3 = self._make_date_order_env("mdy", with_june_sibling=True)
        before3 = _snapshot_states(store3, desk_ctx3)
        cur_conflict = AstakosCurator(store3, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": may_id3,
            "evidence_span": "dentist appointment on 06/05/2026",
            "content": "Attended dentist appointment on 2026-05-06.",
            "entity": "Dentist", "attribute": "appointment",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "responsibility": "owner",
                "episode_key": "dentist-may-06",
            }},
        }]}))
        r_bad = cur_conflict.curate_turn("I attended the dentist appointment on 06/05/2026.", "OK", ctx=desk_ctx3, now=self.NOW)
        self.assertEqual(r_bad["ops_applied"], 0, r_bad)
        self.assertEqual(r_bad["results"][0]["reason"], "conflicting_completion_date")
        self._assert_unrelated_unchanged(before3, _snapshot_states(store3, desk_ctx3), set(), 0)

        cur_ok = AstakosCurator(store3, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": may_id3,
            "evidence_span": "dentist appointment on 05/06/2026",
            "content": "Attended dentist appointment on 2026-05-06.",
            "entity": "Dentist", "attribute": "appointment",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "responsibility": "owner",
                "episode_key": "dentist-may-06",
            }},
        }]}))
        r_ok = cur_ok.curate_turn("I attended the dentist appointment on 05/06/2026.", "Great!", ctx=desk_ctx3, now=self.NOW)
        self.assertEqual(r_ok["ops_applied"], 1, r_ok)
        self.assertEqual(_snapshot_states(store3, desk_ctx3)[june_id3], before3[june_id3])

    def test_date_order_dmy_accepts_day_first_and_rejects_swapped(self) -> None:
        _home, desk_ctx, store, may_id, _ = self._make_date_order_env("dmy")
        before = _snapshot_states(store, desk_ctx)
        cur_swapped = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": may_id,
            "evidence_span": "dentist appointment on 05/06/2026",
            "content": "Attended dentist appointment on 2026-05-06.",
            "entity": "Dentist", "attribute": "appointment",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "responsibility": "owner",
                "episode_key": "dentist-may-06",
            }},
        }]}))
        r_bad = cur_swapped.curate_turn("I attended the dentist appointment on 05/06/2026.", "OK", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_bad["ops_applied"], 0, r_bad)
        self.assertEqual(r_bad["results"][0]["reason"], "conflicting_completion_date")
        self._assert_unrelated_unchanged(before, _snapshot_states(store, desk_ctx), set(), 0)

        cur_ok = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": may_id,
            "evidence_span": "dentist appointment on 06/05/2026",
            "content": "Attended dentist appointment on 2026-05-06.",
            "entity": "Dentist", "attribute": "appointment",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "responsibility": "owner",
                "episode_key": "dentist-may-06",
            }},
        }]}))
        r_ok = cur_ok.curate_turn("I attended the dentist appointment on 06/05/2026.", "Great!", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_ok["ops_applied"], 1, r_ok)

    def test_date_order_none_ambiguity_conflict_and_unambiguous_slash(self) -> None:
        # Ambiguous 05/06/2026 with competing 2026-05-06 & 2026-06-05 siblings -> clarification_required
        _home, desk_ctx, store, may_id, _june_id = self._make_date_order_env(None, with_june_sibling=True)
        before = _snapshot_states(store, desk_ctx)
        cur_amb = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": may_id,
            "evidence_span": "dentist appointment on 05/06/2026",
            "content": "Attended dentist appointment on 2026-05-06.",
            "entity": "Dentist", "attribute": "appointment",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "responsibility": "owner",
                "episode_key": "dentist-may-06",
            }},
        }]}))
        r_amb = cur_amb.curate_turn("I attended the dentist appointment on 05/06/2026.", "OK", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_amb["ops_applied"], 0, r_amb)
        self.assertEqual(r_amb["outcome"], "clarification_required", r_amb)
        self._assert_unrelated_unchanged(before, _snapshot_states(store, desk_ctx), set(), 0)

        # Single 2026-05-06 appointment with 05/07/2026 -> conflicting_completion_date under both orders
        _h2, desk_ctx2, store2, may_id2, _ = self._make_date_order_env(None)
        cur_conf = AstakosCurator(store2, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": may_id2,
            "evidence_span": "dentist appointment on 05/07/2026",
            "content": "Attended dentist appointment on 2026-05-06.",
            "entity": "Dentist", "attribute": "appointment",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "responsibility": "owner",
                "episode_key": "dentist-may-06",
            }},
        }]}))
        r_conf = cur_conf.curate_turn("I attended the dentist appointment on 05/07/2026.", "OK", ctx=desk_ctx2, now=self.NOW)
        self.assertEqual(r_conf["ops_applied"], 0, r_conf)
        self.assertEqual(r_conf["results"][0]["reason"], "conflicting_completion_date")

        # Unambiguous 12/16/2026 matches 2026-12-16 even when date_order is None
        dec_fact = {
            "id": "a" * 32,
            "content": "Dentist appointment scheduled for 2026-12-16.",
            "structured_value": {"followup_v1": {"category": "appointment", "status": "scheduled", "start_at": "2026-12-16"}},
        }
        self.assertFalse(_has_conflicting_date(dec_fact, "I attended on 12/16/2026.", now=self.NOW, date_order=None))

    def test_generic_category_reply_rejected_when_multiple_same_category_pending(self) -> None:
        # 1. Two unrelated tasks ("Repair the bicycle tire" vs "Water the garden")
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        home = Path(td.name)
        mem_dir = home / "astakos_memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "config.json").write_text(json.dumps({"owner_links": LINKS}), encoding="utf-8")
        (mem_dir / "owner-links.json").write_text(json.dumps(LINKS), encoding="utf-8")
        prof = canonical_profile_id(home)
        desk_ctx = AccessContext(
            profile_id=prof, user_id=OWNER, session_id="s-gen-cat",
            origin_channel="desktop", verified_channel="desktop", gateway_session_key=DESK_GSK,
        )
        store = AstakosStore(mem_dir / "astakos_memory.db", HashEmbedder(), profile_id=prof)
        self.addCleanup(store.close)
        bike_id = store.add_fact(
            "Repair the bicycle tire.",
            ctx=desk_ctx, entity="Bicycle", attribute="repair", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "repair-bike-tire",
            }},
            now=self.NOW - timedelta(days=2),
        )["id"]
        garden_id = store.add_fact(
            "Water the garden.",
            ctx=desk_ctx, entity="Garden", attribute="watering", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "water-garden",
            }},
            now=self.NOW - timedelta(days=1),
        )["id"]
        before = _snapshot_states(store, desk_ctx)

        # Curator rejects generic "The task is done."
        cur_generic = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": bike_id,
            "content": "Repaired the bicycle tire.", "entity": "Bicycle", "attribute": "repair",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "task", "status": "completed", "responsibility": "owner",
                "episode_key": "repair-bike-tire",
            }},
        }]}))
        r_gen = cur_generic.curate_turn("The task is done.", "Great!", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_gen["ops_applied"], 0, r_gen)
        self.assertEqual(r_gen["outcome"], "clarification_required", r_gen)
        self._assert_unrelated_unchanged(before, _snapshot_states(store, desk_ctx), set(), 0)

        # Explicit astakos_remember also rejects generic "The task is done."
        p = AstakosMemoryProvider()
        self.addCleanup(p.shutdown)
        p.initialize("s-gen-tool", hermes_home=str(home), platform="desktop", gateway_session_key=DESK_GSK, is_multiplexed=True, embedder=HashEmbedder())
        p.on_turn_start(1, "The task is done.", author_id=DESK_ACTOR, platform="desktop", caller_gsk=DESK_GSK)
        out_gen = json.loads(p.handle_tool_call("astakos_remember", {
            "content": "Repaired the bicycle tire.",
            "replaces_id": bike_id, "expected_revision": 1,
            "memory_type": "fact",
            "structured_value": {"followup_v1": {
                "category": "task", "status": "completed", "episode_key": "repair-bike-tire",
            }},
        }))
        self.assertEqual(out_gen["status"], "rejected", out_gen)
        self.assertEqual(out_gen["reason"], "clarification_required", out_gen)
        self._assert_unrelated_unchanged(before, _snapshot_states(store, desk_ctx), set(), 0)

        # 2. Cross-category same-entity ("Alex" task + appointment) plus unrelated task ("Garden")
        alex_task = store.add_fact(
            "Send contract to Alex.",
            ctx=desk_ctx, entity="Alex", attribute="contract", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "alex-contract-task",
            }},
            now=self.NOW - timedelta(hours=12),
        )["id"]
        alex_appt = store.add_fact(
            "Coffee meeting with Alex.",
            ctx=desk_ctx, entity="Alex", attribute="coffee", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "appointment", "status": "scheduled", "responsibility": "owner",
                "episode_key": "alex-coffee-appt",
            }},
            now=self.NOW - timedelta(hours=10),
        )["id"]
        deliv_id = store.add_fact(
            "Package delivery arriving.",
            ctx=desk_ctx, entity="Courier", attribute="parcel", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "delivery", "status": "scheduled", "responsibility": "owner",
                "episode_key": "courier-parcel-delivery",
            }},
            now=self.NOW - timedelta(hours=8),
        )["id"]
        before_cross = _snapshot_states(store, desk_ctx)
        cur_cross = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": alex_task,
            "content": "Sent contract to Alex.", "entity": "Alex", "attribute": "contract",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "task", "status": "completed", "responsibility": "owner",
                "episode_key": "alex-contract-task",
            }},
        }]}))
        r_cross = cur_cross.curate_turn("The task is done.", "OK", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_cross["ops_applied"], 0, r_cross)
        self.assertEqual(r_cross["outcome"], "clarification_required", r_cross)
        self._assert_unrelated_unchanged(before_cross, _snapshot_states(store, desk_ctx), set(), 0)

        # 3. Specific reply resolves only the bicycle task, leaving garden and others active
        cur_spec = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": bike_id,
            "content": "Repaired the bicycle tire.", "entity": "Bicycle", "attribute": "repair",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "task", "status": "completed", "responsibility": "owner",
                "episode_key": "repair-bike-tire",
            }},
        }]}))
        r_spec = cur_spec.curate_turn("I repaired the bicycle tire.", "Nice!", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_spec["ops_applied"], 1, r_spec)
        after_spec = _snapshot_states(store, desk_ctx)
        self.assertEqual(after_spec[garden_id], before_cross[garden_id])
        self.assertEqual(after_spec[alex_appt], before_cross[alex_appt])

        # 4. Unique category ("delivery") still resolves cleanly
        cur_deliv = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": deliv_id,
            "content": "Package delivery arrived.", "entity": "Courier", "attribute": "parcel",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "delivery", "status": "completed", "responsibility": "owner",
                "episode_key": "courier-parcel-delivery",
            }},
        }]}))
        r_deliv = cur_deliv.curate_turn("The delivery arrived.", "Great!", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_deliv["ops_applied"], 1, r_deliv)
        self.assertEqual(_snapshot_states(store, desk_ctx)[garden_id], before_cross[garden_id])

    def test_retrospective_late_task_completion_allowed_for_unique_task(self) -> None:
        # Invoice task due 2026-12-20, observed 2026-12-15, completed 2026-12-28 (reported 2026-12-30)
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        home = Path(td.name)
        mem_dir = home / "astakos_memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "config.json").write_text(json.dumps({"owner_links": LINKS, "date_order": "dmy"}), encoding="utf-8")
        (mem_dir / "owner-links.json").write_text(json.dumps(LINKS), encoding="utf-8")
        prof = canonical_profile_id(home)
        desk_ctx = AccessContext(
            profile_id=prof, user_id=OWNER, session_id="s-retro",
            origin_channel="desktop", verified_channel="desktop", gateway_session_key=DESK_GSK,
        )
        store = AstakosStore(mem_dir / "astakos_memory.db", HashEmbedder(), profile_id=prof, date_order="dmy")
        self.addCleanup(store.close)
        inv_id = store.add_fact(
            "Pay electricity invoice by 2026-12-20.",
            ctx=desk_ctx, entity="Invoice", attribute="payment", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "invoice-dec-20", "due_at": "2026-12-20",
            }},
            now=datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc),
        )["id"]
        inv_fact = store._active_fact_by_id(inv_id, desk_ctx)
        # Positive: late actual completion (28/12) and early completion (18/12)
        self.assertFalse(_has_conflicting_date(inv_fact, "I paid the invoice on 2026-12-28.", now=self.NOW, date_order="dmy"))
        self.assertFalse(_has_conflicting_date(inv_fact, "I paid the invoice on 2026-12-18.", now=self.NOW, date_order="dmy"))
        # Negative: pre-creation (10/12), wrong year (2025-12-20), and future (2027-01-15)
        self.assertTrue(_has_conflicting_date(inv_fact, "I paid the invoice on 2026-12-10.", now=self.NOW, date_order="dmy"))
        self.assertTrue(_has_conflicting_date(inv_fact, "I paid the invoice on 2025-12-20.", now=self.NOW, date_order="dmy"))
        self.assertTrue(_has_conflicting_date(inv_fact, "I paid the invoice on 2027-01-15.", now=self.NOW, date_order="dmy"))

        # Curator accepts late completion "I paid the invoice on 2026-12-28."
        cur_late = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": inv_id,
            "evidence_span": "paid the invoice on 2026-12-28",
            "content": "Paid electricity invoice on 2026-12-28.", "entity": "Invoice", "attribute": "payment",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "task", "status": "completed", "responsibility": "owner",
                "episode_key": "invoice-dec-20",
            }},
        }]}))
        r_late = cur_late.curate_turn("I paid the invoice on 2026-12-28.", "Noted!", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_late["ops_applied"], 1, r_late)

        # Explicit astakos_remember tool path also accepts late completion
        inv2 = store.add_fact(
            "Pay water invoice by 2026-12-20.",
            ctx=desk_ctx, entity="WaterInvoice", attribute="payment", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "water-invoice-dec-20", "due_at": "2026-12-20",
            }},
            now=datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc),
        )["id"]
        p = AstakosMemoryProvider()
        self.addCleanup(p.shutdown)
        p.initialize("s-retro-tool", hermes_home=str(home), platform="desktop", gateway_session_key=DESK_GSK, is_multiplexed=True, embedder=HashEmbedder())
        p.on_turn_start(1, "I paid the water invoice on 2026-12-28.", author_id=DESK_ACTOR, platform="desktop", caller_gsk=DESK_GSK)
        out = json.loads(p.handle_tool_call("astakos_remember", {
            "content": "Paid water invoice on 2026-12-28.",
            "replaces_id": inv2, "expected_revision": 1,
            "memory_type": "fact",
            "structured_value": {"followup_v1": {
                "category": "task", "status": "completed", "episode_key": "water-invoice-dec-20",
            }},
        }))
        self.assertEqual(out["status"], "updated", out)

    def test_wrong_year_episode_reference_rejected(self) -> None:
        # Even if observed_at predates 2025-12-16, explicit wrong year 16/12/2025 vs 2026-12-16 rejects!
        old_task = {
            "id": "b" * 32,
            "content": "Call mentor on 2026-12-16.",
            "observed_at": "2025-12-01T10:00:00+00:00",
            "structured_value": {"followup_v1": {"category": "task", "status": "committed", "start_at": "2026-12-16"}},
        }
        self.assertTrue(_has_conflicting_date(old_task, "Done the call on 16/12/2025.", now=self.NOW, date_order="dmy"))
        self.assertFalse(_has_conflicting_date(old_task, "Done the call on 16/12/2026.", now=self.NOW, date_order="dmy"))

        # Under mdy, 05/06/2025 against 2026-05-06 appointment rejects as wrong year
        _home, desk_ctx, store, may_id, _ = self._make_date_order_env("mdy")
        cur_wy = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": may_id,
            "evidence_span": "dentist appointment on 05/06/2025",
            "content": "Attended dentist appointment.", "entity": "Dentist", "attribute": "appointment",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "responsibility": "owner",
                "episode_key": "dentist-may-06",
            }},
        }]}))
        r_wy = cur_wy.curate_turn("I attended the dentist appointment on 05/06/2025.", "OK", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_wy["ops_applied"], 0, r_wy)
        self.assertEqual(r_wy["results"][0]["reason"], "conflicting_completion_date")

    def test_ambiguous_same_date_tasks_require_clarification(self) -> None:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        home = Path(td.name)
        mem_dir = home / "astakos_memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "config.json").write_text(json.dumps({"owner_links": LINKS, "date_order": "dmy"}), encoding="utf-8")
        (mem_dir / "owner-links.json").write_text(json.dumps(LINKS), encoding="utf-8")
        prof = canonical_profile_id(home)
        desk_ctx = AccessContext(
            profile_id=prof, user_id=OWNER, session_id="s-samedate",
            origin_channel="desktop", verified_channel="desktop", gateway_session_key=DESK_GSK,
        )
        store = AstakosStore(mem_dir / "astakos_memory.db", HashEmbedder(), profile_id=prof, date_order="dmy")
        self.addCleanup(store.close)
        t1 = store.add_fact(
            "Pay electricity invoice due 2026-12-20.",
            ctx=desk_ctx, entity="Electricity", attribute="invoice", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "elec-20", "due_at": "2026-12-20",
            }},
            now=self.NOW - timedelta(days=12),
        )["id"]
        t2 = store.add_fact(
            "Submit tax form due 2026-12-20.",
            ctx=desk_ctx, entity="TaxOffice", attribute="form", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "tax-20", "due_at": "2026-12-20",
            }},
            now=self.NOW - timedelta(days=12),
        )["id"]
        before = _snapshot_states(store, desk_ctx)
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": t1,
            "content": "Finished task.", "entity": "Electricity", "attribute": "invoice",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "task", "status": "completed", "responsibility": "owner",
                "episode_key": "elec-20",
            }},
        }]}))
        res = cur.curate_turn("I finished the 20/12 task.", "OK", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(res["ops_applied"], 0, res)
        self.assertEqual(res["outcome"], "clarification_required", res)
        self.assertEqual(_snapshot_states(store, desk_ctx), before)
        self.assertIn(t1, before)
        self.assertIn(t2, before)

    def test_curator_prompt_lists_evidence_span_within_size_limit(self) -> None:
        from astakos_memory.curator import _CURATOR_SYSTEM_PROMPT
        allowed_line = next(
            (ln for ln in _CURATOR_SYSTEM_PROMPT.splitlines() if ln.startswith("Allowed keys")),
            "",
        )
        self.assertIn("evidence_span", allowed_line)
        self.assertLess(len(_CURATOR_SYSTEM_PROMPT), 5900)

    def test_fractional_measurements_not_treated_as_calendar_dates(self) -> None:
        from astakos_memory.followup import _text_calendar_dates

        # 1. Non-date fractions and partial regex boundaries must yield no calendar dates
        for sample in (
            "I finished the bicycle repair using a 3/8-inch wrench.",
            "3/8 inch wrench",
            '3/8" wrench',
            "1 3/8 wrench",
            "Take 1/2 tablet after lunch.",
            "Αγόρασα 1/2 κιλό μήλα.",
            "1/2/3",
            "12/16/20265",
            "1.5/8",
            "3/8.5",
            "1-3/8",
            "3/8-in",
            "3/4-mm",
        ):
            with self.subTest(sample=sample):
                self.assertEqual(_text_calendar_dates(sample, date_order="dmy"), set())
                self.assertEqual(_text_calendar_dates(sample, date_order="mdy"), set())

        # 2. Legitimate DMY/MDY dates (including preposition "in" & punctuation) remain intact
        self.assertEqual(_text_calendar_dates("05/06/2026.", date_order="mdy"), {(2026, 5, 6)})
        self.assertEqual(_text_calendar_dates("05/06/2026.", date_order="dmy"), {(2026, 6, 5)})
        self.assertEqual(
            _text_calendar_dates("I finished the appointment on 3/8 in Athens.", date_order="dmy"),
            {(None, 8, 3)},
        )
        self.assertEqual(
            _text_calendar_dates("I finished the appointment on 3/8 in Athens.", date_order="mdy"),
            {(None, 3, 8)},
        )
        self.assertEqual(_text_calendar_dates("Call on (16/12).", date_order="dmy"), {(None, 12, 16)})

        # 3. End-to-end bicycle repair (observed Dec 18, due Dec 20, completed Dec 30) with "3/8-inch wrench"
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        home = Path(td.name)
        mem_dir = home / "astakos_memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "config.json").write_text(json.dumps({"owner_links": LINKS, "date_order": "dmy"}), encoding="utf-8")
        (mem_dir / "owner-links.json").write_text(json.dumps(LINKS), encoding="utf-8")
        prof = canonical_profile_id(home)
        desk_ctx = AccessContext(
            profile_id=prof, user_id=OWNER, session_id="s-frac",
            origin_channel="desktop", verified_channel="desktop", gateway_session_key=DESK_GSK,
        )
        store = AstakosStore(mem_dir / "astakos_memory.db", HashEmbedder(), profile_id=prof, date_order="dmy")
        self.addCleanup(store.close)
        bike_id = store.add_fact(
            "Finish bicycle repair due 2026-12-20.",
            ctx=desk_ctx, entity="Bicycle", attribute="repair", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "bicycle-repair-dec-20", "due_at": "2026-12-20",
            }},
            now=datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc),
        )["id"]
        msg = "I finished the bicycle repair using a 3/8-inch wrench."
        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": bike_id,
            "evidence_span": "finished the bicycle repair using a 3/8-inch wrench",
            "content": "Finished bicycle repair using a 3/8-inch wrench.",
            "entity": "Bicycle", "attribute": "repair",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "task", "status": "completed", "responsibility": "owner",
                "episode_key": "bicycle-repair-dec-20",
            }},
        }]}))
        r_cur = cur.curate_turn(msg, "Nice!", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_cur["ops_applied"], 1, r_cur)

        bike2 = store.add_fact(
            "Finish second bicycle repair due 2026-12-20.",
            ctx=desk_ctx, entity="RoadBike", attribute="repair", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "road-bike-repair-dec-20", "due_at": "2026-12-20",
            }},
            now=datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc),
        )["id"]
        p = AstakosMemoryProvider()
        self.addCleanup(p.shutdown)
        p.initialize("s-frac-tool", hermes_home=str(home), platform="desktop", gateway_session_key=DESK_GSK, is_multiplexed=True, embedder=HashEmbedder())
        p.on_turn_start(1, msg, author_id=DESK_ACTOR, platform="desktop", caller_gsk=DESK_GSK)
        out = json.loads(p.handle_tool_call("astakos_remember", {
            "content": "Finished second bicycle repair using a 3/8-inch wrench.",
            "replaces_id": bike2, "expected_revision": 1,
            "memory_type": "fact",
            "structured_value": {"followup_v1": {
                "category": "task", "status": "completed", "episode_key": "road-bike-repair-dec-20",
            }},
        }))
        self.assertEqual(out["status"], "updated", out)

    def test_mixed_allowed_and_conflicting_dates_rejected(self) -> None:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        home = Path(td.name)
        mem_dir = home / "astakos_memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "config.json").write_text(json.dumps({"owner_links": LINKS, "date_order": "dmy"}), encoding="utf-8")
        (mem_dir / "owner-links.json").write_text(json.dumps(LINKS), encoding="utf-8")
        prof = canonical_profile_id(home)
        desk_ctx = AccessContext(
            profile_id=prof, user_id=OWNER, session_id="s-mixed-dates",
            origin_channel="desktop", verified_channel="desktop", gateway_session_key=DESK_GSK,
        )
        store = AstakosStore(mem_dir / "astakos_memory.db", HashEmbedder(), profile_id=prof, date_order="dmy")
        self.addCleanup(store.close)
        appt_id = store.add_fact(
            "Dentist appointment scheduled for 2026-12-16.",
            ctx=desk_ctx, entity="Dentist", attribute="appointment", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "appointment", "status": "scheduled", "responsibility": "owner",
                "episode_key": "dentist-16", "start_at": "2026-12-16",
            }},
            now=datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc),
        )["id"]
        appt_fact = store._active_fact_by_id(appt_id, desk_ctx)
        # Negative: today's date + wrong appointment date; correct + conflicting date
        self.assertTrue(_has_conflicting_date(
            appt_fact, "Today is 2026-12-30. I attended the dentist appointment on 2026-12-17.",
            now=self.NOW, date_order="dmy",
        ))
        self.assertTrue(_has_conflicting_date(
            appt_fact, "I attended the dentist appointment on 2026-12-16 and 2026-12-17.",
            now=self.NOW, date_order="dmy",
        ))
        # Positive: today's date + exact appointment date
        self.assertFalse(_has_conflicting_date(
            appt_fact, "Today is 2026-12-30. I attended the dentist appointment on 2026-12-16.",
            now=self.NOW, date_order="dmy",
        ))
        # Curator rejects mixed allowed + wrong date
        cur_bad = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": appt_id,
            "evidence_span": "Today is 2026-12-30. I attended the dentist appointment on 2026-12-17.",
            "content": "Attended dentist appointment.", "entity": "Dentist", "attribute": "appointment",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "responsibility": "owner",
                "episode_key": "dentist-16",
            }},
        }]}))
        r_bad = cur_bad.curate_turn(
            "Today is 2026-12-30. I attended the dentist appointment on 2026-12-17.",
            "OK", ctx=desk_ctx, now=self.NOW,
        )
        self.assertEqual(r_bad["ops_applied"], 0, r_bad)
        self.assertEqual(r_bad["results"][0]["reason"], "conflicting_completion_date")

        # Truncated evidence_span omitting the date cannot bypass full-message date check
        cur_trunc = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": appt_id,
            "evidence_span": "I attended the dentist appointment",
            "content": "Attended dentist appointment.", "entity": "Dentist", "attribute": "appointment",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "responsibility": "owner",
                "episode_key": "dentist-16",
            }},
        }]}))
        r_trunc = cur_trunc.curate_turn(
            "I attended the dentist appointment on 2026-12-17.",
            "OK", ctx=desk_ctx, now=self.NOW,
        )
        self.assertEqual(r_trunc["ops_applied"], 0, r_trunc)
        self.assertEqual(r_trunc["results"][0]["reason"], "conflicting_completion_date")

        # Explicit astakos_remember also rejects mixed allowed + wrong date
        p = AstakosMemoryProvider()
        self.addCleanup(p.shutdown)
        p.initialize("s-mixed-tool", hermes_home=str(home), platform="desktop", gateway_session_key=DESK_GSK, is_multiplexed=True, embedder=HashEmbedder())
        p.on_turn_start(1, "Today is 2026-12-30. I attended the dentist appointment on 2026-12-17.", author_id=DESK_ACTOR, platform="desktop", caller_gsk=DESK_GSK)
        out_bad = json.loads(p.handle_tool_call("astakos_remember", {
            "content": "Attended dentist appointment.",
            "replaces_id": appt_id, "expected_revision": 1,
            "memory_type": "fact",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "episode_key": "dentist-16",
            }},
        }))
        self.assertEqual(out_bad["status"], "rejected", out_bad)
        self.assertEqual(out_bad["reason"], "conflicting_completion_date", out_bad)

        # Positive curator: today's date + exact appointment date succeeds
        cur_ok = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": appt_id,
            "evidence_span": "Today is 2026-12-30. I attended the dentist appointment on 2026-12-16.",
            "content": "Attended dentist appointment on 2026-12-16.", "entity": "Dentist", "attribute": "appointment",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "appointment", "status": "completed", "responsibility": "owner",
                "episode_key": "dentist-16",
            }},
        }]}))
        r_ok = cur_ok.curate_turn(
            "Today is 2026-12-30. I attended the dentist appointment on 2026-12-16.",
            "Great!", ctx=desk_ctx, now=self.NOW,
        )
        self.assertEqual(r_ok["ops_applied"], 1, r_ok)

        # Positive retrospective task: today + deadline + actual paid date all pass
        inv_id = store.add_fact(
            "Pay invoice due 2026-12-20.",
            ctx=desk_ctx, entity="Invoice", attribute="payment", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "inv-20", "due_at": "2026-12-20",
            }},
            now=datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc),
        )["id"]
        cur_inv = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{
            "action": "UPDATE", "replaces_id": inv_id,
            "evidence_span": "Today is 2026-12-30. I paid the 2026-12-20 invoice on 2026-12-28.",
            "content": "Paid invoice on 2026-12-28.", "entity": "Invoice", "attribute": "payment",
            "memory_type": "fact", "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {
                "category": "task", "status": "completed", "responsibility": "owner",
                "episode_key": "inv-20",
            }},
        }]}))
        r_inv = cur_inv.curate_turn(
            "Today is 2026-12-30. I paid the 2026-12-20 invoice on 2026-12-28.",
            "Noted!", ctx=desk_ctx, now=self.NOW,
        )
        self.assertEqual(r_inv["ops_applied"], 1, r_inv)

    def test_distinct_categories_sharing_episode_key_not_conflicting(self) -> None:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        home = Path(td.name)
        mem_dir = home / "astakos_memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "config.json").write_text(json.dumps({"owner_links": LINKS, "date_order": "dmy"}), encoding="utf-8")
        (mem_dir / "owner-links.json").write_text(json.dumps(LINKS), encoding="utf-8")
        prof = canonical_profile_id(home)
        desk_ctx = AccessContext(
            profile_id=prof, user_id=OWNER, session_id="s-shared-ep",
            origin_channel="desktop", verified_channel="desktop", gateway_session_key=DESK_GSK,
        )
        store = AstakosStore(mem_dir / "astakos_memory.db", HashEmbedder(), profile_id=prof, date_order="dmy")
        self.addCleanup(store.close)
        task_id = store.add_fact(
            "Buy train tickets for Rome trip.",
            ctx=desk_ctx, entity="Rome", attribute="tickets", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "rome-trip",
            }},
            now=self.NOW - timedelta(days=5),
        )["id"]
        appt_id = store.add_fact(
            "Rome trip departure meeting on 2027-01-05.",
            ctx=desk_ctx, entity="Rome", attribute="meeting", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "appointment", "status": "scheduled", "responsibility": "owner",
                "episode_key": "rome-trip", "start_at": "2027-01-05",
            }},
            now=self.NOW - timedelta(days=5),
        )["id"]

        # Positive: completing task while rescheduling appointment with same episode_key succeeds
        cur_ok = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [
            {
                "action": "UPDATE", "replaces_id": task_id,
                "evidence_span": "bought the train tickets for Rome",
                "content": "Bought train tickets for Rome trip.", "entity": "Rome", "attribute": "tickets",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "task", "status": "completed", "responsibility": "owner",
                    "episode_key": "rome-trip",
                }},
            },
            {
                "action": "UPDATE", "replaces_id": appt_id,
                "evidence_span": "moved the Rome departure meeting to 2027-01-06",
                "content": "Rome trip departure meeting moved to 2027-01-06.", "entity": "Rome", "attribute": "meeting",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "appointment", "status": "scheduled", "responsibility": "owner",
                    "episode_key": "rome-trip", "start_at": "2027-01-06",
                }},
            },
        ]}))
        r_ok = cur_ok.curate_turn(
            "I bought the train tickets for Rome and moved the Rome departure meeting to 2027-01-06.",
            "Updated both!", ctx=desk_ctx, now=self.NOW,
        )
        self.assertEqual(r_ok["ops_applied"], 2, r_ok)

        # Negative: two conflicting statuses on the SAME (category, episode_key) still reject
        task2_id = store.add_fact(
            "Pack bag for Milan trip.",
            ctx=desk_ctx, entity="Milan", attribute="packing", memory_type="fact",
            visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "task", "status": "committed", "responsibility": "owner",
                "episode_key": "milan-trip",
            }},
            now=self.NOW - timedelta(days=2),
        )["id"]
        cur_bad = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [
            {
                "action": "UPDATE", "replaces_id": task2_id,
                "content": "Done packing.", "entity": "Milan", "attribute": "packing",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "task", "status": "completed", "responsibility": "owner",
                    "episode_key": "milan-trip",
                }},
            },
            {
                "action": "UPDATE", "replaces_id": task2_id,
                "content": "Cancelled packing.", "entity": "Milan", "attribute": "packing",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {
                    "category": "task", "status": "cancelled", "responsibility": "owner",
                    "episode_key": "milan-trip",
                }},
            },
        ]}))
        r_bad = cur_bad.curate_turn("About packing for Milan.", "OK", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_bad["ops_applied"], 0, r_bad)
        self.assertEqual(r_bad["rejection_reasons"], ["conflicting_followup_ops"])


if __name__ == "__main__":
    unittest.main()
