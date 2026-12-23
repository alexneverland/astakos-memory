"""Regression tests for clarification-first follow-up completion handling."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import unittest

from astakos_memory import AstakosMemoryProvider, _CLARIFICATION_TTL_SECONDS
from astakos_memory.authz import AccessContext, canonical_profile_id
from astakos_memory.curator import AstakosCurator
from astakos_memory.embedder import HashEmbedder
from astakos_memory.followup import (
    competing_pending_followups,
    followup_sort_key,
    format_clarification_alternatives,
)
from astakos_memory.store import AstakosStore


def _make_provider(
    home: Path,
    *,
    session_id: str,
    platform: str,
    gsk: str,
    owner_links: Optional[Dict[str, Dict[str, str]]] = None,
    llm_fn: Any = None,
    db_path: Optional[Path] = None,
) -> AstakosMemoryProvider:
    mem_dir = home / "astakos_memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    if owner_links is not None:
        (mem_dir / "owner-links.json").write_text(json.dumps(owner_links), encoding="utf-8")
    p = AstakosMemoryProvider()
    p.initialize(
        session_id=session_id,
        hermes_home=str(home),
        platform=platform,
        gateway_session_key=gsk,
        embedder=HashEmbedder(),
        llm_fn=llm_fn,
        **({"db_path": str(db_path)} if db_path is not None else {}),
    )
    return p


class ClarificationFirstTests(unittest.TestCase):
    OWNER = "owner-1"
    TG_ACTOR = "777001"
    DESK_ACTOR = "local-owner"
    LINKS = {"desktop": {DESK_ACTOR: OWNER}, "local": {DESK_ACTOR: OWNER}, "telegram": {TG_ACTOR: OWNER}}
    DESK_GSK = f"agent:main:desktop:dm:{DESK_ACTOR}"
    TG_GSK = f"agent:main:telegram:dm:{TG_ACTOR}"

    def _seed_pair(
        self,
        store: AstakosStore,
        profile_id: str,
        *,
        ent: str = "Alexandros",
        cat: str = "appointment",
        start1: str = "2026-12-19",
        start2: str = "2026-12-21",
        content1: str = "Tournament at Dinos Kouis on 2026-12-19 for Alexandros",
        content2: str = "Tournament organized by Agrotikos Asteras on 2026-12-21 for Alexandros",
        title1: str = "Dinos Kouis tournament",
        title2: str = "Agrotikos Asteras tournament",
        now: Optional[datetime] = None,
    ) -> Tuple[str, str]:
        ctx = AccessContext(
            profile_id=profile_id,
            user_id=self.OWNER,
            session_id="seed-sess",
            origin_channel="telegram",
            verified_channel="telegram",
        )
        t_seed = now or datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
        r1 = store.add_fact(
            content=content1,
            ctx=ctx,
            slot_key="t.first",
            entity=ent,
            attribute="tournament",
            memory_type="fact",
            visibility="user_private",
            verification_state="user_confirmed",
            structured_value={
                "followup_v1": {
                    "category": cat,
                    "status": "scheduled",
                    "responsibility": "owner",
                    "episode_key": "ep_first",
                    "start_at": start1,
                    "notification_title": title1,
                }
            },
            now=t_seed,
        )
        r2 = store.add_fact(
            content=content2,
            ctx=ctx,
            slot_key="t.second",
            entity=ent,
            attribute="tournament",
            memory_type="fact",
            visibility="user_private",
            verification_state="user_confirmed",
            structured_value={
                "followup_v1": {
                    "category": cat,
                    "status": "scheduled",
                    "responsibility": "owner",
                    "episode_key": "ep_second",
                    "start_at": start2,
                    "notification_title": title2,
                }
            },
            now=t_seed + timedelta(minutes=1),
        )
        return r1["id"], r2["id"]

    def _complete_args(self, fid: str, rev: int, ep_key: str, content: str, *, cat: str = "appointment") -> Dict[str, Any]:
        return {
            "content": content,
            "replaces_id": fid,
            "expected_revision": rev,
            "memory_type": "fact",
            "structured_value": {"followup_v1": {"category": cat, "status": "completed", "episode_key": ep_key}},
        }

    def test_structural_helpers_owner_isolation_and_deterministic_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            prof = canonical_profile_id(home)
            st = AstakosStore(home / "m.db", HashEmbedder(), profile_id=prof)
            try:
                id1, id2 = self._seed_pair(st, prof, start1="2026-12-21", start2="2026-12-19")
                c_other = AccessContext(
                    profile_id=prof, user_id="owner-2", session_id="s2",
                    origin_channel="desktop", verified_channel="desktop",
                )
                r_foreign = st.add_fact(
                    content="Foreign tournament",
                    ctx=c_other, slot_key="t.for", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "episode_key": "ep_for", "start_at": "2026-12-20"}},
                )
                c_owner = AccessContext(
                    profile_id=prof, user_id=self.OWNER, session_id="s1",
                    origin_channel="desktop", verified_channel="desktop",
                )
                f1 = st._active_fact_by_id(id1, c_owner)
                f_for = st._active_fact_by_id(r_foreign["id"], c_other)
                all_p = st.list_active_pending_followups(c_owner)
                comp = competing_pending_followups(f1, all_p + [f_for])
                # Deterministic order puts 2026-12-19 (id2) before 2026-12-21 (id1), excluding foreign owner.
                self.assertEqual([f["id"] for f in comp], [id2, id1])
                alts = format_clarification_alternatives(comp)
                self.assertEqual([a["index"] for a in alts], [1, 2])
                self.assertEqual([a["date"] for a in alts], ["2026-12-19", "2026-12-21"])
                self.assertEqual(followup_sort_key(comp[0]) < followup_sort_key(comp[1]), True)
            finally:
                st.close()

    def test_single_unambiguous_episode_completes_live_and_via_curator(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            p = _make_provider(home, session_id="s-desk", platform="desktop", gsk=self.DESK_GSK, owner_links=self.LINKS)
            try:
                p.on_turn_start(1, "Add tournament", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                add_res = json.loads(p.handle_tool_call("astakos_remember", {
                    "content": "Tournament on 2026-12-21 for Alexandros",
                    "slot_key": "t.only",
                    "entity": "Alexandros",
                    "memory_type": "fact",
                    "visibility": "user_private",
                    "structured_value": {"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_only", "start_at": "2026-12-21"}},
                }))
                fid = add_res["id"]
                # Unrelated repair does NOT compete.
                p.handle_tool_call("astakos_remember", {
                    "content": "Boiler pump repair at home",
                    "slot_key": "home.boiler",
                    "entity": "Boiler",
                    "memory_type": "fact",
                    "visibility": "user_private",
                    "structured_value": {"followup_v1": {"category": "repair", "status": "pending", "responsibility": "owner", "episode_key": "ep_boiler"}},
                })
                upd = json.loads(p.handle_tool_call(
                    "astakos_remember",
                    self._complete_args(fid, add_res["revision"], "ep_only", "Alexandros won a medal."),
                ))
                self.assertEqual(upd["status"], "updated", upd)
            finally:
                p.shutdown()

    def test_desktop_natural_clarification_flow_including_short_yes_and_both(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            prof = canonical_profile_id(home)
            p = _make_provider(
                home,
                session_id="s-desk",
                platform="desktop",
                gsk=self.DESK_GSK,
                owner_links=self.LINKS,
                llm_fn=lambda _s, _u: json.dumps({"ops": []}),
            )
            try:
                id1, id2 = self._seed_pair(p._store, prof)

                # Turn 1: Ambiguous statement — live astakos_remember MUST reject (clarification_required).
                p.on_turn_start(1, "Πήρε μετάλλιο.", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                pref1 = p.prefetch("Tournament Alexandros")
                self.assertIn("Competing Pending Follow-ups", pref1)

                rej1 = json.loads(p.handle_tool_call(
                    "astakos_remember",
                    self._complete_args(id2, 1, "ep_second", "Medal at Agrotikos Asteras."),
                ))
                self.assertEqual(rej1["status"], "rejected")
                self.assertEqual(rej1["reason"], "clarification_required")
                self.assertEqual([a["id"] for a in rej1["alternatives"]], [id1, id2])

                # Same-turn anti-bypass: calling astakos_clarify_followup then astakos_remember in SAME turn rejects.
                clar_res = json.loads(p.handle_tool_call("astakos_clarify_followup", {"candidate_ids": [id2, id1]}))
                self.assertEqual(clar_res["status"], "ready")
                self.assertEqual([a["id"] for a in clar_res["alternatives"]], [id1, id2])
                same_turn_rej = json.loads(p.handle_tool_call(
                    "astakos_remember",
                    self._complete_args(id2, 1, "ep_second", "Should fail same turn."),
                ))
                self.assertEqual(same_turn_rej["reason"], "clarification_required")

                # Turn 1 completes with a non-empty reply -> promotes clarification to "presented".
                p.sync_turn("Πήρε μετάλλιο.", "Εννοείς: #1 Dinos Kouis (2026-12-19) ή #2 Agrotikos Asteras (2026-12-21);", session_id="s-desk")

                # Turn 2: Owner replies "Το δεύτερο" -> prefetch surfaces presented alternatives in exact order -> resolves!
                p.on_turn_start(2, "Το δεύτερο", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                pref2 = p.prefetch("Το δεύτερο")
                self.assertIn("Presented Follow-up Clarification Alternatives", pref2)
                self.assertLess(pref2.index(id1), pref2.index(id2))

                ok2 = json.loads(p.handle_tool_call(
                    "astakos_remember",
                    self._complete_args(id2, 1, "ep_second", "Medal at Agrotikos Asteras on 2026-12-21."),
                ))
                self.assertEqual(ok2["status"], "updated", ok2)
                # Confirm ep_first stayed pending.
                c_desk = p._turn_ctx()
                remaining = p._store.list_active_pending_followups(c_desk)
                self.assertEqual([f["id"] for f in remaining], [id1])
                p.sync_turn("Το δεύτερο", "Καταγράφηκε για το Agrotikos Asteras.", session_id="s-desk")
            finally:
                p.shutdown()

        # Short English "Yes" (where Hermes skips prefetch) + multi-item "both" in one turn.
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            prof = canonical_profile_id(home)
            p = _make_provider(
                home,
                session_id="s-both",
                platform="desktop",
                gsk=self.DESK_GSK,
                owner_links=self.LINKS,
                llm_fn=lambda _s, _u: json.dumps({"ops": []}),
            )
            try:
                id1, id2 = self._seed_pair(p._store, prof)
                p.on_turn_start(1, "Medal won", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                self.assertEqual(json.loads(p.handle_tool_call("astakos_clarify_followup", {"candidate_ids": [id1, id2]}))["status"], "ready")
                p.sync_turn("Medal won", "Was it #1 Dinos Kouis or #2 Agrotikos Asteras?", session_id="s-both")

                # Turn 2: caller does NOT even call prefetch (simulating Hermes trivial-prompt gate on "Yes").
                p.on_turn_start(2, "Yes", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                r1 = json.loads(p.handle_tool_call("astakos_remember", self._complete_args(id1, 1, "ep_first", "Completed #1.")))
                r2 = json.loads(p.handle_tool_call("astakos_remember", self._complete_args(id2, 1, "ep_second", "Completed #2.")))
                self.assertEqual(r1["status"], "updated", r1)
                self.assertEqual(r2["status"], "updated", r2)
                self.assertEqual(p._store.list_active_pending_followups(p._turn_ctx()), [])
                p.sync_turn("Yes", "Marked both completed.", session_id="s-both")
            finally:
                p.shutdown()

    def test_telegram_clarification_flow_and_channel_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            prof = canonical_profile_id(home)
            p = _make_provider(
                home,
                session_id="s-tg",
                platform="telegram",
                gsk=self.TG_GSK,
                owner_links=self.LINKS,
                llm_fn=lambda _s, _u: json.dumps({"ops": []}),
            )
            try:
                id1, id2 = self._seed_pair(p._store, prof)
                # Turn 1 on Telegram presents clarification.
                p.on_turn_start(1, "Pire metallio", author_id=self.TG_ACTOR, platform="telegram", caller_gsk=self.TG_GSK)
                res_clar = json.loads(p.handle_tool_call("astakos_clarify_followup", {"candidate_ids": [id1, id2]}))
                self.assertEqual(res_clar["status"], "ready")
                p.sync_turn(
                    "Pire metallio",
                    "Ennoeis #1 Dinos Kouis i #2 Agrotikos Asteras;",
                    session_id="s-tg",
                    turn_author={"id": self.TG_ACTOR, "is_bot": False},
                )

                # Turn 2 on Desktop with SAME session_id MUST NOT consume Telegram's presented clarification!
                p.on_turn_start(2, "To deutero", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                rej_cross = json.loads(p.handle_tool_call("astakos_remember", self._complete_args(id2, 1, "ep_second", "Cross channel")))
                self.assertEqual(rej_cross["reason"], "clarification_required")

                # Turn 3 back on Telegram resolves normally.
                p.on_turn_start(3, "To deutero", author_id=self.TG_ACTOR, platform="telegram", caller_gsk=self.TG_GSK)
                ok_tg = json.loads(p.handle_tool_call("astakos_remember", self._complete_args(id2, 1, "ep_second", "Medal at Agrotikos Asteras.")))
                self.assertEqual(ok_tg["status"], "updated", ok_tg)
            finally:
                p.shutdown()

    def test_background_staged_clarification_not_treated_as_answered(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            prof = canonical_profile_id(home)

            def curator_llm(_s: str, _u: str) -> str:
                return json.dumps({"ops": [{
                    "action": "UPDATE",
                    "replaces_id": id2,
                    "memory_type": "fact",
                    "verification_state": "user_confirmed",
                    "entity": "Alexandros",
                    "content": "Medal.",
                    "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_second"}},
                }]})

            p = _make_provider(
                home,
                session_id="s-stage",
                platform="desktop",
                gsk=self.DESK_GSK,
                owner_links=self.LINKS,
                llm_fn=curator_llm,
            )
            try:
                id1, id2 = self._seed_pair(p._store, prof)
                # Turn 1: agent replies without calling tool; background curator rejects with clarification_required and STAGES it.
                p.on_turn_start(1, "Πήρε μετάλλιο.", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                p.sync_turn("Πήρε μετάλλιο.", "Μπράβο!", session_id="s-stage")
                ident_key = (prof, "s-stage", self.OWNER)
                self.assertEqual(p._clarifications[ident_key].state, "staged")

                # Turn 2: staged clarification has NOT been shown to user yet -> MUST NOT be treated as answered!
                p.on_turn_start(2, "Το δεύτερο", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                pref2 = p.prefetch("Το δεύτερο")
                self.assertIn("Not Yet Shown to Owner", pref2)
                rej2 = json.loads(p.handle_tool_call("astakos_remember", self._complete_args(id2, 1, "ep_second", "Premature close")))
                self.assertEqual(rej2["reason"], "clarification_required")
                # Rejection records presented_clarification_bindings; completing Turn 2 promotes to "presented".
                p.sync_turn("Το δεύτερο", "Εννοείς #1 Dinos Kouis ή #2 Agrotikos Asteras;", session_id="s-stage")
                self.assertEqual(p._clarifications[ident_key].state, "presented")

                # Turn 3: NOW the owner's answer resolves cleanly.
                p.on_turn_start(3, "Το δεύτερο", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                ok3 = json.loads(p.handle_tool_call("astakos_remember", self._complete_args(id2, 1, "ep_second", "Completed #2.")))
                self.assertEqual(ok3["status"], "updated", ok3)
            finally:
                p.shutdown()

    def test_changed_alternatives_reject_without_silent_reinterpretation(self) -> None:
        scenarios = ("expired_first", "revision_bumped_first", "forgotten_first", "new_competitor_added")
        for scenario in scenarios:
            with self.subTest(scenario=scenario):
                with tempfile.TemporaryDirectory() as td:
                    home = Path(td)
                    prof = canonical_profile_id(home)
                    p = _make_provider(
                        home,
                        session_id="s-chg",
                        platform="desktop",
                        gsk=self.DESK_GSK,
                        owner_links=self.LINKS,
                        llm_fn=lambda _s, _u: json.dumps({"ops": []}),
                    )
                    try:
                        id1, id2 = self._seed_pair(p._store, prof)
                        p.on_turn_start(1, "Medal", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                        self.assertEqual(
                            json.loads(p.handle_tool_call("astakos_clarify_followup", {"candidate_ids": [id1, id2]}))["status"],
                            "ready",
                        )
                        p.sync_turn("Medal", "#1 Dinos Kouis or #2 Agrotikos Asteras?", session_id="s-chg")

                        # Mutate alternatives externally before Turn 2.
                        db_path = home / "astakos_memory" / "astakos_memory.db"
                        c_admin = AccessContext(
                            profile_id=prof, user_id=self.OWNER, session_id="admin",
                            origin_channel="desktop", verified_channel="desktop",
                        )
                        if scenario == "expired_first":
                            past_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
                            conn = sqlite3.connect(str(db_path))
                            try:
                                conn.execute("UPDATE facts SET valid_until = ? WHERE id = ?", (past_iso, id1))
                                conn.commit()
                            finally:
                                conn.close()
                        elif scenario == "revision_bumped_first":
                            p._store.update_fact(
                                "Tournament at Dinos Kouis updated note",
                                replaces_id=id1, expected_revision=1, ctx=c_admin,
                                memory_type="fact", verification_state="user_confirmed",
                                structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_first", "start_at": "2026-12-19"}},
                            )
                        elif scenario == "forgotten_first":
                            self.assertTrue(p._store.forget_fact(id1, ctx=c_admin, reason="cleanup"))
                        elif scenario == "new_competitor_added":
                            st2 = AstakosStore(db_path, HashEmbedder(), profile_id=prof)
                            try:
                                st2.add_fact(
                                    content="Third tournament at Central Hall",
                                    ctx=c_admin, slot_key="t.third", entity="Alexandros", attribute="tournament",
                                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_third", "start_at": "2026-12-20"}},
                                )
                            finally:
                                st2.close()

                        # Turn 2: positional/previous answer MUST be rejected with clarification_alternatives_changed!
                        p.on_turn_start(2, "The second one", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                        pref2 = p.prefetch("The second one")
                        self.assertIn("Previously Presented Follow-up Alternatives Changed", pref2)
                        rej = json.loads(p.handle_tool_call(
                            "astakos_remember",
                            self._complete_args(id2, 1, "ep_second", "Should not silently close."),
                        ))
                        self.assertEqual(rej["status"], "rejected")
                        self.assertEqual(rej["reason"], "clarification_alternatives_changed", rej)
                        # ep_second remains active & pending.
                        still_open = p._store._active_fact_by_id(id2, p._turn_ctx())
                        self.assertIsNotNone(still_open)
                        self.assertEqual(still_open["structured_value"]["followup_v1"]["status"], "scheduled")
                        if scenario == "expired_first":
                            # An unrelated single pending episode MUST remain completable even after #1 expired.
                            rep = json.loads(p.handle_tool_call("astakos_remember", {
                                "content": "Boiler pump repair",
                                "slot_key": "home.boiler",
                                "entity": "Boiler",
                                "memory_type": "fact",
                                "visibility": "user_private",
                                "structured_value": {"followup_v1": {"category": "repair", "status": "pending", "responsibility": "owner", "episode_key": "ep_boiler"}},
                            }))
                            rep_ok = json.loads(p.handle_tool_call(
                                "astakos_remember",
                                self._complete_args(rep["id"], rep["revision"], "ep_boiler", "Boiler fixed.", cat="repair"),
                            ))
                            self.assertEqual(rep_ok["status"], "updated", rep_ok)
                    finally:
                        p.shutdown()

    def test_session_switch_end_user_switch_ttl_and_restart_clear_clarification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            prof = canonical_profile_id(home)
            db_path = home / "astakos_memory" / "astakos_memory.db"
            links = {
                "desktop": {self.DESK_ACTOR: self.OWNER, "other-local": "owner-2"},
                "local": {self.DESK_ACTOR: self.OWNER},
            }
            p = _make_provider(
                home, session_id="s-1", platform="desktop", gsk=self.DESK_GSK,
                owner_links=links, llm_fn=lambda _s, _u: json.dumps({"ops": []}), db_path=db_path,
            )
            try:
                id1, id2 = self._seed_pair(p._store, prof)

                def _present(sid: str) -> None:
                    p.on_turn_start(1, "Medal", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK, session_id=sid)
                    self.assertEqual(
                        json.loads(p.handle_tool_call("astakos_clarify_followup", {"candidate_ids": [id1, id2]}))["status"],
                        "ready",
                    )
                    p.sync_turn("Medal", "#1 or #2?", session_id=sid)

                # (a) Session switch -> new session cannot consume old clarification.
                _present("s-1")
                p.on_session_switch("s-2")
                p.on_turn_start(2, "The second one", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK, session_id="s-2")
                self.assertEqual(
                    json.loads(p.handle_tool_call("astakos_remember", self._complete_args(id2, 1, "ep_second", "x")))["reason"],
                    "clarification_required",
                )

                # (b) Session reset clears clarification even if same session id is reused.
                _present("s-1")
                p.on_session_switch("s-1", reset=True)
                p.on_turn_start(3, "The second one", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK, session_id="s-1")
                self.assertEqual(
                    json.loads(p.handle_tool_call("astakos_remember", self._complete_args(id2, 1, "ep_second", "x")))["reason"],
                    "clarification_required",
                )

                # (c) Session end clears clarification.
                _present("s-1")
                p.on_session_end([])
                self.assertEqual(p._clarifications, {})

                # (d) User switch clears clarification for session.
                _present("s-1")
                p.on_turn_start(4, "Hi", author_id="other-local", platform="desktop", caller_gsk="agent:main:desktop:dm:other-local", session_id="s-1")
                self.assertEqual(p._clarifications, {})

                # (e) TTL expiration clears clarification.
                _present("s-1")
                ident_key = (prof, "s-1", self.OWNER)
                old_state = p._clarifications[ident_key]
                from dataclasses import replace as _dc_replace
                p._clarifications[ident_key] = _dc_replace(old_state, created_at=time.monotonic() - _CLARIFICATION_TTL_SECONDS - 10)
                p.on_turn_start(5, "The second one", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK, session_id="s-1")
                self.assertIsNone(p._turn_slot_var.get().clarification_answered_state)

                # (f) Process restart (new provider instance on same DB) starts with empty ephemeral clarification.
                _present("s-1")
            finally:
                p.shutdown()

            p2 = _make_provider(
                home, session_id="s-1", platform="desktop", gsk=self.DESK_GSK,
                owner_links=links, llm_fn=lambda _s, _u: json.dumps({"ops": []}), db_path=db_path,
            )
            try:
                p2.on_turn_start(2, "The second one", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK, session_id="s-1")
                rej_restart = json.loads(p2.handle_tool_call("astakos_remember", self._complete_args(id2, 1, "ep_second", "After restart")))
                self.assertEqual(rej_restart["reason"], "clarification_required")
            finally:
                p2.shutdown()

    def test_duplicate_followup_writes_blocked_when_live_turn_handled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            prof = canonical_profile_id(home)
            captured_results: List[Dict[str, Any]] = []

            def eager_curator(_s: str, _u: str) -> str:
                return json.dumps({"ops": [
                    {
                        "action": "ADD", "memory_type": "fact", "verification_state": "user_confirmed",
                        "slot_key": "t.dup", "entity": "Alexandros", "content": "Duplicate tournament",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_dup"}},
                    },
                    {
                        "action": "ADD", "memory_type": "preference", "verification_state": "user_confirmed",
                        "entity": "Owner", "attribute": "coffee", "content": "Prefers espresso in the morning",
                    },
                ]})

            p = _make_provider(
                home, session_id="s-dup", platform="desktop", gsk=self.DESK_GSK,
                owner_links=self.LINKS, llm_fn=eager_curator,
            )
            try:
                orig_curate = p._curator.curate_turn

                def spy(*args: Any, **kwargs: Any) -> Dict[str, Any]:
                    out = orig_curate(*args, **kwargs)
                    captured_results.append(out)
                    return out

                p._curator.curate_turn = spy  # type: ignore[method-assign]
                id1, _id2 = self._seed_pair(p._store, prof)

                # Turn 1: live clarification presented -> background curator cannot write followup_v1, CAN write preference.
                p.on_turn_start(1, "Medal and espresso", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                self.assertEqual(
                    json.loads(p.handle_tool_call("astakos_clarify_followup", {"candidate_ids": [id1, _id2]}))["status"],
                    "ready",
                )
                p.sync_turn("Medal and espresso", "Which tournament: #1 or #2?", session_id="s-dup")
                self.assertEqual(len(captured_results), 1)
                self.assertEqual(captured_results[0]["results"][0]["status"], "rejected")
                self.assertEqual(captured_results[0]["results"][0]["reason"], "explicit_followup_already_handled")
                self.assertEqual(captured_results[0]["results"][1]["status"], "added")

                # Turn 2: live resolution committed -> background curator also cannot duplicate followup_v1.
                p.on_turn_start(2, "The first one", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                ok = json.loads(p.handle_tool_call("astakos_remember", self._complete_args(id1, 1, "ep_first", "Completed #1.")))
                self.assertEqual(ok["status"], "updated")
                p.sync_turn("The first one", "Marked #1 completed.", session_id="s-dup")
                self.assertEqual(captured_results[1]["results"][0]["reason"], "explicit_followup_already_handled")
            finally:
                p.shutdown()

    def test_live_tool_completion_preserves_validity_of_dated_repair(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            p = _make_provider(
                home, session_id="s-rep", platform="desktop", gsk=self.DESK_GSK, owner_links=self.LINKS,
            )
            try:
                p.on_turn_start(1, "Track repair", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                add_res = json.loads(p.handle_tool_call("astakos_remember", {
                    "content": "The equipment is offline since 2026-12-10",
                    "slot_key": "eq.repair",
                    "entity": "Equipment",
                    "memory_type": "fact",
                    "visibility": "user_private",
                    "structured_value": {"followup_v1": {"category": "repair", "status": "pending", "responsibility": "owner", "episode_key": "eq_repair"}},
                }))
                fid = add_res["id"]
                before = p._store._active_fact_by_id(fid, p._turn_ctx())
                self.assertIsNone(before["valid_until"])

                upd = json.loads(p.handle_tool_call(
                    "astakos_remember",
                    self._complete_args(
                        fid, add_res["revision"], "eq_repair",
                        "The equipment is offline since 2026-12-10 (repaired).", cat="repair",
                    ),
                ))
                self.assertEqual(upd["status"], "updated", upd)
                after = p._store._active_fact_by_id(upd["id"], p._turn_ctx())
                self.assertIsNone(after["valid_until"])
                self.assertEqual(after["structured_value"]["followup_v1"]["status"], "completed")
            finally:
                p.shutdown()

    def test_repeated_calls_to_clarify_do_not_bypass_or_accept_foreign_ids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            prof = canonical_profile_id(home)
            p = _make_provider(
                home, session_id="s-sec", platform="desktop", gsk=self.DESK_GSK, owner_links=self.LINKS,
            )
            try:
                id1, id2 = self._seed_pair(p._store, prof)
                c_for = AccessContext(
                    profile_id=prof, user_id="owner-2", session_id="s-for",
                    origin_channel="desktop", verified_channel="desktop",
                )
                r_for = p._store.add_fact(
                    content="Foreign pending", ctx=c_for, slot_key="f.1", entity="Alexandros",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "episode_key": "ep_f"}},
                )
                p.on_turn_start(1, "Medal", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                rej_for = json.loads(p.handle_tool_call("astakos_clarify_followup", {"candidate_ids": [id1, r_for["id"]]}))
                self.assertEqual(rej_for["status"], "rejected")
                self.assertEqual(rej_for["reason"], "candidate_unavailable_or_unauthorized")
                # Even without owner id, rejected.
                p.on_turn_start(2, "Medal", author_id="unknown", platform="desktop", caller_gsk="agent:main:desktop:dm:unknown")
                rej_unk = json.loads(p.handle_tool_call("astakos_clarify_followup", {"candidate_ids": [id1, id2]}))
                self.assertEqual(rej_unk["status"], "rejected")
            finally:
                p.shutdown()


if __name__ == "__main__":
    unittest.main()
