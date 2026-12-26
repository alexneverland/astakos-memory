"""Regression tests for minimal structural follow-up completion safeguards."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from typing import Any, Dict, Optional, Tuple
import unittest

import astakos_memory
from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext, canonical_profile_id
from astakos_memory.curator import AstakosCurator
from astakos_memory.embedder import HashEmbedder
from astakos_memory.followup import competing_pending_followups, format_clarification_alternatives
from astakos_memory.store import AstakosStore


def _make_provider(
    home: Path,
    *,
    session_id: str,
    platform: str,
    gsk: str,
    owner_links: Dict[str, Dict[str, str]],
    llm_fn: Any = None,
) -> AstakosMemoryProvider:
    mem_dir = home / "astakos_memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    (mem_dir / "owner-links.json").write_text(json.dumps(owner_links), encoding="utf-8")
    p = AstakosMemoryProvider()
    p.initialize(
        session_id=session_id,
        hermes_home=str(home),
        platform=platform,
        gateway_session_key=gsk,
        embedder=HashEmbedder(),
        llm_fn=llm_fn,
    )
    return p


class FollowupCompletionSafeguardsTests(unittest.TestCase):
    OWNER = "owner-1"
    TG_ACTOR = "777001"
    DESK_ACTOR = "local-owner"
    LINKS = {"desktop": {DESK_ACTOR: OWNER}, "local": {DESK_ACTOR: OWNER}, "telegram": {TG_ACTOR: OWNER}}
    DESK_GSK = f"agent:main:desktop:dm:{DESK_ACTOR}"
    TG_GSK = f"agent:main:telegram:dm:{TG_ACTOR}"

    def _seed_pair(self, store: AstakosStore, profile_id: str) -> Tuple[str, str]:
        ctx = AccessContext(
            profile_id=profile_id, user_id=self.OWNER, session_id="seed",
            origin_channel="telegram", verified_channel="telegram",
        )
        t0 = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
        r1 = store.add_fact(
            content="Tournament at Dinos Kouis on 2026-12-19 for Alexandros",
            ctx=ctx, slot_key="t.first", entity="Alexandros", attribute="tournament",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "appointment", "status": "scheduled", "responsibility": "owner",
                "episode_key": "ep_first", "start_at": "2026-12-19", "notification_title": "Dinos Kouis tournament",
            }},
            now=t0,
        )
        r2 = store.add_fact(
            content="Tournament organized by Agrotikos Asteras on 2026-12-21 for Alexandros",
            ctx=ctx, slot_key="t.second", entity="Alexandros", attribute="tournament",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {
                "category": "appointment", "status": "scheduled", "responsibility": "owner",
                "episode_key": "ep_second", "start_at": "2026-12-21", "notification_title": "Agrotikos Asteras tournament",
            }},
            now=t0 + timedelta(minutes=1),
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

    def test_no_custom_clarification_state_machine_or_extra_tool(self) -> None:
        self.assertFalse(hasattr(astakos_memory, "_ClarificationState"))
        self.assertFalse(hasattr(astakos_memory, "_CLARIFICATION_TTL_SECONDS"))
        p = AstakosMemoryProvider()
        self.assertFalse(hasattr(p, "_clarifications"))
        self.assertFalse(hasattr(p, "_clarify_followup_tool"))
        self.assertFalse(hasattr(p, "_clarification_prefetch_block"))
        names = [s["name"] for s in p.get_tool_schemas()]
        self.assertNotIn("astakos_clarify_followup", names)
        self.assertEqual(len(names), 12)
        self.assertNotIn("astakos_clarify_followup", p.system_prompt_block())

        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            prof = canonical_profile_id(home)
            st = AstakosStore(home / "m.db", HashEmbedder(), profile_id=prof)
            try:
                id1, _ = self._seed_pair(st, prof)
                ctx = AccessContext(profile_id=prof, user_id=self.OWNER, session_id="s1", origin_channel="desktop", verified_channel="desktop")
                f1 = st._active_fact_by_id(id1, ctx)
                alts = format_clarification_alternatives(competing_pending_followups(f1, st.list_active_pending_followups(ctx)))
                self.assertEqual(len(alts), 2)
                for item in alts:
                    self.assertNotIn("index", item)
            finally:
                st.close()

    def test_non_competing_completion_validity_preservation_and_dup_prevention(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            seen_results = []

            def eager_curator(_s: str, _u: str) -> str:
                return json.dumps({"ops": [
                    {
                        "action": "ADD", "memory_type": "fact", "verification_state": "user_confirmed",
                        "slot_key": "eq.dup", "entity": "Equipment", "content": "Duplicate repair follow-up",
                        "structured_value": {"followup_v1": {"category": "repair", "status": "completed", "episode_key": "eq_dup"}},
                    },
                    {
                        "action": "ADD", "memory_type": "preference", "verification_state": "user_confirmed",
                        "entity": "Owner", "attribute": "coffee", "content": "Prefers espresso in the morning",
                    },
                ]})

            p = _make_provider(home, session_id="s1", platform="desktop", gsk=self.DESK_GSK, owner_links=self.LINKS, llm_fn=eager_curator)
            try:
                orig = p._curator.curate_turn
                p._curator.curate_turn = lambda *a, **kw: (seen_results.append(r := orig(*a, **kw)) or r)  # type: ignore[method-assign]

                p.on_turn_start(1, "Track repair", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                added = json.loads(p.handle_tool_call("astakos_remember", {
                    "content": "The equipment is offline since 2026-12-10",
                    "slot_key": "eq.repair", "entity": "Equipment", "memory_type": "fact",
                    "visibility": "user_private",
                    "structured_value": {"followup_v1": {"category": "repair", "status": "pending", "responsibility": "owner", "episode_key": "eq_repair"}},
                }))
                # Unrelated tournament does NOT compete with repair.
                p.handle_tool_call("astakos_remember", {
                    "content": "Football tournament next week", "slot_key": "t.one", "entity": "Alexandros",
                    "memory_type": "fact", "visibility": "user_private",
                    "structured_value": {"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "t_one"}},
                })
                upd = json.loads(p.handle_tool_call(
                    "astakos_remember",
                    self._complete_args(added["id"], added["revision"], "eq_repair", "The equipment is offline since 2026-12-10 (fixed).", cat="repair"),
                ))
                self.assertEqual(upd["status"], "updated", upd)
                after = p._store._active_fact_by_id(upd["id"], p._turn_ctx())
                self.assertIsNone(after["valid_until"])
                self.assertEqual(after["structured_value"]["followup_v1"]["status"], "completed")

                # Duplicate background curator followup write is blocked; independent preference still commits.
                p.sync_turn("Fixed equipment, prefer espresso.", "Recorded.", session_id="s1")
                self.assertEqual(len(seen_results), 1)
                self.assertEqual(seen_results[0]["results"][0]["reason"], "explicit_followup_already_handled")
                self.assertEqual(seen_results[0]["results"][1]["status"], "added")
            finally:
                p.shutdown()

    def test_competing_episodes_remain_pending_across_channels_and_model_ids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            prof = canonical_profile_id(home)
            p = _make_provider(
                home, session_id="s-desk", platform="desktop", gsk=self.DESK_GSK,
                owner_links=self.LINKS, llm_fn=lambda _s, _u: json.dumps({"ops": []}),
            )
            try:
                id1, id2 = self._seed_pair(p._store, prof)

                # Even across multiple turns with prior assistant text naming #2, a model-selected ID alone cannot close it.
                for turn, plat, actor, gsk in (
                    (1, "desktop", self.DESK_ACTOR, self.DESK_GSK),
                    (2, "desktop", self.DESK_ACTOR, self.DESK_GSK),
                    (3, "telegram", self.TG_ACTOR, self.TG_GSK),
                ):
                    p.on_turn_start(turn, "The second one", author_id=actor, platform=plat, caller_gsk=gsk)
                    rej = json.loads(p.handle_tool_call("astakos_remember", self._complete_args(id2, 1, "ep_second", "Medal.")))
                    self.assertEqual(rej["status"], "rejected", rej)
                    self.assertEqual(rej["reason"], "clarification_required", rej)
                    self.assertEqual({a["id"] for a in rej["alternatives"]}, {id1, id2})
                    self.assertNotIn("index", rej["alternatives"][0])
                    p.sync_turn("The second one", "Do you mean Dinos Kouis or Agrotikos Asteras?", session_id="s-desk")

                # Both remain active and scheduled.
                self.assertEqual(len(p._store.list_active_pending_followups(p._turn_ctx())), 2)
            finally:
                p.shutdown()

    def test_authorization_revision_and_envelope_fencing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            prof = canonical_profile_id(home)
            links = {**self.LINKS, "desktop": {self.DESK_ACTOR: self.OWNER, "other": "owner-2"}}
            p = _make_provider(home, session_id="s1", platform="desktop", gsk=self.DESK_GSK, owner_links=links)
            try:
                c_owner = AccessContext(profile_id=prof, user_id=self.OWNER, session_id="seed", origin_channel="desktop", verified_channel="desktop")
                r = p._store.add_fact(
                    content="Submit tax return", ctx=c_owner, slot_key="tax.2026", entity="Tax",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "deadline", "status": "pending", "responsibility": "owner", "episode_key": "tax_2026"}},
                )
                fid = r["id"]
                # Foreign owner denied.
                p.on_turn_start(1, "Done", author_id="other", platform="desktop", caller_gsk="agent:main:desktop:dm:other")
                rej_foreign = json.loads(p.handle_tool_call("astakos_remember", self._complete_args(fid, 1, "tax_2026", "Done", cat="deadline")))
                self.assertEqual(rej_foreign["status"], "rejected")
                # Bot turn denied.
                p.on_turn_start(2, "Done", author_id=self.DESK_ACTOR, author_is_bot=True, platform="desktop", caller_gsk=self.DESK_GSK)
                rej_bot = json.loads(p.handle_tool_call("astakos_remember", self._complete_args(fid, 1, "tax_2026", "Done", cat="deadline")))
                self.assertEqual(rej_bot["status"], "rejected")
                # Stale revision & mismatched episode_key denied.
                p.on_turn_start(3, "Done", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                rej_rev = json.loads(p.handle_tool_call("astakos_remember", self._complete_args(fid, 99, "tax_2026", "Done", cat="deadline")))
                self.assertEqual(rej_rev["reason"], "stale_revision")
                rej_ep = json.loads(p.handle_tool_call("astakos_remember", self._complete_args(fid, 1, "wrong_ep", "Done", cat="deadline")))
                self.assertEqual(rej_ep["reason"], "tracked_followup_requires_revision_and_envelope")
            finally:
                p.shutdown()

    def test_live_remember_catches_concurrent_competitor_transactionally(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            prof = canonical_profile_id(home)
            db_path = home / "astakos_memory" / "astakos_memory.db"
            p = _make_provider(home, session_id="s1", platform="desktop", gsk=self.DESK_GSK, owner_links=self.LINKS)
            try:
                c_owner = AccessContext(profile_id=prof, user_id=self.OWNER, session_id="seed", origin_channel="desktop", verified_channel="desktop")
                r1 = p._store.add_fact(
                    content="Tournament at East Hall", ctx=c_owner, slot_key="t.e", entity="Alexandros",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_e"}},
                )
                lock_held = threading.Event()
                holder_err = []

                def _insert_competitor() -> None:
                    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
                    try:
                        conn.execute("BEGIN IMMEDIATE")
                        lock_held.set()
                        time.sleep(0.08)
                        now_iso = datetime.now(timezone.utc).isoformat()
                        conn.execute(
                            """INSERT INTO facts (
                                   id, profile_id, owner_user_id, visibility, scope, session_id,
                                   applicable_channel, origin_channel, memory_type, slot_key,
                                   entity, attribute, structured_value_json, content, content_folded,
                                   status, revision, verification_state, valid_from, valid_until,
                                   observed_at, created_at, updated_at
                               ) VALUES (?, ?, ?, 'user_private', 'global', 's-other', NULL, 'desktop', 'fact', 't.w',
                                         'Alexandros', 'tournament', ?, 'Tournament at West Hall',
                                         'tournament at west hall', 'active', 1, 'user_confirmed',
                                         ?, NULL, ?, ?, ?)""",
                            (
                                "f_comp_race", prof, self.OWNER,
                                json.dumps({"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_w"}}),
                                now_iso, now_iso, now_iso, now_iso,
                            ),
                        )
                        conn.execute("COMMIT")
                    except BaseException as exc:
                        holder_err.append(exc)
                        if conn.in_transaction:
                            conn.execute("ROLLBACK")
                    finally:
                        conn.close()

                p.on_turn_start(1, "Medal", author_id=self.DESK_ACTOR, platform="desktop", caller_gsk=self.DESK_GSK)
                th = threading.Thread(target=_insert_competitor, daemon=True)
                th.start()
                self.assertTrue(lock_held.wait(timeout=2.0))
                res = json.loads(p.handle_tool_call("astakos_remember", self._complete_args(r1["id"], 1, "ep_e", "Medal.")))
                th.join(timeout=5.0)
                self.assertEqual(holder_err, [])
                self.assertEqual(res["status"], "rejected", res)
                self.assertEqual(res["reason"], "clarification_required", res)
            finally:
                p.shutdown()


if __name__ == "__main__":
    unittest.main()
