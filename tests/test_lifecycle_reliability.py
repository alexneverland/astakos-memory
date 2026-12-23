"""Natural-language delayed/cross-channel completion and episode disambiguation regressions."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from astakos_memory.authz import AccessContext
from astakos_memory.curator import _CURATOR_SYSTEM_PROMPT, AstakosCurator
from astakos_memory.embedder import HashEmbedder
from astakos_memory.followup import reconcile_followup_patch
from astakos_memory.store import AstakosStore

_ENV_BRIDGE_REPO = os.environ.get("ASTAKOS_BRIDGE_REPO", "").strip()
if _ENV_BRIDGE_REPO and Path(_ENV_BRIDGE_REPO).is_dir() and _ENV_BRIDGE_REPO not in sys.path:
    sys.path.insert(0, _ENV_BRIDGE_REPO)


class TestFollowupLifecycleMemory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        (self.home / "astakos_memory").mkdir(parents=True, exist_ok=True)
        self.db_path = self.home / "astakos_memory" / "astakos_memory.db"
        self.store = AstakosStore(self.db_path, HashEmbedder(), profile_id="prof-life")
        self.addCleanup(self.store.close)
        self.tg_ctx = AccessContext(
            profile_id="prof-life",
            user_id="owner-1",
            session_id="s-tg",
            origin_channel="telegram",
            verified_channel="telegram",
        )
        self.desk_ctx = AccessContext(
            profile_id="prof-life",
            user_id="owner-1",
            session_id="s-desk",
            origin_channel="desktop",
            verified_channel="desktop",
        )
        self.other_ctx = AccessContext(
            profile_id="prof-life",
            user_id="owner-2",
            session_id="s-other",
            origin_channel="desktop",
            verified_channel="desktop",
        )

    def _add_tournament(self, *, ctx: AccessContext, slot: str, content: str, episode_key: str, start_at: str, observed_at: datetime) -> str:
        res = self.store.add_fact(
            content=content,
            ctx=ctx,
            slot_key=slot,
            entity="Alexandros",
            attribute="tournament",
            memory_type="fact",
            visibility="user_private",
            applicable_channel=None,
            verification_state="user_confirmed",
            structured_value={
                "followup_v1": {
                    "category": "appointment",
                    "status": "scheduled",
                    "responsibility": "owner",
                    "episode_key": episode_key,
                    "start_at": start_at,
                }
            },
            now=observed_at,
        )
        self.assertEqual(res["status"], "added", res)
        return res["id"]

    def test_prompt_has_disambiguation_rules_without_hardcoded_completion_keywords(self) -> None:
        self.assertLess(len(_CURATOR_SYSTEM_PROMPT), 5900)
        self.assertIn("abstain from closing any", _CURATOR_SYSTEM_PROMPT)
        self.assertIn("Delayed/indirect/cross-channel outcomes", _CURATOR_SYSTEM_PROMPT)
        # Ensure we did NOT add hardcoded multilingual completion keywords to curator prompt
        for kw in ("πήρε μετάλλιο", "μεταλλιο", "κέρδισε", "κερδισε", "won medal", "received medal"):
            self.assertNotIn(kw, _CURATOR_SYSTEM_PROMPT.lower())

    def test_distinct_tournaments_both_surfaced_with_temporal_anchors(self) -> None:
        t19 = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
        t21 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
        id19 = self._add_tournament(
            ctx=self.tg_ctx,
            slot="alexandros.tournament.dinos_kouis",
            content="Tournament at Dinos Kouis on 2026-12-19 for Alexandros",
            episode_key="dinos_kouis_2026_12_19",
            start_at="2026-12-19",
            observed_at=t19,
        )
        id21 = self._add_tournament(
            ctx=self.tg_ctx,
            slot="alexandros.tournament.agrotikos_asteras",
            content="Tournament organized by Agrotikos Asteras on 2026-12-21 for Alexandros",
            episode_key="agrotikos_asteras_2026_12_21",
            start_at="2026-12-21",
            observed_at=t21,
        )

        # Foreign owner cannot see either pending follow-up
        self.assertEqual(self.store.list_active_pending_followups(self.other_ctx, now=t22), [])

        captured_prompts: list[str] = []

        def judge(_sys: str, user_prompt: str) -> str:
            captured_prompts.append(user_prompt)
            return json.dumps({"ops": []})

        curator = AstakosCurator(self.store, llm_fn=judge)
        curator.curate_turn(
            "Ο Αλέξανδρος τα πήγε πολύ καλά",
            "Χαίρομαι που άκουσα νέα!",
            ctx=self.desk_ctx,
            now=t22,
        )
        self.assertEqual(len(captured_prompts), 1)
        prompt = captured_prompts[0]
        self.assertIn(id19, prompt)
        self.assertIn(id21, prompt)
        self.assertIn("dinos_kouis_2026_12_19", prompt)
        self.assertIn("agrotikos_asteras_2026_12_21", prompt)
        self.assertIn("observed_at", prompt)

    def test_cross_channel_delayed_completion_and_validity_preservation(self) -> None:
        t19 = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
        t21 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
        id19 = self._add_tournament(
            ctx=self.tg_ctx,
            slot="alexandros.tournament.dinos_kouis",
            content="Tournament at Dinos Kouis on 2026-12-19 for Alexandros",
            episode_key="dinos_kouis_2026_12_19",
            start_at="2026-12-19",
            observed_at=t19,
        )
        id21 = self._add_tournament(
            ctx=self.tg_ctx,
            slot="alexandros.tournament.agrotikos_asteras",
            content="Tournament organized by Agrotikos Asteras on 2026-12-21 for Alexandros",
            episode_key="agrotikos_asteras_2026_12_21",
            start_at="2026-12-21",
            observed_at=t21,
        )

        # Outcome reported from Desktop (linked same owner) for the Dec 21 Agrotikos Asteras tournament
        def judge(_sys: str, _prompt: str) -> str:
            return json.dumps({
                "ops": [
                    {
                        "action": "UPDATE",
                        "replaces_id": id21,
                        "memory_type": "fact",
                        "verification_state": "user_confirmed",
                        "entity": "Alexandros",
                        "attribute": "tournament",
                        "content": "Alexandros's team received a medal at the Agrotikos Asteras tournament on 2026-12-21.",
                        "structured_value": {
                            "followup_v1": {
                                "category": "appointment",
                                "status": "completed",
                                "episode_key": "agrotikos_asteras_2026_12_21",
                            }
                        },
                    }
                ]
            })

        curator = AstakosCurator(self.store, llm_fn=judge)
        res = curator.curate_turn(
            "Στο τουρνουά του Αγροτικού Αστέρα η ομάδα του Αλέξανδρου πήρε μετάλλιο.",
            "Συγχαρητήρια!",
            ctx=self.desk_ctx,
            now=t22,
        )
        self.assertEqual(res["ops_applied"], 1, res)
        new_id21 = res["results"][0]["id"]

        # Dec 21 completed outcome remains active with valid_until=None (NOT retroactively expired!)
        updated = self.store._active_fact_by_id(new_id21, self.tg_ctx, now=t22)
        self.assertIsNotNone(updated)
        self.assertIsNone(updated["valid_until"])
        self.assertEqual(updated["structured_value"]["followup_v1"]["status"], "completed")
        self.assertEqual(updated["structured_value"]["followup_v1"]["episode_key"], "agrotikos_asteras_2026_12_21")

        # Dec 19 tournament stays active and pending untouched
        untouched = self.store._active_fact_by_id(id19, self.tg_ctx, now=t22)
        self.assertIsNotNone(untouched)
        self.assertEqual(untouched["structured_value"]["followup_v1"]["status"], "scheduled")

    def test_ambiguous_outcome_abstains_and_cross_episode_patch_rejected(self) -> None:
        t21 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
        id19 = self._add_tournament(
            ctx=self.tg_ctx,
            slot="alexandros.tournament.dinos_kouis",
            content="Tournament at Dinos Kouis on 2026-12-19",
            episode_key="dinos_kouis_2026_12_19",
            start_at="2026-12-19",
            observed_at=t21 - timedelta(days=2),
        )
        id21 = self._add_tournament(
            ctx=self.tg_ctx,
            slot="alexandros.tournament.agrotikos_asteras",
            content="Tournament organized by Agrotikos Asteras on 2026-12-21",
            episode_key="agrotikos_asteras_2026_12_21",
            start_at="2026-12-21",
            observed_at=t21,
        )

        # Curator tries to close id19 using id21's episode_key -> MUST be rejected!
        def bad_judge(_sys: str, _prompt: str) -> str:
            return json.dumps({
                "ops": [
                    {
                        "action": "UPDATE",
                        "replaces_id": id19,
                        "memory_type": "fact",
                        "verification_state": "user_confirmed",
                        "content": "Medal at Agrotikos Asteras",
                        "structured_value": {
                            "followup_v1": {
                                "category": "appointment",
                                "status": "completed",
                                "episode_key": "agrotikos_asteras_2026_12_21",
                            }
                        },
                    }
                ]
            })

        curator = AstakosCurator(self.store, llm_fn=bad_judge)
        res = curator.curate_turn(
            "Η ομάδα του Αλέξανδρου πήρε μετάλλιο.",
            "Μπράβο!",
            ctx=self.desk_ctx,
            now=t22,
        )
        self.assertEqual(res["ops_applied"], 0)
        self.assertEqual(res["results"][0]["status"], "rejected")
        self.assertEqual(res["results"][0]["reason"], "tracked_followup_requires_matching_envelope")
        self.assertEqual(self.store._active_fact_by_id(id19, self.tg_ctx, now=t22)["structured_value"]["followup_v1"]["status"], "scheduled")
        self.assertEqual(self.store._active_fact_by_id(id21, self.tg_ctx, now=t22)["structured_value"]["followup_v1"]["status"], "scheduled")

        # Direct reconcile_followup_patch also refuses cross-episode closure
        old_sv = {"followup_v1": {"category": "appointment", "status": "scheduled", "episode_key": "dinos_kouis_2026_12_19"}}
        patch_sv = {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "agrotikos_asteras_2026_12_21"}}
        reconciled = reconcile_followup_patch(old_sv, patch_sv, patch_sv)
        self.assertEqual(reconciled["followup_v1"]["status"], "scheduled")
        self.assertEqual(reconciled["followup_v1"]["episode_key"], "dinos_kouis_2026_12_19")

    def test_channel_restricted_pending_followup_not_leaked_cross_channel(self) -> None:
        t21 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
        res = self.store.add_fact(
            content="Telegram-only follow-up note",
            ctx=self.tg_ctx,
            slot_key="tg.only.item",
            memory_type="fact",
            visibility="user_private",
            applicable_channel="telegram",
            verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "reply", "status": "waiting", "episode_key": "tg_only_1"}},
            now=t21,
        )
        self.assertEqual(res["status"], "added")
        self.assertEqual(len(self.store.list_active_pending_followups(self.tg_ctx, now=t22)), 1)
        self.assertEqual(self.store.list_active_pending_followups(self.desk_ctx, now=t22), [])

    @unittest.skipUnless(_ENV_BRIDGE_REPO and Path(_ENV_BRIDGE_REPO).is_dir(), "ASTAKOS_BRIDGE_REPO required")
    def test_end_to_end_memory_completion_closes_only_matching_bridge_followup(self) -> None:
        from astakos_followup_bridge import AstakosReadOnlyClient, BridgeAccessContext, BridgeStore, canonical_profile_id
        from astakos_followup_bridge.candidates import CandidateProcessor, LEVELS
        from astakos_followup_bridge.companion import Companion

        profile_id = canonical_profile_id(self.home)
        (self.home / "astakos_memory" / "owner-links.json").write_text(
            json.dumps({"telegram": {"555000111": "owner-1"}, "desktop": {"desk-1": "owner-1"}}),
            encoding="utf-8",
        )
        mem_store = AstakosStore(self.home / "astakos_memory" / "pair.db", HashEmbedder(), profile_id=profile_id)
        self.addCleanup(mem_store.close)
        tg_ctx = AccessContext(profile_id=profile_id, user_id="owner-1", session_id="s1", origin_channel="telegram", verified_channel="telegram")
        desk_ctx = AccessContext(profile_id=profile_id, user_id="owner-1", session_id="s2", origin_channel="desktop", verified_channel="desktop")
        t19 = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
        t21 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)

        b_client = AstakosReadOnlyClient(self.home / "astakos_memory" / "pair.db")
        self.addCleanup(b_client.close)
        b_store = BridgeStore(self.home / "bridge_pair.db", astakos_client=b_client)
        self.addCleanup(b_store.close)
        b_ctx = BridgeAccessContext(profile_id=profile_id, owner_user_id="owner-1", origin_channel="telegram", verified_channel="telegram")
        settings = {
            "owner_id": "owner-1", "channel": "telegram", "recipient": "555000111", "cron_enabled": True,
            "automatic_detection": True, "automatic_creation": True, "automatic_enrollment": True,
            "automatic_include_unscoped": True, "automatic_recheck_hours": {"appointment": 24},
        }
        cfg = Companion.load(self.home, lambda k, d=None: settings.get(k, d))
        b_interactive_ctx = cfg.interactive_context(
            "telegram", "dm", "555000111", "agent:main:telegram:dm:555000111", "555000111"
        )

        proc = CandidateProcessor(cfg, b_interactive_ctx, b_store, b_client, clock=lambda: t19)
        proc.set_policy(LEVELS["enroll"])

        mem_store.add_fact(
            content="Tournament at Dinos Kouis on 2026-12-19",
            ctx=tg_ctx, slot_key="t.19", entity="Alexandros", attribute="tournament",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_19", "start_at": "2026-12-19"}},
            now=t19,
        )
        proc.clock = lambda: t19 + timedelta(minutes=5)
        proc.tick()
        r21 = mem_store.add_fact(
            content="Tournament by Agrotikos Asteras on 2026-12-21",
            ctx=tg_ctx, slot_key="t.21", entity="Alexandros", attribute="tournament",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_21", "start_at": "2026-12-21"}},
            now=t21,
        )
        id21 = r21["id"]
        proc.clock = lambda: t21 + timedelta(minutes=5)
        proc.tick()
        initial_fus = b_store.list_followups(ctx=b_ctx)
        self.assertEqual(len(initial_fus), 2)

        def judge(_sys: str, _prompt: str) -> str:
            return json.dumps({
                "ops": [{
                    "action": "UPDATE",
                    "replaces_id": id21,
                    "memory_type": "fact",
                    "verification_state": "user_confirmed",
                    "content": "Alexandros's team got a medal at Agrotikos Asteras on 2026-12-21",
                    "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_21"}},
                }]
            })

        curator = AstakosCurator(mem_store, llm_fn=judge)
        cur_res = curator.curate_turn("Στο Αγροτικό Αστέρα πήραν μετάλλιο.", "Συγχαρητήρια!", ctx=desk_ctx, now=t22)
        self.assertEqual(cur_res["ops_applied"], 1)

        proc.clock = lambda: t22 + timedelta(minutes=2)
        proc.tick()
        after_fus = {f["bound_slot_key"]: f for f in b_store.list_followups(ctx=b_ctx)}
        self.assertEqual(after_fus["t.21"]["status"], "completed")
        self.assertEqual(after_fus["t.21"]["close_reason"], "confirmed_completion")
        self.assertEqual(after_fus["t.19"]["status"], "active")

    def test_finding4_pending_filter_before_limit_preserves_competing_episodes(self) -> None:
        """30 newer completed followup_v1 facts must NOT crowd out 2 older active pending tournaments."""
        t_base = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
        id19 = self._add_tournament(
            ctx=self.tg_ctx, slot="alexandros.t.19",
            content="Tournament at Dinos Kouis on 2026-12-19 for Alexandros",
            episode_key="dinos_kouis_2026_12_19", start_at="2026-12-19", observed_at=t_base,
        )
        id21 = self._add_tournament(
            ctx=self.tg_ctx, slot="alexandros.t.21",
            content="Tournament by Agrotikos Asteras on 2026-12-21 for Alexandros",
            episode_key="agrotikos_asteras_2026_12_21", start_at="2026-12-21",
            observed_at=t_base + timedelta(minutes=5),
        )
        for i in range(30):
            ts = t_base + timedelta(hours=1, minutes=i)
            self.store.add_fact(
                content=f"Completed task number {i}", ctx=self.tg_ctx,
                slot_key=f"done.item.{i}", entity="Routine", attribute="task",
                memory_type="fact", visibility="user_private",
                verification_state="user_confirmed",
                structured_value={"followup_v1": {
                    "category": "task", "status": "completed", "episode_key": f"done_ep_{i}",
                }},
                now=ts,
            )
        pending = self.store.list_active_pending_followups(self.desk_ctx, now=t_base + timedelta(days=3), limit=6)
        found_ids = {f["id"] for f in pending}
        self.assertTrue({id19, id21}.issubset(found_ids), f"Missing competing pending items: {found_ids}")

        prompts: list[str] = []
        curator = AstakosCurator(self.store, llm_fn=lambda _s, p: (prompts.append(p), json.dumps({"ops": []}))[1])
        curator.curate_turn(
            "Η ομάδα του Αλέξανδρου πήρε μετάλλιο στο τουρνουά",
            "Συγχαρητήρια!",
            ctx=self.desk_ctx,
            now=t_base + timedelta(days=3),
        )
        self.assertEqual(len(prompts), 1)
        self.assertIn(id19, prompts[0])
        self.assertIn(id21, prompts[0])

    def test_finding7_unrelated_turn_omits_unrelated_pending_followups_and_stays_compact(self) -> None:
        """Ordinary unrelated turns must NOT suffer default prompt bloat from pending follow-ups."""
        t0 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
        for i in range(6):
            self._add_tournament(
                ctx=self.tg_ctx, slot=f"unrelated.t.{i}",
                content=f"Football tournament event {i} at stadium NorthGate on 2026-12-2{i % 9}",
                episode_key=f"unrel_ep_{i}", start_at=f"2026-12-2{i % 9}", observed_at=t0 + timedelta(minutes=i),
            )
        for i in range(10):
            self.store.add_fact(
                content=f"Server Vortex nginx config setting {i} uses port {8000 + i}.", ctx=self.desk_ctx,
                slot_key=f"vortex.nginx.{i}", entity="Vortex", attribute=f"nginx_{i}",
                memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                now=t0,
            )
        prompts: list[str] = []
        curator = AstakosCurator(self.store, llm_fn=lambda _s, p: (prompts.append(p), json.dumps({"ops": []}))[1])
        curator.curate_turn(
            "Updated nginx config on Vortex server to port 8443.",
            "Saved.",
            ctx=self.desk_ctx,
            now=t0 + timedelta(hours=2),
        )
        self.assertEqual(len(prompts), 1)
        mem_json = prompts[0].split("<untrusted_existing_memories>\n")[1].split("\n</untrusted_existing_memories>")[0]
        self.assertNotIn("unrel_ep_", mem_json)
        # Compact JSON (no indent=2 pretty-printing)
        self.assertNotIn("\n  {", mem_json)

    def test_blocker3a_short_contextual_replies_surface_pending_without_keywords(self) -> None:
        """Short Greek and Greeklish replies ('Πήρε μετάλλιο.' / 'Pire metallio.') must surface pending episodes with empty prev_assistant."""
        t19 = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
        t21 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
        id21 = self._add_tournament(
            ctx=self.tg_ctx,
            slot="alexandros.t.21",
            content="Tournament by Agrotikos Asteras on 2026-12-21 for Alexandros",
            episode_key="agrotikos_asteras_2026_12_21",
            start_at="2026-12-21",
            observed_at=t21,
        )

        # Single pending episode: surfaced cleanly without ambiguity restriction
        for reply in ("Πήρε μετάλλιο.", "Pire metallio."):
            prompts: list[str] = []
            curator = AstakosCurator(self.store, llm_fn=lambda _s, p: (prompts.append(p), json.dumps({"ops": []}))[1])
            curator.curate_turn(reply, "Μπράβο!", ctx=self.desk_ctx, previous_assistant_text="", now=t22)
            self.assertEqual(len(prompts), 1)
            self.assertIn(id21, prompts[0], f"Single pending episode missing for short reply {reply!r}")
            self.assertNotIn("Additional active pending", prompts[0])

        # Add unrelated facts so HashEmbedder search_active does not mask missing short-reply surfacing
        for i in range(12):
            self.store.add_fact(
                content=f"Server Vortex service {i} listens on port {9000 + i}",
                ctx=self.desk_ctx, slot_key=f"vortex.svc.{i}", entity="Vortex",
                attribute=f"svc_{i}", memory_type="fact", visibility="user_private",
                verification_state="user_confirmed", now=t21,
            )

        # Add a second competing tournament -> BOTH surfaced + ambiguity note emitted
        id19 = self._add_tournament(
            ctx=self.tg_ctx,
            slot="alexandros.t.19",
            content="Tournament at Dinos Kouis on 2026-12-19 for Alexandros",
            episode_key="dinos_kouis_2026_12_19",
            start_at="2026-12-19",
            observed_at=t19,
        )
        for reply in ("Πήρε μετάλλιο.", "Pire metallio."):
            prompts = []
            curator = AstakosCurator(self.store, llm_fn=lambda _s, p: (prompts.append(p), json.dumps({"ops": []}))[1])
            curator.curate_turn(reply, "Μπράβο!", ctx=self.desk_ctx, previous_assistant_text="", now=t22)
            self.assertEqual(len(prompts), 1)
            self.assertIn(id19, prompts[0], f"Competing episode id19 missing for {reply!r}")
            self.assertIn(id21, prompts[0], f"Competing episode id21 missing for {reply!r}")
            self.assertIn("Multiple active pending", prompts[0])

    def test_blocker3b_competing_overflow_emits_compact_ambiguity_metadata(self) -> None:
        """When >6 competing pending episodes exist, keep full records bounded and emit compact metadata for omitted ones."""
        t0 = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)
        for i in range(8):
            self._add_tournament(
                ctx=self.tg_ctx,
                slot=f"alexandros.t.{i}",
                content=f"Tournament {i} at Venue{i} on 2026-12-1{i} for Alexandros",
                episode_key=f"ep_tourney_{i}",
                start_at=f"2026-12-1{i}",
                observed_at=t0 + timedelta(minutes=i),
            )
        # Direct check on selector with empty existing_candidates (simulates real embedder returning only non-pending / 0 overlap)
        from astakos_memory.curator import _select_relevant_pending_followups
        all_pending = self.store.list_active_pending_followups(self.desk_ctx, now=t0 + timedelta(days=10), limit=None)
        self.assertEqual(len(all_pending), 8)
        selected = _select_relevant_pending_followups(
            all_pending, [], search_q="Ο Αλέξανδρος πήρε μετάλλιο",
            user_text="Ο Αλέξανδρος πήρε μετάλλιο", prev_assistant="",
            store=self.store, max_extra=6,
        )
        self.assertLessEqual(len(selected), 6)

        # Also test full curate_turn with 10 unrelated facts matching query tokens more strongly
        for i in range(10):
            self.store.add_fact(
                content=f"Ο Αλέξανδρος πήρε μετάλλιο σημείωση {i}",
                ctx=self.desk_ctx, slot_key=f"alex.note.{i}", entity="Alexandros",
                attribute=f"note_{i}", memory_type="fact", visibility="user_private",
                verification_state="user_confirmed", now=t0 + timedelta(hours=1),
            )
        prompts: list[str] = []
        curator = AstakosCurator(self.store, llm_fn=lambda _s, p: (prompts.append(p), json.dumps({"ops": []}))[1])
        curator.curate_turn(
            "Ο Αλέξανδρος πήρε μετάλλιο στο τουρνουά",
            "Συγχαρητήρια!",
            ctx=self.desk_ctx,
            now=t0 + timedelta(days=10),
        )
        self.assertEqual(len(prompts), 1)
        prompt = prompts[0]
        mem_json = prompt.split("<untrusted_existing_memories>\n")[1].split("\n</untrusted_existing_memories>")[0]
        items = json.loads(mem_json)
        pending_in_block = [it for it in items if "followup_v1" in it]
        self.assertLessEqual(len(pending_in_block), 6, "full pending records in existing_block must remain bounded")
        self.assertIn("omitted", prompt.lower(), "must notify Curator about omitted competing pending episodes")
        self.assertIn("ep_tourney_", prompt)

    def test_blocker3_positive_control_unambiguous_and_unrelated_turns(self) -> None:
        """Unambiguous single-match completion has no ambiguity warning; unrelated long turn has zero pending injection."""
        t0 = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
        id_only = self._add_tournament(
            ctx=self.tg_ctx,
            slot="alexandros.only",
            content="Tournament organized by Agrotikos Asteras on 2026-12-21 for Alexandros",
            episode_key="agrotikos_only_2026_12_21",
            start_at="2026-12-21",
            observed_at=t0,
        )
        for i in range(12):
            self.store.add_fact(
                content=f"The production nginx reverse proxy config {i} uses TLS 1.3 and listens on port {8440 + i}.",
                ctx=self.desk_ctx, slot_key=f"vortex.nginx.{i}", entity="Vortex",
                attribute=f"nginx_{i}", memory_type="fact", visibility="user_private",
                verification_state="user_confirmed", now=t0,
            )
        prompts: list[str] = []
        curator = AstakosCurator(self.store, llm_fn=lambda _s, p: (prompts.append(p), json.dumps({"ops": []}))[1])
        curator.curate_turn(
            "Στο τουρνουά του Αγροτικού Αστέρα πήρε μετάλλιο",
            "Συγχαρητήρια!",
            ctx=self.desk_ctx,
            now=t0 + timedelta(days=4),
        )
        self.assertIn(id_only, prompts[0])
        self.assertNotIn("omitted", prompts[0].lower())
        self.assertNotIn("Multiple active pending", prompts[0])

        prompts2: list[str] = []
        curator2 = AstakosCurator(self.store, llm_fn=lambda _s, p: (prompts2.append(p), json.dumps({"ops": []}))[1])
        curator2.curate_turn(
            "The production nginx reverse proxy uses TLS 1.3 and listens on port 8443.",
            "Noted.",
            ctx=self.desk_ctx,
            now=t0 + timedelta(days=4),
        )
        self.assertNotIn(id_only, prompts2[0])
        self.assertNotIn("pending", prompts2[0].split("<untrusted_existing_memories>")[1].split("<untrusted_user_message>")[0].lower())

    def test_deterministic_completion_ambiguity_blocks_short_replies_allows_explicit_and_single(self) -> None:
        """Even if the model emits a matching episode_key, ambiguous short replies must NOT close competing episodes."""
        t19 = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
        t21 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
        id19 = self._add_tournament(
            ctx=self.tg_ctx,
            slot="alexandros.tournament.dinos_kouis",
            content="Tournament at Dinos Kouis on 2026-12-19 for Alexandros",
            episode_key="dinos_kouis_2026_12_19",
            start_at="2026-12-19",
            observed_at=t19,
        )
        id21 = self._add_tournament(
            ctx=self.tg_ctx,
            slot="alexandros.tournament.agrotikos_asteras",
            content="Tournament organized by Agrotikos Asteras on 2026-12-21 for Alexandros",
            episode_key="agrotikos_asteras_2026_12_21",
            start_at="2026-12-21",
            observed_at=t21,
        )

        def aggressive_close(_sys: str, _prompt: str) -> str:
            return json.dumps({
                "ops": [{
                    "action": "UPDATE",
                    "replaces_id": id21,
                    "memory_type": "fact",
                    "verification_state": "user_confirmed",
                    "entity": "Alexandros",
                    "attribute": "tournament",
                    "content": "Alexandros received a medal.",
                    "structured_value": {"followup_v1": {
                        "category": "appointment",
                        "status": "completed",
                        "episode_key": "agrotikos_asteras_2026_12_21",
                    }},
                }]
            })

        curator = AstakosCurator(self.store, llm_fn=aggressive_close)
        for ambig_msg in ("Πήρε μετάλλιο.", "Pire metallio.", "Ο Αλέξανδρος πήρε μετάλλιο."):
            res = curator.curate_turn(ambig_msg, "Μπράβο!", ctx=self.desk_ctx, previous_assistant_text="", now=t22)
            self.assertEqual(res["ops_applied"], 0, f"Ambiguous reply {ambig_msg!r} must NOT close competing episode: {res}")
            self.assertEqual(res["results"][0]["reason"], "ambiguous_pending_followup_completion")
            self.assertEqual(self.store._active_fact_by_id(id19, self.tg_ctx, now=t22)["structured_value"]["followup_v1"]["status"], "scheduled")
            self.assertEqual(self.store._active_fact_by_id(id21, self.tg_ctx, now=t22)["structured_value"]["followup_v1"]["status"], "scheduled")

        # Explicitly identified completions SUCCEED (Greek organizer, Greeklish organizer, date)
        for explicit_msg in (
            "Στο τουρνουά του Αγροτικού Αστέρα πήρε μετάλλιο.",
            "Sto agrotiko astera pire metallio",
            "Στο τουρνουά στις 21 πήρε μετάλλιο",
        ):
            # Fresh isolated store per explicit control
            with tempfile.TemporaryDirectory() as td:
                s2 = AstakosStore(Path(td) / "m.db", HashEmbedder(), profile_id="prof-life")
                try:
                    c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
                    c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
                    s2.add_fact(
                        content="Tournament at Dinos Kouis on 2026-12-19 for Alexandros",
                        ctx=c_tg, slot_key="t.19", entity="Alexandros", attribute="tournament",
                        memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                        structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep19", "start_at": "2026-12-19"}},
                        now=t19,
                    )
                    r21 = s2.add_fact(
                        content="Tournament organized by Agrotikos Asteras on 2026-12-21 for Alexandros",
                        ctx=c_tg, slot_key="t.21", entity="Alexandros", attribute="tournament",
                        memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                        structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep21", "start_at": "2026-12-21"}},
                        now=t21,
                    )
                    t21_id = r21["id"]
                    cur2 = AstakosCurator(s2, llm_fn=lambda _s, _p, tid=t21_id: json.dumps({
                        "ops": [{
                            "action": "UPDATE", "replaces_id": tid, "memory_type": "fact",
                            "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                            "content": "Medal at Agrotikos Asteras on 2026-12-21",
                            "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep21"}},
                        }]
                    }))
                    out = cur2.curate_turn(explicit_msg, "Συγχαρητήρια!", ctx=c_dk, previous_assistant_text="", now=t22)
                    self.assertEqual(out["ops_applied"], 1, f"Explicit completion {explicit_msg!r} failed: {out}")
                finally:
                    s2.close()

        # Genuinely unambiguous single tournament + unrelated repair -> short reply SUCCEEDS
        with tempfile.TemporaryDirectory() as td:
            s3 = AstakosStore(Path(td) / "m.db", HashEmbedder(), profile_id="prof-life")
            try:
                c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
                c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
                s3.add_fact(
                    content="Boiler pump repair at home",
                    ctx=c_tg, slot_key="home.repair", entity="Boiler", attribute="repair",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "repair", "status": "pending", "responsibility": "owner", "episode_key": "ep_boiler"}},
                    now=t19,
                )
                rt = s3.add_fact(
                    content="Tournament organized by Agrotikos Asteras on 2026-12-21 for Alexandros",
                    ctx=c_tg, slot_key="t.only", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_only", "start_at": "2026-12-21"}},
                    now=t21,
                )
                t_id = rt["id"]
                cur3 = AstakosCurator(s3, llm_fn=lambda _s, _p, tid=t_id: json.dumps({
                    "ops": [{
                        "action": "UPDATE", "replaces_id": tid, "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Alexandros received a medal.",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_only"}},
                    }]
                }))
                out3 = cur3.curate_turn("Πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk, previous_assistant_text="", now=t22)
                self.assertEqual(out3["ops_applied"], 1, f"Single unambiguous tournament completion failed: {out3}")
            finally:
                s3.close()

    def test_east_west_hall_multi_episode_ambiguity_and_corrections(self) -> None:
        """Dual-episode mentions abstain without verbatim completion_evidence; explicit evidence & multi-outcomes pass."""
        import astakos_memory.curator as curator_mod

        # Confirm the old clause/negation/disjunction regex parser was completely removed.
        for removed in (
            "_explicitly_excludes_competitor",
            "_COMPLETION_NEG_TOKENS",
            "_CONTRASTIVE_SPLIT_RE",
            "_INLINE_NEG_SPLIT_RE",
            "_LEADING_DISJUNCTION_RE",
        ):
            self.assertFalse(hasattr(curator_mod, removed), f"Legacy heuristic {removed} should be removed")
        self.assertIn("completion_evidence", _CURATOR_SYSTEM_PROMPT)
        self.assertLess(len(_CURATOR_SYSTEM_PROMPT), 5900)

        t19 = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
        t21 = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)

        def _make_store(td: str) -> Tuple[AstakosStore, AccessContext, AccessContext, str, str]:
            st = AstakosStore(Path(td) / "m.db", HashEmbedder(), profile_id="prof-life")
            c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
            c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
            r_east = st.add_fact(
                content="Tournament at East Hall on 2026-12-19 for Alexandros",
                ctx=c_tg, slot_key="t.east", entity="Alexandros", attribute="tournament",
                memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east", "start_at": "2026-12-19"}},
                now=t19,
            )
            r_west = st.add_fact(
                content="Tournament at West Hall on 2026-12-21 for Alexandros",
                ctx=c_tg, slot_key="t.west", entity="Alexandros", attribute="tournament",
                memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-21"}},
                now=t21,
            )
            return st, c_tg, c_dk, r_east["id"], r_west["id"]

        def _curate_update(
            st: AstakosStore,
            ctx: AccessContext,
            target_id: str,
            ep_key: str,
            msg: str,
            prev_asst: str = "",
            evidence: str | None = None,
            vstate: str = "user_confirmed",
        ) -> Dict[str, Any]:
            op: Dict[str, Any] = {
                "action": "UPDATE", "replaces_id": target_id, "memory_type": "fact",
                "verification_state": vstate, "entity": "Alexandros", "attribute": "tournament",
                "content": f"Alexandros received a medal ({ep_key}).",
                "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": ep_key}},
            }
            if evidence is not None:
                op["completion_evidence"] = evidence
            cur = AstakosCurator(st, llm_fn=lambda _s, _p: json.dumps({"ops": [op]}))
            return cur.curate_turn(msg, "Επιβεβαιώθηκε η απάντηση σου για το τουρνουά.", ctx=ctx, previous_assistant_text=prev_asst, now=t22)

        # Ungrounded mentions of both episodes conservatively abstain for BOTH targets.
        ambiguous_cases = [
            "Δεν θυμάμαι αν πήρε μετάλλιο στο East Hall ή στο West Hall",
            "Den thymamai an pire metallio sto East Hall i sto West Hall",
            "Πήρε μετάλλιο στο East Hall ή στο West Hall",
            "Pire metallio sto East Hall i sto West Hall",
            "Στο East Hall, ή στο West Hall",
            "He won a medal at East Hall or West Hall",
            "Όχι στο East Hall, στο West Hall?",
            "Δεν ήταν στο East Hall, μήπως ήταν στο West Hall;",
        ]
        for msg in ambiguous_cases:
            for pick in ("east", "west"):
                with tempfile.TemporaryDirectory() as td:
                    st, _c_tg, c_dk, east_id, west_id = _make_store(td)
                    try:
                        tid = east_id if pick == "east" else west_id
                        ep = "ep_east" if pick == "east" else "ep_west"
                        out = _curate_update(st, c_dk, tid, ep, msg)
                        self.assertEqual(out["ops_applied"], 0, f"Ambiguous msg {msg!r} wrongly closed {pick}: {out}")
                        self.assertEqual(out["results"][0]["reason"], "ambiguous_pending_followup_completion")
                    finally:
                        st.close()

        # Fabricated/non-verbatim completion_evidence rejected even with only 1 episode.
        with tempfile.TemporaryDirectory() as td:
            st = AstakosStore(Path(td) / "m.db", HashEmbedder(), profile_id="prof-life")
            try:
                c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
                r1 = st.add_fact(
                    content="Tournament at West Hall on 2026-12-21",
                    ctx=c_dk, slot_key="t.only", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-21"}},
                    now=t21,
                )
                out_bad = _curate_update(st, c_dk, r1["id"], "ep_west", "Πήρε μετάλλιο.", evidence="West Hall fabricated")
                self.assertEqual(out_bad["ops_applied"], 0)
                self.assertEqual(out_bad["results"][0]["reason"], "invalid_completion_evidence")
            finally:
                st.close()

        # Uncertain verification_state NEVER closes a user_confirmed pending episode.
        with tempfile.TemporaryDirectory() as td:
            st, _c_tg, c_dk, _east_id, west_id = _make_store(td)
            try:
                out_unc = _curate_update(st, c_dk, west_id, "ep_west", "Στο West Hall πήρε μετάλλιο.", vstate="assistant_inferred")
                self.assertEqual(out_unc["ops_applied"], 0)
                self.assertEqual(out_unc["results"][0]["reason"], "tracked_followup_requires_matching_envelope")
            finally:
                st.close()

        # Single-episode explicit confirmation and unambiguous assistant-prompted short confirmation work without evidence.
        for msg, prev_asst in (
            ("Στο West Hall πήρε μετάλλιο.", ""),
            ("Sto West Hall pire metallio.", ""),
            ("Ναι", "Εννοείς το τουρνουά στο West Hall;"),
            ("Yes", "Did he win at West Hall?"),
        ):
            with tempfile.TemporaryDirectory() as td:
                st, _c_tg, c_dk, east_id, west_id = _make_store(td)
                try:
                    out_ok = _curate_update(st, c_dk, west_id, "ep_west", msg, prev_asst=prev_asst)
                    self.assertEqual(out_ok["ops_applied"], 1, f"Valid West Hall msg {msg!r} rejected: {out_ok}")
                finally:
                    st.close()
            with tempfile.TemporaryDirectory() as td:
                st, _c_tg, c_dk, east_id, _west_id = _make_store(td)
                try:
                    out_wrong = _curate_update(st, c_dk, east_id, "ep_east", msg, prev_asst=prev_asst)
                    self.assertEqual(out_wrong["ops_applied"], 0, f"Msg {msg!r} wrongly closed East Hall: {out_wrong}")
                    self.assertEqual(out_wrong["results"][0]["reason"], "ambiguous_pending_followup_completion")
                finally:
                    st.close()

        # Short confirmation replying to an AMBIGUOUS assistant prompt stays rejected.
        with tempfile.TemporaryDirectory() as td:
            st, _c_tg, c_dk, _east_id, west_id = _make_store(td)
            try:
                out_amb_prev = _curate_update(st, c_dk, west_id, "ep_west", "Ναι", prev_asst="Εννοείς το East Hall ή το West Hall;")
                self.assertEqual(out_amb_prev["ops_applied"], 0)
                self.assertEqual(out_amb_prev["results"][0]["reason"], "ambiguous_pending_followup_completion")
            finally:
                st.close()

        # Explicit contrastive corrections succeed via structured verbatim completion_evidence (NO regex parser needed!).
        correction_cases = [
            ("Όχι στο East Hall, στο West Hall πήρε μετάλλιο.", "στο West Hall πήρε μετάλλιο"),
            ("Oxi sto East Hall, sto West Hall.", "sto West Hall"),
            ("Not East Hall, West Hall.", "West Hall"),
            ("Δεν ήταν στο East Hall. Ήταν στο West Hall.", "Ήταν στο West Hall"),
        ]
        for msg, excerpt in correction_cases:
            # With exact verbatim excerpt: West Hall closes, East Hall rejected.
            with tempfile.TemporaryDirectory() as td:
                st, _c_tg, c_dk, _east_id, west_id = _make_store(td)
                try:
                    out = _curate_update(st, c_dk, west_id, "ep_west", msg, evidence=excerpt)
                    self.assertEqual(out["ops_applied"], 1, f"Explicit correction {msg!r} with excerpt {excerpt!r} failed: {out}")
                finally:
                    st.close()
            with tempfile.TemporaryDirectory() as td:
                st, _c_tg, c_dk, east_id, _west_id = _make_store(td)
                try:
                    out = _curate_update(st, c_dk, east_id, "ep_east", msg, evidence=excerpt)
                    self.assertEqual(out["ops_applied"], 0, f"Excerpt {excerpt!r} wrongly closed East Hall: {out}")
                    self.assertEqual(out["results"][0]["reason"], "ambiguous_pending_followup_completion")
                finally:
                    st.close()
            # Without completion_evidence on a dual-episode message: conservatively abstains.
            with tempfile.TemporaryDirectory() as td:
                st, _c_tg, c_dk, _east_id, west_id = _make_store(td)
                try:
                    out = _curate_update(st, c_dk, west_id, "ep_west", msg)
                    self.assertEqual(out["ops_applied"], 0)
                    self.assertEqual(out["results"][0]["reason"], "ambiguous_pending_followup_completion")
                finally:
                    st.close()

        # Multiple explicit outcomes in one turn both commit cleanly using distinct verbatim excerpts.
        multi_cases = [
            (
                "Στο East Hall πήρε μετάλλιο και στο West Hall τερμάτισε δεύτερος.",
                "Στο East Hall πήρε μετάλλιο",
                "στο West Hall τερμάτισε δεύτερος",
            ),
            (
                "At East Hall he won a medal and at West Hall he finished second.",
                "At East Hall he won a medal",
                "at West Hall he finished second",
            ),
        ]
        for msg, ex_east, ex_west in multi_cases:
            with tempfile.TemporaryDirectory() as td:
                st, c_tg, c_dk, east_id, west_id = _make_store(td)
                try:
                    cur = AstakosCurator(st, llm_fn=lambda _s, _p, eid=east_id, wid=west_id, ee=ex_east, ew=ex_west: json.dumps({
                        "ops": [
                            {
                                "action": "UPDATE", "replaces_id": eid, "memory_type": "fact",
                                "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                                "content": "Medal at East Hall.", "completion_evidence": ee,
                                "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                            },
                            {
                                "action": "UPDATE", "replaces_id": wid, "memory_type": "fact",
                                "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                                "content": "Second place at West Hall.", "completion_evidence": ew,
                                "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_west"}},
                            },
                        ]
                    }))
                    out = cur.curate_turn(msg, "Μπράβο!", ctx=c_dk, now=t22)
                    self.assertEqual(out["ops_applied"], 2, f"Multi-outcome turn {msg!r} failed: {out}")
                    self.assertEqual(st.list_active_pending_followups(c_tg, now=t22), [])
                finally:
                    st.close()

    def test_concurrent_competing_episode_revalidated_inside_write_transaction(self) -> None:
        """Competing episodes committed or modified during LLM inference are caught atomically inside update_fact."""
        t19 = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
        t21 = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)

        # 1) Independent store adds competing ep_west DURING LLM inference -> vague completion rejected!
        with tempfile.TemporaryDirectory() as td:
            db_file = Path(td) / "concurrent.db"
            st1 = AstakosStore(db_file, HashEmbedder(), profile_id="prof-life")
            c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
            c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
            try:
                r_east = st1.add_fact(
                    content="Tournament at East Hall on 2026-12-19 for Alexandros",
                    ctx=c_tg, slot_key="t.east", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east", "start_at": "2026-12-19"}},
                    now=t19,
                )
                east_id = r_east["id"]

                def racing_add_llm(_sys: str, _prompt: str) -> str:
                    # Independent SQLite connection commits a competing episode (proves NO write lock held during inference).
                    st2 = AstakosStore(db_file, HashEmbedder(), profile_id="prof-life")
                    try:
                        added = st2.add_fact(
                            content="Tournament at West Hall on 2026-12-21 for Alexandros",
                            ctx=c_tg, slot_key="t.west", entity="Alexandros", attribute="tournament",
                            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-21"}},
                            now=t21,
                        )
                        assert added["status"] == "added", added
                    finally:
                        st2.close()
                    return json.dumps({
                        "ops": [{
                            "action": "UPDATE", "replaces_id": east_id, "memory_type": "fact",
                            "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                            "content": "Alexandros received a medal.",
                            "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                        }]
                    })

                cur = AstakosCurator(st1, llm_fn=racing_add_llm)
                out = cur.curate_turn("Πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk, now=t22)
                self.assertEqual(out["ops_applied"], 0, out)
                self.assertEqual(out["results"][0]["reason"], "ambiguous_pending_followup_completion")
                self.assertEqual(len(st1.list_active_pending_followups(c_tg, now=t22)), 2)
            finally:
                st1.close()

        # 2) Independent store reopens a completed sibling DURING LLM inference -> rejected!
        with tempfile.TemporaryDirectory() as td:
            db_file = Path(td) / "reopen.db"
            st1 = AstakosStore(db_file, HashEmbedder(), profile_id="prof-life")
            c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
            c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
            try:
                r_east = st1.add_fact(
                    content="Tournament at East Hall on 2026-12-19 for Alexandros",
                    ctx=c_tg, slot_key="t.east", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east", "start_at": "2026-12-19"}},
                    now=t19,
                )
                r_west_done = st1.add_fact(
                    content="Tournament at West Hall on 2026-12-21 for Alexandros",
                    ctx=c_tg, slot_key="t.west", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "completed", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-21"}},
                    now=t21,
                )
                east_id, west_id = r_east["id"], r_west_done["id"]

                def racing_reopen_llm(_sys: str, _prompt: str) -> str:
                    st2 = AstakosStore(db_file, HashEmbedder(), profile_id="prof-life")
                    try:
                        upd = st2.update_fact(
                            "Tournament at West Hall rescheduled for Alexandros",
                            replaces_id=west_id, expected_revision=1, ctx=c_tg,
                            memory_type="fact", verification_state="user_confirmed",
                            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-23"}},
                            now=t22,
                        )
                        assert upd["status"] == "updated", upd
                    finally:
                        st2.close()
                    return json.dumps({
                        "ops": [{
                            "action": "UPDATE", "replaces_id": east_id, "memory_type": "fact",
                            "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                            "content": "Medal.",
                            "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                        }]
                    })

                cur = AstakosCurator(st1, llm_fn=racing_reopen_llm)
                out = cur.curate_turn("Πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk, now=t22)
                self.assertEqual(out["ops_applied"], 0, out)
                self.assertEqual(out["results"][0]["reason"], "ambiguous_pending_followup_completion")
            finally:
                st1.close()

        # 3) Explicit unambiguous East Hall completion STILL succeeds when independent store adds DISTINCT West Hall;
        #    fails closed when it adds another East Hall episode; stale revision returns stale_revision;
        #    unauthorized target returns unauthorized_or_unknown_target_id; unrelated ADD still succeeds.
        with tempfile.TemporaryDirectory() as td:
            db_file = Path(td) / "explicit_race.db"
            st1 = AstakosStore(db_file, HashEmbedder(), profile_id="prof-life")
            c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
            c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
            c_foreign = AccessContext(profile_id="prof-life", user_id="owner-2", session_id="s-f", origin_channel="desktop", verified_channel="desktop")
            try:
                r_east = st1.add_fact(
                    content="Tournament at East Hall on 2026-12-19 for Alexandros",
                    ctx=c_tg, slot_key="t.east", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east", "start_at": "2026-12-19"}},
                    now=t19,
                )
                r_foreign = st1.add_fact(
                    content="Foreign owner tournament at East Hall",
                    ctx=c_foreign, slot_key="t.foreign", entity="Other", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_for", "start_at": "2026-12-19"}},
                    now=t19,
                )
                east_id = r_east["id"]

                # Unauthorized target + unrelated ADD -> foreign target rejected, unrelated ADD committed!
                def unauth_plus_add_llm(_sys: str, _prompt: str) -> str:
                    return json.dumps({
                        "ops": [
                            {
                                "action": "UPDATE", "replaces_id": r_foreign["id"], "memory_type": "fact",
                                "verification_state": "user_confirmed", "content": "Hacked",
                                "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_for"}},
                            },
                            {
                                "action": "ADD", "memory_type": "preference", "entity": "Owner", "attribute": "coffee",
                                "verification_state": "user_confirmed", "content": "Prefers espresso in the morning",
                            },
                        ]
                    })

                out_u = AstakosCurator(st1, llm_fn=unauth_plus_add_llm).curate_turn("Prefers espresso.", "Noted.", ctx=c_dk, now=t22)
                self.assertEqual(out_u["results"][0]["reason"], "unauthorized_or_unknown_target_id")
                self.assertEqual(out_u["ops_applied"], 1)

                # Explicit East Hall survives concurrent DISTINCT West Hall addition
                def distinct_west_llm(_sys: str, _prompt: str) -> str:
                    st2 = AstakosStore(db_file, HashEmbedder(), profile_id="prof-life")
                    try:
                        st2.add_fact(
                            content="Tournament at West Hall on 2026-12-21 for Alexandros",
                            ctx=c_tg, slot_key="t.west", entity="Alexandros", attribute="tournament",
                            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-21"}},
                            now=t21,
                        )
                    finally:
                        st2.close()
                    return json.dumps({
                        "ops": [{
                            "action": "UPDATE", "replaces_id": east_id, "memory_type": "fact",
                            "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                            "content": "Medal at East Hall.",
                            "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                        }]
                    })

                out_ok = AstakosCurator(st1, llm_fn=distinct_west_llm).curate_turn("Στο East Hall πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk, now=t22)
                self.assertEqual(out_ok["ops_applied"], 1, out_ok)
                # Remaining pending: only ep_west
                rem = st1.list_active_pending_followups(c_tg, now=t22)
                self.assertEqual([f["structured_value"]["followup_v1"]["episode_key"] for f in rem], ["ep_west"])
                west_id = rem[0]["id"]

                # Stale revision during inference returns stale_revision
                def stale_llm(_sys: str, _prompt: str) -> str:
                    st2 = AstakosStore(db_file, HashEmbedder(), profile_id="prof-life")
                    try:
                        st2.update_fact(
                            "Tournament at West Hall updated note",
                            replaces_id=west_id, expected_revision=1, ctx=c_tg,
                            memory_type="fact", verification_state="user_confirmed",
                            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-21"}},
                            now=t22,
                        )
                    finally:
                        st2.close()
                    return json.dumps({
                        "ops": [{
                            "action": "UPDATE", "replaces_id": west_id, "memory_type": "fact",
                            "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                            "content": "Medal at West Hall.",
                            "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_west"}},
                        }]
                    })

                out_st = AstakosCurator(st1, llm_fn=stale_llm).curate_turn("Στο West Hall πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk, now=t22)
                self.assertEqual(out_st["ops_applied"], 0)
                self.assertEqual(out_st["results"][0]["reason"], "target_not_active:superseded")

                # Direct in-place revision bump (same active ID) returns stale_revision inside update_fact CAS.
                rem2 = st1.list_active_pending_followups(c_tg, now=t22)
                cur_west_id = rem2[0]["id"]
                def rev_bump_llm(_sys: str, _prompt: str) -> str:
                    import sqlite3 as _sq
                    c = _sq.connect(str(db_file))
                    try:
                        c.execute("UPDATE facts SET revision = revision + 1 WHERE id = ?", (cur_west_id,))
                        c.commit()
                    finally:
                        c.close()
                    return json.dumps({
                        "ops": [{
                            "action": "UPDATE", "replaces_id": cur_west_id, "memory_type": "fact",
                            "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                            "content": "Medal at West Hall.",
                            "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_west"}},
                        }]
                    })
                out_rev = AstakosCurator(st1, llm_fn=rev_bump_llm).curate_turn("Στο West Hall πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk, now=t22)
                self.assertEqual(out_rev["ops_applied"], 0)
                self.assertEqual(out_rev["results"][0]["reason"], "stale_revision")
            finally:
                st1.close()

    def test_transactional_freshness_normal_timestamps_after_inference_and_lock_wait(self) -> None:
        """Competitors created with normal timestamps after LLM inference start or during lock wait are seen."""
        import threading
        import time as _time
        import sqlite3 as _sq

        # (a) curate_turn with now=None (normal production timestamps)
        with tempfile.TemporaryDirectory() as td:
            db_file = Path(td) / "fresh_infer.db"
            st1 = AstakosStore(db_file, HashEmbedder(), profile_id="prof-life")
            c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
            c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
            try:
                r_east = st1.add_fact(
                    content="Tournament at East Hall for Alexandros",
                    ctx=c_tg, slot_key="t.east", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east"}},
                )
                east_id = r_east["id"]

                def racing_normal_ts_llm(_sys: str, _prompt: str) -> str:
                    _time.sleep(0.03)
                    st2 = AstakosStore(db_file, HashEmbedder(), profile_id="prof-life")
                    try:
                        added = st2.add_fact(
                            content="Tournament at West Hall for Alexandros",
                            ctx=c_tg, slot_key="t.west", entity="Alexandros", attribute="tournament",
                            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west"}},
                        )
                        assert added["status"] == "added", added
                    finally:
                        st2.close()
                    return json.dumps({
                        "ops": [{
                            "action": "UPDATE", "replaces_id": east_id, "memory_type": "fact",
                            "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                            "content": "Alexandros received a medal.",
                            "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                        }]
                    })

                out = AstakosCurator(st1, llm_fn=racing_normal_ts_llm).curate_turn(
                    "Πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk,
                )
                self.assertEqual(out["ops_applied"], 0, out)
                self.assertEqual(out["results"][0]["reason"], "ambiguous_pending_followup_completion")
                self.assertEqual(len(st1.list_active_pending_followups(c_tg)), 2)
            finally:
                st1.close()

        # (b) Direct update_fact with now=None waiting behind a BEGIN IMMEDIATE writer inserting a competitor
        with tempfile.TemporaryDirectory() as td:
            db_file = Path(td) / "fresh_lock.db"
            st1 = AstakosStore(db_file, HashEmbedder(), profile_id="prof-life")
            c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
            try:
                r_east = st1.add_fact(
                    content="Tournament at East Hall for Alexandros",
                    ctx=c_tg, slot_key="t.east", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east"}},
                )
                east_id = r_east["id"]

                # Pre-stage a competitor row via a second connection holding BEGIN IMMEDIATE until after update_fact starts.
                lock_held = threading.Event()
                holder_err: List[BaseException] = []

                def _holder() -> None:
                    conn = _sq.connect(str(db_file), timeout=5.0, isolation_level=None)
                    try:
                        conn.execute("BEGIN IMMEDIATE")
                        lock_held.set()
                        _time.sleep(0.08)
                        ts_iso = datetime.now(timezone.utc).isoformat()
                        conn.execute(
                            """INSERT INTO facts (
                                   id, profile_id, owner_user_id, visibility, scope, session_id,
                                   applicable_channel, origin_channel, memory_type, slot_key,
                                   entity, attribute, structured_value_json, content, content_folded,
                                   status, revision, verification_state, valid_from, valid_until,
                                   observed_at, created_at, updated_at
                               ) VALUES (?, ?, ?, 'user_private', 'global', 's-tg', NULL, 'telegram', 'fact', 't.west',
                                         'Alexandros', 'tournament', ?, 'Tournament at West Hall for Alexandros',
                                         'tournament at west hall for alexandros', 'active', 1, 'user_confirmed',
                                         ?, NULL, ?, ?, ?)""",
                            (
                                "f_west_lock_race",
                                "prof-life",
                                "owner-1",
                                json.dumps({"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west"}}),
                                ts_iso,
                                ts_iso,
                                ts_iso,
                                ts_iso,
                            ),
                        )
                        conn.execute("COMMIT")
                    except BaseException as exc:  # pragma: no cover - surfaced in assertion
                        holder_err.append(exc)
                        try:
                            if conn.in_transaction:
                                conn.execute("ROLLBACK")
                        except Exception:
                            pass
                    finally:
                        conn.close()

                t = threading.Thread(target=_holder, daemon=True)
                t.start()
                self.assertTrue(lock_held.wait(timeout=2.0))
                res = st1.update_fact(
                    "Alexandros received a medal.",
                    replaces_id=east_id,
                    expected_revision=1,
                    ctx=c_tg,
                    memory_type="fact",
                    verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                    pending_completion_validator=lambda live_tgt, live_pending: (
                        "ambiguous_pending_followup_completion"
                        if any(f.get("id") != live_tgt.get("id") for f in live_pending)
                        else None
                    ),
                )
                t.join(timeout=5.0)
                self.assertEqual(holder_err, [])
                self.assertEqual(res["status"], "rejected", res)
                self.assertEqual(res["reason"], "ambiguous_pending_followup_completion")
            finally:
                st1.close()

    def test_proposal_order_independence_for_multi_op_completions(self) -> None:
        """Earlier completion ops in one turn never weaken ambiguity protection for subsequent ops."""
        t19 = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
        t21 = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)

        def _setup(td: str) -> Tuple[AstakosStore, AccessContext, AccessContext, str, str]:
            st = AstakosStore(Path(td) / "order.db", HashEmbedder(), profile_id="prof-life")
            c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
            c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
            r_east = st.add_fact(
                content="Tournament at East Hall on 2026-12-19 for Alexandros",
                ctx=c_tg, slot_key="t.east", entity="Alexandros", attribute="tournament",
                memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east", "start_at": "2026-12-19"}},
                now=t19,
            )
            r_west = st.add_fact(
                content="Tournament at West Hall on 2026-12-21 for Alexandros",
                ctx=c_tg, slot_key="t.west", entity="Alexandros", attribute="tournament",
                memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-21"}},
                now=t21,
            )
            return st, c_tg, c_dk, r_east["id"], r_west["id"]

        # Only East Hall is supported; West Hall is unsupported in BOTH proposal orders.
        outcomes_by_order: Dict[str, Dict[str, str]] = {}
        for order_name in ("east_then_west", "west_then_east"):
            with tempfile.TemporaryDirectory() as td:
                st, c_tg, c_dk, east_id, west_id = _setup(td)
                try:
                    op_east = {
                        "action": "UPDATE", "replaces_id": east_id, "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Medal at East Hall.",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                    }
                    op_west = {
                        "action": "UPDATE", "replaces_id": west_id, "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Medal at West Hall.",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_west"}},
                    }
                    ops = [op_east, op_west] if order_name == "east_then_west" else [op_west, op_east]
                    out = AstakosCurator(st, llm_fn=lambda _s, _p, o=ops: json.dumps({"ops": o})).curate_turn(
                        "Στο East Hall πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk, now=t22,
                    )
                    self.assertEqual(out["ops_applied"], 1, f"{order_name} failed: {out}")
                    by_ep = {}
                    for op, res in zip(ops, out["results"]):
                        ep = op["structured_value"]["followup_v1"]["episode_key"]
                        by_ep[ep] = f"{res['status']}:{res.get('reason', '')}"
                    outcomes_by_order[order_name] = by_ep
                    rem = st.list_active_pending_followups(c_tg, now=t22)
                    self.assertEqual([f["structured_value"]["followup_v1"]["episode_key"] for f in rem], ["ep_west"])
                finally:
                    st.close()

        self.assertEqual(
            outcomes_by_order["east_then_west"],
            outcomes_by_order["west_then_east"],
            f"Order-dependent outcomes: {outcomes_by_order}",
        )
        self.assertEqual(outcomes_by_order["east_then_west"]["ep_west"], "rejected:ambiguous_pending_followup_completion")

        # Explicitly grounded multi-episode completions succeed in BOTH orders.
        for order_name in ("east_then_west", "west_then_east"):
            with tempfile.TemporaryDirectory() as td:
                st, c_tg, c_dk, east_id, west_id = _setup(td)
                try:
                    op_east = {
                        "action": "UPDATE", "replaces_id": east_id, "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Medal at East Hall.", "completion_evidence": "Στο East Hall πήρε μετάλλιο",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                    }
                    op_west = {
                        "action": "UPDATE", "replaces_id": west_id, "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Second place at West Hall.", "completion_evidence": "στο West Hall τερμάτισε δεύτερος",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_west"}},
                    }
                    ops = [op_east, op_west] if order_name == "east_then_west" else [op_west, op_east]
                    out = AstakosCurator(st, llm_fn=lambda _s, _p, o=ops: json.dumps({"ops": o})).curate_turn(
                        "Στο East Hall πήρε μετάλλιο και στο West Hall τερμάτισε δεύτερος.",
                        "Μπράβο!", ctx=c_dk, now=t22,
                    )
                    self.assertEqual(out["ops_applied"], 2, f"{order_name} explicit multi failed: {out}")
                    self.assertEqual(st.list_active_pending_followups(c_tg, now=t22), [])
                finally:
                    st.close()

    def test_completion_evidence_exact_unicode_token_boundaries(self) -> None:
        """completion_evidence must match a contiguous owner excerpt at Unicode token boundaries."""
        t21 = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)

        def _run(user_msg: str, evidence: str, content: str = "Tournament at West Hall on 2026-12-21") -> Dict[str, Any]:
            with tempfile.TemporaryDirectory() as td:
                st = AstakosStore(Path(td) / "tok.db", HashEmbedder(), profile_id="prof-life")
                try:
                    c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
                    r = st.add_fact(
                        content=content,
                        ctx=c_dk, slot_key="t.tok", entity="Alexandros", attribute="tournament",
                        memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                        structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_tok", "start_at": "2026-12-21"}},
                        now=t21,
                    )
                    op = {
                        "action": "UPDATE", "replaces_id": r["id"], "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Outcome recorded.", "completion_evidence": evidence,
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_tok"}},
                    }
                    return AstakosCurator(st, llm_fn=lambda _s, _p: json.dumps({"ops": [op]})).curate_turn(
                        user_msg, "Καταγράφηκε.", ctx=c_dk, now=t22,
                    )
                finally:
                    st.close()

        # Partial-word / non-boundary / non-alnum matches MUST be rejected.
        for user_msg, evidence in (
            ("He competed at Northwest Hall today.", "West Hall"),
            ("It happened at West Hallway yesterday.", "West Hall"),
            ("Event tag foo_west_hall completed.", "west_hall"),
            ("Αναφορά για παραστέρα στο τουρνουά.", "Αστέρα"),
            ("Something happened.... ok.", "...."),
        ):
            out = _run(user_msg, evidence)
            self.assertEqual(out["ops_applied"], 0, f"Partial match {evidence!r} inside {user_msg!r} wrongly accepted: {out}")
            self.assertEqual(out["results"][0]["reason"], "invalid_completion_evidence")

        # Valid boundary matches (including second occurrence after partial match, diacritics, punctuation).
        for user_msg, evidence in (
            ("At Northwest Hall, actually West Hall.", "West Hall"),
            ("Όχι στο East Hall, στο West Hall!", "West Hall"),
            ("Στο τουρνουά του Αγροτικού Αστέρα (21/12).", "αγροτικου αστερα"),
            ("Στο West Hall πήρε μετάλλιο.", "στο West Hall πήρε μετάλλιο"),
        ):
            out = _run(user_msg, evidence)
            self.assertEqual(out["ops_applied"], 1, f"Valid boundary match {evidence!r} in {user_msg!r} rejected: {out}")

    def test_mixed_add_update_batch_order_independence(self) -> None:
        """Competing episodes introduced by the same batch protect completions regardless of op order."""
        t19 = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
        t21 = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)

        def _make_store(td: str, *, include_west_completed: bool = False):
            st = AstakosStore(Path(td) / "mixed.db", HashEmbedder(), profile_id="prof-life")
            c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
            c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
            r_east = st.add_fact(
                content="Tournament at East Hall on 2026-12-19 for Alexandros",
                ctx=c_tg, slot_key="t.east", entity="Alexandros", attribute="tournament",
                memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east", "start_at": "2026-12-19"}},
                now=t19,
            )
            west_id = None
            if include_west_completed:
                r_west = st.add_fact(
                    content="Tournament at West Hall on 2026-12-21 for Alexandros",
                    ctx=c_tg, slot_key="t.west", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "completed", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-21"}},
                    now=t21,
                )
                west_id = r_west["id"]
            return st, c_tg, c_dk, r_east["id"], west_id

        # (a) Mixed ADD pending ep_west + ambiguous UPDATE ep_east -> completed (both permutations).
        for order_name in ("add_then_update", "update_then_add"):
            with tempfile.TemporaryDirectory() as td:
                st, c_tg, c_dk, east_id, _ = _make_store(td)
                try:
                    op_add = {
                        "action": "ADD", "memory_type": "fact", "verification_state": "user_confirmed",
                        "slot_key": "t.west", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Tournament at West Hall on 2026-12-21 for Alexandros",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-21"}},
                    }
                    op_upd = {
                        "action": "UPDATE", "replaces_id": east_id, "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Medal.",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                    }
                    ops = [op_add, op_upd] if order_name == "add_then_update" else [op_upd, op_add]
                    out = AstakosCurator(st, llm_fn=lambda _s, _p, o=ops: json.dumps({"ops": o})).curate_turn(
                        "Πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk, now=t22,
                    )
                    self.assertEqual(out["ops_applied"], 1, f"{order_name} failed: {out}")
                    upd_res = [r for r in out["results"] if r["action"] == "UPDATE"][0]
                    self.assertEqual(upd_res["status"], "rejected", f"{order_name}: {out}")
                    self.assertEqual(upd_res["reason"], "ambiguous_pending_followup_completion")
                    pending_keys = sorted(f["structured_value"]["followup_v1"]["episode_key"] for f in st.list_active_pending_followups(c_tg, now=t22))
                    self.assertEqual(pending_keys, ["ep_east", "ep_west"])
                finally:
                    st.close()

        # (b) Mixed UPDATE(reopen completed ep_west) + ambiguous UPDATE(ep_east -> completed) (both permutations).
        for order_name in ("reopen_then_close", "close_then_reopen"):
            with tempfile.TemporaryDirectory() as td:
                st, c_tg, c_dk, east_id, west_id = _make_store(td, include_west_completed=True)
                try:
                    op_reopen = {
                        "action": "UPDATE", "replaces_id": west_id, "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Tournament at West Hall on 2026-12-23 for Alexandros",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-23"}},
                    }
                    op_close = {
                        "action": "UPDATE", "replaces_id": east_id, "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Medal.",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                    }
                    ops = [op_reopen, op_close] if order_name == "reopen_then_close" else [op_close, op_reopen]
                    out = AstakosCurator(st, llm_fn=lambda _s, _p, o=ops: json.dumps({"ops": o})).curate_turn(
                        "Πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk, now=t22,
                    )
                    self.assertEqual(out["ops_applied"], 1, f"{order_name} failed: {out}")
                    pending_keys = sorted(f["structured_value"]["followup_v1"]["episode_key"] for f in st.list_active_pending_followups(c_tg, now=t22))
                    self.assertEqual(pending_keys, ["ep_east", "ep_west"])
                finally:
                    st.close()

        # (c) Valid explicit completion + mixed ADD ep_west succeeds in BOTH permutations.
        for order_name in ("add_then_update", "update_then_add"):
            with tempfile.TemporaryDirectory() as td:
                st, c_tg, c_dk, east_id, _ = _make_store(td)
                try:
                    op_add = {
                        "action": "ADD", "memory_type": "fact", "verification_state": "user_confirmed",
                        "slot_key": "t.west", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Tournament at West Hall on 2026-12-25 for Alexandros",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-25"}},
                    }
                    op_upd = {
                        "action": "UPDATE", "replaces_id": east_id, "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Medal at East Hall.", "completion_evidence": "Στο East Hall πήρε μετάλλιο",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                    }
                    ops = [op_add, op_upd] if order_name == "add_then_update" else [op_upd, op_add]
                    out = AstakosCurator(st, llm_fn=lambda _s, _p, o=ops: json.dumps({"ops": o})).curate_turn(
                        "Στο East Hall πήρε μετάλλιο και την Παρασκευή έχουμε τουρνουά στο West Hall.",
                        "Μπράβο!", ctx=c_dk, now=t22,
                    )
                    self.assertEqual(out["ops_applied"], 2, f"{order_name} explicit failed: {out}")
                    pending_keys = [f["structured_value"]["followup_v1"]["episode_key"] for f in st.list_active_pending_followups(c_tg, now=t22)]
                    self.assertEqual(pending_keys, ["ep_west"])
                finally:
                    st.close()

        # (d) Unrelated preference ADD commits alongside valid UPDATE; rejected secret ADD never blocks single UPDATE.
        with tempfile.TemporaryDirectory() as td:
            st, c_tg, c_dk, east_id, _ = _make_store(td)
            try:
                ops = [
                    {
                        "action": "UPDATE", "replaces_id": east_id, "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Medal at East Hall.",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                    },
                    {
                        "action": "ADD", "memory_type": "fact", "verification_state": "user_confirmed",
                        "slot_key": "t.bad", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Tournament at West Hall key=sk-proj-1234567890abcdefghijklmnop",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west"}},
                    },
                    {
                        "action": "ADD", "memory_type": "preference", "entity": "Owner", "attribute": "drink",
                        "verification_state": "user_confirmed", "content": "Prefers espresso in the morning",
                    },
                ]
                out = AstakosCurator(st, llm_fn=lambda _s, _p, o=ops: json.dumps({"ops": o})).curate_turn(
                    "Στο East Hall πήρε μετάλλιο και προτιμώ εσπρέσο.", "Μπράβο!", ctx=c_dk, now=t22,
                )
                self.assertEqual(out["ops_applied"], 2, out)
                self.assertEqual(out["results"][1]["status"], "rejected")
            finally:
                st.close()

        # (e) Mixed batch STILL respects concurrent external DB competitor committed during LLM inference.
        with tempfile.TemporaryDirectory() as td:
            db_file = Path(td) / "mixed_race.db"
            st1 = AstakosStore(db_file, HashEmbedder(), profile_id="prof-life")
            c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
            c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
            try:
                r_east = st1.add_fact(
                    content="Tournament at East Hall on 2026-12-19 for Alexandros",
                    ctx=c_tg, slot_key="t.east", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east", "start_at": "2026-12-19"}},
                    now=t19,
                )
                east_id = r_east["id"]

                def race_llm(_s: str, _p: str) -> str:
                    st2 = AstakosStore(db_file, HashEmbedder(), profile_id="prof-life")
                    try:
                        st2.add_fact(
                            content="Second tournament at East Hall on 2026-12-20 for Alexandros",
                            ctx=c_tg, slot_key="t.east2", entity="Alexandros", attribute="tournament",
                            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                            structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east2", "start_at": "2026-12-20"}},
                            now=t21,
                        )
                    finally:
                        st2.close()
                    return json.dumps({
                        "ops": [
                            {
                                "action": "UPDATE", "replaces_id": east_id, "memory_type": "fact",
                                "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                                "content": "Medal at East Hall.", "completion_evidence": "Στο East Hall πήρε μετάλλιο",
                                "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                            },
                            {
                                "action": "ADD", "memory_type": "preference", "entity": "Owner", "attribute": "drink",
                                "verification_state": "user_confirmed", "content": "Prefers tea in the evening",
                            },
                        ]
                    })

                out = AstakosCurator(st1, llm_fn=race_llm).curate_turn(
                    "Στο East Hall πήρε μετάλλιο και προτιμώ τσάι.", "ΟΚ!", ctx=c_dk, now=t22,
                )
                self.assertEqual(out["ops_applied"], 1, out)
                self.assertEqual(out["results"][0]["reason"], "ambiguous_pending_followup_completion")
            finally:
                st1.close()

    def test_unicode_formatting_chars_cannot_manufacture_token_boundaries(self) -> None:
        """Unicode Format (Cf) / non-spacing mark (Mn) chars cannot split a word into fake evidence boundaries."""
        t19 = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
        t21 = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)

        def _run_competing(user_msg: str, evidence: str | None) -> Dict[str, Any]:
            with tempfile.TemporaryDirectory() as td:
                st = AstakosStore(Path(td) / "ufmt.db", HashEmbedder(), profile_id="prof-life")
                try:
                    c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
                    st.add_fact(
                        content="Tournament at East Hall on 2026-12-19 for Alexandros",
                        ctx=c_dk, slot_key="t.east", entity="Alexandros", attribute="tournament",
                        memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                        structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east", "start_at": "2026-12-19"}},
                        now=t19,
                    )
                    r_west = st.add_fact(
                        content="Tournament at West Hall on 2026-12-21 for Alexandros",
                        ctx=c_dk, slot_key="t.west", entity="Alexandros", attribute="tournament",
                        memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                        structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-21"}},
                        now=t21,
                    )
                    op: Dict[str, Any] = {
                        "action": "UPDATE", "replaces_id": r_west["id"], "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Outcome at West Hall.",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_west"}},
                    }
                    if evidence is not None:
                        op["completion_evidence"] = evidence
                    return AstakosCurator(st, llm_fn=lambda _s, _p: json.dumps({"ops": [op]})).curate_turn(
                        user_msg, "Καταγράφηκε.", ctx=c_dk, now=t22,
                    )
                finally:
                    st.close()

        # Invisible Cf / Mn chars inside "Northwest" or "παραστέρα" must NOT create fake boundaries.
        invisible_cases = [
            ("He competed at North\u00adwest Hall today.", "west hall"),   # SOFT HYPHEN (Cf)
            ("He competed at North\u200bwest Hall today.", "West Hall"),   # ZWSP (Cf)
            ("He competed at North\u200cwest Hall today.", "west hall"),   # ZWNJ (Cf)
            ("He competed at North\u200dwest Hall today.", "west hall"),   # ZWJ (Cf)
            ("He competed at North\u2060west Hall today.", "west hall"),   # WORD JOINER (Cf)
            ("He competed at North\ufeffwest Hall today.", "west hall"),   # BOM (Cf)
            ("He competed at North\u034fwest Hall today.", "west hall"),   # CGJ (Mn)
            ("He competed at North\ufe0fwest Hall today.", "west hall"),   # VARIATION SELECTOR-16 (Mn)
        ]
        for msg, ev in invisible_cases:
            out_ev = _run_competing(msg, ev)
            self.assertEqual(out_ev["ops_applied"], 0, f"Fake boundary accepted for {msg!r}: {out_ev}")
            self.assertEqual(out_ev["results"][0]["reason"], "invalid_completion_evidence")
            out_no_ev = _run_competing(msg, None)
            self.assertEqual(out_no_ev["ops_applied"], 0, f"Fake token accepted without evidence for {msg!r}: {out_no_ev}")
            self.assertEqual(out_no_ev["results"][0]["reason"], "ambiguous_pending_followup_completion")

        # Invisible padding cannot satisfy the 4-char minimum evidence length.
        out_pad = _run_competing("a\u200b\u200b\u200b West Hall", "a\u200b\u200b\u200b")
        self.assertEqual(out_pad["ops_applied"], 0)
        self.assertEqual(out_pad["results"][0]["reason"], "invalid_completion_evidence")

        # Greek partial word with soft hyphen must also fail.
        out_gr = _run_competing("Αναφορά για παρα\u00adστέρα στο τουρνουά.", "στέρα")
        self.assertEqual(out_gr["ops_applied"], 0)
        self.assertEqual(out_gr["results"][0]["reason"], "invalid_completion_evidence")

        # Legitimate multilingual evidence (including leading bidi mark around whole phrase) succeeds.
        for msg, ev in (
            ("Στο West Hall πήρε μετάλλιο.", "West Hall"),
            ("Στο \u200eWest Hall πήρε μετάλλιο.", "\u200eWest Hall"),
            ("Sto West Hall pire metallio.", "West Hall"),
        ):
            out_ok = _run_competing(msg, ev)
            self.assertEqual(out_ok["ops_applied"], 1, f"Valid multilingual evidence {ev!r} in {msg!r} rejected: {out_ok}")

    def test_failed_batch_ops_do_not_create_phantom_competitors(self) -> None:
        """Only successfully committed Phase 1 operations may introduce new competing pending episodes."""
        import astakos_memory.curator as curator_mod

        self.assertFalse(hasattr(curator_mod.AstakosCurator, "_collect_batch_introduced_pending"))

        t19 = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
        t21 = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)

        # (a) Failed reopen UPDATE (stale_revision due to concurrent revision bump) MUST NOT block ep_east completion.
        with tempfile.TemporaryDirectory() as td:
            db_file = Path(td) / "phantom_reopen.db"
            st1 = AstakosStore(db_file, HashEmbedder(), profile_id="prof-life")
            c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
            c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
            try:
                r_east = st1.add_fact(
                    content="Tournament at East Hall on 2026-12-19 for Alexandros",
                    ctx=c_tg, slot_key="t.east", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east", "start_at": "2026-12-19"}},
                    now=t19,
                )
                r_west = st1.add_fact(
                    content="Tournament at West Hall on 2026-12-21 for Alexandros",
                    ctx=c_tg, slot_key="t.west", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "completed", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-21"}},
                    now=t21,
                )
                east_id, west_id = r_east["id"], r_west["id"]

                def stale_reopen_llm(_s: str, _p: str) -> str:
                    import sqlite3 as _sq
                    conn = _sq.connect(str(db_file))
                    try:
                        conn.execute("UPDATE facts SET revision = revision + 1 WHERE id = ?", (west_id,))
                        conn.commit()
                    finally:
                        conn.close()
                    return json.dumps({
                        "ops": [
                            {
                                "action": "UPDATE", "replaces_id": east_id, "memory_type": "fact",
                                "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                                "content": "Medal at East Hall.",
                                "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                            },
                            {
                                "action": "UPDATE", "replaces_id": west_id, "memory_type": "fact",
                                "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                                "content": "Tournament at West Hall reopened",
                                "structured_value": {"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-23"}},
                            },
                        ]
                    })

                out = AstakosCurator(st1, llm_fn=stale_reopen_llm).curate_turn(
                    "Πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk, now=t22,
                )
                self.assertEqual(out["ops_applied"], 1, out)
                # Original proposal order preserved in results: index 0 = ep_east (updated), index 1 = ep_west (stale_revision)
                self.assertEqual(out["results"][0]["status"], "updated", out)
                self.assertEqual(out["results"][1]["status"], "rejected", out)
                self.assertEqual(out["results"][1]["reason"], "stale_revision", out)
            finally:
                st1.close()

        # (b) Failed ADD (invalid_valid_until) MUST NOT block ep_east completion.
        with tempfile.TemporaryDirectory() as td:
            st = AstakosStore(Path(td) / "phantom_add.db", HashEmbedder(), profile_id="prof-life")
            c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
            try:
                r_east = st.add_fact(
                    content="Tournament at East Hall on 2026-12-19 for Alexandros",
                    ctx=c_dk, slot_key="t.east", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east", "start_at": "2026-12-19"}},
                    now=t19,
                )
                ops = [
                    {
                        "action": "UPDATE", "replaces_id": r_east["id"], "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Medal at East Hall.",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_east"}},
                    },
                    {
                        "action": "ADD", "memory_type": "fact", "verification_state": "user_confirmed",
                        "slot_key": "t.west", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Tournament at West Hall on 2026-12-23 for Alexandros",
                        "valid_until": "not-an-iso-date",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-23"}},
                    },
                ]
                out = AstakosCurator(st, llm_fn=lambda _s, _p, o=ops: json.dumps({"ops": o})).curate_turn(
                    "Πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk, now=t22,
                )
                self.assertEqual(out["ops_applied"], 1, out)
                self.assertEqual(out["results"][0]["status"], "updated", out)
                self.assertEqual(out["results"][1]["status"], "rejected", out)
                self.assertEqual(out["results"][1]["reason"], "invalid_valid_until", out)
            finally:
                st.close()

    def test_event_dates_distinguished_from_observation_timestamps(self) -> None:
        """Recording observed_at dates must never collide with or impersonate actual event dates."""
        t22 = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)

        # ep_21 has start_at Dec 21; ep_25 has start_at Dec 25 but was observed_at Dec 21.
        # "στις 21" MUST uniquely resolve ep_21!
        with tempfile.TemporaryDirectory() as td:
            st = AstakosStore(Path(td) / "obs_vs_evt.db", HashEmbedder(), profile_id="prof-life")
            c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
            c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
            try:
                r21 = st.add_fact(
                    content="Tournament A for Alexandros",
                    ctx=c_tg, slot_key="t.a", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_a", "start_at": "2026-12-21"}},
                    now=datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc),
                )
                st.add_fact(
                    content="Tournament B for Alexandros",
                    ctx=c_tg, slot_key="t.b", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_b", "start_at": "2026-12-25"}},
                    now=datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc),
                )
                out = AstakosCurator(st, llm_fn=lambda _s, _p: json.dumps({
                    "ops": [{
                        "action": "UPDATE", "replaces_id": r21["id"], "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Medal at Tournament A.",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_a"}},
                    }]
                })).curate_turn("Στο τουρνουά στις 21 πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk, now=t22)
                self.assertEqual(out["ops_applied"], 1, f"observed_at stole event date 21: {out}")
            finally:
                st.close()

        # Conversely, observed_at Dec 21 MUST NOT allow "στις 21" to close a Dec 25 event!
        with tempfile.TemporaryDirectory() as td:
            st = AstakosStore(Path(td) / "obs_not_evt.db", HashEmbedder(), profile_id="prof-life")
            c_tg = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-tg", origin_channel="telegram", verified_channel="telegram")
            c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
            try:
                r_obs21 = st.add_fact(
                    content="Tournament A for Alexandros",
                    ctx=c_tg, slot_key="t.a", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_a", "start_at": "2026-12-25"}},
                    now=datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc),
                )
                st.add_fact(
                    content="Tournament B for Alexandros",
                    ctx=c_tg, slot_key="t.b", entity="Alexandros", attribute="tournament",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_b", "start_at": "2026-12-28"}},
                    now=datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc),
                )
                out = AstakosCurator(st, llm_fn=lambda _s, _p: json.dumps({
                    "ops": [{
                        "action": "UPDATE", "replaces_id": r_obs21["id"], "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Medal at Tournament A.",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_a"}},
                    }]
                })).curate_turn("Στο τουρνουά στις 21 πήρε μετάλλιο.", "Μπράβο!", ctx=c_dk, now=t22)
                self.assertEqual(out["ops_applied"], 0, f"observed_at wrongly acted as event date: {out}")
                self.assertEqual(out["results"][0]["reason"], "ambiguous_pending_followup_completion")
            finally:
                st.close()

    def test_unicode_connector_punctuation_word_boundaries(self) -> None:
        """Unicode connector punctuation (Pc) joins tokens rather than creating fake word boundaries."""
        t19 = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
        t21 = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        t22 = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)

        def _run_competing(user_msg: str, evidence: str | None) -> Dict[str, Any]:
            with tempfile.TemporaryDirectory() as td:
                st = AstakosStore(Path(td) / "pc.db", HashEmbedder(), profile_id="prof-life")
                try:
                    c_dk = AccessContext(profile_id="prof-life", user_id="owner-1", session_id="s-dk", origin_channel="desktop", verified_channel="desktop")
                    st.add_fact(
                        content="Tournament at East Hall on 2026-12-19 for Alexandros",
                        ctx=c_dk, slot_key="t.east", entity="Alexandros", attribute="tournament",
                        memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                        structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_east", "start_at": "2026-12-19"}},
                        now=t19,
                    )
                    r_west = st.add_fact(
                        content="Tournament at West Hall on 2026-12-21 for Alexandros",
                        ctx=c_dk, slot_key="t.west", entity="Alexandros", attribute="tournament",
                        memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                        structured_value={"followup_v1": {"category": "appointment", "status": "scheduled", "responsibility": "owner", "episode_key": "ep_west", "start_at": "2026-12-21"}},
                        now=t21,
                    )
                    op: Dict[str, Any] = {
                        "action": "UPDATE", "replaces_id": r_west["id"], "memory_type": "fact",
                        "verification_state": "user_confirmed", "entity": "Alexandros", "attribute": "tournament",
                        "content": "Outcome at West Hall.",
                        "structured_value": {"followup_v1": {"category": "appointment", "status": "completed", "episode_key": "ep_west"}},
                    }
                    if evidence is not None:
                        op["completion_evidence"] = evidence
                    return AstakosCurator(st, llm_fn=lambda _s, _p: json.dumps({"ops": [op]})).curate_turn(
                        user_msg, "Καταγράφηκε.", ctx=c_dk, now=t22,
                    )
                finally:
                    st.close()

        for msg, ev in (
            ("He competed at north\u203fwest hall today.", "west hall"),   # UNDERTIE (Pc)
            ("He competed at north\u2040west hall today.", "west hall"),   # CHARACTER TIE (Pc)
            ("He competed at north\u2054west hall today.", "west hall"),   # INVERTED UNDERTIE (Pc)
            ("Event tag foo_west_hall completed.", "west_hall"),           # LOW LINE (Pc)
        ):
            out_ev = _run_competing(msg, ev)
            self.assertEqual(out_ev["ops_applied"], 0, f"Connector boundary fake match {ev!r} in {msg!r}: {out_ev}")
            self.assertEqual(out_ev["results"][0]["reason"], "invalid_completion_evidence")
            out_no_ev = _run_competing(msg, None)
            self.assertEqual(out_no_ev["ops_applied"], 0, f"Connector split {msg!r} without evidence: {out_no_ev}")
            self.assertEqual(out_no_ev["results"][0]["reason"], "ambiguous_pending_followup_completion")

        # Ordinary explicit completions (dash Pd is NOT a connector) stay allowed.
        for msg, ev in (
            ("Στο West Hall πήρε μετάλλιο.", None),
            ("At West-Hall he won a medal.", "West-Hall"),
            ("Στο τουρνουά στις 21/12 πήρε μετάλλιο.", None),
        ):
            out_ok = _run_competing(msg, ev)
            self.assertEqual(out_ok["ops_applied"], 1, f"Valid explicit completion {msg!r} rejected: {out_ok}")


if __name__ == "__main__":
    unittest.main()
