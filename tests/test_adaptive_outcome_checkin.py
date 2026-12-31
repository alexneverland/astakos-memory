"""Targeted regression tests for adaptive outcome_checkin delay in Astakos Memory."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

from astakos_memory.authz import AccessContext
from astakos_memory.curator import AstakosCurator, CuratorConfig, _CURATOR_SYSTEM_PROMPT
from astakos_memory.followup import (
    CHECKIN_DELAY_HOURS_MAX,
    CHECKIN_DELAY_HOURS_MIN,
    normalize_checkin_delay_hours,
    project_followup_for_shortlist,
    reconcile_followup_patch,
    sanitize_followup_v1,
)
from astakos_memory.store import AstakosStore


class _DummyEmbedder:
    model_name = "dummy-test-embedder"
    dim = 4

    def embed(self, text: str):
        return [0.25, 0.25, 0.25, 0.25]

    def embed_query(self, text: str):
        return self.embed(text)

    def embed_documents(self, texts):
        return [self.embed(t) for t in texts]

    def embed_batch(self, texts):
        return [self.embed(t) for t in texts]

    def close(self):
        pass


class TestAdaptiveOutcomeCheckinMemory(unittest.TestCase):
    def test_normalize_checkin_delay_hours_bounds_and_types(self):
        self.assertEqual(CHECKIN_DELAY_HOURS_MIN, 1)
        self.assertEqual(CHECKIN_DELAY_HOURS_MAX, 48)
        for valid, expected in ((1, 1), (3, 3), (12, 12), (48, 48), (6.0, 6)):
            with self.subTest(valid=valid):
                self.assertEqual(normalize_checkin_delay_hours(valid), expected)
        for invalid in (None, True, False, 0, -2, 49, 100, 2.5, math.nan, math.inf, "4", [], {}):
            with self.subTest(invalid=invalid):
                self.assertIsNone(normalize_checkin_delay_hours(invalid))

    def test_sanitize_followup_v1_valid_invalid_and_missing_delay(self):
        base = {
            "category": "outcome_checkin",
            "status": "pending",
            "responsibility": "owner",
            "episode_key": "ep_match_evening",
            "start_at": "2027-01-10T18:00:00+02:00",
            "end_at": "2027-01-10T20:00:00+02:00",
        }
        valid = sanitize_followup_v1({**base, "checkin_delay_hours": 3})
        self.assertIsNotNone(valid)
        self.assertEqual(valid["checkin_delay_hours"], 3)

        # Invalid delay is dropped safely without discarding the valid envelope.
        for bad in (0, 72, True, "3", 2.5):
            with self.subTest(bad=bad):
                cleaned = sanitize_followup_v1({**base, "checkin_delay_hours": bad})
                self.assertIsNotNone(cleaned)
                self.assertNotIn("checkin_delay_hours", cleaned)
                self.assertEqual(cleaned["episode_key"], "ep_match_evening")

        # Omitted delay stays absent for Bridge 12h fallback.
        omitted = sanitize_followup_v1(base)
        self.assertIsNotNone(omitted)
        self.assertNotIn("checkin_delay_hours", omitted)

        # Resolved envelopes never persist checkin_delay_hours.
        resolved = sanitize_followup_v1({**base, "status": "completed", "checkin_delay_hours": 4})
        self.assertIsNotNone(resolved)
        self.assertNotIn("checkin_delay_hours", resolved)

        # Unrelated non-checkin categories (e.g., deadline, delivery) ignore checkin_delay_hours.
        for other_cat in ("deadline", "delivery", "reply"):
            with self.subTest(other_cat=other_cat):
                other = sanitize_followup_v1({
                    "category": other_cat,
                    "status": "pending",
                    "responsibility": "owner",
                    "episode_key": "ep_other",
                    "checkin_delay_hours": 4,
                })
                self.assertIsNotNone(other)
                self.assertNotIn("checkin_delay_hours", other)

    def test_reconcile_followup_patch_updates_clears_and_strips_on_close(self):
        old_struct = {
            "followup_v1": {
                "category": "outcome_checkin",
                "status": "pending",
                "responsibility": "owner",
                "episode_key": "ep_interview",
                "start_at": "2027-01-12T10:00:00+02:00",
                "end_at": "2027-01-12T11:00:00+02:00",
                "checkin_delay_hours": 3,
            }
        }
        # Update delay to a new valid value
        patch_upd = {"followup_v1": {"status": "pending", "checkin_delay_hours": 24}}
        merged_upd = {"followup_v1": {**old_struct["followup_v1"], **patch_upd["followup_v1"]}}
        rec_upd = reconcile_followup_patch(old_struct, patch_upd, merged_upd)
        self.assertEqual(rec_upd["followup_v1"]["checkin_delay_hours"], 24)

        # Explicit null removes old delay cleanly
        patch_null = {"followup_v1": {"status": "pending", "checkin_delay_hours": None}}
        merged_null = {"followup_v1": {**old_struct["followup_v1"], **patch_null["followup_v1"]}}
        rec_null = reconcile_followup_patch(old_struct, patch_null, merged_null)
        self.assertNotIn("checkin_delay_hours", rec_null["followup_v1"])

        # Closing strips checkin_delay_hours
        patch_done = {"followup_v1": {"status": "completed"}}
        merged_done = {"followup_v1": {**old_struct["followup_v1"], **patch_done["followup_v1"]}}
        rec_done = reconcile_followup_patch(old_struct, patch_done, merged_done)
        self.assertNotIn("checkin_delay_hours", rec_done["followup_v1"])

    def test_curator_single_llm_call_emits_checkin_delay_and_is_provider_neutral(self):
        # Prompt must instruct optional checkin_delay_hours with no hardcoded providers/models.
        self.assertIn("checkin_delay_hours", _CURATOR_SYSTEM_PROMPT)
        for forbidden in ("openai", "anthropic", "gemini", "gpt-", "claude", "codex"):
            self.assertNotIn(forbidden, _CURATOR_SYSTEM_PROMPT.lower())

        calls = []

        def fake_llm(system_prompt: str, user_prompt: str) -> str:
            calls.append((system_prompt, user_prompt))
            return json.dumps({
                "ops": [{
                    "action": "ADD",
                    "content": "Synthetic evening interview on 2027-01-12 from 15:00 to 16:00.",
                    "memory_type": "fact",
                    "visibility": "user_private",
                    "verification_state": "user_confirmed",
                    "entity": "interview",
                    "attribute": "outcome",
                    "structured_value": {
                        "followup_v1": {
                            "category": "outcome_checkin",
                            "status": "pending",
                            "responsibility": "owner",
                            "episode_key": "ep_synth_interview",
                            "start_at": "2027-01-12T15:00:00+02:00",
                            "end_at": "2027-01-12T16:00:00+02:00",
                            "checkin_delay_hours": 2,
                        }
                    },
                }]
            })

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "astakos_memory.db"
            embedder = _DummyEmbedder()
            store = AstakosStore(db_path, embedder=embedder)
            try:
                ctx = AccessContext(
                    profile_id="test-prof",
                    agent_identity="agent:test",
                    user_id="owner-1",
                    session_id="sess-1",
                    origin_channel="telegram",
                    verified_channel="telegram",
                )
                curator = AstakosCurator(
                    store=store,
                    config=CuratorConfig(provider="custom-provider", model="custom-model", allow_fallback=False),
                    llm_fn=fake_llm,
                )
                res = curator.curate_turn(
                    user_text="I have a synthetic job interview on 2027-01-12 from 15:00 to 16:00.",
                    assistant_text="Good luck with the interview.",
                    ctx=ctx,
                )
                self.assertEqual(len(calls), 1)
                self.assertEqual(res.get("ops_applied"), 1)
                self.assertEqual(res.get("llm_calls"), 1)
                self.assertEqual(res.get("additional_llm_calls"), 0)
                fact_id = res["results"][0]["id"]
                active = [f for f in store.list_active(ctx=ctx) if f["id"] == fact_id]
                self.assertEqual(len(active), 1)
                fv = project_followup_for_shortlist(active[0]["structured_value"])
                self.assertIsNotNone(fv)
                self.assertEqual(fv["checkin_delay_hours"], 2)
            finally:
                store.close()
                embedder.close()


if __name__ == "__main__":
    unittest.main()
