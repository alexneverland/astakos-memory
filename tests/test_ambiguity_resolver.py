"""Regression tests for provider-neutral, bounded LLM ambiguity resolution (100% synthetic data)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
from typing import Any, Dict, List
import unittest
from unittest.mock import patch

from astakos_memory import AstakosMemoryProvider
from astakos_memory.ambiguity_resolver import (
    _AMBIGUITY_RESOLVER_SYSTEM_PROMPT,
    empty_ambiguity_telemetry,
)
from astakos_memory.authz import AccessContext, canonical_profile_id
from astakos_memory.curator import (
    AstakosCurator,
    CuratorConfig,
    _extract_usage_tokens,
    invoke_hermes_aux_llm,
)
from astakos_memory.diagnostics import collect_unified_diagnostics
from astakos_memory.embedder import HashEmbedder
from astakos_memory.followup import competing_pending_followups
from astakos_memory.reminder_context import ReminderReference
from astakos_memory.store import AstakosStore, SCHEMA_VERSION
from scripts.install_plugin import PLUGIN_FILES

OWNER = "owner-amb-synth"
OTHER_OWNER = "owner-other-amb"
TG_ACTOR = "801234"
DESK_ACTOR = "desk-amb"
TG_GSK = f"agent:main:telegram:dm:{TG_ACTOR}"
DESK_GSK = f"agent:main:desktop:dm:{DESK_ACTOR}"
LINKS = {
    "desktop": {DESK_ACTOR: OWNER, "other-desk": OTHER_OWNER},
    "local": {DESK_ACTOR: OWNER},
    "telegram": {TG_ACTOR: OWNER},
}


class _DualStageLLM:
    """Routes primary curator calls and second-stage resolver calls independently."""

    def __init__(self, primary_fn, resolver_fn=None) -> None:
        self.primary_fn = primary_fn
        self.resolver_fn = resolver_fn
        self.calls: List[Dict[str, str]] = []

    def __call__(self, system_prompt: str, user_prompt: str) -> str | None:
        is_resolver = system_prompt == _AMBIGUITY_RESOLVER_SYSTEM_PROMPT
        self.calls.append({
            "stage": "resolver" if is_resolver else "primary",
            "system": system_prompt,
            "user": user_prompt,
        })
        if is_resolver:
            if self.resolver_fn is None:
                raise AssertionError("Unexpected ambiguity resolver invocation")
            return self.resolver_fn(system_prompt, user_prompt)
        return self.primary_fn(system_prompt, user_prompt)

    @property
    def primary_calls(self) -> List[Dict[str, str]]:
        return [c for c in self.calls if c["stage"] == "primary"]

    @property
    def resolver_calls(self) -> List[Dict[str, str]]:
        return [c for c in self.calls if c["stage"] == "resolver"]


def _snapshot_states(store: AstakosStore, ctx: AccessContext) -> Dict[str, tuple[int, str]]:
    out: Dict[str, tuple[int, str]] = {}
    for f in store.list_active(ctx=ctx):
        fu = (f.get("structured_value") or {}).get("followup_v1") or {}
        out[f["id"]] = (int(f["revision"]), str(fu.get("status") or ""))
    return out


class AmbiguityResolverTests(unittest.TestCase):
    NOW = datetime(2026, 12, 30, 16, 30, 0, tzinfo=timezone.utc)

    def _seed_env(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        home = Path(td.name).resolve()
        mem_dir = home / "astakos_memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "owner-links.json").write_text(json.dumps(LINKS), encoding="utf-8")
        prof = canonical_profile_id(home)
        desk_ctx = AccessContext(
            profile_id=prof, user_id=OWNER, session_id="s-desk",
            gateway_session_key=DESK_GSK, origin_channel="desktop", verified_channel="desktop",
        )
        tg_ctx = AccessContext(
            profile_id=prof, user_id=OWNER, session_id="s-tg",
            gateway_session_key=TG_GSK, origin_channel="telegram", verified_channel="telegram",
        )
        other_ctx = AccessContext(
            profile_id=prof, user_id=OTHER_OWNER, session_id="s-other",
            gateway_session_key="agent:main:desktop:dm:other-desk", origin_channel="desktop", verified_channel="desktop",
        )
        store = AstakosStore(mem_dir / "astakos_memory.db", HashEmbedder(), profile_id=prof, date_order="dmy")
        self.addCleanup(store.close)
        ids: Dict[str, str] = {}

        def add(key: str, content: str, *, entity: str = "", attr: str = "", cat: str = "task",
                st: str = "pending", resp: str = "owner", ep: str, start_at: str | None = None,
                due_at: str | None = None, title: str = "", days_ago: int = 7,
                vis: str = "user_private", ch: str | None = None, ctx: AccessContext = desk_ctx) -> str:
            fv: Dict[str, Any] = {"category": cat, "status": st, "responsibility": resp, "episode_key": ep}
            if start_at:
                fv["start_at"] = start_at
            if due_at:
                fv["due_at"] = due_at
            if title:
                fv["notification_title"] = title
            res = store.add_fact(
                content, ctx=ctx, entity=entity, attribute=attr,
                memory_type="fact", visibility=vis, applicable_channel=ch,
                verification_state="user_confirmed", structured_value={"followup_v1": fv},
                now=self.NOW - timedelta(days=days_ago),
            )
            ids[key] = res["id"]
            return res["id"]

        # Greek subset-overlap pair mirroring production regression (pickup tokens subset of cash tokens).
        add(
            "stools_pickup",
            "Τα σκαμπό της κουζίνας έχουν φτάσει και ο χρήστης θα τα παραλάβει το πρωί της 2026-12-24.",
            entity="σκαμπό κουζίνας", attr="παραλαβή", cat="task", st="scheduled",
            ep="kitchen-stools-pickup-24", start_at="2026-12-24", title="Παραλαβή σκαμπό κουζίνας",
        )
        add(
            "stools_cash",
            "Ο χρήστης πρέπει να κάνει ανάληψη μετρητών γυρνώντας από τη δουλειά στις 2026-12-23, για την πρωινή παραλαβή των σκαμπό της κουζίνας στις 2026-12-24.",
            entity="σκαμπό κουζίνας", attr="ανάληψη μετρητών για την παραλαβή", cat="task", st="pending",
            ep="cash-for-kitchen-stools-24", start_at="2026-12-23", due_at="2026-12-24",
            title="Μετρητά για τα σκαμπό κουζίνας",
        )
        # Empty-entity tasks that also surface in lexical fallback.
        add("art_list", "Λίστα αγορών για ζωγραφική: μπλοκ ακουαρέλας και πινέλα.", entity="", attr="", ep="art-list", days_ago=16)
        add("car_search", "Αναζήτηση μεταχειρισμένου οικογενειακού αυτοκινήτου.", entity="", attr="", ep="car-search", days_ago=14)
        # English equivalent subset-overlap pair (pickup vs cash withdrawal for a desk lamp).
        add(
            "lamp_pickup",
            "The desk lamp has arrived and the owner will pick it up on 2026-12-24 morning.",
            entity="desk lamp", attr="pickup", cat="task", st="scheduled",
            ep="desk-lamp-pickup-24", start_at="2026-12-24", title="Pick up desk lamp",
        )
        add(
            "lamp_cash",
            "The owner needs to withdraw cash on 2026-12-23 for the morning pickup of the desk lamp on 2026-12-24.",
            entity="desk lamp", attr="cash withdrawal for pickup", cat="task", st="pending",
            ep="desk-lamp-cash-24", start_at="2026-12-23", due_at="2026-12-24",
            title="Cash for desk lamp pickup",
        )
        # Genuine ambiguity pair (two similar shifts on same entity).
        add("shift_am", "Maya works the morning shift at the clinic.", entity="Maya", attr="shift", cat="commitment", st="scheduled", ep="maya-shift-am", start_at="2026-12-28")
        add("shift_pm", "Maya works the evening shift at the clinic.", entity="Maya", attr="shift", cat="commitment", st="scheduled", ep="maya-shift-pm", start_at="2026-12-28")
        # Independent unambiguous follow-up.
        add("parcel", "Pick up courier parcel for Nick.", entity="Nick", attr="parcel", cat="delivery", st="in_transit", ep="nick-parcel-30", days_ago=2)
        # Unrelated filler facts to simulate realistic crowded context.
        for idx in range(8):
            add(f"filler_{idx}", f"Pending item number {idx} for unrelated household task {idx}.", entity=f"Item{idx}", ep=f"filler-{idx}", days_ago=idx + 1)
        # Agent-owned task (never competes with owner-facing items).
        add("agent_job", "Agent should check backup status.", entity="σκαμπό κουζίνας", cat="task", st="pending", resp="agent", ep="agent-job-1", days_ago=1)
        # Foreign owner & channel-restricted items.
        add("foreign_stool", "Παραλαβή σκαμπό κουζίνας άλλου χρήστη.", entity="σκαμπό κουζίνας", attr="παραλαβή", ep="foreign-stool", ctx=other_ctx)
        add("tg_only", "Telegram-only reminder about desk lamp pickup.", entity="desk lamp", attr="pickup", ep="tg-only-lamp", ch="telegram", ctx=tg_ctx)

        return home, prof, desk_ctx, tg_ctx, other_ctx, store, ids

    def _pickup_update_op(self, tid: str, *, entity: str, ep: str, content: str) -> Dict[str, Any]:
        return {
            "action": "UPDATE",
            "replaces_id": tid,
            "content": content,
            "entity": entity,
            "attribute": "παραλαβή" if entity == "σκαμπό κουζίνας" else "pickup",
            "memory_type": "fact",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "task", "status": "completed", "responsibility": "owner", "episode_key": ep}},
        }

    def test_greek_pickup_vs_cash_regression_resolves_only_pickup(self) -> None:
        _home, _prof, desk_ctx, _tg, _oth, store, ids = self._seed_env()
        before = _snapshot_states(store, desk_ctx)
        msg = "Τα σκαμπό της κουζίνας που περίμενα να παραλάβω τα παρέλαβα κανονικά, τα έχουμε ήδη στο σπίτι."
        # Verify deterministic baseline truly hits ambiguity (>=2 competing, incl. cash withdrawal).
        target = store._active_fact_by_id(ids["stools_pickup"], desk_ctx, now=self.NOW)
        all_pend = store.list_active_pending_followups(desk_ctx, now=self.NOW, limit=None, include_acknowledged=True)
        comp = competing_pending_followups(target, all_pend, owner_text=msg, full_owner_text=msg, now=self.NOW, date_order="dmy")
        self.assertGreaterEqual(len(comp), 2)
        self.assertIn(ids["stools_cash"], {c["id"] for c in comp})

        llm = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [
                self._pickup_update_op(
                    ids["stools_pickup"], entity="σκαμπό κουζίνας",
                    ep="kitchen-stools-pickup-24", content="Τα σκαμπό της κουζίνας παραλήφθηκαν και είναι στο σπίτι.",
                )
            ]}),
            resolver_fn=lambda _s, u: json.dumps({"decisions": [{
                "proposal_index": 0,
                "decision": "resolve",
                "target_id": ids["stools_pickup"],
                "evidence_span": "τα παρέλαβα κανονικά, τα έχουμε ήδη στο σπίτι",
            }]}),
        )
        cur = AstakosCurator(store, llm_fn=llm)
        res = cur.curate_turn(msg, "SECRET_ASSISTANT_REPLY_SHOULD_NOT_LEAK", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(res["outcome"], "ok_write", res)
        self.assertEqual(res["ops_applied"], 1)
        self.assertEqual(res["llm_calls"], 2)
        self.assertEqual(res["additional_llm_calls"], 1)
        self.assertEqual(len(llm.primary_calls), 1)
        self.assertEqual(len(llm.resolver_calls), 1)

        # Prompt hygiene: resolver never saw assistant reply, unrelated filler, or domain examples.
        r_prompt = llm.resolver_calls[0]["user"]
        self.assertNotIn("SECRET_ASSISTANT_REPLY_SHOULD_NOT_LEAK", r_prompt)
        self.assertNotIn("unrelated household task", r_prompt)
        self.assertNotIn("σκαμπό", llm.resolver_calls[0]["system"])
        self.assertNotIn("kitchen stools", llm.resolver_calls[0]["system"].lower())
        self.assertNotIn("παρέλαβα", llm.resolver_calls[0]["system"])

        after = _snapshot_states(store, desk_ctx)
        self.assertNotIn(ids["stools_pickup"], after)
        self.assertEqual(after[ids["stools_cash"]], before[ids["stools_cash"]])
        for k, v in before.items():
            if k != ids["stools_pickup"]:
                self.assertEqual(after[k], v)

        # Replaying the already-completed turn cannot double-update or escalate again.
        replay = cur.curate_turn(msg, "OK", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(replay["additional_llm_calls"], 0)
        self.assertEqual(replay["ops_applied"], 0)
        self.assertEqual(len(llm.resolver_calls), 1)

    def test_indirect_completion_mixed_with_add_vs_add_only_miss(self) -> None:
        _home, _prof, desk_ctx, _tg, _oth, store, ids = self._seed_env()
        msg = "Τα σκαμπό της κουζίνας που φέραμε μας βόλεψαν πάρα πολύ, φτάνει και ο Αλέξανδρος στον πάγκο."

        # Case A: primary emits ADD(lesson) only -> zero escalation (no extra call on ADD/NOOP).
        llm_add_only = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [{
                "action": "ADD", "memory_type": "procedure", "attribute": "learned_lesson",
                "slot_key": "lesson.stools-counter-height", "entity": "σκαμπό κουζίνας",
                "verification_state": "user_confirmed",
                "lesson_evidence": "Τα σκαμπό της κουζίνας που φέραμε μας βόλεψαν πάρα πολύ",
                "content": "Τα σκαμπό κουζίνας βοηθούν ώστε ο Αλέξανδρος να φτάνει στον πάγκο.",
            }]}),
        )
        res_a = AstakosCurator(store, llm_fn=llm_add_only).curate_turn(msg, "Nice!", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(res_a["llm_calls"], 1)
        self.assertEqual(res_a["additional_llm_calls"], 0)
        self.assertEqual(len(llm_add_only.resolver_calls), 0)

        # Case B: primary emits ADD(fact) + UPDATE(pickup) -> 1 resolver call resolves pickup & keeps ADD.
        llm_mixed = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [
                {
                    "action": "ADD", "memory_type": "fact", "entity": "σκαμπό κουζίνας",
                    "attribute": "χρήση", "verification_state": "user_confirmed",
                    "content": "Τα σκαμπό της κουζίνας είναι ήδη σε χρήση και βολεύουν στον πάγκο.",
                },
                self._pickup_update_op(
                    ids["stools_pickup"], entity="σκαμπό κουζίνας",
                    ep="kitchen-stools-pickup-24", content="Τα σκαμπό της κουζίνας παραλήφθηκαν και χρησιμοποιούνται.",
                ),
            ]}),
            resolver_fn=lambda _s, _u: json.dumps({"decisions": [{
                "proposal_index": 0, "decision": "resolve", "target_id": ids["stools_pickup"],
                "evidence_span": "Τα σκαμπό της κουζίνας που φέραμε",
            }]}),
        )
        res_b = AstakosCurator(store, llm_fn=llm_mixed).curate_turn(msg, "Nice!", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(res_b["outcome"], "ok_write", res_b)
        self.assertEqual(res_b["ops_applied"], 2, res_b)
        self.assertEqual(res_b["additional_llm_calls"], 1)
        self.assertEqual(len(llm_mixed.resolver_calls), 1)
        after = _snapshot_states(store, desk_ctx)
        self.assertNotIn(ids["stools_pickup"], after)
        self.assertIn(ids["stools_cash"], after)

    def test_english_and_multi_completion_single_batched_resolver_call(self) -> None:
        _home, _prof, desk_ctx, _tg, _oth, store, ids = self._seed_env()
        # 1) Clear non-competing pair -> zero extra calls.
        msg_clear = "I picked up Nick's parcel today and everything is fine."
        llm_clear = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [{
                "action": "UPDATE", "replaces_id": ids["parcel"],
                "content": "Courier parcel for Nick picked up.", "entity": "Nick", "attribute": "parcel",
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "delivery", "status": "delivered", "responsibility": "owner", "episode_key": "nick-parcel-30"}},
            }]}),
        )
        r_clear = AstakosCurator(store, llm_fn=llm_clear).curate_turn(msg_clear, "OK", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_clear["outcome"], "ok_write", r_clear)
        self.assertEqual(r_clear["additional_llm_calls"], 0)

        # 2) Two sibling-ambiguous commitments in one message -> ONE batched resolver call.
        msg_two = "I picked up the desk lamp from the shop, and παρέλαβα τα σκαμπό της κουζίνας κανονικά."
        llm_two = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [
                self._pickup_update_op(ids["lamp_pickup"], entity="desk lamp", ep="desk-lamp-pickup-24", content="Picked up the desk lamp."),
                self._pickup_update_op(ids["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Picked up the kitchen stools."),
            ]}),
            resolver_fn=lambda _s, _u: json.dumps({"decisions": [
                {"proposal_index": 0, "decision": "resolve", "target_id": ids["lamp_pickup"], "evidence_span": "picked up the desk lamp from the shop"},
                {"proposal_index": 1, "decision": "resolve", "target_id": ids["stools_pickup"], "evidence_span": "παρέλαβα τα σκαμπό της κουζίνας κανονικά"},
            ]}),
        )
        r_two = AstakosCurator(store, llm_fn=llm_two).curate_turn(msg_two, "Great!", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_two["outcome"], "ok_write", r_two)
        self.assertEqual(r_two["ops_applied"], 2, r_two)
        self.assertEqual(r_two["llm_calls"], 2)
        self.assertEqual(r_two["additional_llm_calls"], 1)
        self.assertEqual(len(llm_two.resolver_calls), 1)
        after = _snapshot_states(store, desk_ctx)
        self.assertNotIn(ids["lamp_pickup"], after)
        self.assertNotIn(ids["stools_pickup"], after)
        self.assertIn(ids["lamp_cash"], after)
        self.assertIn(ids["stools_cash"], after)

    def test_overlapping_spans_and_duplicate_targets_fail_closed(self) -> None:
        _home, _prof, desk_ctx, _tg, _oth, store, ids = self._seed_env()
        msg = "I picked up the desk lamp and παρέλαβα τα σκαμπό της κουζίνας."
        # Overlapping spans must downgrade both to failed.
        llm_ov = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [
                self._pickup_update_op(ids["lamp_pickup"], entity="desk lamp", ep="desk-lamp-pickup-24", content="Picked up the desk lamp."),
                self._pickup_update_op(ids["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Picked up the kitchen stools."),
            ]}),
            resolver_fn=lambda _s, _u: json.dumps({"decisions": [
                {"proposal_index": 0, "decision": "resolve", "target_id": ids["lamp_pickup"], "evidence_span": "picked up the desk lamp and παρέλαβα"},
                {"proposal_index": 1, "decision": "resolve", "target_id": ids["stools_pickup"], "evidence_span": "and παρέλαβα τα σκαμπό της κουζίνας"},
            ]}),
        )
        res = AstakosCurator(store, llm_fn=llm_ov).curate_turn(msg, "OK", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(res["ops_applied"], 0, res)
        self.assertEqual(res["outcome"], "clarification_required", res)
        self.assertEqual(res["ambiguity_resolver"]["outcome"], "failed")
        self.assertEqual(res["ambiguity_resolver"]["detail"], "overlapping_evidence_spans")

    def test_genuine_ambiguity_bare_confirmation_and_abstention(self) -> None:
        _home, _prof, desk_ctx, _tg, _oth, store, ids = self._seed_env()
        # Bare short confirmation -> 0 extra LLM calls.
        llm_bare = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [{
                "action": "UPDATE", "replaces_id": ids["shift_am"], "content": "Shift done.",
                "entity": "Maya", "attribute": "shift", "memory_type": "fact",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "commitment", "status": "completed", "responsibility": "owner", "episode_key": "maya-shift-am"}},
            }]}),
        )
        r_bare = AstakosCurator(store, llm_fn=llm_bare).curate_turn(
            "Ναι έγινε", "OK", ctx=desk_ctx,
            previous_assistant_text="Did Maya finish her shift?", now=self.NOW,
        )
        self.assertEqual(r_bare["outcome"], "clarification_required")
        self.assertEqual(r_bare["additional_llm_calls"], 0)
        self.assertEqual(len(llm_bare.resolver_calls), 0)

        # Ambiguous substantive message -> resolver abstains -> clarification_required & telemetry recorded.
        llm_abs = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [{
                "action": "UPDATE", "replaces_id": ids["shift_am"], "content": "Maya finished her shift.",
                "entity": "Maya", "attribute": "shift", "memory_type": "fact",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": {"category": "commitment", "status": "completed", "responsibility": "owner", "episode_key": "maya-shift-am"}},
            }]}),
            resolver_fn=lambda _s, _u: json.dumps({"decisions": [{
                "proposal_index": 0, "decision": "abstain", "target_id": None, "evidence_span": None,
            }]}),
        )
        r_abs = AstakosCurator(store, llm_fn=llm_abs).curate_turn("Maya finished the shift at the clinic.", "OK", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(r_abs["outcome"], "clarification_required")
        self.assertEqual(r_abs["ops_applied"], 0)
        self.assertEqual(r_abs["additional_llm_calls"], 1)
        self.assertEqual(r_abs["ambiguity_resolver"]["outcome"], "abstained")
        tel = store.get_ambiguity_resolver_telemetry()
        self.assertEqual(tel["invocations"], 1)
        self.assertEqual(tel["outcomes"]["abstained"], 1)

    def test_consecutive_merged_advisory_vs_single_advisory_and_strict_binding(self) -> None:
        _home, _prof, _desk, tg_ctx, _oth, store, ids = self._seed_env()
        # 1) Single advisory reminder -> 0 extra LLM calls.
        single_ref = ReminderReference(
            fact_id=ids["stools_pickup"],
            revision=1,
            message="Παρέλαβες τα σκαμπό της κουζίνας;",
            strict_binding=False,
        )
        llm_single = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [
                self._pickup_update_op(ids["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Παραλήφθηκαν τα σκαμπό."),
            ]}),
        )
        r_single = AstakosCurator(store, llm_fn=llm_single).curate_turn(
            "Ναι το έκανα κανονικά.", "OK", ctx=tg_ctx, reminder_reference=single_ref, now=self.NOW,
        )
        self.assertEqual(r_single["outcome"], "ok_write", r_single)
        self.assertEqual(r_single["additional_llm_calls"], 0)

        # 2) Strict binding -> never escalates even if multiple candidates exist in store.
        strict_ref = ReminderReference(
            fact_id=ids["lamp_pickup"],
            revision=1,
            message="Picked up the desk lamp?",
            strict_binding=True,
        )
        llm_strict = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [
                self._pickup_update_op(ids["lamp_pickup"], entity="desk lamp", ep="desk-lamp-pickup-24", content="Picked up the desk lamp."),
            ]}),
        )
        r_strict = AstakosCurator(store, llm_fn=llm_strict).curate_turn(
            "Yes picked it up!", "OK", ctx=tg_ctx, reminder_reference=strict_ref, now=self.NOW,
        )
        self.assertEqual(r_strict["outcome"], "ok_write", r_strict)
        self.assertEqual(r_strict["additional_llm_calls"], 0)

        # 3) Merged consecutive advisory reminders -> disambiguates via 1 resolver call.
        _h2, _p2, _d2, tg2, _o2, store2, ids2 = self._seed_env()
        merged_ref = ReminderReference(
            fact_id=ids2["stools_pickup"],
            revision=1,
            additional_facts=((ids2["stools_cash"], 1),),
            message="Astakos · Παρέλαβες τα σκαμπό;\nAstakos · Έβγαλες μετρητά για τα σκαμπό;",
            member_texts=("Παρέλαβες τα σκαμπό;", "Έβγαλες μετρητά για τα σκαμπό;"),
            strict_binding=False,
        )
        llm_merged = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [
                self._pickup_update_op(ids2["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Τα σκαμπό παραλήφθηκαν."),
            ]}),
            resolver_fn=lambda _s, u: (
                self.assertIn("untrusted_recent_reminders", u)
                or json.dumps({"decisions": [{
                    "proposal_index": 0, "decision": "resolve", "target_id": ids2["stools_pickup"],
                    "evidence_span": "τα σκαμπό τα παρέλαβα ήδη",
                }]})
            ),
        )
        r_merged = AstakosCurator(store2, llm_fn=llm_merged).curate_turn(
            "τα σκαμπό τα παρέλαβα ήδη στο σπίτι", "OK", ctx=tg2, reminder_reference=merged_ref, now=self.NOW,
        )
        self.assertEqual(r_merged["outcome"], "ok_write", r_merged)
        self.assertEqual(r_merged["additional_llm_calls"], 1)
        after2 = _snapshot_states(store2, tg2)
        self.assertNotIn(ids2["stools_pickup"], after2)
        self.assertIn(ids2["stools_cash"], after2)

    def test_hard_safety_guards_never_escalate_or_get_overridden(self) -> None:
        _home, _prof, desk_ctx, _tg, other_ctx, store, ids = self._seed_env()
        # 1) Conflicting explicit calendar date -> 0 extra LLM calls.
        llm_date = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [
                self._pickup_update_op(ids["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Picked up stools."),
            ]}),
        )
        r_date = AstakosCurator(store, llm_fn=llm_date).curate_turn(
            "Παρέλαβα τα σκαμπό της κουζίνας στις 10/11/2025.", "OK", ctx=desk_ctx, now=self.NOW,
        )
        self.assertEqual(r_date["outcome"], "invalid_schema", r_date)
        self.assertEqual(r_date["results"][0]["reason"], "conflicting_completion_date")
        self.assertEqual(r_date["additional_llm_calls"], 0)

        # 2) Foreign owner / unauthorized target -> 0 extra calls.
        llm_auth = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [
                self._pickup_update_op(ids["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Picked up."),
            ]}),
        )
        r_auth = AstakosCurator(store, llm_fn=llm_auth).curate_turn(
            "Παρέλαβα τα σκαμπό της κουζίνας.", "OK", ctx=other_ctx, now=self.NOW,
        )
        self.assertEqual(r_auth["additional_llm_calls"], 0)
        self.assertEqual(r_auth["ops_applied"], 0)

        # 3) Bot turn -> 0 extra calls.
        bot_ctx = AccessContext(
            profile_id=desk_ctx.profile_id, user_id="bot:helper", session_id="s-bot",
            origin_channel="desktop", verified_channel="desktop",
        )
        r_bot = AstakosCurator(store, llm_fn=llm_auth).curate_turn(
            "Παρέλαβα τα σκαμπό της κουζίνας.", "OK", ctx=bot_ctx, now=self.NOW,
        )
        self.assertEqual(r_bot["additional_llm_calls"], 0)

        # 4) Secret / private text -> 0 extra calls.
        r_sec = AstakosCurator(store, llm_fn=llm_auth).curate_turn(
            "Παρέλαβα τα σκαμπό token=sk-1234567890abcdefghijklmnop", "OK", ctx=desk_ctx, now=self.NOW,
        )
        self.assertEqual(r_sec["outcome"], "blocked_secret")
        self.assertEqual(r_sec["additional_llm_calls"], 0)

        # 5) Resolver returning wrong target_id (mismatch) or unauthorized target_id -> fail closed.
        for bad_tid, expected_detail in (
            (ids["stools_cash"], "target_mismatch"),
            (ids["foreign_stool"], "unauthorized_target_id"),
        ):
            llm_bad = _DualStageLLM(
                primary_fn=lambda _s, _u: json.dumps({"ops": [
                    self._pickup_update_op(ids["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Picked up stools."),
                ]}),
                resolver_fn=lambda _s, _u, t=bad_tid: json.dumps({"decisions": [{
                    "proposal_index": 0, "decision": "resolve", "target_id": t,
                    "evidence_span": "τα παρέλαβα κανονικά",
                }]}),
            )
            rb = AstakosCurator(store, llm_fn=llm_bad).curate_turn(
                "Τα σκαμπό της κουζίνας τα παρέλαβα κανονικά.", "OK", ctx=desk_ctx, now=self.NOW,
            )
            self.assertEqual(rb["ops_applied"], 0, rb)
            self.assertEqual(rb["outcome"], "clarification_required", rb)
            self.assertEqual(rb["ambiguity_resolver"]["detail"], expected_detail)

    def test_routine_chat_noop_has_zero_additional_calls(self) -> None:
        _home, _prof, desk_ctx, _tg, _oth, store, _ids = self._seed_env()
        llm = _DualStageLLM(primary_fn=lambda _s, _u: json.dumps({"ops": []}))
        res = AstakosCurator(store, llm_fn=llm).curate_turn("Τι ωραία μέρα σήμερα για βόλτα!", "Πράγματι!", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(res["outcome"], "ok_noop")
        self.assertEqual(res["llm_calls"], 1)
        self.assertEqual(res["additional_llm_calls"], 0)
        self.assertEqual(len(llm.resolver_calls), 0)

    def test_resolver_malformed_and_failure_modes_fail_closed(self) -> None:
        _home, _prof, desk_ctx, _tg, _oth, store, ids = self._seed_env()
        msg = "Τα σκαμπό της κουζίνας τα παρέλαβα κανονικά, είναι σπίτι."
        bad_outputs = [
            ("timeout", TimeoutError("request timed out")),
            ("quota_exhausted", RuntimeError("insufficient_quota")),
            ("invalid_json", "not json at all"),
            ("invalid_json", '{"decisions": [], "decisions": []}'),
            ("invalid_decision_count", json.dumps({"decisions": []})),
            ("invalid_decision_keys", json.dumps({"decisions": [{"proposal_index": 0, "decision": "abstain", "target_id": None, "evidence_span": None, "extra": 1}]})),
            ("ungrounded_evidence", json.dumps({"decisions": [{"proposal_index": 0, "decision": "resolve", "target_id": ids["stools_pickup"], "evidence_span": "fabricated quote not in message"}]})),
            ("ungrounded_evidence", json.dumps({"decisions": [{"proposal_index": 0, "decision": "resolve", "target_id": ids["stools_pickup"], "evidence_span": "ναι έγινε"}]})),
            ("blocked_secret", json.dumps({"decisions": [{"proposal_index": 0, "decision": "resolve", "target_id": ids["stools_pickup"], "evidence_span": "sk-1234567890abcdefghijklmnop"}]})),
        ]
        for expected_detail, bad_val in bad_outputs:
            if isinstance(bad_val, Exception):
                def _rf(_s, _u, exc=bad_val):
                    raise exc
            else:
                def _rf(_s, _u, txt=bad_val):
                    return txt
            llm = _DualStageLLM(
                primary_fn=lambda _s, _u: json.dumps({"ops": [
                    self._pickup_update_op(ids["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Picked up stools."),
                ]}),
                resolver_fn=_rf,
            )
            res = AstakosCurator(store, llm_fn=llm).curate_turn(msg, "OK", ctx=desk_ctx, now=self.NOW)
            self.assertEqual(res["ops_applied"], 0, (expected_detail, res))
            self.assertEqual(res["outcome"], "clarification_required", (expected_detail, res))
            self.assertEqual(res["additional_llm_calls"], 1)
            self.assertEqual(res["ambiguity_resolver"]["detail"], expected_detail, (expected_detail, res))

    def test_resolver_uses_max_retries_zero_and_exact_configured_provider(self) -> None:
        _home, _prof, desk_ctx, _tg, _oth, store, ids = self._seed_env()
        seen_calls: List[Dict[str, Any]] = []

        def _fake_invoke(sys_prompt: str, usr_prompt: str, *, config=None, max_tokens=1200):
            seen_calls.append({"sys": sys_prompt, "cfg": config, "max_tokens": max_tokens})
            if sys_prompt == _AMBIGUITY_RESOLVER_SYSTEM_PROMPT:
                return None, {"outcome": "timeout", "provider": "my-prov", "model": "my-mod", "latency_ms": 12.3}
            return json.dumps({"ops": [
                self._pickup_update_op(ids["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Picked up stools."),
            ]}), {"outcome": "ok", "provider": "my-prov", "model": "my-mod", "latency_ms": 40.0, "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130}}

        cfg = CuratorConfig(provider="my-prov", model="my-mod", allow_fallback=False, max_retries=2)
        with patch("astakos_memory.curator.invoke_hermes_aux_llm", side_effect=_fake_invoke):
            res = AstakosCurator(store, config=cfg).curate_turn(
                "Τα σκαμπό της κουζίνας τα παρέλαβα κανονικά.", "OK", ctx=desk_ctx, now=self.NOW,
            )
        self.assertEqual(len(seen_calls), 2)
        self.assertEqual(seen_calls[0]["cfg"].provider, "my-prov")
        self.assertEqual(seen_calls[1]["cfg"].provider, "my-prov")
        self.assertEqual(seen_calls[1]["cfg"].model, "my-mod")
        self.assertFalse(seen_calls[1]["cfg"].allow_fallback)
        self.assertEqual(seen_calls[1]["cfg"].max_retries, 0)
        self.assertLessEqual(seen_calls[1]["max_tokens"], 500)
        self.assertEqual(res["curator_usage"]["total_tokens"], 130)
        self.assertEqual(res["outcome"], "clarification_required")

    def test_concurrent_revision_and_new_competitor_during_resolver_window_fail_closed(self) -> None:
        # 1) Target revised concurrently during resolver network_window (no fence) -> stale_revision.
        _home, _prof, desk_ctx, _tg, _oth, store, ids = self._seed_env()
        call_n = {"n": 0}

        @contextmanager
        def _mutate_target_on_second_window():
            call_n["n"] += 1
            if call_n["n"] == 2:
                store.update_fact(
                    "Τα σκαμπό της κουζίνας αναμένεται να φτάσουν αργότερα.",
                    ctx=desk_ctx, replaces_id=ids["stools_pickup"], expected_revision=1,
                    entity="σκαμπό κουζίνας", attribute="παραλαβή", memory_type="fact",
                    verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "task", "status": "scheduled", "responsibility": "owner", "episode_key": "kitchen-stools-pickup-24"}},
                    now=self.NOW,
                )
            yield

        llm = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [
                self._pickup_update_op(ids["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Picked up."),
            ]}),
            resolver_fn=lambda _s, _u: json.dumps({"decisions": [{
                "proposal_index": 0, "decision": "resolve", "target_id": ids["stools_pickup"],
                "evidence_span": "τα παρέλαβα κανονικά",
            }]}),
        )
        res = AstakosCurator(store, llm_fn=llm).curate_turn(
            "Τα σκαμπό της κουζίνας τα παρέλαβα κανονικά.", "OK",
            ctx=desk_ctx, now=self.NOW, network_window=_mutate_target_on_second_window,
        )
        self.assertEqual(res["outcome"], "stale_revision", res)
        self.assertEqual(res["ops_applied"], 0)
        self.assertTrue(res["ambiguity_resolver"].get("commit_stale"))

        # 2) Brand-new competing sibling inserted during resolver window -> stale_revision.
        _h2, _p2, desk2, _t2, _o2, store2, ids2 = self._seed_env()
        n2 = {"n": 0}

        @contextmanager
        def _insert_competitor_on_second_window():
            n2["n"] += 1
            if n2["n"] == 2:
                store2.add_fact(
                    "Παραλαβή δεύτερου σετ σκαμπό κουζίνας.",
                    ctx=desk2, entity="σκαμπό κουζίνας", attribute="παραλαβή",
                    memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                    structured_value={"followup_v1": {"category": "task", "status": "scheduled", "responsibility": "owner", "episode_key": "kitchen-stools-pickup-2"}},
                    now=self.NOW,
                )
            yield

        llm2 = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [
                self._pickup_update_op(ids2["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Picked up."),
            ]}),
            resolver_fn=lambda _s, _u: json.dumps({"decisions": [{
                "proposal_index": 0, "decision": "resolve", "target_id": ids2["stools_pickup"],
                "evidence_span": "τα παρέλαβα κανονικά",
            }]}),
        )
        res2 = AstakosCurator(store2, llm_fn=llm2).curate_turn(
            "Τα σκαμπό της κουζίνας τα παρέλαβα κανονικά.", "OK",
            ctx=desk2, now=self.NOW, network_window=_insert_competitor_on_second_window,
        )
        self.assertEqual(res2["outcome"], "stale_revision", res2)
        self.assertEqual(res2["ops_applied"], 0)

    def test_provider_sync_turn_concurrent_write_causes_zero_partial_writes(self) -> None:
        home, prof, desk_ctx, _tg, _oth, seed_store, ids = self._seed_env()
        seed_store.close()

        def _primary(_s: str, _u: str) -> str:
            return json.dumps({"ops": [
                {"action": "ADD", "memory_type": "fact", "entity": "σκαμπό κουζίνας", "attribute": "χρώμα", "verification_state": "user_confirmed", "content": "Τα σκαμπό είναι ξύλινα."},
                self._pickup_update_op(ids["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Picked up."),
            ]})

        prov = AstakosMemoryProvider()
        self.addCleanup(prov.shutdown)

        def _resolver(_s: str, _u: str) -> str:
            # Simulate concurrent manual memory write during resolver inference.
            prov._store.add_fact("Concurrent independent preference.", ctx=desk_ctx, entity="Owner", attribute="note", memory_type="preference", visibility="user_private", verification_state="user_confirmed", now=self.NOW)
            return json.dumps({"decisions": [{
                "proposal_index": 0, "decision": "resolve", "target_id": ids["stools_pickup"],
                "evidence_span": "τα παρέλαβα κανονικά",
            }]})

        llm = _DualStageLLM(primary_fn=_primary, resolver_fn=_resolver)
        prov.initialize(
            session_id="s-desk", hermes_home=str(home), platform="desktop",
            gateway_session_key=DESK_GSK, embedder=HashEmbedder(), llm_fn=llm,
        )
        prov.on_turn_start(1, "Τα σκαμπό της κουζίνας τα παρέλαβα κανονικά.", author_id=DESK_ACTOR, platform="desktop", caller_gsk=DESK_GSK)
        prov.sync_turn("Τα σκαμπό της κουζίνας τα παρέλαβα κανονικά.", "OK", session_id="s-desk")

        # Neither the ADD ("ξύλινα") nor the UPDATE (pickup) should have committed.
        active = prov._store.list_active(ctx=desk_ctx)
        self.assertFalse(any("ξύλινα" in f["content"] for f in active))
        self.assertTrue(any(f["id"] == ids["stools_pickup"] for f in active))
        self.assertTrue(any("Concurrent independent" in f["content"] for f in active))

    def test_telemetry_diagnostics_schema_and_installer_completeness(self) -> None:
        home, _prof, desk_ctx, _tg, _oth, store, _ids = self._seed_env()
        self.assertEqual(SCHEMA_VERSION, 3)
        self.assertIn("ambiguity_resolver.py", PLUGIN_FILES)
        self.assertEqual(_extract_usage_tokens(SimpleNamespace(usage=SimpleNamespace(prompt_tokens=11, completion_tokens=5, total_tokens=16))), {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16})
        self.assertEqual(_extract_usage_tokens(SimpleNamespace(usage=SimpleNamespace(input_tokens=7, output_tokens=3))), {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10})
        self.assertIsNone(_extract_usage_tokens(SimpleNamespace()))

        store.record_ambiguity_resolver_metric(
            outcome="resolved", detail="resolved", provider="openai-codex", model="gpt-test",
            latency_ms=125.5, usage={"prompt_tokens": 200, "completion_tokens": 45, "total_tokens": 245}, additional_llm_calls=1,
        )
        store.record_ambiguity_resolver_metric(
            outcome="abstained", detail="abstained", provider="openai-codex", model="gpt-test",
            latency_ms=84.5, usage=None, additional_llm_calls=1,
        )
        diag = store.get_diagnostics(ctx=desk_ctx, now=self.NOW)
        tel = diag["ambiguity_resolver"]
        self.assertEqual(tel["invocations"], 2)
        self.assertEqual(tel["outcomes"]["resolved"], 1)
        self.assertEqual(tel["outcomes"]["abstained"], 1)
        self.assertEqual(tel["additional_llm_calls_total"], 2)
        self.assertEqual(tel["max_additional_calls_per_turn"], 1)
        self.assertEqual(tel["tokens"]["total_tokens"], 245)
        self.assertEqual(tel["tokens"]["measured_calls"], 1)
        self.assertEqual(tel["tokens"]["unmeasured_calls"], 1)
        self.assertEqual(tel["last_provider"], "openai-codex")
        self.assertEqual(tel["last_model"], "gpt-test")
        # Ensure unified diagnostics works both live and standalone read-only.
        live_uni = collect_unified_diagnostics(store=store, ctx=desk_ctx, hermes_home=home, now=self.NOW)
        self.assertEqual(live_uni["ecosystem"]["ambiguity_resolver"]["invocations"], 2)
        standalone_uni = collect_unified_diagnostics(hermes_home=home, now=self.NOW)
        self.assertEqual(standalone_uni["ecosystem"]["ambiguity_resolver"]["invocations"], 2)
        # Ensure zero private owner text leaked into schema_meta.
        raw_meta = store._conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'ambiguity_resolver_telemetry_json'"
        ).fetchone()[0]
        self.assertNotIn("σκαμπό", raw_meta)
        self.assertNotIn("Maya", raw_meta)
        self.assertEqual(empty_ambiguity_telemetry()["invocations"], 0)

    def test_candidate_selection_includes_same_entity_structural_and_fails_closed_on_overflow(self) -> None:
        _home, _prof, desk_ctx, _tg, _oth, store, ids = self._seed_env()
        # Add a same-entity different-category follow-up (Tier 3 structural competitor).
        diff_cat = store.add_fact(
            "Παράδοση απόδειξης για τα σκαμπό κουζίνας.",
            ctx=desk_ctx, entity="σκαμπό κουζίνας", attribute="απόδειξη",
            memory_type="fact", visibility="user_private", verification_state="user_confirmed",
            structured_value={"followup_v1": {"category": "delivery", "status": "pending", "responsibility": "owner", "episode_key": "stools-receipt-25"}},
            now=self.NOW - timedelta(days=5),
        )["id"]
        msg = "Τα σκαμπό της κουζίνας που περίμενα να παραλάβω τα παρέλαβα κανονικά, τα έχουμε ήδη στο σπίτι."
        captured_prompts: List[str] = []

        def _capture_resolver(_s: str, u: str) -> str:
            captured_prompts.append(u)
            return json.dumps({"decisions": [{
                "proposal_index": 0, "decision": "resolve", "target_id": ids["stools_pickup"],
                "evidence_span": "τα παρέλαβα κανονικά, τα έχουμε ήδη στο σπίτι",
            }]})

        llm = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [
                self._pickup_update_op(ids["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Picked up stools."),
            ]}),
            resolver_fn=_capture_resolver,
        )
        res = AstakosCurator(store, llm_fn=llm).curate_turn(msg, "OK", ctx=desk_ctx, now=self.NOW)
        self.assertEqual(res["outcome"], "ok_write", res)
        self.assertEqual(len(captured_prompts), 1)
        self.assertIn(ids["stools_cash"], captured_prompts[0])
        self.assertIn(diff_cat, captured_prompts[0])
        self.assertNotIn("unrelated household task", captured_prompts[0])

        # Overflow: >8 close siblings for the same entity/category/topic must fail closed (0 extra LLM calls).
        _h2, _p2, desk2, _t2, _o2, store2, ids2 = self._seed_env()
        for i in range(8):
            store2.add_fact(
                f"Επιπλέον παραλαβή σκαμπό κουζίνας #{i}.",
                ctx=desk2, entity="σκαμπό κουζίνας", attribute="παραλαβή",
                memory_type="fact", visibility="user_private", verification_state="user_confirmed",
                structured_value={"followup_v1": {"category": "task", "status": "scheduled", "responsibility": "owner", "episode_key": f"extra-stool-{i}"}},
                now=self.NOW - timedelta(days=i + 1),
            )
        llm_ov = _DualStageLLM(
            primary_fn=lambda _s, _u: json.dumps({"ops": [
                self._pickup_update_op(ids2["stools_pickup"], entity="σκαμπό κουζίνας", ep="kitchen-stools-pickup-24", content="Picked up stools."),
            ]}),
        )
        res_ov = AstakosCurator(store2, llm_fn=llm_ov).curate_turn(msg, "OK", ctx=desk2, now=self.NOW)
        self.assertEqual(res_ov["outcome"], "clarification_required", res_ov)
        self.assertEqual(res_ov["ops_applied"], 0)
        self.assertEqual(res_ov["additional_llm_calls"], 0)
        self.assertEqual(len(llm_ov.resolver_calls), 0)


if __name__ == "__main__":
    unittest.main()
