"""Offline unit, lifecycle, isolation, and Bridge M5 contract tests for curator followup_v1."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from astakos_memory.authz import AccessContext
from astakos_memory.curator import _CURATOR_SYSTEM_PROMPT, AstakosCurator, validate_curator_op
from astakos_memory.embedder import HashEmbedder
from astakos_memory.followup import (
    FOLLOWUP_CATEGORIES,
    FOLLOWUP_CATEGORY_ALIASES,
    clean_notification_question,
    project_followup_for_shortlist,
    reconcile_followup_patch,
    sanitize_followup_v1,
    sanitize_structured_value_for_curator,
)
from astakos_memory.store import AstakosStore

_ENV_BRIDGE_REPO = os.environ.get("ASTAKOS_BRIDGE_REPO", "").strip()
BRIDGE_ROOT = Path(_ENV_BRIDGE_REPO).expanduser() if _ENV_BRIDGE_REPO else None
BRIDGE_FIXTURE = (BRIDGE_ROOT / "tests" / "fixtures" / "m5_curator_benchmark.json") if BRIDGE_ROOT is not None else None


class CuratorFollowupV1Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "astakos.db"
        self.store = AstakosStore(self.db_path, HashEmbedder(), profile_id="test-prof")
        self.addCleanup(self.store.close)
        self.ctx = AccessContext(
            profile_id="test-prof",
            user_id="owner-1",
            session_id="s1",
            origin_channel="telegram",
            verified_channel="telegram",
        )

    def _now(self) -> datetime:
        from datetime import timedelta
        return datetime(2026, 12, 11, 12, 0, tzinfo=timezone(timedelta(hours=2)))

    def test_prompt_contract_and_single_llm_call_invariant(self) -> None:
        for term in ("followup_v1", "job_application", "confirmation", "delivery", "repair", "episode_key", "requires_preparation"):
            self.assertIn(term, _CURATOR_SYSTEM_PROMPT)
        self.assertIn('Eligible ADD and UPDATE MUST include "structured_value.followup_v1" alongside other structured fields', _CURATOR_SYSTEM_PROMPT)
        self.assertIn("or unconfirmed inferences.", _CURATOR_SYSTEM_PROMPT)
        # Keep the curator prompt compact after adding explicit responsibility (< 5900 chars).
        self.assertIn("ADD a new confirmed pending item about a protected event as a separate fact", _CURATOR_SYSTEM_PROMPT)
        self.assertIn("UPDATE that fact by its ID on changes, completion or cancellation", _CURATOR_SYSTEM_PROMPT)
        self.assertIn('On ADD and UPDATE use "memory_type":"fact" and omit "relation_type"', _CURATOR_SYSTEM_PROMPT)
        self.assertIn("Keep ALL stated anchors in one envelope", _CURATOR_SYSTEM_PROMPT)
        self.assertIn("never an ETA", _CURATOR_SYSTEM_PROMPT)
        self.assertIn("no parallel plain event unless independently needed", _CURATOR_SYSTEM_PROMPT)
        self.assertLess(len(_CURATOR_SYSTEM_PROMPT), 5900)

        calls = []

        def fake_llm(sys_p: str, usr_p: str) -> str:
            calls.append((sys_p, usr_p))
            return json.dumps({
                "ops": [{
                    "action": "ADD",
                    "content": "Περιμένω απάντηση από το γραφείο.",
                    "slot_key": "office.reply",
                    "entity": "Office",
                    "attribute": "status",
                    "memory_type": "fact",
                    "visibility": "user_private",
                    "verification_state": "user_confirmed",
                    "structured_value": {
                        "followup_v1": {
                            "category": "απάντηση",
                            "status": "σε αναμονή",
                            "episode_key": "office_reply_dec", "responsibility": "owner",
                        }
                    },
                }]
            }, ensure_ascii=False)

        curator = AstakosCurator(self.store, llm_fn=fake_llm)
        res = curator.curate_turn(
            "Περιμένω απάντηση από το γραφείο.",
            "Καταγράφηκε.",
            ctx=self.ctx,
            now=self._now(),
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(res["status"], "curated")
        self.assertEqual(res["ops_applied"], 1)
        active = self.store.list_active(ctx=self.ctx, now=self._now())
        self.assertEqual(len(active), 1)
        self.assertEqual(
            active[0]["structured_value"]["followup_v1"],
            {"category": "reply", "status": "σε_αναμονη", "episode_key": "office_reply_dec", "responsibility": "owner"},
        )

    def test_outcome_checkin_envelope_keeps_event_anchors_without_reminder(self) -> None:
        envelope = {
            "category": "outcome_checkin", "status": "pending", "responsibility": "owner",
            "episode_key": "workshop_outcome", "start_at": "2026-12-28",
            "notification_title": "Workshop", "notification_question": "How did the workshop go?",
        }
        self.assertEqual(sanitize_followup_v1(envelope), envelope)
        self.assertIsNone(sanitize_followup_v1({**envelope, "check_at": "2026-12-28T08:00:00Z"}))

    def test_notification_question_preserves_local_punctuation(self) -> None:
        for sample in ("¿Cómo fue la clase?", "كيف كان الدرس؟", "授業はどうでしたか？", "Πώς πήγε το μάθημα;"):
            self.assertEqual(clean_notification_question(sample), sample)
        self.assertIsNone(clean_notification_question("¿Cuál es tu API key?"))
        self.assertIsNone(clean_notification_question("Workshop ended at 9？"))
        self.assertIsNone(clean_notification_question("¿Cómo fue la clase\n?"))

    def test_outcome_checkin_capture_and_cross_channel_resolution(self) -> None:
        now = self._now()
        desktop = replace(self.ctx, session_id="s2", origin_channel="desktop", verified_channel="desktop")
        for index, (opening, question, closing) in enumerate((
            ("Έκλεισα το εργαστήριο κεραμικής.", "Πώς πήγε το εργαστήριο κεραμικής;", "Το εργαστήριο κεραμικής πήγε καλά."),
            ("Ekloisa to mathima fotografias.", "Pos pige to mathima fotografias?", "To mathima fotografias pige kala."),
            ("I booked the drawing workshop.", "How did the drawing workshop go?", "The drawing workshop went well."),
        )):
            with self.subTest(question=question):
                envelope = {"category": "outcome_checkin", "status": "pending", "responsibility": "owner",
                            "episode_key": f"workshop_{index}", "notification_question": question}
                op = {"action": "ADD", "content": opening, "memory_type": "fact",
                      "slot_key": f"workshop.{index}.outcome", "verification_state": "user_confirmed",
                      "structured_value": {"followup_v1": envelope}}
                replies = [op]
                calls = []

                def judge(*args):
                    calls.append(args)
                    return json.dumps({"ops": [replies.pop(0)]})

                curator = AstakosCurator(self.store, llm_fn=judge)
                added = curator.curate_turn(opening, "Acknowledged.", ctx=self.ctx, now=now, share_owner_channels=True)
                self.assertEqual(added["ops_applied"], 1, added)
                fact_id = added["results"][0]["id"]
                visible = {fact["id"]: fact for fact in self.store.list_active(ctx=desktop, now=now)}
                self.assertEqual(visible[fact_id]["visibility"], "user_private")
                self.assertEqual(visible[fact_id]["structured_value"]["followup_v1"]["notification_question"], question)
                replies.append({**op, "action": "UPDATE", "replaces_id": fact_id, "content": closing,
                                "structured_value": {"followup_v1": {**envelope, "status": "completed"}}})
                updated = curator.curate_turn(closing, "Acknowledged.", ctx=desktop, now=now, share_owner_channels=True)
                self.assertEqual(updated["ops_applied"], 1, updated)
                active = next(fact for fact in self.store.list_active(ctx=self.ctx, now=now)
                              if fact["slot_key"] == op["slot_key"])
                self.assertEqual(active["structured_value"]["followup_v1"]["status"], "completed")
                self.assertEqual(len(calls), 2)

    def test_outcome_checkin_cannot_widen_owner_scope(self) -> None:
        op = {"action": "ADD", "content": "I booked a drawing workshop.", "memory_type": "fact",
              "verification_state": "user_confirmed", "visibility": "global",
              "structured_value": {"followup_v1": {"category": "outcome_checkin", "status": "pending",
                                   "responsibility": "owner", "episode_key": "drawing_workshop"}}}
        curator = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps({"ops": [op]}))
        global_result = curator.curate_turn(op["content"], "Acknowledged.", ctx=self.ctx, now=self._now())
        self.assertEqual(global_result["results"][0]["reason"], "checkin_requires_private_scope")
        op.pop("visibility")
        session_result = curator.curate_turn(op["content"], "Acknowledged.", ctx=self.ctx, now=self._now(),
                                             default_scope="session")
        self.assertEqual(session_result["results"][0]["reason"], "checkin_requires_private_scope")
        self.assertEqual(self.store.list_active(ctx=self.ctx, now=self._now()), [])
        target = self.store.add_fact(op["content"], ctx=self.ctx, now=self._now(), visibility="global")
        op.update({"action": "UPDATE", "replaces_id": target["id"]})
        update_result = curator.curate_turn(op["content"], "Acknowledged.", ctx=self.ctx, now=self._now())
        self.assertEqual(update_result["results"][0]["reason"], "checkin_requires_private_scope")
        [fact] = self.store.list_active(ctx=self.ctx, now=self._now())
        self.assertFalse(fact["structured_value"])

    def test_outcome_checkin_does_not_inherit_session_only_event(self) -> None:
        now = self._now()
        content = "I booked a drawing workshop for 2026-12-13."
        event = self.store.add_fact(content, ctx=self.ctx, now=now, memory_type="event", visibility="session")
        op = {"action": "ADD", "content": content, "memory_type": "fact",
              "verification_state": "user_confirmed", "visibility": "user_private",
              "structured_value": {"followup_v1": {"category": "outcome_checkin", "status": "pending",
                                   "responsibility": "owner", "episode_key": "drawing_workshop"}}}
        curator = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps({"ops": [op]}))
        captured = curator.curate_turn(content, "Acknowledged.", ctx=self.ctx, now=now)
        self.assertEqual(captured["results"][0]["reason"], "checkin_requires_private_scope")
        self.assertEqual([fact["id"] for fact in self.store.list_active(ctx=self.ctx, now=now)], [event["id"]])

    def test_natural_question_stored_in_existing_curator_call(self) -> None:
        envelope = {"responsibility": "owner", "category": "task", "status": "pending", "episode_key": "test-watercolors",
                    "notification_title": "Painting supplies",
                    "notification_question": "Did you find the watercolors?"}
        calls = []
        def judge(*args):
            calls.append(args)
            return json.dumps({"ops": [{
                "action": "ADD", "content": "Need to check if we have watercolors.",
                "memory_type": "fact", "visibility": "user_private",
                "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": envelope},
            }]})
        result = AstakosCurator(self.store, llm_fn=judge).curate_turn(
            "I will check if we have watercolors.", "Check what you have first.",
            ctx=self.ctx, now=self._now(),
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["ops_applied"], 1, result)
        [fact] = self.store.list_active(ctx=self.ctx, now=self._now())
        self.assertEqual(fact["structured_value"]["followup_v1"], envelope)

    def test_pending_confirmation_add_keeps_calendar_metadata(self) -> None:
        envelope = {"responsibility": "owner", "category": "confirmation", "status": "pending"}
        calendar = {"approximate_time": "11:00", "date": "2026-12-12",
                    "status": "pending_confirmation", "timezone": "Europe/Athens"}
        text = "Αύριο γύρω στις 11 ίσως γίνει το μάθημα κεραμικής. Περιμένω επιβεβαίωση για τη μεταφορά."
        calls = []

        def judge(*args):
            calls.append(args)
            return json.dumps({"ops": [{
                "action": "ADD", "content": text, "memory_type": "temporary_state",
                "slot_key": "class.confirmation", "visibility": "user_private",
                "verification_state": "user_confirmed",
                "structured_value": {**calendar, "followup_v1": envelope},
            }]})

        result = AstakosCurator(self.store, llm_fn=judge).curate_turn(text, "Εκκρεμεί επιβεβαίωση.",
                                                                   ctx=self.ctx, now=self._now())
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["ops_applied"], 1, result)
        [fact] = self.store.list_active(ctx=self.ctx, now=self._now())
        self.assertEqual(fact["structured_value"], {**calendar, "followup_v1": envelope})

    def test_pending_update_persists_envelope_on_normal_path(self) -> None:
        initial = self.store.add_fact(
            "Η ομαδική μετακίνηση έχει κανονιστεί.", ctx=self.ctx, slot_key="trip.progress",
            visibility="user_private", structured_value={"tickets": "issued"}, now=self._now(),
        )
        text = "Η ομαδική μετακίνηση έχει κανονιστεί και περιμένω απάντηση για το σημείο συνάντησης."
        envelope = {"responsibility": "owner", "category": "reply", "status": "waiting_for_reply"}
        calls = []

        def judge(*args):
            calls.append(args)
            return json.dumps({"ops": [{
                "action": "UPDATE", "replaces_id": initial["id"], "content": text,
                "verification_state": "user_confirmed", "structured_value": {"followup_v1": envelope},
            }]})

        result = AstakosCurator(self.store, llm_fn=judge).curate_turn(text, "Η απάντηση εκκρεμεί.",
                                                                   ctx=self.ctx, now=self._now())
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["ops_applied"], 1, result)
        [fact] = self.store.list_active(ctx=self.ctx, now=self._now())
        self.assertEqual(fact["structured_value"], {"tickets": "issued", "followup_v1": envelope})

    def test_episode_content_only_update_discards_emitted_envelope(self) -> None:
        initial = self.store.add_fact(
            "A group outing is booked for 2026-12-13.", ctx=self.ctx,
            memory_type="event", visibility="user_private", now=self._now(),
        )
        content = "A group outing is booked for 2026-12-13. I am waiting for the host to confirm the meeting point."
        op = {
            "action": "UPDATE", "replaces_id": initial["id"], "content": content,
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "reply", "status": "waiting_for_reply"}},
        }
        validated, error = validate_curator_op(op, allowed_ids={initial["id"]}, user_text=content,
                                               allow_forget=False, existing_sv={})
        self.assertEqual(error, "")
        self.assertIn("followup_v1", validated["structured_value"])
        calls = []

        def judge(*args):
            calls.append(args)
            return json.dumps({"ops": [op]})

        result = AstakosCurator(self.store, llm_fn=judge).curate_turn(
            f"Update episode {initial['id']}: {content}", "The meeting point is still pending.",
            ctx=self.ctx, now=self._now(),
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["ops_applied"], 1, result)
        [fact] = self.store.list_active(ctx=self.ctx, now=self._now())
        self.assertEqual(fact["content"], content)
        self.assertEqual(fact["structured_value"], {})

    def test_related_pending_fact_has_its_own_lifecycle_and_owner(self) -> None:
        now = self._now()
        event = self.store.add_fact(
            "A workshop is booked for 2026-12-13.", ctx=self.ctx,
            memory_type="event", visibility="user_private", now=now,
        )
        envelope = {"responsibility": "owner", "category": "reply", "status": "waiting_for_reply",
                    "episode_key": "workshop_meeting_point", "start_at": "2026-12-13"}
        op = {"action": "ADD", "content": "I am waiting for the workshop host to confirm the meeting point.",
              "slot_key": "workshop.meeting_point_reply", "verification_state": "user_confirmed",
              "memory_type": "fact",
              "visibility": "user_private", "structured_value": {"followup_v1": envelope}}
        calls = []

        def judge(*args):
            calls.append(args)
            return json.dumps({"ops": [op]})

        curator = AstakosCurator(self.store, llm_fn=judge)

        def turn(text, ctx=self.ctx):
            before = len(calls)
            result = curator.curate_turn(text, "Understood.", ctx=ctx, now=now)
            self.assertEqual(len(calls), before + 1)
            return result

        for status, content in (
            ("waiting_for_reply", op["content"]),
            ("waiting_for_reply", "The host still owes me the workshop meeting point after my reminder."),
            ("confirmed", "The workshop host has now confirmed the meeting point."),
        ):
            op["content"] = content
            op["structured_value"] = {"followup_v1": {**envelope, "status": status}}
            result = turn(content)
            self.assertEqual(result["ops_applied"], 1, result)
            self.assertEqual(result["results"][0]["action"], op["action"])
            rows = {row["id"]: row for row in self.store.list_active(ctx=self.ctx, now=now)}
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[event["id"]]["revision"], 1)
            self.assertEqual(rows[event["id"]]["structured_value"], {})
            child_id = result["results"][0]["id"]
            self.assertNotEqual(child_id, event["id"])
            self.assertEqual(rows[child_id]["memory_type"], "fact")
            self.assertEqual(rows[child_id]["relation_type"], "")
            expected = {**envelope, "status": status}
            if status == "confirmed":
                expected["episode_anchors"] = {"start_at": expected.pop("start_at")}
            self.assertEqual(rows[child_id]["structured_value"]["followup_v1"], expected)
            op.update(action="UPDATE", replaces_id=child_id)

        other = replace(self.ctx, user_id="other-owner", session_id="s2")
        denied = turn("I cancelled the workshop meeting point confirmation.", ctx=other)
        self.assertEqual(denied["ops_applied"], 0)
        self.assertEqual(denied["results"][0]["reason"], "unauthorized_or_unknown_target_id")
        self.assertEqual(self.store.list_active(ctx=other, now=now), [])

    def test_plain_tool_memory_does_not_replace_lifecycle_target(self) -> None:
        now = self._now()
        text = "Waiting for a supplier reply about the workshop."
        envelope = {"category": "reply", "status": "waiting_for_reply",
                    "episode_key": "supplier_reply", "start_at": "2026-12-13"}
        plain = self.store.add_fact(text, ctx=self.ctx, now=now, source="tool",
                                    memory_type="temporary_state", visibility="user_private")
        tracked = self.store.add_fact(text, ctx=self.ctx, now=now, memory_type="fact",
                                      visibility="user_private", structured_value={"followup_v1": envelope})
        # The ordinary tool updates its own record first, as in the actual observed path.
        changed = "The supplier will reply before the workshop, on 2026-12-12 at 16:00. Check at 16:30."
        tool_result = self.store.update_fact(changed, ctx=self.ctx, now=now,
                                            replaces_id=plain["id"], source="tool")
        self.assertEqual(tool_result["status"], "updated", tool_result)
        updated_envelope = {**envelope, "check_at": "2026-12-12T16:30:00+02:00"}
        calls = []
        def judge(system, prompt):
            calls.append(prompt)
            self.assertIn("already recorded the change", system)
            self.assertLess(prompt.index(tracked["id"]), prompt.index(tool_result["id"]))
            return json.dumps({"ops": [{
                "action": "UPDATE", "replaces_id": tracked["id"], "content": changed,
                "memory_type": "fact", "verification_state": "user_confirmed",
                "structured_value": {"followup_v1": updated_envelope},
            }]})
        result = AstakosCurator(self.store, llm_fn=judge).curate_turn(
            changed, "Noted.", ctx=self.ctx, now=now)
        self.assertEqual(result["ops_applied"], 1, result)
        self.assertEqual(len(calls), 1)
        active = self.store.list_active(ctx=self.ctx, now=now)
        self.assertEqual(len(active), 2)
        managed = [r for r in active if "followup_v1" in r["structured_value"]]
        self.assertEqual(len(managed), 1)
        self.assertEqual(managed[0]["structured_value"]["followup_v1"], updated_envelope)

    def test_pending_lifecycle_does_not_infer_expiry_from_dated_prose(self) -> None:
        now = self._now()
        envelope = {"responsibility": "owner", "category": "reply", "status": "waiting_for_reply",
                    "episode_key": "supplier_reply", "check_at": "2026-12-15T16:30:00+02:00"}
        text = "The workshop was cancelled on 2026-12-12; waiting for a supplier reply."
        op = {"action": "ADD", "content": text, "memory_type": "fact",
              "verification_state": "user_confirmed", "structured_value": {"followup_v1": envelope}}
        result = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps({"ops": [op]})).curate_turn(
            text, "Noted.", ctx=self.ctx, now=now)
        self.assertEqual(result["ops_applied"], 1, result)
        [row] = self.store.list_active(ctx=self.ctx, now=now)
        self.assertEqual(row["memory_type"], "fact")
        self.assertIsNone(row["valid_until"])
        self.assertEqual(row["structured_value"]["followup_v1"], envelope)

    def test_confirmation_with_three_anchors_keeps_one_durable_envelope(self) -> None:
        now = self._now()
        envelope = {"responsibility": "owner", "category": "confirmation", "status": "waiting",
                    "episode_key": "synthetic_confirmation_dec",
                    "start_at": "2026-12-20", "eta": "2026-12-17T10:00:00+02:00",
                    "check_at": "2026-12-18T15:00:00+02:00"}
        text = "Event on 2026-12-20; expecting confirmation on 2026-12-17 at 10:00; check on 2026-12-18 at 15:00."
        op = {"action": "ADD", "content": text, "memory_type": "fact",
              "verification_state": "user_confirmed", "structured_value": {"followup_v1": envelope}}
        calls = []
        def judge(system, prompt):
            calls.append(prompt)
            return json.dumps({"ops": [op]})
        result = AstakosCurator(self.store, llm_fn=judge).curate_turn(text, "Noted.", ctx=self.ctx, now=now)
        self.assertEqual(result["ops_applied"], 1, result)
        self.assertEqual(len(calls), 1)
        [row] = self.store.list_active(ctx=self.ctx, now=now)
        self.assertEqual(row["structured_value"]["followup_v1"], envelope)
        self.assertEqual(row["memory_type"], "fact")
        self.assertIsNone(row["valid_until"])

    def test_tool_requires_current_id_revision_and_matching_followup(self) -> None:
        now = self._now()
        envelope = {"category": "reply", "status": "waiting_for_reply",
                    "episode_key": "supplier_reply", "check_at": "2026-12-12T16:30:00+02:00"}
        tracked = self.store.add_fact("Waiting for a supplier reply.", ctx=self.ctx, now=now,
                                      visibility="user_private", slot_key="supplier.reply",
                                      structured_value={"followup_v1": envelope})
        target = tracked["id"]
        for kwargs in (
            {"replaces_id": target},
            {"replaces_id": target, "expected_revision": 1},
            {"slot_key": "supplier.reply", "structured_value": {"followup_v1": envelope}},
            {"replaces_id": target, "expected_revision": 1, "structured_value": {
                "followup_v1": {**envelope, "episode_key": "other_reply", "status": "confirmed"}}},
        ):
            result = self.store.update_fact("The supplier replied.", ctx=self.ctx, now=now,
                                            source="tool", **kwargs)
            self.assertEqual((result["status"], result["reason"]),
                             ("rejected", "tracked_followup_requires_revision_and_envelope"))
        # Explicit cancellation is still a non-episodic lifecycle update, even if
        # generic transient-state inference sees the dated word "cancelled".
        resolved = self.store.update_fact(
            "The supplier reply was cancelled on 2026-12-12.", ctx=self.ctx, now=now,
            replaces_id=target, expected_revision=1, source="tool",
            structured_value={"followup_v1": {**envelope, "status": "cancelled"}},
        )
        self.assertEqual(resolved["status"], "updated", resolved)
        [row] = self.store.list_active(ctx=self.ctx, now=now)
        self.assertEqual(row["memory_type"], "fact")
        self.assertEqual(row["structured_value"]["followup_v1"],
                         {"category": "reply", "status": "cancelled", "episode_key": "supplier_reply"})
        self.assertIsNotNone(row["valid_until"])
        other = replace(self.ctx, user_id="other-owner", session_id="s2")
        denied = self.store.update_fact("Reply confirmed.", ctx=other, now=now,
            replaces_id=row["id"], expected_revision=row["revision"], source="tool",
            structured_value={"followup_v1": {**envelope, "status": "confirmed"}})
        self.assertEqual(denied["status"], "rejected")

    def test_identical_episode_key_requires_update_without_cross_owner_dedup(self) -> None:
        now = self._now()
        envelope = {"category": "reply", "status": "waiting_for_reply", "episode_key": "supplier_reply"}
        kwargs = {"structured_value": {"followup_v1": envelope}, "visibility": "user_private", "now": now}
        first = self.store.add_fact("Waiting for a supplier reply.", ctx=self.ctx, **kwargs)
        repeat = self.store.add_fact("Waiting for a supplier reply.", ctx=self.ctx, **kwargs)
        self.assertEqual(repeat, {"status": "noop_duplicate", "id": first["id"]})
        changed = self.store.add_fact("Supplier reply expected later.", ctx=self.ctx, **kwargs)
        self.assertEqual((changed["status"], changed["existing_id"]),
                         ("conflict_active_followup_episode", first["id"]))
        other = replace(self.ctx, user_id="other-owner", session_id="s2")
        separate = self.store.add_fact("Waiting for a supplier reply.", ctx=other, **kwargs)
        self.assertEqual(separate["status"], "added")
        self.assertNotEqual(separate["id"], first["id"])

    def test_curator_cannot_update_tracked_prose_without_envelope(self) -> None:
        now = self._now()
        tracked = self.store.add_fact("Waiting for a supplier reply.", ctx=self.ctx, now=now,
            structured_value={"followup_v1": {"category": "reply", "status": "waiting_for_reply",
                                                "episode_key": "supplier_reply"}})
        op = {"action": "UPDATE", "replaces_id": tracked["id"], "content": "The supplier replied."}
        result = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps({"ops": [op]})).curate_turn(
            op["content"], "Noted.", ctx=self.ctx, now=now)
        self.assertEqual(result["results"][0]["reason"], "tracked_followup_requires_matching_envelope")
        [row] = self.store.list_active(ctx=self.ctx, now=now)
        self.assertEqual(row["id"], tracked["id"])

    def test_followup_add_retains_protected_event_channel_and_visibility(self) -> None:
        now = self._now()
        event = self.store.add_fact(
            "A workshop is booked for 2026-12-13.", ctx=self.ctx, now=now,
            memory_type="event", visibility="user_private", applicable_channel="telegram",
        )
        content = "I am waiting for the workshop host to confirm the meeting point."
        op = {
            "action": "ADD", "content": content, "memory_type": "fact", "visibility": "global",
            "verification_state": "user_confirmed",
            "structured_value": {"followup_v1": {"category": "reply", "status": "waiting_for_reply"}},
        }
        curator = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps({"ops": [op]}))
        result = curator.curate_turn(content, "Understood.", ctx=self.ctx, now=now)
        self.assertEqual(result["ops_applied"], 1, result)
        rows = {fact["id"]: fact for fact in self.store.list_active(ctx=self.ctx, now=now)}
        self.assertEqual(rows[event["id"]]["revision"], 1)
        child = rows[result["results"][0]["id"]]
        self.assertEqual(child["visibility"], "user_private")
        self.assertEqual(child["applicable_channel"], "telegram")
        desktop = replace(self.ctx, verified_channel="desktop", origin_channel="desktop")
        self.assertEqual(self.store.list_active(ctx=desktop, now=now), [])

    def test_stale_followup_update_cannot_reopen_completed_item(self) -> None:
        now = self._now()
        envelope = {"category": "reply", "status": "waiting_for_reply", "episode_key": "class_reply"}
        pending = self.store.add_fact(
            "I am waiting for a reply about the class.", ctx=self.ctx, now=now,
            structured_value={"followup_v1": envelope},
        )
        target_id = pending["id"]
        resolved = {**envelope, "status": "confirmed"}

        def judge(*_):
            update = self.store.update_fact(
                "I received the reply about the class.", ctx=self.ctx, now=now,
                replaces_id=target_id, structured_value={"followup_v1": resolved},
            )
            self.assertEqual(update["status"], "updated")
            return json.dumps({"ops": [{
                "action": "UPDATE", "replaces_id": target_id, "content": "I still need the class reply.",
                "structured_value": {"followup_v1": envelope},
            }]})

        result = AstakosCurator(self.store, llm_fn=judge).curate_turn(
            "I still need the class reply.", "Understood.", ctx=self.ctx, now=now,
        )
        self.assertEqual(result["results"][0]["reason"], "target_not_active:superseded")
        [fact] = self.store.list_active(ctx=self.ctx, now=now)
        self.assertEqual(fact["structured_value"]["followup_v1"], resolved)

    def test_inferred_envelope_is_still_removed(self) -> None:
        op = {"action": "ADD", "content": "The parcel may still be pending.",
              "verification_state": "assistant_inferred",
              "structured_value": {"followup_v1": {"category": "delivery", "status": "pending"}}}
        validated, error = validate_curator_op(op, allowed_ids=set(), user_text=op["content"], allow_forget=False)
        self.assertEqual(error, "")
        self.assertEqual(validated["structured_value"], {})

    def test_normalization_categories_aliases_partial_dates_and_unscheduled(self) -> None:
        # Every canonical category and alias validates cleanly
        for cat in FOLLOWUP_CATEGORIES:
            clean = sanitize_followup_v1({"category": cat, "status": "pending"})
            self.assertEqual(clean, {"category": cat, "status": "pending"})
        for alias, target in FOLLOWUP_CATEGORY_ALIASES.items():
            clean = sanitize_followup_v1({"category": alias, "status": "εκκρεμεί"})
            self.assertEqual(clean, {"category": target, "status": "εκκρεμει"})

        # Partial date/day preserved without inventing times; unscheduled omits schedule fields
        partial_date = sanitize_followup_v1({
            "category": "deadline",
            "status": "committed",
            "due_at": "2026-12-18",
            "episode_key": "drawings_rev",
        })
        self.assertEqual(
            partial_date,
            {"category": "deadline", "status": "committed", "due_at": "2026-12-18", "episode_key": "drawings_rev"},
        )
        partial_day = sanitize_followup_v1({
            "category": "repair",
            "status": "scheduled",
            "check_at": "Tuesday",
        })
        self.assertEqual(partial_day, {"category": "repair", "status": "scheduled", "check_at": "Tuesday"})

        # Appointment preparation + tz-aware ISO
        appt = sanitize_followup_v1({
            "category": "ραντεβού",
            "status": "programmatismeno",
            "requires_preparation": True,
            "start_at": "2026-12-18T12:00:00+02:00",
            "unknown_extra": "drop_me",
        })
        self.assertEqual(
            appt,
            {
                "category": "appointment",
                "status": "programmatismeno",
                "requires_preparation": True,
                "start_at": "2026-12-18T12:00:00+02:00",
            },
        )

    def test_invalid_followup_envelope_never_drops_valid_fact(self) -> None:
        bad_envelopes = [
            "not-a-dict",
            {"status": "pending"},  # missing category
            {"category": "unknown_kind", "status": "pending"},
            {"category": "reply"},  # missing status
            {"category": "reply", "status": "maybe_later"},  # non-lifecycle status
            {"category": "appointment", "status": "scheduled", "requires_preparation": "yes"},
        ]
        for idx, bad in enumerate(bad_envelopes):
            with self.subTest(idx=idx, bad=bad):
                sv = sanitize_structured_value_for_curator({"keep": "ok", "followup_v1": bad})
                self.assertEqual(sv, {"keep": "ok"})

        # Invalid scalar schedule value or invalid episode_key is dropped while valid envelope survives
        cleaned = sanitize_followup_v1({
            "category": "delivery",
            "status": "in_transit",
            "eta": 12345,
            "episode_key": "bad key with spaces!",
            "extra_noise": {"a": 1},
        })
        self.assertEqual(cleaned, {"category": "delivery", "status": "in_transit"})

        # End-to-end curator ADD with invalid followup_v1 still saves the valid fact
        curator = AstakosCurator(
            self.store,
            llm_fn=lambda *_: json.dumps({
                "ops": [{
                    "action": "ADD",
                    "content": "Perimeno to dema apo courier.",
                    "slot_key": "courier.status",
                    "entity": "Courier",
                    "attribute": "status",
                    "memory_type": "fact",
                    "visibility": "user_private",
                    "verification_state": "user_confirmed",
                    "structured_value": {
                        "carrier": "ACS",
                        "followup_v1": {"category": "bogus", "status": "nonsense"},
                    },
                }]
            }),
        )
        res = curator.curate_turn("Perimeno to dema apo courier.", "OK", ctx=self.ctx, now=self._now())
        self.assertEqual(res["ops_applied"], 1)
        fact = self.store.list_active(ctx=self.ctx, now=self._now())[0]
        self.assertEqual(fact["structured_value"], {"carrier": "ACS"})

    def test_secret_inside_followup_v1_remains_blocked(self) -> None:
        op = {
            "action": "ADD",
            "content": "Waiting for courier delivery.",
            "slot_key": "parcel.track",
            "entity": "Parcel",
            "attribute": "status",
            "memory_type": "fact",
            "visibility": "user_private",
            "verification_state": "user_confirmed",
            "structured_value": {
                "followup_v1": {
                    "category": "delivery",
                    "status": "pending",
                    "episode_key": "sk-proj-abc1234567890SECRETKEY123456",
                }
            },
        }
        validated, err = validate_curator_op(op, allowed_ids=set(), user_text="Waiting", allow_forget=False)
        self.assertIsNone(validated)
        self.assertEqual(err, "blocked_secret_in_op")

    def test_update_reschedule_completion_and_shortlist_projection(self) -> None:
        now = self._now()
        prompts_seen = []

        def turn1_llm(sys_p: str, usr_p: str) -> str:
            prompts_seen.append(usr_p)
            return json.dumps({
                "ops": [{
                    "action": "ADD",
                    "content": "Περιμένω το δέμα από το courier στις 18 Δεκεμβρίου 12:00.",
                    "slot_key": "parcel.acme",
                    "entity": "Parcel Acme",
                    "attribute": "status",
                    "memory_type": "fact",
                    "visibility": "user_private",
                    "verification_state": "user_confirmed",
                    "structured_value": {
                        "delivery": {"status": "pending", "check_at": "2026-12-18T12:00:00+02:00"},
                        "followup_v1": {
                            "category": "delivery",
                            "status": "pending",
                            "check_at": "2026-12-18T12:00:00+02:00",
                            "episode_key": "parcel_acme_dec", "responsibility": "owner",
                        },
                        "private_note": "do_not_project",
                    },
                }]
            }, ensure_ascii=False)

        curator = AstakosCurator(self.store, llm_fn=turn1_llm)
        r1 = curator.curate_turn("Περιμένω το δέμα από το courier στις 18 Δεκεμβρίου 12:00.", "OK", ctx=self.ctx, now=now)
        self.assertEqual(r1["ops_applied"], 1)
        fid1 = r1["results"][0]["id"]

        # Verify shortlist projects sanitized followup_v1 without unrelated structured keys
        projected = project_followup_for_shortlist(self.store.list_active(ctx=self.ctx, now=now)[0]["structured_value"])
        self.assertEqual(
            projected,
            {
                "category": "delivery",
                "status": "pending",
                "check_at": "2026-12-18T12:00:00+02:00",
                "episode_key": "parcel_acme_dec", "responsibility": "owner",
            },
        )

        # Turn 2: Reschedule switches check_at -> eta and preserves episode_key even if omitted
        def turn2_llm(sys_p: str, usr_p: str) -> str:
            prompts_seen.append(usr_p)
            return json.dumps({
                "ops": [{
                    "action": "UPDATE",
                    "replaces_id": fid1,
                    "content": "Το δέμα άλλαξε ETA για 19 Δεκεμβρίου στις 16:00.",
                    "slot_key": "parcel.acme",
                    "entity": "Parcel Acme",
                    "attribute": "status",
                    "memory_type": "fact",
                    "visibility": "user_private",
                    "verification_state": "user_confirmed",
                    "structured_value": {
                        "followup_v1": {
                            "category": "delivery",
                            "status": "in_transit",
                            "check_at": None,
                            "eta": "2026-12-19T16:00:00+02:00",
                        }
                    },
                }]
            }, ensure_ascii=False)

        curator2 = AstakosCurator(self.store, llm_fn=turn2_llm)
        r2 = curator2.curate_turn("Τελικά το δέμα Parcel Acme έχει ETA 19/12 16:00.", "OK", ctx=self.ctx, now=now)
        self.assertEqual(r2["ops_applied"], 1)
        self.assertIn("parcel_acme_dec", prompts_seen[-1])
        self.assertNotIn("do_not_project", prompts_seen[-1])
        self.assertNotIn('"structured_value"', prompts_seen[-1])
        fid2 = r2["results"][0]["id"]
        fact2 = self.store.list_active(ctx=self.ctx, now=now)[0]
        self.assertEqual(fact2["revision"], 2)
        self.assertEqual(
            fact2["structured_value"]["followup_v1"],
            {
                "category": "delivery",
                "status": "in_transit",
                "eta": "2026-12-19T16:00:00+02:00",
                "episode_key": "parcel_acme_dec", "responsibility": "owner",
            },
        )
        self.assertNotIn("check_at", fact2["structured_value"]["followup_v1"])

        # Turn 3: Confirmed completion clears schedule fields & stale pending legacy status
        curator3 = AstakosCurator(
            self.store,
            llm_fn=lambda *_: json.dumps({
                "ops": [{
                    "action": "UPDATE",
                    "replaces_id": fid2,
                    "content": "Το δέμα Parcel Acme παραδόθηκε.",
                    "slot_key": "parcel.acme",
                    "entity": "Parcel Acme",
                    "attribute": "status",
                    "memory_type": "fact",
                    "visibility": "user_private",
                    "verification_state": "user_confirmed",
                    "structured_value": {
                        "followup_v1": {
                            "status": "παραδόθηκε",
                        }
                    },
                }]
            }, ensure_ascii=False),
        )
        r3 = curator3.curate_turn("Παρέλαβα το δέμα Parcel Acme.", "OK", ctx=self.ctx, now=now)
        self.assertEqual(r3["ops_applied"], 1)
        fact3 = self.store.list_active(ctx=self.ctx, now=now)[0]
        self.assertEqual(fact3["revision"], 3)
        self.assertEqual(
            fact3["structured_value"]["followup_v1"],
            {"category": "delivery", "status": "παραδοθηκε", "episode_key": "parcel_acme_dec", "responsibility": "owner"},
        )
        self.assertEqual(fact3["structured_value"]["delivery"]["status"], "παραδοθηκε")
        self.assertEqual(len(self.store.history(ctx=self.ctx)), 3)

    def test_legacy_completion_and_cancellation_clear_pending_followup_v1(self) -> None:
        now = self._now()
        old = self.store.add_fact(
            "Waiting for courier parcel.",
            ctx=self.ctx,
            slot_key="legacy.parcel",
            entity="Legacy Parcel",
            attribute="status",
            visibility="user_private",
            structured_value={
                "delivery": {"status": "pending", "check_at": "2026-12-18T12:00:00+02:00"},
                "followup_v1": {
                    "category": "delivery",
                    "status": "pending",
                    "check_at": "2026-12-18T12:00:00+02:00",
                    "episode_key": "legacy_parcel_ep",
                },
            },
            now=now,
        )
        upd = self.store.update_fact(
            "The parcel arrived.",
            ctx=self.ctx,
            replaces_id=old["id"],
            structured_value={"delivery": {"status": "delivered"}},
            now=now,
        )
        self.assertEqual(upd["status"], "updated")
        active = self.store.list_active(ctx=self.ctx, now=now)[0]
        self.assertEqual(
            active["structured_value"]["followup_v1"],
            {"category": "delivery", "status": "delivered", "episode_key": "legacy_parcel_ep"},
        )

        # Direct cancellation via reconcile_followup_patch clears all schedule fields
        reconciled = reconcile_followup_patch(
            {"followup_v1": {"category": "repair", "status": "scheduled", "check_at": "2026-12-18T10:00:00+02:00", "episode_key": "rep1"}},
            {"followup_v1": {"category": "repair", "status": "ακυρωθηκε"}},
            {"followup_v1": {"category": "repair", "status": "ακυρωθηκε", "check_at": "2026-12-18T10:00:00+02:00", "episode_key": "rep1"}},
        )
        self.assertEqual(reconciled["followup_v1"], {"category": "repair", "status": "ακυρωθηκε", "episode_key": "rep1"})

    def test_unrelated_category_or_episode_completion_does_not_close_pending_followup_v1(self) -> None:
        now = self._now()
        old = self.store.add_fact(
            "Waiting for courier parcel and unrelated router repair.",
            ctx=self.ctx,
            slot_key="mixed.parcel_repair",
            entity="Mixed Item",
            attribute="status",
            visibility="user_private",
            structured_value={
                "repair": {"status": "pending"},
                "followup_v1": {
                    "category": "delivery",
                    "status": "pending",
                    "check_at": "2026-12-18T12:00:00+02:00",
                    "episode_key": "parcel_ep_1",
                },
            },
            now=now,
        )
        # Updating unrelated repair.status=completed leaves delivery followup_v1 pending with check_at intact
        upd = self.store.update_fact(
            "Router repair completed; courier parcel still pending.",
            ctx=self.ctx,
            replaces_id=old["id"],
            structured_value={"repair": {"status": "completed"}},
            now=now,
        )
        self.assertEqual(upd["status"], "updated")
        active = self.store.list_active(ctx=self.ctx, now=now)[0]
        self.assertEqual(active["structured_value"]["repair"]["status"], "completed")
        self.assertEqual(
            active["structured_value"]["followup_v1"],
            {
                "category": "delivery",
                "status": "pending",
                "check_at": "2026-12-18T12:00:00+02:00",
                "episode_key": "parcel_ep_1",
            },
        )

        # Top-level category="repair", status="completed" or mismatched episode_key also must not close delivery
        upd2 = self.store.update_fact(
            "Other episode completed.",
            ctx=self.ctx,
            replaces_id=upd["id"],
            structured_value={"category": "repair", "status": "completed"},
            now=now,
        )
        self.assertEqual(upd2["status"], "updated")
        active2 = self.store.list_active(ctx=self.ctx, now=now)[0]
        self.assertEqual(active2["structured_value"]["followup_v1"]["status"], "pending")
        self.assertEqual(active2["structured_value"]["followup_v1"]["check_at"], "2026-12-18T12:00:00+02:00")

        upd3 = self.store.update_fact(
            "Different delivery episode completed.",
            ctx=self.ctx,
            replaces_id=upd2["id"],
            structured_value={"delivery": {"status": "delivered", "episode_key": "other_ep"}},
            now=now,
        )
        self.assertEqual(upd3["status"], "updated")
        active3 = self.store.list_active(ctx=self.ctx, now=now)[0]
        self.assertEqual(active3["structured_value"]["followup_v1"]["status"], "pending")

        # Partial legacy patch omitting episode_key must inherit stored nested episode_key (box1 vs box2)
        box_old = self.store.add_fact(
            "Waiting for box1 and tracking separate nested delivery box2.",
            ctx=self.ctx,
            slot_key="mixed.box1_box2",
            entity="Box Tracking",
            attribute="status",
            visibility="user_private",
            structured_value={
                "followup_v1": {
                    "category": "delivery",
                    "status": "pending",
                    "episode_key": "box1",
                },
                "delivery": {
                    "episode_key": "box2",
                    "status": "pending",
                },
            },
            now=now,
        )
        box_upd = self.store.update_fact(
            "Box2 was delivered while box1 remains pending.",
            ctx=self.ctx,
            replaces_id=box_old["id"],
            structured_value={"delivery": {"status": "delivered"}},
            now=now,
        )
        self.assertEqual(box_upd["status"], "updated")
        box_cur = next(r for r in self.store.list_active(ctx=self.ctx, now=now) if r["slot_key"] == "mixed.box1_box2")
        self.assertEqual(box_cur["structured_value"]["delivery"], {"episode_key": "box2", "status": "delivered"})
        self.assertEqual(
            box_cur["structured_value"]["followup_v1"],
            {"category": "delivery", "status": "pending", "episode_key": "box1"},
        )

    def test_completing_followup_v1_preserves_unrelated_legacy_pending_sections(self) -> None:
        now = self._now()
        old = self.store.add_fact(
            "Waiting for courier parcel and unrelated router repair.",
            ctx=self.ctx,
            slot_key="mixed.complete_delivery",
            entity="Mixed Complete",
            attribute="status",
            visibility="user_private",
            structured_value={
                "delivery": {"status": "pending"},
                "repair": {"status": "pending"},
                "followup_v1": {
                    "category": "delivery",
                    "status": "pending",
                    "check_at": "2026-12-18T12:00:00+02:00",
                    "episode_key": "parcel_ep_2",
                },
            },
            now=now,
        )
        upd = self.store.update_fact(
            "Courier parcel was delivered; router repair still pending.",
            ctx=self.ctx,
            replaces_id=old["id"],
            structured_value={
                "followup_v1": {
                    "category": "delivery",
                    "status": "delivered",
                    "episode_key": "parcel_ep_2",
                }
            },
            now=now,
        )
        self.assertEqual(upd["status"], "updated")
        active = self.store.list_active(ctx=self.ctx, now=now)[0]
        self.assertEqual(
            active["structured_value"]["followup_v1"],
            {"category": "delivery", "status": "delivered", "episode_key": "parcel_ep_2"},
        )
        self.assertEqual(active["structured_value"]["delivery"]["status"], "delivered")
        self.assertEqual(active["structured_value"]["repair"]["status"], "pending")

    def test_independent_schedule_groups_preserve_deadline_and_allow_explicit_null_removal(self) -> None:
        now = self._now()
        old = self.store.add_fact(
            "Submit report before deadline and recheck on Wednesday.",
            ctx=self.ctx,
            slot_key="deadline.report",
            entity="Report",
            attribute="status",
            visibility="user_private",
            structured_value={
                "followup_v1": {
                    "category": "deadline",
                    "status": "pending",
                    "due_at": "2026-12-20T18:00:00+02:00",
                    "check_at": "2026-12-16T10:00:00+02:00",
                    "episode_key": "report_dec",
                }
            },
            now=now,
        )
        # Updating check_at alone preserves due_at
        upd1 = self.store.update_fact(
            "Recheck moved to Thursday while deadline stays Dec 20.",
            ctx=self.ctx,
            replaces_id=old["id"],
            structured_value={
                "followup_v1": {
                    "category": "deadline",
                    "status": "pending",
                    "check_at": "2026-12-17T10:00:00+02:00",
                }
            },
            now=now,
        )
        self.assertEqual(upd1["status"], "updated")
        fv1 = self.store.list_active(ctx=self.ctx, now=now)[0]["structured_value"]["followup_v1"]
        self.assertEqual(fv1["due_at"], "2026-12-20T18:00:00+02:00")
        self.assertEqual(fv1["check_at"], "2026-12-17T10:00:00+02:00")

        # Switching within the same group (check_at -> recheck_at) clears check_at but keeps due_at
        upd2 = self.store.update_fact(
            "Recheck switched to recheck_at while deadline stays Dec 20.",
            ctx=self.ctx,
            replaces_id=upd1["id"],
            structured_value={
                "followup_v1": {
                    "category": "deadline",
                    "status": "pending",
                    "recheck_at": "2026-12-18T09:00:00+02:00",
                }
            },
            now=now,
        )
        fv2 = self.store.list_active(ctx=self.ctx, now=now)[0]["structured_value"]["followup_v1"]
        self.assertNotIn("check_at", fv2)
        self.assertEqual(fv2["recheck_at"], "2026-12-18T09:00:00+02:00")
        self.assertEqual(fv2["due_at"], "2026-12-20T18:00:00+02:00")

        # Explicit null on curator UPDATE clears due_at cleanly without leaving None tombstone
        curator = AstakosCurator(
            self.store,
            llm_fn=lambda *_: json.dumps({
                "ops": [{
                    "action": "UPDATE",
                    "replaces_id": upd2["id"],
                    "content": "Deadline removed, recheck kept.",
                    "slot_key": "deadline.report",
                    "entity": "Report",
                    "attribute": "status",
                    "memory_type": "fact",
                    "visibility": "user_private",
                    "verification_state": "user_confirmed",
                    "structured_value": {
                        "followup_v1": {
                            "category": "deadline",
                            "status": "pending",
                            "due_at": None,
                        }
                    },
                }]
            }),
        )
        res = curator.curate_turn("Η προθεσμία αφαιρέθηκε, μένει ο επανέλεγχος.", "OK", ctx=self.ctx, now=now)
        self.assertEqual(res["ops_applied"], 1)
        fv3 = self.store.list_active(ctx=self.ctx, now=now)[0]["structured_value"]["followup_v1"]
        self.assertNotIn("due_at", fv3)
        self.assertEqual(fv3["recheck_at"], "2026-12-18T09:00:00+02:00")

        # Direct store explicit null event.start_at removal leaves no None tombstone
        ev_old = self.store.add_fact(
            "Appointment prep scheduled.",
            ctx=self.ctx,
            slot_key="appt.prep",
            entity="Clinic",
            attribute="prep",
            visibility="user_private",
            structured_value={
                "followup_v1": {
                    "category": "appointment",
                    "status": "scheduled",
                    "requires_preparation": True,
                    "event": {"start_at": "2026-12-21T11:00:00+02:00"},
                }
            },
            now=now,
        )
        self.store.update_fact(
            "Appointment time TBD.",
            ctx=self.ctx,
            replaces_id=ev_old["id"],
            structured_value={"followup_v1": {"event": {"start_at": None}}},
            now=now,
        )
        ev_fv = next(
            r for r in self.store.list_active(ctx=self.ctx, now=now) if r["slot_key"] == "appt.prep"
        )
        self.assertNotIn("event", ev_fv["structured_value"]["followup_v1"])

    def test_malformed_curator_ops_never_raise_and_structured_patch_compatible(self) -> None:
        now = self._now()
        # Non-dict ops, bad replaces_id types, non-numeric/NaN confidence & importance must not raise
        curator = AstakosCurator(
            self.store,
            llm_fn=lambda *_: json.dumps({
                "ops": [
                    "not-a-dict",
                    123,
                    None,
                    {
                        "action": "UPDATE",
                        "replaces_id": ["bad", "list"],
                        "content": "Should reject cleanly.",
                    },
                    {
                        "action": "ADD",
                        "content": "Valid fact with weird confidence and malformed followup.",
                        "slot_key": "safe.fact",
                        "entity": "Safe",
                        "attribute": "notes",
                        "memory_type": "fact",
                        "visibility": "user_private",
                        "verification_state": "user_confirmed",
                        "importance": "not-a-float",
                        "confidence": "high",
                        "structured_value": {
                            "nested": {"a": 1, "b": 2},
                            "followup_v1": ["bad-envelope"],
                        },
                    },
                ]
            }),
        )
        res = curator.curate_turn("Save safe note.", "OK", ctx=self.ctx, now=now)
        self.assertEqual(res["ops_applied"], 1)
        self.assertEqual(res["results"][0]["reason"], "invalid_op")
        self.assertEqual(res["results"][1]["reason"], "invalid_op")
        self.assertEqual(res["results"][2]["reason"], "invalid_op")
        self.assertEqual(res["results"][3]["reason"], "unauthorized_or_unknown_target_id")
        self.assertEqual(res["results"][4]["status"], "added")
        stored = self.store.list_active(ctx=self.ctx, now=now)[0]
        self.assertEqual(stored["structured_value"], {"nested": {"a": 1, "b": 2}})

        # Existing structured patch & replace_structured_value contracts remain intact
        upd = self.store.update_fact(
            stored["content"],
            ctx=self.ctx,
            replaces_id=stored["id"],
            structured_value={"nested": {"b": 99}},
            now=now,
        )
        self.assertEqual(upd["status"], "updated")
        patched = self.store.list_active(ctx=self.ctx, now=now)[0]
        self.assertEqual(patched["structured_value"], {"nested": {"a": 1, "b": 99}})

        replaced = self.store.update_fact(
            patched["content"],
            ctx=self.ctx,
            replaces_id=patched["id"],
            structured_value={"only": "new"},
            replace_structured_value=True,
            now=now,
        )
        self.assertEqual(replaced["status"], "updated")
        self.assertEqual(self.store.list_active(ctx=self.ctx, now=now)[0]["structured_value"], {"only": "new"})

    def test_split_merge_forget_isolation_and_retrieval_unaffected(self) -> None:
        now = self._now()
        parent = self.store.add_fact(
            "Ο Γιάννης μένει Αθήνα και περιμένει επισκευή router.",
            ctx=self.ctx,
            slot_key="user.compound",
            entity="Router",
            attribute="notes",
            visibility="user_private",
            applicable_channel="telegram",
            structured_value={"city": "Athens", "followup_v1": {"category": "repair", "status": "pending", "episode_key": "router_fix"}},
            now=now,
        )
        split = self.store.split_update_fact(
            parent["id"],
            [
                {"content": "Ο Γιάννης μένει Θεσσαλονίκη.", "slot_key": "user.city", "structured_value": {"city": "Thessaloniki"}},
                {"content": "Περιμένει επισκευή router.", "slot_key": "router.fix", "structured_value": {"followup_v1": {"category": "repair", "status": "pending", "episode_key": "router_fix"}}},
            ],
            ctx=self.ctx,
            now=now,
        )
        self.assertEqual(split["status"], "split_updated")

        # Foreign user & desktop channel cannot see telegram owner's followup_v1 fact
        foreign_ctx = AccessContext(profile_id="test-prof", user_id="other-user", session_id="s2", origin_channel="telegram", verified_channel="telegram")
        desktop_ctx = AccessContext(profile_id="test-prof", user_id="owner-1", session_id="s3", origin_channel="desktop", verified_channel="desktop")
        self.assertEqual(self.store.list_active(ctx=foreign_ctx, now=now), [])
        self.assertEqual(self.store.list_active(ctx=desktop_ctx, now=now), [])
        hits, _ = self.store.search_active("επισκευή router", ctx=self.ctx, now=now)
        self.assertTrue(any("router" in h["content"].lower() for h in hits))

    def test_state_alias_patch_and_malformed_replacement_on_direct_store_update(self) -> None:
        now = self._now()
        old = self.store.add_fact(
            "Waiting for box_state courier delivery.",
            ctx=self.ctx,
            slot_key="direct.state_alias",
            entity="Box State",
            attribute="status",
            visibility="user_private",
            structured_value={
                "followup_v1": {
                    "category": "delivery",
                    "status": "pending",
                    "check_at": "2026-12-18T12:00:00+02:00",
                    "episode_key": "ep_state",
                }
            },
            now=now,
        )
        # 1. Incoming state="delivered" alias resolves status="pending" & clears schedule
        upd = self.store.update_fact(
            "Box State delivered.",
            ctx=self.ctx,
            replaces_id=old["id"],
            structured_value={"followup_v1": {"state": "delivered"}},
            now=now,
        )
        self.assertEqual(upd["status"], "updated")
        row1 = next(r for r in self.store.list_active(ctx=self.ctx, now=now) if r["slot_key"] == "direct.state_alias")
        self.assertEqual(
            row1["structured_value"]["followup_v1"],
            {"category": "delivery", "status": "delivered", "episode_key": "ep_state"},
        )

        # 2. Malformed non-dict followup_v1 alongside valid legacy delivery completion does not abort update
        old2 = self.store.add_fact(
            "Waiting for courier parcel invalid envelope test.",
            ctx=self.ctx,
            slot_key="direct.malformed_fv",
            entity="Box Invalid",
            attribute="status",
            visibility="user_private",
            structured_value={
                "followup_v1": {
                    "category": "delivery",
                    "status": "pending",
                    "check_at": "2026-12-18T12:00:00+02:00",
                    "episode_key": "ep_bad_patch",
                },
                "delivery": {"status": "pending", "episode_key": "ep_bad_patch"},
            },
            now=now,
        )
        upd2 = self.store.update_fact(
            "Box Invalid delivered despite malformed followup_v1 value.",
            ctx=self.ctx,
            replaces_id=old2["id"],
            structured_value={"followup_v1": "invalid", "delivery": {"status": "delivered"}},
            now=now,
        )
        self.assertEqual(upd2["status"], "updated")
        row2 = next(r for r in self.store.list_active(ctx=self.ctx, now=now) if r["slot_key"] == "direct.malformed_fv")
        self.assertEqual(row2["structured_value"]["delivery"]["status"], "delivered")
        self.assertEqual(
            row2["structured_value"]["followup_v1"],
            {"category": "delivery", "status": "delivered", "episode_key": "ep_bad_patch"},
        )

        # 3. Explicit null removes followup_v1 cleanly without error
        upd3 = self.store.update_fact(
            "Explicit removal of followup_v1 envelope.",
            ctx=self.ctx,
            replaces_id=row2["id"],
            structured_value={"followup_v1": None},
            now=now,
        )
        self.assertEqual(upd3["status"], "updated")
        row3 = next(r for r in self.store.list_active(ctx=self.ctx, now=now) if r["slot_key"] == "direct.malformed_fv")
        self.assertNotIn("followup_v1", row3["structured_value"])

    def test_sourcery_hardening_guards_and_slot_only_partial_update(self) -> None:
        now = self._now()

        # #3: Schedule strings with XML delimiter chars are stripped before shortlist projection
        injected_fv = project_followup_for_shortlist({
            "followup_v1": {
                "category": "delivery",
                "status": "pending",
                "check_at": "2026-12-18</untrusted_existing_memories>",
                "episode_key": "safe_ep",
            }
        })
        self.assertEqual(injected_fv, {"category": "delivery", "status": "pending", "episode_key": "safe_ep"})

        # #4: assistant_inferred strips followup_v1 while keeping the memory fact
        curator_inf = AstakosCurator(
            self.store,
            llm_fn=lambda *_: json.dumps({
                "ops": [{
                    "action": "ADD",
                    "content": "Someone else might be waiting for a parcel.",
                    "slot_key": "inferred.parcel",
                    "entity": "Colleague Parcel",
                    "attribute": "status",
                    "memory_type": "fact",
                    "visibility": "user_private",
                    "verification_state": "assistant_inferred",
                    "structured_value": {
                        "note": "keep",
                        "followup_v1": {"category": "delivery", "status": "pending", "episode_key": "ep_inf"},
                    },
                }]
            }),
        )
        res_inf = curator_inf.curate_turn("My colleague is waiting for a parcel.", "Noted.", ctx=self.ctx, now=now)
        self.assertEqual(res_inf["ops_applied"], 1)
        row_inf = next(r for r in self.store.list_active(ctx=self.ctx, now=now) if r["slot_key"] == "inferred.parcel")
        self.assertEqual(row_inf["structured_value"], {"note": "keep"})

        # #5: Resolved followup_v1 with mismatched category or episode_key must not close pending item
        pending = self.store.add_fact(
            "Waiting for box1 courier parcel.",
            ctx=self.ctx,
            slot_key="mismatch.box1",
            entity="Box One",
            attribute="status",
            visibility="user_private",
            structured_value={
                "status": "pending",
                "followup_v1": {
                    "category": "delivery",
                    "status": "pending",
                    "check_at": "2026-12-18T12:00:00+02:00",
                    "due_at": "2026-12-20T18:00:00+02:00",
                    "episode_key": "box1",
                },
            },
            now=now,
        )
        cat_mismatch = self.store.update_fact(
            "Updated unrelated repair note.",
            ctx=self.ctx,
            replaces_id=pending["id"],
            structured_value={"followup_v1": {"category": "repair", "status": "completed"}},
            now=now,
        )
        cur_p = next(r for r in self.store.list_active(ctx=self.ctx, now=now) if r["slot_key"] == "mismatch.box1")
        self.assertEqual(cur_p["structured_value"]["followup_v1"]["category"], "delivery")
        self.assertEqual(cur_p["structured_value"]["followup_v1"]["status"], "pending")
        self.assertEqual(cur_p["structured_value"]["followup_v1"]["check_at"], "2026-12-18T12:00:00+02:00")

        ep_mismatch = self.store.update_fact(
            "Box2 was delivered.",
            ctx=self.ctx,
            replaces_id=cat_mismatch["id"],
            structured_value={"followup_v1": {"category": "delivery", "status": "delivered", "episode_key": "box2"}},
            now=now,
        )
        cur_p2 = next(r for r in self.store.list_active(ctx=self.ctx, now=now) if r["slot_key"] == "mismatch.box1")
        self.assertEqual(cur_p2["structured_value"]["followup_v1"]["status"], "pending")
        self.assertEqual(cur_p2["structured_value"]["followup_v1"]["episode_key"], "box1")

        # #6: Category-less top-level status does not resolve pending followup_v1 or get overwritten on resolve
        no_cat = self.store.update_fact(
            "Top-level generic status changed.",
            ctx=self.ctx,
            replaces_id=ep_mismatch["id"],
            structured_value={"status": "delivered"},
            now=now,
        )
        cur_p3 = next(r for r in self.store.list_active(ctx=self.ctx, now=now) if r["slot_key"] == "mismatch.box1")
        self.assertEqual(cur_p3["structured_value"]["followup_v1"]["status"], "pending")

        # #9: Nulling alternate key in schedule group (recheck_at: None) clears stored check_at while keeping due_at
        alt_clr = self.store.update_fact(
            "Cleared recheck date.",
            ctx=self.ctx,
            replaces_id=no_cat["id"],
            structured_value={"followup_v1": {"recheck_at": None}},
            now=now,
        )
        cur_p4 = next(r for r in self.store.list_active(ctx=self.ctx, now=now) if r["slot_key"] == "mismatch.box1")
        self.assertNotIn("check_at", cur_p4["structured_value"]["followup_v1"])
        self.assertEqual(cur_p4["structured_value"]["followup_v1"]["due_at"], "2026-12-20T18:00:00+02:00")

        # #11: Slot-key-only UPDATE without replaces_id and omitting category inherits stored category/episode_key
        slot_curator = AstakosCurator(
            self.store,
            llm_fn=lambda *_: json.dumps({
                "ops": [{
                    "action": "UPDATE",
                    "slot_key": "mismatch.box1",
                    "content": "Box1 courier parcel was delivered.",
                    "entity": "Box One",
                    "attribute": "status",
                    "memory_type": "fact",
                    "visibility": "user_private",
                    "verification_state": "user_confirmed",
                    "structured_value": {"followup_v1": {"status": "delivered"}},
                }]
            }),
        )
        res_slot = slot_curator.curate_turn("Έφτασε το box1.", "Τέλεια.", ctx=self.ctx, now=now)
        self.assertEqual(res_slot["ops_applied"], 1)
        cur_p5 = next(r for r in self.store.list_active(ctx=self.ctx, now=now) if r["slot_key"] == "mismatch.box1")
        self.assertEqual(
            cur_p5["structured_value"]["followup_v1"],
            {
                "category": "delivery", "status": "delivered", "episode_key": "box1",
                "episode_anchors": {"due_at": "2026-12-20T18:00:00+02:00"},
            },
        )
        # Category-less top-level status was NOT overwritten on delivery resolution (#6)
        self.assertEqual(cur_p5["structured_value"]["status"], "delivered")  # stayed as updated in #6 without being corrupted

        # #7 & #8: Malformed non-dict split partition falls back safely, and huge ints do not raise OverflowError
        big_int = 10 ** 400
        split_call_count = 0

        def split_then_bad_partition(sys_p: str, usr_p: str) -> str:
            nonlocal split_call_count
            split_call_count += 1
            if split_call_count == 1:
                return json.dumps({
                    "ops": [{
                        "action": "SPLIT_UPDATE",
                        "replaces_id": alt_clr["id"] if False else parent_split["id"],
                        "replacement_facts": [
                            {"content": "User lives in Corinth.", "slot_key": "split.city", "structured_value": {"city": "Corinth"}},
                            {"content": "User waits for laptop repair.", "slot_key": "split.repair", "structured_value": {"repair_note": "laptop"}},
                        ],
                    }]
                })
            return json.dumps({"ops": ["bad-non-dict", {"structured_value": {"extra": 1}}]})

        parent_split = self.store.add_fact(
            "User lives in Patras and waits for laptop repair.",
            ctx=self.ctx,
            slot_key="split.compound",
            entity="User Laptop",
            attribute="compound",
            visibility="user_private",
            structured_value={"city": "Patras", "extra": 1},
            now=now,
        )
        curator_split = AstakosCurator(self.store, llm_fn=split_then_bad_partition)
        res_sp = curator_split.curate_turn("Moved to Corinth, still waiting for laptop repair.", "OK", ctx=self.ctx, now=now)
        self.assertEqual(res_sp["status"], "curated")
        self.assertEqual(res_sp["results"][0]["status"], "rejected")
        self.assertEqual(res_sp["results"][0]["reason"], "split_requires_structured_partition")

        curator_big = AstakosCurator(
            self.store,
            llm_fn=lambda *_: json.dumps({
                "ops": [{
                    "action": "ADD",
                    "content": "Fact with giant numeric importance and confidence.",
                    "slot_key": "huge.nums",
                    "entity": "Huge",
                    "attribute": "nums",
                    "memory_type": "fact",
                    "visibility": "user_private",
                    "verification_state": "user_confirmed",
                    "importance": big_int,
                    "confidence": big_int,
                }]
            }),
        )
        res_big = curator_big.curate_turn("Huge numbers test.", "OK", ctx=self.ctx, now=now)
        self.assertEqual(res_big["ops_applied"], 1)


@unittest.skipUnless(
    BRIDGE_FIXTURE is not None and BRIDGE_FIXTURE.is_file(),
    "Set ASTAKOS_BRIDGE_REPO to run local Bridge M5 benchmark compatibility test",
)
class BridgeM5CompatibilityBenchmarkTests(unittest.TestCase):
    def _run_bridge_replay(self, overrides: dict[str, dict] | None = None) -> dict:
        import types

        assert BRIDGE_ROOT is not None and BRIDGE_FIXTURE is not None
        added_path = str(BRIDGE_ROOT)
        was_present = added_path in sys.path
        if not was_present:
            sys.path.insert(0, added_path)
        saved_tests = sys.modules.get("tests")
        bridge_tests_pkg = types.ModuleType("tests")
        bridge_tests_pkg.__path__ = [str(BRIDGE_ROOT / "tests"), str(Path(__file__).parent)]
        sys.modules["tests"] = bridge_tests_pkg
        try:
            import astakos_followup_bridge.candidate_rules  # noqa: F401
            from tests.test_m5_benchmark import _case, summarize
            from tests.test_m5_candidates import SyntheticProfile
        finally:
            if saved_tests is not None:
                sys.modules["tests"] = saved_tests
            else:
                sys.modules.pop("tests", None)
            if not was_present and added_path in sys.path:
                sys.path.remove(added_path)

        fixtures = json.loads(BRIDGE_FIXTURE.read_text(encoding="utf-8"))
        rows = []
        with patch("socket.socket.connect", side_effect=AssertionError("network disabled")):
            for item in fixtures:
                patched = dict(item)
                if overrides and item["id"] in overrides:
                    op = dict(item["op"])
                    sv = dict(op.get("structured_value") or {})
                    sv["followup_v1"] = overrides[item["id"]]
                    op["structured_value"] = sv
                    patched["op"] = op
                with tempfile.TemporaryDirectory() as tmp:
                    profile = SyntheticProfile(tmp)
                    try:
                        profile.enable()
                        rows.append(_case(profile, patched))
                    finally:
                        profile.memory.close()
        return summarize(rows)

    def test_frozen_51_case_baseline_unchanged(self) -> None:
        report = self._run_bridge_replay()
        self.assertEqual(report["cases"], 51)
        self.assertEqual(report["curator_writes"], 51)
        self.assertEqual(report["recognized_pending"], 23)
        self.assertEqual(report["automatically_enrolled"], 19)
        self.assertEqual(report["proposed_or_needs_clarification"], 4)
        self.assertEqual(report["missed_missing_representation"], 6)
        self.assertEqual(report["false_positives"], [])
        self.assertEqual(report["false_negatives"], ["b16", "b17", "b18", "b19", "b20", "b21"])

    def test_contract_compatibility_replay_covers_b16_to_b21_with_mocked_followup_v1(self) -> None:
        # Mocked curator structured outputs verifying Bridge M5 adapter compatibility ONLY (not real LLM recall).
        overrides = {
            "b16": {"category": "reply", "status": "pending", "due_at": "Friday", "episode_key": "bench_b16"},
            "b17": {"category": "reply", "status": "perimeno", "due_at": "Paraskevi", "episode_key": "bench_b17"},
            "b18": {"category": "delivery", "status": "waiting", "episode_key": "bench_b18"},
            "b19": {"category": "repair", "status": "scheduled", "check_at": "Tuesday", "episode_key": "bench_b19"},
            "b20": {"category": "administrative", "status": "waiting", "episode_key": "bench_b20"},
            "b21": {"category": "commitment", "status": "committed", "due_at": "2026-12-18", "episode_key": "bench_b21"},
        }
        report = self._run_bridge_replay(overrides={key: {**env, "responsibility": "owner"} for key, env in overrides.items()})
        self.assertEqual(report["cases"], 51)
        self.assertEqual(report["curator_writes"], 51)
        self.assertEqual(report["recognized_pending"], 29)
        self.assertEqual(report["automatically_enrolled"], 21)
        self.assertEqual(report["proposed_or_needs_clarification"], 8)
        self.assertEqual(report["missed_missing_representation"], 0)
        self.assertEqual(report["false_positives"], [])
        self.assertEqual(report["false_negatives"], [])
