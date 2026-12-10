"""Offline regression tests for explicit episode lineage and bounded reschedules."""

from datetime import datetime, timedelta, timezone
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from astakos_memory import AstakosMemoryProvider
from astakos_memory.curator import AstakosCurator
from astakos_memory.embedder import HashEmbedder
from astakos_memory.store import AstakosStore


class EpisodicUpdates(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = AstakosStore(Path(tmp.name) / "episodes.db", HashEmbedder())
        self.addCleanup(self.store.close)
        self.ctx = self.store._ctx(user_id="fictional-owner")
        self.now = datetime(2032, 1, 1, 12, tzinfo=timezone.utc)

    def test_ambiguous_greeklish_episode_correction_cannot_be_added_as_new(self):
        for label in ('alpha', 'beta'):
            self.store.add_fact(f'Ραντεβού Juniper {label} στις 2032-01-02.', ctx=self.ctx,
                                memory_type='event', now=self.now)
        op = {'action': 'ADD', 'memory_type': 'event', 'content': 'Ραντεβού Juniper στις 2032-01-02 στις 11:30.'}
        curator = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps({'ops': [op]}))
        change = curator.curate_turn('To rantevou Juniper metaferthike stis 11:30.', ctx=self.ctx, now=self.now)
        self.assertEqual('episode_update_requires_explicit_lineage', change['results'][0]['reason'])
        self.assertEqual(2, len(self.store.list_active(ctx=self.ctx, now=self.now)))

    def test_date_only_reschedule_does_not_accept_model_fields(self):
        old = self.store.add_fact('Juniper event 2032-01-02 at 11:00.', ctx=self.ctx, now=self.now,
            slot_key='juniper.event', memory_type='event', structured_value={'room': 'A'})
        op = {'action':'UPDATE','memory_type':'event','replaces_id':old['id'],
              'content':'Juniper event 2032-01-04 at 11:00.', 'slot_key':'other.event',
              'structured_value':{'room':'B'}, 'visibility':'user_private'}
        curator = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps({'ops':[op]}))
        result = curator.curate_turn(f"Reschedule {old['id']} to 2032-01-04.", ctx=self.ctx, now=self.now)
        self.assertEqual(1, result['ops_applied'], result)
        current, = self.store.list_active(ctx=self.ctx, now=self.now)
        self.assertEqual(('juniper.event', {'room':'A'}, 'global'),
                         (current['slot_key'], current['structured_value'], current['visibility']))

    def test_curator_cannot_split_current_event_without_confirmation(self):
        old = self.store.add_fact('Juniper event 2032-01-02 at 11:00.', ctx=self.ctx, now=self.now, memory_type='event')
        op = {'action':'SPLIT_UPDATE','replaces_id':old['id'], 'replacement_facts':[
            {'content':'Juniper event starts at 11:00.'}, {'content':'Juniper event is on 2032-01-02.'}]}
        curator = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps({'ops':[op]}))
        result = curator.curate_turn('Το ραντεβού Juniper είναι προγραμματισμένο.', ctx=self.ctx, now=self.now)
        self.assertEqual('episode_split_requires_explicit_authorization', result['results'][0]['reason'])
        self.assertEqual([old['id']], [r['id'] for r in self.store.list_active(ctx=self.ctx, now=self.now)])

    def test_explicit_reschedule_supersedes_one_episode_and_uses_new_deadline(self):
        for kind in ("event", "temporary_state"):
            with self.subTest(kind=kind):
                slot = f"juniper.{kind}"
                base: dict[str, Any] = dict(ctx=self.ctx, now=self.now, slot_key=slot, memory_type=kind)
                original = self.store.add_fact(f"Juniper {kind} alpha 2032-01-02 at 11:00.", **base)
                unrelated = self.store.add_fact(f"Juniper {kind} beta 2032-01-03 at 14:00.", **base)
                content = f"Juniper {kind} alpha 2032-01-04 at 11:00."
                self.assertEqual(original["status"], "added")
                self.assertEqual(unrelated["status"], "added")
                slot_only = self.store.update_fact(content, **base)
                self.assertEqual(slot_only["reason"], "non_canonical_slot_requires_replaces_id")
                updated = self.store.update_fact(
                    content, replaces_id=original["id"], expected_revision=1,
                    reschedule=True, **base,
                )
                self.assertEqual(updated["status"], "updated", updated)
                self.assertEqual(updated["superseded_ids"], [original["id"]])
                self.assertEqual(updated["revision"], 2)
                before_write, _ = self.store.search_active("Juniper booking alpha", ctx=self.ctx, now=self.now - timedelta(seconds=1))
                self.assertNotIn(updated["id"], {r["id"] for r in before_write})
                before = self.now + timedelta(days=2)
                visible = {r["id"]: r for r in self.store.list_active(ctx=self.ctx, now=before) if r["slot_key"] == slot}
                self.assertEqual(set(visible), {updated["id"], unrelated["id"]})
                cutoff = datetime(2032, 1, 5, tzinfo=timezone.utc)
                self.assertEqual(visible[updated["id"]]["valid_until"], cutoff.isoformat())
                hits, _ = self.store.search_active("Juniper booking alpha", ctx=self.ctx, now=cutoff)
                self.assertNotIn(updated["id"], {r["id"] for r in hits})
                history = {r["id"]: r for r in self.store.history(ctx=self.ctx, slot_key=slot)}
                self.assertEqual(history[original["id"]]["superseded_by"], updated["id"])

    def test_expired_or_future_episode_cannot_be_replaced(self):
        original = self.store.add_fact(
            "Juniper booking alpha 2032-01-02 at 11:00.",
            ctx=self.ctx, now=self.now, memory_type="event",
        )
        for when in (self.now - timedelta(seconds=1), self.now + timedelta(days=2)):
            with self.subTest(when=when):
                result = self.store.update_fact(
                    "Juniper booking alpha 2032-01-04 at 11:00.",
                    ctx=self.ctx, replaces_id=original["id"], now=when,
                )
                self.assertEqual(result, {"status": "rejected", "reason": "episode_not_current"})
        self.assertEqual([r["id"] for r in self.store.history(ctx=self.ctx)], [original["id"]])

    def test_curator_reschedule_uses_owner_supplied_id_and_date(self):
        original = self.store.add_fact(
            "Juniper booking alpha is scheduled for 2032-01-02 at 11:00.",
            ctx=self.ctx, now=self.now, memory_type="event",
        )
        op = {
            "action": "UPDATE", "replaces_id": original["id"],
            "content": "Juniper booking alpha is scheduled for 2032-01-04 at 11:00.",
            "verification_state": "user_confirmed",
        }
        curator = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps({"ops": [op]}))
        unrelated = curator.curate_turn(
            "I booked another Juniper appointment on 2032-01-04.", ctx=self.ctx, now=self.now,
        )
        self.assertEqual(unrelated["results"][0]["reason"], "episode_update_requires_explicit_lineage")
        wrong_date = curator.curate_turn(
            f"Reschedule {original['id']} to 2032-01-03.", ctx=self.ctx, now=self.now,
        )
        self.assertEqual(wrong_date["results"][0]["reason"], "reschedule_date_mismatch")
        confirmed = curator.curate_turn(
            f"Reschedule {original['id']} to 2032-01-04.", ctx=self.ctx, now=self.now,
        )
        self.assertEqual(confirmed["ops_applied"], 1, confirmed)
        row, = self.store.list_active(ctx=self.ctx, now=self.now + timedelta(days=3))
        self.assertEqual(row["memory_type"], "event")
        self.assertEqual(row["valid_until"], "2032-01-05T00:00:00+00:00")
        self.assertEqual(row["revision"], 2)

    def test_curator_reschedule_resolves_exact_id_outside_ranked_shortlist(self):
        original = self.store.add_fact(
            "Juniper booking alpha is scheduled for 2032-01-02.",
            ctx=self.ctx, now=self.now, memory_type="event",
        )
        op = {
            "action": "UPDATE", "replaces_id": original["id"],
            "content": "Juniper booking alpha is scheduled for 2032-01-04.",
            "valid_until": "2032-01-10T00:00:00+00:00",
        }
        # Discovery must use the exact authorized ID, not rely on semantic ranking.
        with patch.object(self.store, "search_active", return_value=([], {})):
            curator = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps({"ops": [op]}))
            result = curator.curate_turn(f"Reschedule {original['id']} to 2032-01-04.", ctx=self.ctx, now=self.now)
        self.assertEqual(result["ops_applied"], 1, result)
        row, = self.store.list_active(ctx=self.ctx, now=self.now)
        self.assertEqual(row["valid_until"], "2032-01-05T00:00:00+00:00")

    def test_curator_does_not_add_when_explicit_reschedule_is_proposed_as_add(self):
        original = self.store.add_fact(
            "Juniper booking alpha is scheduled for 2032-01-02 at 11:00.",
            ctx=self.ctx, now=self.now, memory_type="event",
        )
        op = {"action": "ADD", "content": "Juniper booking alpha is scheduled for 2032-01-04 at 11:00.", "memory_type": "event"}
        curator = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps({"ops": [op]}))
        result = curator.curate_turn(f"Reschedule {original['id']} to 2032-01-04.", ctx=self.ctx, now=self.now)
        self.assertEqual(result["results"][0]["reason"], "explicit_episode_command_requires_matching_update")
        self.assertEqual([r["id"] for r in self.store.history(ctx=self.ctx)], [original["id"]])

    def test_remember_explicit_episode_correction_inherits_type_and_visibility(self):
        provider = AstakosMemoryProvider()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        provider.initialize("fictional-session", user_id="fictional-owner", hermes_home=tmp.name, embedder=HashEmbedder())
        self.addCleanup(provider.shutdown)
        original = json.loads(provider.handle_tool_call("astakos_remember", {
            "content": "Juniper booking alpha is scheduled in room Tern.",
            "slot_key": "juniper.booking", "memory_type": "event", "visibility": "user_private",
            "valid_until": "2099-01-03T00:00:00+00:00",
        }))
        result = json.loads(provider.handle_tool_call("astakos_remember", {
            "content": "Juniper booking alpha is scheduled in room Finch.",
            "replaces_id": original["id"], "valid_until": "2099-01-05T00:00:00+00:00",
        }))
        self.assertEqual(result["status"], "updated", result)
        row, = provider._store.list_active(ctx=provider._ctx)
        self.assertEqual((row["memory_type"], row["visibility"]), ("event", "user_private"))
        self.assertEqual(row["valid_until"], "2099-01-03T00:00:00+00:00")

    def test_reschedule_without_a_new_deadline_does_not_extend_temporary_state(self):
        original = self.store.add_fact(
            "Juniper node is offline.", memory_type="temporary_state", ctx=self.ctx, now=self.now,
            valid_until="2032-01-01T14:00:00+00:00",
        )
        result = self.store.update_fact(
            "Juniper node is unavailable.", replaces_id=original["id"],
            reschedule=True, ctx=self.ctx, now=self.now,
        )
        self.assertEqual(result.get("reason"), "reschedule_requires_future_deadline", result)
        self.assertEqual([r["id"] for r in self.store.history(ctx=self.ctx)], [original["id"]])

    def test_same_text_with_distinct_booking_slots_does_not_collapse_appointments(self):
        for kind in ("event", "temporary_state"):
            with self.subTest(kind=kind):
                one = self.store.add_fact(
                    f"Juniper {kind} 2032-01-02 at 11:00.", ctx=self.ctx, now=self.now,
                    memory_type=kind, slot_key=f"juniper.{kind}.a",
                )
                two = self.store.add_fact(
                    f"Juniper {kind} 2032-01-02 at 11:00.", ctx=self.ctx, now=self.now,
                    memory_type=kind, slot_key=f"juniper.{kind}.b",
                )
                self.assertEqual(two["status"], "added", two)
                self.assertNotEqual(one["id"], two["id"])

    def test_curator_reschedule_rejects_a_concurrent_in_place_revision(self):
        content = "Juniper booking alpha 2032-01-02 at 11:00."
        original = self.store.add_fact(content, ctx=self.ctx, now=self.now, memory_type="event")
        op = {
            "action": "UPDATE", "replaces_id": original["id"], "memory_type": "event",
            "content": "Juniper booking alpha 2032-01-04 at 11:00.",
        }

        def judge(*_):
            tightened = self.store.add_fact(content, ctx=self.ctx, now=self.now, memory_type="event",
                                            valid_until="2032-01-02T18:00:00+00:00")
            self.assertEqual(tightened, {"status": "updated", "id": original["id"]})
            return json.dumps({"ops": [op]})

        result = AstakosCurator(self.store, llm_fn=judge).curate_turn(
            f"Reschedule {original['id']} to 2032-01-04.", ctx=self.ctx, now=self.now,
        )
        self.assertEqual(result["results"][0]["reason"], "stale_revision", result)
        actual, = self.store.list_active(ctx=self.ctx, now=self.now)
        self.assertEqual(actual["id"], original["id"])
