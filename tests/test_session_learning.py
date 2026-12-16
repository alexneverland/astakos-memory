"""Synthetic tests for owner-evidenced procedural learning."""
import json
from pathlib import Path
import tempfile
import unittest

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext
from astakos_memory.curator import AstakosCurator
from astakos_memory.embedder import HashEmbedder
from astakos_memory.store import AstakosStore


class SessionLearningTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.store = AstakosStore(self.home / "facts.db", HashEmbedder(), profile_id="synthetic")
        self.addCleanup(self.store.close)
        self.ctx = AccessContext(profile_id="synthetic", user_id="owner", session_id="one",
                                 verified_channel="desktop")
        self.report = "The Nimbus upload worked when I acquired the lock before upload."
        self.lesson = {
            "action": "ADD", "content": "For Nimbus upload, acquire the lock before upload.",
            "entity": "Nimbus", "attribute": "learned_lesson",
            "slot_key": "lesson.nimbus.upload_lock", "memory_type": "procedure",
            "verification_state": "user_confirmed",
            "lesson_evidence": self.report, "visibility": "global",
        }

    def run_op(self, op, user=None, ctx=None, **kw):
        calls = []
        def judge(system, prompt):
            calls.append((system, prompt))
            return json.dumps({"ops": [op]})
        result = AstakosCurator(self.store, llm_fn=judge).curate_turn(
            self.report if user is None else user, "Acknowledged the result.",
            ctx=ctx or self.ctx, **kw)
        self.assertLessEqual(len(calls), 1)
        return result, calls

    def test_owner_confirmed_lesson_recalled_across_sessions(self):
        result, calls = self.run_op(self.lesson, previous_assistant_text="Try acquiring the lock first.")
        self.assertEqual(1, len(calls))
        self.assertIn("Session learning:", calls[0][1])
        self.assertEqual(1, result["ops_applied"], result)
        fact, = self.store.list_active(ctx=self.ctx)
        self.assertEqual("procedure", fact["memory_type"])
        self.assertEqual("learned_lesson", fact["attribute"])
        self.assertEqual("user_private", fact["visibility"])
        self.assertEqual("owner", fact["owner_user_id"])
        self.assertIsNone(fact["applicable_channel"])
        self.assertEqual({}, fact["structured_value"])
        self.assertNotIn(self.report, json.dumps({k:v for k,v in fact.items() if k != "_vec"}))
        other = AccessContext(profile_id="synthetic", user_id="owner", session_id="two",
                              verified_channel="telegram")
        hits, _ = self.store.search_active("How do I upload Nimbus with a lock?", ctx=other, top_k=5)
        self.assertEqual([fact["id"]], [f["id"] for f in hits])
        self.assertEqual([], self.store.list_active(ctx=AccessContext(profile_id="synthetic", user_id="stranger")))
        self.assertEqual([], self.store.list_active(ctx=AccessContext(profile_id="synthetic")))

    def test_updates_keep_lineage(self):
        self.assertEqual(1, self.run_op(self.lesson)[0]["ops_applied"])
        old, = self.store.list_active(ctx=self.ctx)
        report = "The Nimbus upload now works with a shared lock before upload."
        change = {**self.lesson, "action":"UPDATE", "replaces_id":old["id"],
                  "content":"For Nimbus upload, acquire the shared lock before upload.",
                  "lesson_evidence":report}
        result, calls = self.run_op(change, user=report)
        self.assertEqual(1, len(calls))
        self.assertEqual(1, result["ops_applied"], result)
        current, = self.store.list_active(ctx=self.ctx)
        self.assertEqual(2, current["revision"])
        self.assertEqual("user_private", current["visibility"])
        history = self.store.history(ctx=self.ctx)
        self.assertEqual(2, len(history))
        self.assertEqual(current["id"], next(f for f in history if f["id"] == old["id"])["superseded_by"])

    def test_fabricated_missing_or_assistant_only_evidence_rejected(self):
        for op, user in (
            ({**self.lesson, "lesson_evidence":"I verified a totally different outcome."}, self.report),
            ({k:v for k,v in self.lesson.items() if k != "lesson_evidence"}, self.report),
            ({**self.lesson, "lesson_evidence":"That sounds good"}, "That sounds good"),
            ({**self.lesson, "lesson_evidence":"Nimbus sounds good"}, "Nimbus sounds good"),
            ({**self.lesson, "lesson_evidence":"Acknowledged the result."}, "Please propose a procedure."),
            ({**self.lesson, "verification_state":"assistant_inferred"}, self.report),
            ({k:v for k,v in self.lesson.items() if k != "verification_state"}, self.report),
        ):
            with self.subTest(op=op, user=user):
                result, calls = self.run_op(op, user=user)
                self.assertEqual(0, result["ops_applied"], result)
        self.assertEqual([], self.store.list_active(ctx=self.ctx))

    def test_unknown_owner_and_lifecycle_turn_cannot_create_lesson(self):
        for ctx, kw in ((AccessContext(profile_id="synthetic", session_id="one"), {}),
                        (self.ctx, {"scheduling_handled":True}),
                        (self.ctx, {"steering_updates":("Additional context.",)})):
            result, calls = self.run_op(self.lesson, ctx=ctx, **kw)
            self.assertEqual(0, result["ops_applied"], result)
            if calls:
                self.assertNotIn("Session learning:", calls[0][1])
        self.assertEqual([], self.store.list_active(ctx=self.ctx))

    def test_session_and_channel_sources_remain_scoped(self):
        added = self.store.add_fact("Nimbus upload uses a lock.", entity="Nimbus",
                                    visibility="session", applicable_channel="desktop", ctx=self.ctx)
        self.assertEqual("added", added["status"])
        result, _ = self.run_op(self.lesson)
        self.assertEqual(1, result["ops_applied"], result)
        lesson = next(f for f in self.store.list_active(ctx=self.ctx) if f["attribute"] == "learned_lesson")
        self.assertEqual("session", lesson["visibility"])
        self.assertEqual("desktop", lesson["applicable_channel"])
        self.assertEqual([], self.store.list_active(ctx=AccessContext(profile_id="synthetic",
                         user_id="owner", session_id="other", verified_channel="desktop")))
        self.assertEqual([], self.store.list_active(ctx=AccessContext(profile_id="synthetic",
                         user_id="owner", session_id="one", verified_channel="telegram")))

    def test_shared_owner_opt_in_preserves_explicit_session_lesson_channel(self):
        for suffix, visibility, default_scope in (
                ("explicit", "session", "global"), ("default", "global", "session")):
            op = {**self.lesson, "slot_key":"lesson.nimbus."+suffix,
                  "visibility":visibility, "applicable_channel":"desktop",
                  "content":self.lesson["content"]+" Context: "+suffix+"."}
            result, _ = self.run_op(op, share_owner_channels=True, default_scope=default_scope)
            self.assertEqual(1, result["ops_applied"], result)
        rows = self.store.list_active(ctx=self.ctx)
        self.assertEqual(2, len(rows))
        self.assertTrue(all(f["visibility"]=="session" and f["applicable_channel"]=="desktop"
                            for f in rows), rows)
        other = AccessContext(profile_id="synthetic", user_id="owner", session_id="one",
                              verified_channel="telegram")
        self.assertEqual([], self.store.list_active(ctx=other))

    def test_shared_owner_opt_in_preserves_channel_when_session_source_requires_it(self):
        added = self.store.add_fact("Nimbus upload uses a lock.", entity="Nimbus",
                                    visibility="session", ctx=self.ctx)
        self.assertEqual("added", added["status"])
        result, _ = self.run_op({**self.lesson, "applicable_channel":"desktop"},
                                share_owner_channels=True)
        self.assertEqual(1, result["ops_applied"], result)
        lesson = next(f for f in self.store.list_active(ctx=self.ctx)
                      if f["attribute"]=="learned_lesson")
        self.assertEqual(("session","desktop"),(lesson["visibility"],lesson["applicable_channel"]))

    def test_shared_owner_opt_in_shares_non_session_lesson(self):
        result, _ = self.run_op({**self.lesson, "applicable_channel":"desktop"},
                                share_owner_channels=True)
        self.assertEqual(1, result["ops_applied"], result)
        lesson, = self.store.list_active(ctx=self.ctx)
        self.assertEqual(("user_private",None),(lesson["visibility"],lesson["applicable_channel"]))
        other = AccessContext(profile_id="synthetic", user_id="owner", session_id="two",
                              verified_channel="telegram")
        self.assertEqual([lesson["id"]], [f["id"] for f in self.store.list_active(ctx=other)])

    def test_lesson_cannot_smuggle_other_record_types(self):
        for extra in (
            {"memory_type":"fact"},
            {"structured_value":{"followup_v1":{"category":"task","status":"pending"}}},
            {"relationships":[{"predicate":"uses","object":"Other"}]},
            {"applicable_channel":"telegram"},
            {"slot_key":"ordinary.nimbus"},
            {"valid_until":"2030-01-01"},
        ):
            result, _ = self.run_op({**self.lesson, **extra})
            self.assertEqual(0, result["ops_applied"], result)
        self.assertEqual([], self.store.list_active(ctx=self.ctx))

    def test_ordinary_procedures_unchanged(self):
        result, _ = self.run_op({"action":"ADD","memory_type":"procedure",
                                "content":"Nimbus supports a manual upload procedure.",
                                "entity":"Nimbus", "slot_key":"nimbus.manual"})
        self.assertEqual(1, result["ops_applied"], result)

    def test_no_implicit_or_unmarked_lesson_update(self):
        self.assertEqual(1, self.run_op(self.lesson)[0]["ops_applied"])
        original, = self.store.list_active(ctx=self.ctx)
        for op in (
            {"action":"UPDATE","replaces_id":original["id"],"content":"Different content."},
            {"action":"UPDATE","slot_key":self.lesson["slot_key"],"content":"Different content."},
            {**self.lesson, "action":"UPDATE"},
        ):
            result, _ = self.run_op(op)
            self.assertEqual(0, result["ops_applied"], result)
        self.assertEqual([original["id"]], [f["id"] for f in self.store.list_active(ctx=self.ctx)])

    def test_lesson_evidence_is_not_a_persistent_raw_turn(self):
        report = "The Nimbus upload worked when I acquired the lock before upload. Extra temporary details."
        result, _ = self.run_op(self.lesson, user=report)
        self.assertEqual(1, result["ops_applied"], result)
        fact, = self.store.list_active(ctx=self.ctx)
        self.assertEqual(self.lesson["content"], fact["content"])
        self.assertNotIn("lesson_evidence", json.dumps({k:v for k,v in fact.items() if k != "_vec"}))

    def test_greek_and_greeklish_owner_evidence(self):
        for suffix, report, content in (
            ("el", "\u03a4\u03bf Nimbus upload \u03b4\u03bf\u03cd\u03bb\u03b5\u03c8\u03b5 \u03bc\u03b5 lock.", "\u0393\u03b9\u03b1 Nimbus upload, \u03c7\u03c1\u03b7\u03c3\u03b9\u03bc\u03bf\u03c0\u03bf\u03af\u03b7\u03c3\u03b5 lock."),
            ("grl", "To Nimbus upload doulepse me lock.", "Gia Nimbus upload, vale lock."),
        ):
            op = {**self.lesson, "slot_key":"lesson.nimbus."+suffix,
                  "lesson_evidence":report, "content":content}
            result, calls = self.run_op(op, user=report)
            self.assertEqual(1, len(calls))
            self.assertEqual(1, result["ops_applied"], result)

    def test_learning_is_not_confirmation_of_a_pending_task(self):
        from astakos_memory.followup import project_followup_for_shortlist
        result, calls = self.run_op(self.lesson)
        self.assertEqual(1, result["ops_applied"])
        fact, = self.store.list_active(ctx=self.ctx)
        self.assertIsNone(project_followup_for_shortlist(fact["structured_value"]))

    def test_one_lesson_per_turn_preserves_independent_fact(self):
        second = {**self.lesson, "content":"For Nimbus upload, use a lock.",
                  "slot_key":"lesson.nimbus.second"}
        ordinary = {"action":"ADD","content":"Nimbus supports uploads.",
                    "entity":"Nimbus","slot_key":"nimbus.support"}
        calls = []
        def judge(*args):
            calls.append(args)
            return json.dumps({"ops":[self.lesson, second, ordinary]})
        result = AstakosCurator(self.store, llm_fn=judge).curate_turn(
            self.report, "Acknowledged.", ctx=self.ctx)
        self.assertEqual(1, len(calls))
        self.assertEqual(2, result["ops_applied"], result)
        self.assertEqual("lesson_limit_per_turn", result["results"][1]["reason"])

    def test_explicit_forget_still_allowed(self):
        self.assertEqual(1, self.run_op(self.lesson)[0]["ops_applied"])
        fact, = self.store.list_active(ctx=self.ctx)
        result, calls = self.run_op({"action":"FORGET","replaces_id":fact["id"]},
                                     user="Forget the Nimbus upload lock lesson.")
        self.assertEqual(1, result["ops_applied"], result)
        self.assertEqual([], self.store.list_active(ctx=self.ctx))

    def test_provider_prefetch_returns_procedure_after_curation(self):
        provider = AstakosMemoryProvider()
        self.addCleanup(provider.shutdown)
        provider.initialize("one", hermes_home=str(self.home/"profile"), db_path=str(self.store.db_path),
                            embedder=HashEmbedder(), user_id="owner", platform="desktop")
        ctx = provider._turn_ctx()
        result, calls = self.run_op(self.lesson, ctx=ctx)
        self.assertEqual(1, result["ops_applied"], result)
        out = provider.prefetch("How do I upload Nimbus with a lock?")
        self.assertIn(self.lesson["content"], out)
        self.assertIn("learned procedure; apply only if context matches", out)

    def test_astakos_remember_blocks_reserved_learned_lesson_bypass(self):
        provider = AstakosMemoryProvider()
        self.addCleanup(provider.shutdown)
        provider.initialize("one", hermes_home=str(self.home / "profile2"), db_path=str(self.store.db_path),
                            embedder=HashEmbedder(), user_id="owner", platform="desktop")
        for args in (
            {"content": "Bypass lesson.", "memory_type": "procedure", "attribute": "learned_lesson", "slot_key": "lesson.bypass"},
            {"content": "Bypass by slot.", "memory_type": "procedure", "slot_key": "lesson.only"},
            {"content": "Bypass by attr.", "memory_type": "procedure", "attribute": "learned_lesson"},
        ):
            res = json.loads(provider.handle_tool_call("astakos_remember", args))
            self.assertEqual("rejected", res["status"], res)
            self.assertEqual("reserved_learned_lesson", res["reason"], res)
        # Ordinary procedures still succeed cleanly.
        ok = json.loads(provider.handle_tool_call("astakos_remember", {
            "content": "Nimbus supports manual restart.", "entity": "Nimbus",
            "attribute": "runbook", "slot_key": "nimbus.runbook", "memory_type": "procedure",
        }))
        self.assertEqual("added", ok["status"], ok)

    def test_cross_script_greeklish_to_greek_and_greek_to_greeklish_learning(self):
        cases = (
            ("grl_to_el", "Router",
             "Sto router xreiazetai epanekkinisi meta to update gia na doulepsei.",
             "Στο router χρειάζεται επανεκκίνηση μετά το update."),
            ("el_to_grl", "Router",
             "Στο router χρειάζεται επανεκκίνηση μετά το update για να δουλέψει.",
             "Sto router xreiazetai epanekkinisi meta to update."),
            ("grl_ent_el", "Δρομολογητής",
             "O dromologitis xreiazetai rythmisi meta to restart.",
             "Ο Δρομολογητής χρειάζεται ρύθμιση μετά το restart."),
        )
        for suffix, entity, report, lesson_content in cases:
            op = {
                **self.lesson,
                "entity": entity,
                "slot_key": f"lesson.{suffix}",
                "content": lesson_content,
                "lesson_evidence": report,
            }
            res, _ = self.run_op(op, user=report)
            self.assertEqual(1, res["ops_applied"], (suffix, res))
        # Negative: unrelated Greeklish evidence cannot pass cross-script check.
        bad = {
            **self.lesson,
            "entity": "Router",
            "slot_key": "lesson.bad_cross",
            "content": "Στο router χρειάζεται επανεκκίνηση.",
            "lesson_evidence": "To router exei kalodio ethernet.",
        }
        bad_res, _ = self.run_op(bad, user="To router exei kalodio ethernet.")
        self.assertEqual(0, bad_res["ops_applied"], bad_res)


if __name__ == "__main__":
    unittest.main()
