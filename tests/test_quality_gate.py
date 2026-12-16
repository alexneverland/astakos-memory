"""Quality checks on curator proposals; no live model or personal data."""
import json
from pathlib import Path
import tempfile
import unittest

from astakos_memory import AstakosMemoryProvider
from astakos_memory.curator import AstakosCurator, _parse_ops_json, validate_curator_op
from astakos_memory.embedder import HashEmbedder


class QualityGateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.provider = AstakosMemoryProvider()
        self.addCleanup(self.provider.shutdown)
        self.provider.initialize("one", hermes_home=str(home), db_path=str(home/"facts.db"),
                                 embedder=HashEmbedder(), user_id="owner", platform="desktop")
        self.ctx = self.provider._turn_ctx()
        self.store = self.provider._store

    def curate(self, ops, user="Nimbus upload uses a lock."):
        calls = []
        def judge(system, prompt):
            calls.append((system, prompt))
            return json.dumps({"ops": ops})
        result = AstakosCurator(self.store, llm_fn=judge).curate_turn(user, "Acknowledged.", ctx=self.ctx)
        self.assertEqual(1, len(calls))
        return result

    def test_strict_json_rejects_duplicate_keys_and_nonfinite_values(self):
        for raw in (
            '{"ops": [], "ops": []}',
            '{"ops": [{"action": "ADD", "content": "a", "content": "b"}]}',
            '{"ops": [{"structured_value": {"value": 1, "value": 2}}]}',
            '{"ops": [{"importance": NaN}]}',
            '{"ops": [{"confidence": Infinity}]}',
            '{"ops": [{"confidence": 1e999}]}',
        ):
            self.assertEqual((None, "invalid_json"), _parse_ops_json(raw), raw)
        self.assertEqual(([{"action":"NOOP"}], ""), _parse_ops_json('{"ops":[{"action":"NOOP"}]}'))

    def test_invalid_supplied_field_types_and_values(self):
        base = {"action":"ADD", "content":"Nimbus supports uploads."}
        for change in (
            {"content":["Nimbus","upload"]}, {"content":123}, {"entity":{"name":"Nimbus"}},
            {"aliases":["Nimbus",42]}, {"relationships":[42]}, {"source_ids":{}},
            {"memory_type":"guess"}, {"verification_state":"trusted_by_magic"},
            {"visibility":"everyone"}, {"applicable_channel":"invalid"},
            {"visibility":"session","scope":"global"},
            {"verification_state":"assistant_inferred","importance":True},
            {"verification_state":"uncertain","confidence":"0.9"},
            {"verification_state":"assistant_inferred","confidence":1.1},
            {"source_ids":["wrong-action"]}, {"replacement_facts":[{"content":"wrong action"}]},
        ):
            with self.subTest(change=change):
                op, error = validate_curator_op({**base,**change}, allowed_ids=set(),
                                  user_text=base["content"], allow_forget=False)
                self.assertIsNone(op,change)
                self.assertTrue(error)

    def test_bad_optional_scores_do_not_discard_confirmed_content(self):
        op={"action":"ADD","content":"Nimbus supports uploads.","importance":"high",
            "confidence":True,"verification_state":"user_confirmed"}
        validated,error=validate_curator_op(op,allowed_ids=set(),user_text=op["content"],allow_forget=False)
        self.assertEqual("",error)
        self.assertNotIn("importance",validated)
        self.assertNotIn("confidence",validated)
        self.assertEqual(1,self.curate([op])["ops_applied"])

    def test_greek_question_is_not_a_durable_statement(self):
        question="\u03a0\u03bf\u03b9\u03bf \u03b5\u03af\u03bd\u03b1\u03b9 \u03c4\u03bf \u03cc\u03c1\u03b9\u03bf Nimbus;"
        result=self.curate([{"action":"ADD","content":question}])
        self.assertEqual(0,result["ops_applied"])
        self.assertEqual("quality_question_not_fact",result["results"][0]["reason"])

    def test_invalid_split_fields_rejected_without_writing(self):
        fid=self.store.add_fact("Nimbus supports uploads and exports.",ctx=self.ctx)["id"]
        result=self.curate([{"action":"SPLIT_UPDATE","replaces_id":fid,
                            "replacement_facts":[{"content":"Nimbus supports uploads."},
                                                 {"content":{"invented":"value"}}]}])
        self.assertEqual(0,result["ops_applied"],result)
        self.assertEqual([fid],[f["id"] for f in self.store.list_active(ctx=self.ctx)])

    def test_noise_and_question_proposals_not_saved(self):
        result=self.curate([{"action":"ADD","content":c} for c in (
            "Thanks!", "Sounds good.", "OK", "...", "stdout: 1234",
            "What is the Nimbus upload limit?", "\u039d\u03b1\u03b9!", "\u0395\u03c5\u03c7\u03b1\u03c1\u03b9\u03c3\u03c4\u03ce!"
        )])
        self.assertEqual(0,result["ops_applied"],result)
        self.assertTrue(all(r["reason"].startswith("quality_") for r in result["results"]))
        self.assertEqual([],self.store.list_active(ctx=self.ctx))

    def test_contextual_acknowledgment_shaped_values_are_preserved(self):
        cases = [
            ("No", "Nimbus", "supports_uploads", "Nimbus does not support uploads."),
            ("K", "Orion", "temperature_unit", "Orion uses K as its temperature unit."),
            ("\u039d\u03b1\u03b9", "Cedar", "supports_export", "\u03a4\u03bf Cedar \u03c5\u03c0\u03bf\u03c3\u03c4\u03b7\u03c1\u03af\u03b6\u03b5\u03b9 export."),
            ("\u038c\u03c7\u03b9", "Atlas", "supports_export", "\u03a4\u03bf Atlas \u03b4\u03b5\u03bd \u03c5\u03c0\u03bf\u03c3\u03c4\u03b7\u03c1\u03af\u03b6\u03b5\u03b9 export."),
        ]
        for value, entity, attribute, user in cases:
            with self.subTest(value=value):
                op = {"action":"ADD","content":value,"entity":entity,"attribute":attribute,
                      "slot_key":entity.lower()+"."+attribute,"verification_state":"user_confirmed"}
                result = self.curate([op], user=user)
                self.assertEqual(1,result["ops_applied"],result)
        self.assertEqual(
            {(v,e,a) for v,e,a,_ in cases},
            {(f["content"],f["entity"],f["attribute"]) for f in self.store.list_active(ctx=self.ctx)},
        )

    def test_partial_or_missing_context_does_not_rescue_acknowledgments(self):
        for context in ({}, {"entity":"Nimbus"}, {"attribute":"supports_uploads"},
                        {"slot_key":"nimbus.supports_uploads"},
                        {"entity":"Nimbus","attribute":" "},
                        {"entity":"...","attribute":"supports_uploads"}):
            result = self.curate([{"action":"ADD","content":"No",**context}])
            self.assertEqual(0,result["ops_applied"],result)
            self.assertEqual("quality_noninformative_content",result["results"][0]["reason"])
        self.assertEqual([],self.store.list_active(ctx=self.ctx))

    def test_context_does_not_rescue_noise_questions_or_weak_inferences(self):
        context = {"entity":"Nimbus","attribute":"status","slot_key":"nimbus.status"}
        for content in ("...", "stdout: 1234", '{"status":"ok"}', "What is the status?"):
            result = self.curate([{"action":"ADD","content":content,**context}])
            self.assertEqual(0,result["ops_applied"],result)
        result = self.curate([{"action":"ADD","content":"No",**context,
                               "verification_state":"uncertain","importance":0.2,"confidence":0.2}])
        self.assertEqual(0,result["ops_applied"],result)
        self.assertEqual("quality_low_value_inference",result["results"][0]["reason"])
        self.assertEqual([],self.store.list_active(ctx=self.ctx))

    def test_weak_inference_rejected_useful_short_values_kept(self):
        result=self.curate([
            {"action":"ADD","content":"Nimbus might have an optional exporter.",
             "verification_state":"assistant_inferred","confidence":0.3,"importance":0.3},
            {"action":"ADD","content":"ZIP","entity":"Nimbus","attribute":"format","slot_key":"nimbus.format"},
            {"action":"ADD","content":"Nimbus supports uploads.","verification_state":"user_confirmed",
             "importance":0.3,"confidence":0.3},
        ])
        self.assertEqual(2,result["ops_applied"],result)
        self.assertEqual("quality_low_value_inference",result["results"][0]["reason"])
        self.assertEqual({"ZIP","Nimbus supports uploads."},{f["content"] for f in self.store.list_active(ctx=self.ctx)})

    def test_useful_inference_still_saved_and_labelled(self):
        content="Nimbus upload uses a lock."
        result=self.curate([{"action":"ADD","content":content,"entity":"Nimbus","attribute":"lock",
                            "verification_state":"assistant_inferred","confidence":0.7,"importance":0.8}])
        self.assertEqual(1,result["ops_applied"],result)
        out=self.provider.prefetch("How does Nimbus upload use a lock?")
        self.assertIn(content,out)
        self.assertIn("unconfirmed memory",out)
        r=json.loads(self.provider.handle_tool_call("astakos_recall",{"query":"Nimbus upload lock","limit":1}))
        self.assertEqual("assistant_inferred",r["results"][0]["verification_state"])

    def test_document_exact_copy_does_not_lose_provenance(self):
        content="Nimbus upload limit is 24 MB."
        ref={"document_id":"nimbus","fragment_key":"limit","title":"Nimbus manual",
             "version":"v1","locator":"Page 4","kind":"excerpt"}
        res=json.loads(self.provider.handle_tool_call("astakos_remember",{"content":content,"entity":"Nimbus",
             "attribute":"limit","structured_value":{"document_v1":ref}}))
        self.assertEqual("added",res["status"],res)
        result=self.curate([{"action":"ADD","content":content,"verification_state":"user_confirmed",
                             "entity":"Nimbus","slot_key":"nimbus.limit"}],user="What does the Nimbus manual say about upload limit?")
        self.assertEqual(0,result["ops_applied"],result)
        self.assertEqual("quality_document_copy_requires_source",result["results"][0]["reason"])
        facts=self.store.list_active(ctx=self.ctx)
        self.assertEqual(1,len(facts))
        self.assertEqual(ref,facts[0]["structured_value"]["document_v1"])

    def test_confirmed_fact_and_lifecycle_not_blocked(self):
        result=self.curate([
            {"action":"ADD","content":"Nimbus uses CSV export.","entity":"Nimbus","attribute":"format"},
            {"action":"ADD","content":"Waiting for the Nimbus delivery.","entity":"Nimbus",
             "memory_type":"fact","verification_state":"user_confirmed","structured_value":{
                 "followup_v1":{"category":"delivery","episode_key":"nimbus_delivery","status":"pending","responsibility":"owner"}}},
        ],user="Nimbus uses CSV export and I am waiting for its delivery.")
        self.assertEqual(2,result["ops_applied"],result)
        self.assertEqual(2,len(self.store.list_active(ctx=self.ctx)))

    def test_invalid_proposal_does_not_block_independent_fact(self):
        result=self.curate([{"action":"ADD","content":{"bad":"value"}},
                            {"action":"ADD","content":"Nimbus supports uploads."}])
        self.assertEqual(1,result["ops_applied"],result)
        self.assertEqual("invalid_field_type:content",result["results"][0]["reason"])

    def test_weak_inference_with_omitted_importance_is_rejected_without_dropping_important_uncertain(self):
        result = self.curate([
            {"action": "ADD", "content": "It might rain tomorrow afternoon.",
             "entity": "Weather", "attribute": "guess",
             "verification_state": "uncertain", "confidence": 0.2},
            {"action": "ADD", "content": "Nimbus disk SMART errors reported intermittently.",
             "entity": "Nimbus", "attribute": "health",
             "verification_state": "uncertain", "confidence": 0.4, "importance": 0.85},
            {"action": "ADD", "content": "Nimbus supports TLS 1.3.",
             "entity": "Nimbus", "attribute": "tls",
             "verification_state": "user_confirmed", "confidence": 0.3},
        ])
        self.assertEqual("quality_low_value_inference", result["results"][0]["reason"])
        self.assertEqual(2, result["ops_applied"], result)
        contents = {f["content"] for f in self.store.list_active(ctx=self.ctx)}
        self.assertNotIn("It might rain tomorrow afternoon.", contents)
        self.assertIn("Nimbus disk SMART errors reported intermittently.", contents)
        self.assertIn("Nimbus supports TLS 1.3.", contents)

if __name__=="__main__":
    unittest.main()
