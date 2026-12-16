"""Synthetic tests for selective, source-attributed document memory."""
import json
from pathlib import Path
import tempfile
import unittest

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext
from astakos_memory.curator import AstakosCurator
from astakos_memory.document import document_slot, validate_document
from astakos_memory.embedder import HashEmbedder


class DocumentMemoryTests(unittest.TestCase):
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
        self.ref = {"document_id":"nimbus-manual", "fragment_key":"upload-limit",
                    "title":"Nimbus Manual", "version":"v1", "locator":"Page 7", "kind":"excerpt"}
        self.args = {"content":"Nimbus upload limit is 24 MB.", "entity":"Nimbus",
                     "attribute":"limit", "structured_value":{"document_v1":self.ref}}

    def remember(self, **args):
        return json.loads(self.provider.handle_tool_call("astakos_remember", args or self.args))

    def test_selective_capture_and_source_aware_recall(self):
        saved = self.remember()
        self.assertEqual("added", saved["status"], saved)
        fact, = self.store.list_active(ctx=self.ctx)
        self.assertEqual(self.ref, fact["structured_value"]["document_v1"])
        self.assertEqual(document_slot(self.ref), fact["slot_key"])
        self.assertEqual("uncertain", fact["verification_state"])
        self.assertEqual("document", fact["provenance_source"])
        self.assertEqual("user_private", fact["visibility"])
        self.assertEqual("owner", fact["owner_user_id"])
        self.assertEqual("noop_duplicate", self.remember()["status"])
        self.provider.on_session_switch("two", reset=True)
        result = json.loads(self.provider.handle_tool_call("astakos_recall", {"query":"What is the Nimbus upload limit?"}))
        self.assertEqual(self.ref, result["results"][0]["document_v1"])
        self.assertEqual("uncertain", result["results"][0]["verification_state"])
        out = self.provider.prefetch("What is the Nimbus upload limit?")
        self.assertIn(self.args["content"], out)
        self.assertIn("document-reported excerpt", out)
        self.assertIn("Page 7", out)
        self.assertIn("v1", out)
        self.assertIn("Nimbus Manual", out)

    def test_distinct_documents_and_fragments_not_deduped(self):
        for doc, fragment in (("nimbus-manual","upload-limit"), ("nimbus-manual","other-limit"),
                              ("nimbus-guide","upload-limit")):
            ref = {**self.ref,"document_id":doc,"fragment_key":fragment}
            res = self.remember(**{**self.args,"structured_value":{"document_v1":ref}})
            self.assertEqual("added", res["status"], res)
        self.assertEqual(3,len(self.store.list_active(ctx=self.ctx)))

    def test_version_update_requires_exact_id_revision_and_identity(self):
        saved = self.remember()
        fid = saved["id"]
        ref = {**self.ref,"version":"v2","locator":"Section 4","kind":"summary"}
        args = {**self.args,"content":"Nimbus upload limit is 48 MB.",
                "structured_value":{"document_v1":ref}}
        self.assertEqual("conflict_active_slot", self.remember(**args)["status"])
        self.assertEqual("rejected",self.remember(**args,replaces_id=fid)["status"])
        self.assertEqual("stale_revision",self.remember(**args,replaces_id=fid,expected_revision=2)["reason"])
        wrong = {**args,"structured_value":{"document_v1":{**ref,"fragment_key":"other"}}}
        self.assertEqual("rejected",self.remember(**wrong,replaces_id=fid,expected_revision=1)["status"])
        updated = self.remember(**args,replaces_id=fid,expected_revision=1)
        self.assertEqual("updated", updated["status"], updated)
        fact, = self.store.list_active(ctx=self.ctx)
        self.assertEqual(2,fact["revision"])
        self.assertEqual(ref,fact["structured_value"]["document_v1"])
        self.assertEqual("uncertain",fact["verification_state"])
        old = next(f for f in self.store.history(ctx=self.ctx) if f["id"]==fid)
        self.assertEqual(self.ref,old["structured_value"]["document_v1"])
        self.assertEqual(fact["id"],old["superseded_by"])

    def test_wrong_owner_session_and_channel_denied(self):
        self.assertEqual("added",self.remember(**self.args,visibility="session",applicable_channel="desktop")["status"])
        for ctx in (AccessContext(profile_id=self.ctx.profile_id,user_id="other",session_id="one",verified_channel="desktop"),
                    AccessContext(profile_id=self.ctx.profile_id,user_id="owner",session_id="two",verified_channel="desktop"),
                    AccessContext(profile_id=self.ctx.profile_id,user_id="owner",session_id="one",verified_channel="telegram"),
                    AccessContext(profile_id=self.ctx.profile_id,session_id="one",verified_channel="desktop"),
                    AccessContext(profile_id="other",user_id="owner",session_id="one",verified_channel="desktop")):
            with self.subTest(ctx=ctx):
                self.assertEqual([],self.store.list_active(ctx=ctx))
        self.assertEqual("rejected",self.remember(**self.args,applicable_channel="telegram")["status"])

    def test_invalid_metadata_and_reserved_slot_rejected(self):
        for ref in ({**self.ref,"version":""},{**self.ref,"extra":"x"},
                    {**self.ref,"kind":"verified"},{**self.ref,"title":"line\nnext"},
                    {**self.ref,"document_id":"../../private"},
                    {**self.ref,"locator":"password=synthetic-secret-123"}):
            self.assertIsNone(validate_document(ref),ref)
            self.assertEqual("rejected",self.remember(**{**self.args,"structured_value":{"document_v1":ref}})["status"])
        self.assertEqual("rejected",self.remember(content="Nimbus",slot_key=document_slot(self.ref))["status"])
        self.assertEqual("rejected",self.remember(**self.args,visibility="global")["status"])
        self.assertEqual("rejected",self.remember(**self.args,visibility="user_private",scope="session")["status"])
        self.assertEqual("rejected",self.remember(**{**self.args,"structured_value":{"document_v1":self.ref,
                              "followup_v1":{"category":"task","status":"pending"}}})["status"])
        self.assertEqual([],self.store.list_active(ctx=self.ctx))

    def test_document_cannot_be_mutated_via_ordinary_write_paths(self):
        fid=self.remember()["id"]
        self.assertEqual("rejected",self.remember(content="Changed.",replaces_id=fid,expected_revision=1)["status"])
        self.assertEqual("rejected",self.store.update_fact("Changed.",ctx=self.ctx,replaces_id=fid)["status"])
        self.assertEqual("rejected",self.store.split_update_fact(fid,[{"content":"Changed."}],ctx=self.ctx)["status"])
        second=self.store.add_fact("Nimbus supports uploads.",entity="Nimbus",ctx=self.ctx,visibility="user_private")["id"]
        self.assertEqual("rejected",self.store.merge_facts([fid,second],"Nimbus claims.",ctx=self.ctx)["status"])
        self.assertEqual("rejected",self.store.update_fact("Nimbus claims.",ctx=self.ctx,replaces_id=second,
                         expected_revision=1,slot_key=document_slot(self.ref),source="tool",memory_type="fact",
                         structured_value={"document_v1":self.ref},replace_structured_value=True)["status"])

    def test_curator_cannot_create_document_claim(self):
        calls=[]
        def judge(system,prompt):
            calls.append(prompt)
            return json.dumps({"ops":[{"action":"ADD",**self.args,"slot_key":document_slot(self.ref),
                                      "visibility":"user_private"}]})
        res=AstakosCurator(self.store,llm_fn=judge).curate_turn("The Nimbus manual states an upload limit.",
                     "Acknowledged.",ctx=self.ctx)
        self.assertEqual(1,len(calls))
        self.assertEqual(0,res["ops_applied"],res)
        self.assertEqual([],self.store.list_active(ctx=self.ctx))

    def test_curator_preserves_existing_document_provenance(self):
        fid=self.remember()["id"]
        calls=[]
        def judge(system,prompt):
            calls.append(prompt)
            return json.dumps({"ops":[{"action":"UPDATE","replaces_id":fid,
                                      "content":"Nimbus upload limit is 100 MB."}]})
        res=AstakosCurator(self.store,llm_fn=judge).curate_turn("Nimbus upload limit is 100 MB.",
                       "Acknowledged.",ctx=self.ctx)
        self.assertEqual(0,res["ops_applied"],res)
        self.assertIn("Document records are source-attributed claims",calls[0])
        self.assertEqual([fid],[f["id"] for f in self.store.list_active(ctx=self.ctx)])

    def test_document_source_is_not_owner_lifecycle(self):
        args={**self.args,"content":"Nimbus manual: Today the upload is pending."}
        saved=self.remember(**args)
        self.assertEqual("added",saved["status"],saved)
        fact,=self.store.list_active(ctx=self.ctx)
        self.assertEqual("fact",fact["memory_type"])
        self.assertIsNone(fact["valid_until"])
        self.assertNotIn("followup_v1",fact["structured_value"])

    def test_source_update_preserves_subject_and_scope(self):
        saved = self.remember(**self.args, visibility="session", applicable_channel="desktop")
        fid = saved["id"]
        args = {k:v for k,v in self.args.items() if k != "entity"}
        args["content"] = "Nimbus upload limit is 48 MB."
        args["structured_value"] = {"document_v1": {**self.ref,"version":"v2"}}
        self.assertEqual("rejected", self.remember(**args,replaces_id=fid,
                         expected_revision=1,visibility="user_private")["status"])
        self.assertEqual("updated",self.remember(**args,replaces_id=fid,expected_revision=1)["status"])
        current,=self.store.list_active(ctx=self.ctx)
        self.assertEqual("Nimbus",current["entity"])
        self.assertEqual("session",current["visibility"])
        self.assertEqual("desktop",current["applicable_channel"])

    def test_document_metadata_cannot_carry_secret_domain(self):
        self.assertEqual("rejected",self.remember(**self.args,domain="password=synthetic-secret-123")["status"])
        self.assertEqual([],self.store.list_active(ctx=self.ctx))

    def test_forget_document_fragment(self):
        fid=self.remember()["id"]
        result=json.loads(self.provider.handle_tool_call("astakos_forget",{"fact_id":fid}))
        self.assertTrue(result["forgotten"])
        self.assertEqual([],self.store.list_active(ctx=self.ctx))

if __name__=="__main__":
    unittest.main()
