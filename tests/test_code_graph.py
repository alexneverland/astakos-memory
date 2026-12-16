"""Version-pinned code graph tests (fictional repositories, no source access)."""
import json
from pathlib import Path
import tempfile
import unittest

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext
from astakos_memory.document import document_slot, validate_document
from astakos_memory.embedder import HashEmbedder


class CodeGraphTests(unittest.TestCase):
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
        self.sha = "a"*40

    def args(self, subject="app.run", obj="lib.load", *, repo="nimbus", sha=None, predicate="calls", fragment=None):
        ref = {"document_id":repo, "fragment_key":fragment or "edge",
               "title":"Nimbus source", "version":sha or self.sha, "locator":"app.py:7",
               "kind":"summary", "code_edge":{"subject":subject,"predicate":predicate,"object":obj}}
        return {"content":f"{subject} {predicate} {obj}.", "entity":subject,
                "structured_value":{"document_v1":ref}}

    def remember(self, args=None, **kw):
        return json.loads(self.provider.handle_tool_call("astakos_remember", {**(args or self.args()), **kw}))

    def query(self, **kw):
        return {"document_id":"nimbus", "version":self.sha, "symbol":"app.run", **kw}

    def graph(self, limit=15, **kw):
        return json.loads(self.provider.handle_tool_call("astakos_recall",
                         {"query":"","code_graph":self.query(**kw),"limit":limit}))

    def add(self, *args, **kw):
        r=self.remember(self.args(*args,**kw))
        self.assertEqual("added",r["status"],r)
        return r["id"]

    def test_outgoing_and_incoming_paths(self):
        one=self.add()
        two=self.add("lib.load","db.read")
        self.add("db.read","app.run")
        r=self.graph(depth=2)
        self.assertEqual("ok",r["status"])
        self.assertEqual([(one,1),(two,2)],[(x["id"],x["depth"]) for x in r["results"]])
        self.assertEqual("uncertain",r["results"][0]["verification_state"])
        self.assertEqual("app.py:7",r["results"][0]["document_v1"]["locator"])
        self.assertEqual([two,one],[x["id"] for x in self.graph(symbol="db.read",direction="incoming",depth=2)["results"]])

    def test_exact_commit_repository_and_symbol_case(self):
        one=self.add()
        other=self.add(sha="b"*40)
        self.add("lib.load","db.read",sha="b"*40)
        self.add("lib.load","db.read",repo="other")
        self.add("App.run","other.load")
        self.assertEqual([one],[x["id"] for x in self.graph(depth=2)["results"]])
        self.assertIn(other,[x["id"] for x in self.graph(version="b"*40,depth=2)["results"]])
        self.assertEqual(0,self.graph(version="c"*40)["count"])

    def test_generic_recall_and_aliases_exclude_code(self):
        self.add()
        self.assertEqual([],self.store.search_active("app.run",ctx=self.ctx)[0])
        self.assertEqual("",self.provider.prefetch("What does app.run call?"))
        self.assertEqual(set(),self.store.active_entities_and_aliases(ctx=self.ctx)[0])
        self.assertEqual(0,json.loads(self.provider.handle_tool_call("astakos_recall",{"query":"app.run"}))["count"])
        # Ordinary facts remain searchable.
        r=self.store.add_fact("Nimbus supports uploads.",entity="Nimbus",ctx=self.ctx)
        self.assertEqual("added",r["status"])
        self.assertEqual([r["id"]],[x["id"] for x in self.store.search_active("Nimbus uploads",ctx=self.ctx)[0]])

    def test_no_scope_leak(self):
        first=self.remember(visibility="session",applicable_channel="desktop")
        self.assertEqual("added",first["status"],first)
        self.assertEqual(1,self.graph()["count"])
        for c in (
            AccessContext(profile_id=self.ctx.profile_id,user_id="other",session_id="one",verified_channel="desktop"),
            AccessContext(profile_id=self.ctx.profile_id,user_id="owner",session_id="two",verified_channel="desktop"),
            AccessContext(profile_id=self.ctx.profile_id,user_id="owner",session_id="one",verified_channel="telegram"),
            AccessContext(profile_id="other",user_id="owner",session_id="one",verified_channel="desktop"),
        ):
            self.assertEqual(0,self.store.recall_code_graph(self.query(),ctx=c)["count"])
        self.assertEqual("rejected",self.store.recall_code_graph(self.query(),ctx=AccessContext(profile_id=self.ctx.profile_id))["status"])

    def test_forget_and_exact_correction(self):
        fid=self.add()
        self.assertEqual("noop_duplicate",self.remember()["status"])
        wrong=self.args(sha="b"*40)
        self.assertEqual("rejected",self.remember(wrong,replaces_id=fid,expected_revision=1)["status"])
        wrong=self.args(obj="other.load")
        self.assertEqual("rejected",self.remember(wrong,replaces_id=fid,expected_revision=1)["status"])
        args=self.args()
        args["structured_value"]["document_v1"]["locator"]="app.py:9"
        self.assertEqual("rejected",self.remember(args,replaces_id=fid,expected_revision=2)["status"])
        updated=self.remember(args,replaces_id=fid,expected_revision=1)
        self.assertEqual("updated",updated["status"],updated)
        self.assertEqual(2,self.graph()["results"][0]["revision"])
        self.assertEqual("app.py:9",self.graph()["results"][0]["document_v1"]["locator"])
        self.assertTrue(json.loads(self.provider.handle_tool_call("astakos_forget",{"fact_id":updated["id"]}))["forgotten"])
        self.assertEqual(0,self.graph()["count"])

    def test_invalid_queries_and_records(self):
        for kw in ({"version":"main"},{"symbol":"../private"},{"depth":True},{"depth":3},{"direction":"both"},{"document_id":"../../other"}):
            self.assertEqual("rejected",self.graph(**kw)["status"],kw)
        self.assertEqual("rejected",self.graph(limit=True)["status"])
        for args in (self.args(sha="main"),self.args(subject="../private"),self.args(predicate="guessed")):
            self.assertEqual("rejected",self.remember(args)["status"],args)
        self.assertEqual([],self.store.list_active(ctx=self.ctx))

    def test_budget_and_cycles(self):
        self.add("app.run","lib.load")
        self.add("lib.load","app.run")
        self.assertEqual(2,self.graph(depth=2)["count"])
        self.assertEqual("abstained",self.graph(depth=2,limit=1)["status"])
        for i in range(8):
            self.add("app.run",f"lib.extra{i}")
        r=self.graph()
        self.assertEqual("abstained",r["status"])
        self.assertEqual([],r["results"])

    def test_ordinary_update_merge_split_cannot_mutate_graph(self):
        fid=self.add()
        other=self.add("lib.load","db.read")
        self.assertEqual("rejected",self.remember({"content":"Changed"},replaces_id=fid,expected_revision=1)["status"])
        self.assertEqual("rejected",self.store.split_update_fact(fid,[{"content":"Changed"}],ctx=self.ctx)["status"])
        self.assertEqual("rejected",self.store.merge_facts([fid,other],"Merged",ctx=self.ctx)["status"])

if __name__=="__main__":
    unittest.main()
