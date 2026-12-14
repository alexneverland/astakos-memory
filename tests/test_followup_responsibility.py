"""Responsibility classification is explicit; legacy records remain readable."""
import json
import tempfile
import unittest
from pathlib import Path
from astakos_memory.authz import AccessContext
from astakos_memory.curator import AstakosCurator, validate_curator_op
from astakos_memory.embedder import HashEmbedder
from astakos_memory.followup import sanitize_followup_v1, reconcile_followup_patch
from astakos_memory.store import AstakosStore

class ResponsibilityTests(unittest.TestCase):
    def setUp(self):
        self.base = {"category": "task", "status": "scheduled", "episode_key": "test-job"}
        self.ctx = AccessContext(profile_id="test", user_id="owner", session_id="s",
                                 origin_channel="telegram", verified_channel="telegram")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = AstakosStore(Path(temp.name)/"memory.db", HashEmbedder(), profile_id="test")
        self.addCleanup(self.store.close)

    def test_explicit_and_legacy_normalization(self):
        self.assertEqual(sanitize_followup_v1(self.base), self.base)
        for value in ("owner", "agent", "unknown", None, True, [], "OWNER"):
            expected = value if isinstance(value, str) and value in {"owner","agent","unknown"} else "unknown"
            self.assertEqual(sanitize_followup_v1({**self.base, "responsibility":value})["responsibility"], expected)

    def test_new_curator_envelopes_fail_closed_without_responsibility(self):
        for value in ({}, {"responsibility":"agent"}, {"responsibility":"owner"}):
            op = {"action":"ADD","content":"Synthetic pending action", "structured_value":{"followup_v1":{**self.base, **value}}}
            result, reason = validate_curator_op(op, allowed_ids=set(), user_text="Synthetic request", allow_forget=False)
            self.assertFalse(reason)
            self.assertEqual(result["structured_value"]["followup_v1"]["responsibility"], value.get("responsibility","unknown"))

    def test_agent_and_owner_in_same_turn_are_distinct(self):
        calls = []
        def judge(*args):
            calls.append(args)
            return json.dumps({"ops":[
                {"action":"ADD","content":"Assistant scheduled a device check.", "slot_key":"agent.job",
                 "structured_value":{"followup_v1":{**self.base, "responsibility":"agent"}}},
                {"action":"ADD","content":"Owner will buy paper.", "slot_key":"owner.task",
                 "structured_value":{"followup_v1":{**self.base, "episode_key":"owner-task","responsibility":"owner"}}}
            ]})
        result = AstakosCurator(self.store,llm_fn=judge).curate_turn(
            "Please run the device check later. I will buy paper.", "Scheduled.",ctx=self.ctx)
        self.assertEqual(len(calls),1)
        self.assertEqual(result["ops_applied"],2,result)
        self.assertEqual({f["structured_value"]["followup_v1"]["responsibility"] for f in self.store.list_active(ctx=self.ctx)},{"agent","owner"})

    def test_patch_preserves_agent_and_invalid_is_unknown(self):
        old = {"followup_v1":{**self.base,"responsibility":"agent"}}
        for change, expected in (({"status":"pending"},"agent"), ({"responsibility":None},"unknown"), ({"responsibility":"owner"},"owner")):
            patch = {"followup_v1":change}
            merged = {"followup_v1":{**old["followup_v1"],**change}}
            result = reconcile_followup_patch(old, patch, merged)
            self.assertEqual(result["followup_v1"]["responsibility"],expected)

    def test_full_replacement_preserves_same_episode(self):
        old = self.store.add_fact("Assistant scheduled a device check.",ctx=self.ctx,visibility="user_private",
                                 slot_key="test.job",structured_value={"followup_v1":{**self.base,"responsibility":"agent"}})
        self.assertEqual(old["status"],"added")
        updated = self.store.update_fact("Assistant will check the device later.",ctx=self.ctx,replaces_id=old["id"],
                    slot_key="test.job",structured_value={"followup_v1":{**self.base,"status":"pending"}},
                    replace_structured_value=True, source="curator")
        self.assertEqual(updated["status"],"updated",updated)
        [fact] = self.store.list_active(ctx=self.ctx)
        self.assertEqual(fact["structured_value"]["followup_v1"]["responsibility"],"agent")
