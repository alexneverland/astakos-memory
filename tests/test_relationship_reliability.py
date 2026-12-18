from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from astakos_memory import AstakosMemoryProvider
from astakos_memory.curator import AstakosCurator
from astakos_memory.embedder import HashEmbedder


class RelationshipReliabilityTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.provider = AstakosMemoryProvider()
        self.provider.initialize("synthetic-session", hermes_home=tmp.name, user_id="owner",
                                 platform="desktop", embedder=HashEmbedder())
        self.addCleanup(self.provider.shutdown)
        self.store = self.provider._store
        self.ctx = self.provider._turn_ctx()
        self.now = datetime.now(timezone.utc) - timedelta(minutes=5)

    def curate(self, content, entity, *, action="ADD", now=None, user_text=None, **fields):
        op = {"action": action, "content": content, "verification_state": "user_confirmed", **fields}
        if entity is not None:
            op["entity"] = entity
        judge = Mock(return_value=json.dumps({"ops": [op]}))
        result = AstakosCurator(self.store, llm_fn=judge).curate_turn(
            user_text or content, "I have noted that.", ctx=self.ctx, now=now or self.now,
        )
        judge.assert_called_once()
        self.assertEqual(len(result["results"]), 1, result)
        return result["results"][0]

    def edges(self):
        return [dict(row) for row in self.store._conn.execute(
            "SELECT * FROM entity_relationships ORDER BY created_at, id",
        )]

    def test_curator_persists_equivalent_predicates_in_three_languages(self):
        for text, entity, predicate, obj in (
            ("Project Vortex is hosted on Atlas.", "Vortex", "hosted_on", "Atlas"),
            ("Το Nimbus φιλοξενείται στο Orion.", "Nimbus", "φιλοξενείται_σε", "Orion"),
            ("To Juniper filoxeneitai sto Elm.", "Juniper", "filoxeneitai se", "Elm"),
            ("Το Vega τροφοδοτεί το Cedar.", "Vega", "τροφοδοτεί", "Cedar"),
        ):
            result = self.curate(text, entity, relationships=[{"predicate": predicate, "object": obj}])
            self.assertEqual(result["status"], "added")
        self.assertEqual(sorted(row["predicate"] for row in self.edges()),
                         ["hosted_on", "hosted_on", "hosted_on", "τροφοδοτει"])

    def test_bad_optional_edges_are_rejected_without_discarding_the_fact(self):
        res = self.curate("Vortex runs on Atlas.", "Vortex", relationships=[
            42,
            {"predicate": "runs_on", "object": "Atlas", "polarity": "maybe"},
            {"predicate": "runs_on", "object": "Atlas", "confidence": "high"},
            {"predicate": "runs_on", "object": "Unmentioned Orion"},
            {"predicate": "runs_on", "object": "Atlas", "password": "synthetic-password"},
            {"predicate": "runs_on", "object": "Atlas"},
        ])
        self.assertEqual(res["status"], "added")
        self.assertEqual(len(self.edges()), 1)
        metrics = self.store.get_diagnostics(ctx=self.ctx)["relationship_outcomes"]
        self.assertEqual(metrics, {"persisted": 1, "proposed": 6, "rejected_evidence": 1,
                                   "rejected_secret": 1, "rejected_shape": 1, "rejected_value": 2,
                                   "validated": 1})

    def test_curator_enrichment_is_idempotent_and_duplicate_add_does_not_write(self):
        sentence = "Vortex is hosted on Atlas."
        edge = {"predicate": "hosted_on", "object": "Atlas"}
        first = self.curate(sentence, "Vortex")
        dup = self.curate(sentence, "Vortex", relationships=[edge])
        self.assertEqual(dup["status"], "noop_duplicate")
        self.assertEqual(self.edges(), [])
        enriched_at = self.now + timedelta(minutes=1)
        enriched = self.curate(sentence, None, action="UPDATE", replaces_id=first["id"],
                               now=enriched_at, relationships=[edge])
        self.assertEqual((enriched["status"], enriched["id"], enriched["revision"]),
                         ("updated", first["id"], 1))
        self.assertEqual(self.edges()[0]["valid_from"], enriched_at.isoformat())
        again = self.curate(sentence, None, action="UPDATE", replaces_id=first["id"],
                            now=enriched_at, relationships=[{**edge, "predicate": "φιλοξενείται σε"}])
        self.assertEqual((again["status"], again["revision"]), ("unchanged", 1))
        self.assertEqual(len(self.edges()), 1)
        self.assertEqual(len(self.store.history(ctx=self.ctx)), 1)

    def test_owner_negation_cannot_support_a_positive_relationship(self):
        result = self.curate(
            "Vortex is hosted on Atlas.", "Vortex", user_text="Vortex is not hosted on Atlas.",
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}],
        )
        self.assertEqual(result["status"], "added")
        self.assertEqual(self.edges(), [])

    def test_enrichment_requires_exact_current_revision_and_full_scope(self):
        sentence = "Vortex is hosted on Atlas."
        ctx = replace(self.ctx, verified_channel="telegram")
        fact = self.store.add_fact(sentence, ctx=ctx, entity="Vortex", visibility="session",
                                   applicable_channel="telegram", now=self.now)
        for caller in (
            replace(ctx, profile_id="other"), replace(ctx, user_id="other"),
            replace(ctx, session_id="other"), replace(ctx, verified_channel="desktop"),
            replace(ctx, user_id=""),
        ):
            res = self.store.enrich_relationships(fact["id"], 1, [{"predicate": "hosted_on", "object": "Atlas"}],
                                                  ctx=caller, evidence=sentence, now=self.now)
            self.assertEqual(res["status"], "rejected")
        self.assertEqual(self.edges(), [])
        edge = {"predicate": "hosted_on", "object": "Atlas"}
        stale = self.store.enrich_relationships(fact["id"], 2, [edge], ctx=ctx, evidence=sentence, now=self.now)
        self.assertEqual(stale["reason"], "stale_revision")
        self.assertEqual(self.store.enrich_relationships(
            fact["id"], 1, [edge], ctx=ctx, evidence=sentence, now=self.now)["revision"], 1)
        [stored] = self.edges()
        self.assertEqual((stored["owner_user_id"], stored["session_id"], stored["applicable_channel"]),
                         (ctx.user_id, ctx.session_id, "telegram"))

    def test_corrected_source_retires_relationship_at_supersession(self):
        first = self.curate("Vortex is hosted on Atlas.", "Vortex",
                            relationships=[{"predicate": "hosted_on", "object": "Atlas"}])
        changed_at = self.now + timedelta(minutes=1)
        second = self.curate("Vortex is hosted on Orion.", "Vortex", action="UPDATE",
                             replaces_id=first["id"], now=changed_at)
        self.assertEqual(second["status"], "updated")
        [old] = self.edges()
        self.assertEqual((old["status"], old["source_fact_id"], old["valid_until"]),
                         ("superseded", first["id"], changed_at.isoformat()))

    def test_expiry_forget_and_archive_end_relationship_lifetime(self):
        expiry = self.now + timedelta(minutes=1)
        edge = {"predicate": "uses", "object": "Atlas"}
        first = self.store.add_fact("Vortex uses Atlas.", entity="Vortex", ctx=self.ctx,
                                    relationships=[edge], valid_until=expiry.isoformat(), now=self.now)
        self.store.add_fact("Nimbus uses Atlas.", entity="Nimbus", ctx=self.ctx,
                            relationships=[edge], importance=0.1, now=self.now)
        self.assertEqual(self.store.get_diagnostics(ctx=self.ctx, now=expiry)["relationship_counts_by_status"],
                         {"active": 1, "expired": 1})
        self.assertTrue(self.store.forget_fact(first["id"], ctx=self.ctx, now=expiry))
        after = self.now + timedelta(days=40)
        self.store.archive_stale_facts(ctx=self.ctx, now=after)
        self.assertEqual(self.store.get_diagnostics(ctx=self.ctx, now=after)["relationship_counts_by_status"],
                         {"archived": 1, "forgotten": 1})
        self.assertEqual(next(edge for edge in self.edges() if edge["status"] == "forgotten")["valid_until"],
                         expiry.isoformat())

    def test_graph_recall_uses_curated_one_and_two_hop_evidence(self):
        for content, entity, edge, attr in (
            ("Project Vortex is hosted on Atlas.", "Vortex", {"predicate": "hosted_on", "object": "Atlas"}, ""),
            ("Atlas uses gateway Cedar.", "Atlas", {"predicate": "uses", "object": "Cedar"}, ""),
            ("Gateway Cedar SSH port is 2222.", "Cedar", None, "port"),
            ("Project Juniper is hosted on Elm.", "Juniper", {"predicate": "hosted_on", "object": "Elm"}, ""),
            ("Elm SSH port is 3333.", "Elm", None, "port"),
        ):
            result = self.curate(content, entity, relationships=[edge] if edge else [], attribute=attr)
            self.assertEqual(result["status"], "added")
        one = self.provider.prefetch("What SSH port is used for project Juniper?")
        two = self.provider.prefetch("What SSH port is used for project Vortex?")
        self.assertIn("3333", one)
        self.assertTrue(all(term in two for term in ("Vortex is hosted on Atlas", "Atlas uses gateway Cedar", "2222")))
        stats = self.store.get_diagnostics(ctx=self.ctx)["relationship_outcomes"]
        self.assertEqual((stats["recalled_1_hop"], stats["recalled_2_hop"]), (1, 1))
        self.curate("Juniper is no longer hosted on Elm.", "Juniper", memory_type="relationship",
                    relationships=[{"predicate": "hosted_on", "object": "Elm", "polarity": "negated"}])
        self.assertNotIn("3333", self.provider.prefetch("What SSH port is used for project Juniper?"))
