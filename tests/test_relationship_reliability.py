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

    def test_live_visibility_alias_replay(self):
        statements = (
            ("Το project Vortex φιλοξενείται στο Atlas.", "Vortex", "hosted_on", "Atlas"),
            ("Ο Atlas χρησιμοποιεί το gateway Cedar.", "Atlas", "uses", "Cedar"),
        )
        for text, entity, pred, obj in statements:
            result = self.curate(text, entity, visibility="private",
                                 relationships=[{"subject": entity, "predicate": pred,
                                                 "object": obj, "evidence": text}])
            self.assertEqual(result["status"], "added")
        rows = self.store._conn.execute("SELECT visibility FROM facts").fetchall()
        self.assertEqual([r[0] for r in rows], ["user_private", "user_private"])
        self.assertEqual(len(self.edges()), 2)

    def test_live_prompt_names_scope_and_recall_metadata(self):
        from astakos_memory.curator import _CURATOR_SYSTEM_PROMPT
        for marker in ('"user_private", "session", or "global"', 'top-level "entity"',
                       '"attribute" for its property', 'not scalar values'):
            self.assertIn(marker, _CURATOR_SYSTEM_PROMPT)
        self.assertLess(len(_CURATOR_SYSTEM_PROMPT), 5900)

    def test_visibility_alias_does_not_relax_validation(self):
        from astakos_memory.curator import validate_curator_op
        base = {"action": "ADD", "content": "Vortex uses Atlas."}
        def validate(fields):
            return validate_curator_op({**base, **fields}, allowed_ids=set(),
                                       user_text=base["content"], allow_forget=False)
        op, error = validate({"visibility": "private", "scope": "user_private"})
        self.assertFalse(error)
        self.assertEqual(op["visibility"], "user_private")
        for fields, reason in (
            ({"visibility": "private", "scope": "global"}, "conflicting_visibility"),
            ({"visibility": "public"}, "invalid_enum:visibility"),
            ({"visibility": 42}, "invalid_field_type:visibility"),
        ):
            op, error = validate(fields)
            self.assertIsNone(op)
            self.assertEqual(error, reason)
        op, error = validate_curator_op(
            {"action": "SPLIT_UPDATE", "replaces_id": "parent",
             "replacement_facts": [{"content": "Vortex uses Atlas.", "scope": "private"}]},
            allowed_ids={"parent"}, user_text=base["content"], allow_forget=False)
        self.assertFalse(error)
        self.assertEqual(op["replacement_facts"][0]["scope"], "user_private")

    def test_curator_persists_equivalent_predicates_in_three_languages(self):
        for text, entity, predicate, obj in (
            ("Project Vortex is hosted on Atlas.", "Vortex", "hosted_on", "Atlas"),
            ("Το Nimbus φιλοξενείται στο Orion.", "Nimbus", "φιλοξενείται_σε", "Orion"),
            ("To Juniper filoxeneitai sto Elm.", "Juniper", "filoxeneitai se", "Elm"),
            ("Το Vega τροφοδοτεί το Cedar.", "Vega", "τροφοδοτεί", "Cedar"),
        ):
            result = self.curate(text, entity, relationships=[{"predicate": predicate, "object": obj, "evidence": text}])
            self.assertEqual(result["status"], "added")
        self.assertEqual(sorted(row["predicate"] for row in self.edges()),
                         ["hosted_on", "hosted_on", "hosted_on", "τροφοδοτει"])

    def test_curator_requires_exact_predicate_direction_and_polarity_evidence(self):
        affirmed = "Vortex is hosted on Atlas."
        for owner, fact, predicate, polarity, quote in (
            ("Vortex uses Atlas.", "Vortex uses Atlas.", "hosted_on", "positive", "Vortex uses Atlas."),
            (affirmed, affirmed, "hosted_on", "negated", affirmed),
            ("Vortex and Atlas are two unrelated project names.",
             "Vortex and Atlas are two unrelated project names.", "hosted_on", "positive",
             "Vortex and Atlas are two unrelated project names."),
            ("Atlas is hosted on Vortex.", "Atlas is hosted on Vortex.", "hosted_on", "positive",
             "Atlas is hosted on Vortex."),
            ("If Vortex is hosted on Atlas, update the diagram.", affirmed, "hosted_on", "positive", affirmed),
            ('Example: "Vortex is hosted on Atlas."', affirmed, "hosted_on", "positive", affirmed),
            ('"Vortex is hosted on Atlas."', affirmed, "hosted_on", "positive", '"Vortex is hosted on Atlas."'),
            (affirmed, affirmed, "hosted_on", "positive", None),
            (affirmed + " That is only an example.", affirmed, "hosted_on", "positive", affirmed),
            (affirmed, "Vortex uses Atlas.", "hosted_on", "positive", affirmed),
        ):
            with self.subTest(owner=owner, predicate=predicate, polarity=polarity, quote=quote):
                edge = {"predicate": predicate, "object": "Atlas", "polarity": polarity}
                if quote is not None:
                    edge["evidence"] = quote
                self.curate(fact, "Vortex", user_text=owner, relationships=[edge])
                self.assertEqual(self.edges(), [])
        metrics = self.store.get_diagnostics(ctx=self.ctx)["relationship_outcomes"]
        self.assertEqual(metrics["rejected_evidence"], 10)
        self.assertNotIn("evidence_validated", metrics)

    def test_curator_persists_explicit_denials_in_three_languages(self):
        for statement, subject in (
            ("Vortex is not hosted on Atlas.", "Vortex"),
            ("Το Nimbus δεν φιλοξενείται στο Atlas.", "Nimbus"),
            ("To Juniper den filoxeneitai sto Atlas.", "Juniper"),
        ):
            self.curate(statement, subject, relationships=[
                {"predicate": "hosted_on", "object": "Atlas", "polarity": "negated", "evidence": statement},
            ])
        self.assertEqual([row["polarity"] for row in self.edges()], ["negated"] * 3)
        metrics = self.store.get_diagnostics(ctx=self.ctx)["relationship_outcomes"]
        self.assertEqual(metrics["evidence_validated"], 3)

    def test_bad_optional_edges_are_rejected_without_discarding_the_fact(self):
        res = self.curate("Vortex runs on Atlas.", "Vortex", relationships=[
            42,
            {"predicate": "runs_on", "object": "Atlas", "polarity": "maybe"},
            {"predicate": "runs_on", "object": "Atlas", "confidence": "high"},
            {"predicate": "runs_on", "object": "Unmentioned Orion", "evidence": "Vortex runs on Atlas."},
            {"predicate": "runs_on", "object": "Atlas", "password": "synthetic-password"},
            {"predicate": "runs_on", "object": "Atlas", "evidence": "Vortex runs on Atlas."},
        ])
        self.assertEqual(res["status"], "added")
        self.assertEqual(len(self.edges()), 1)
        metrics = self.store.get_diagnostics(ctx=self.ctx)["relationship_outcomes"]
        self.assertEqual(metrics, {"persisted": 1, "proposed": 6, "rejected_evidence": 1,
                                   "rejected_secret": 1, "rejected_shape": 1, "rejected_value": 2,
                                   "validated": 1, "evidence_validated": 1})

    def test_curator_enrichment_is_idempotent_and_duplicate_add_does_not_write(self):
        sentence = "Vortex is hosted on Atlas."
        edge = {"predicate": "hosted_on", "object": "Atlas", "evidence": sentence}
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
            relationships=[{"predicate": "hosted_on", "object": "Atlas", "evidence": "Vortex is not hosted on Atlas."}],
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
        edge = {"predicate": "hosted_on", "object": "Atlas", "evidence": sentence}
        stale = self.store.enrich_relationships(fact["id"], 2, [edge], ctx=ctx, evidence=sentence, now=self.now)
        self.assertEqual(stale["reason"], "stale_revision")
        self.assertEqual(self.store.enrich_relationships(
            fact["id"], 1, [edge], ctx=ctx, evidence=sentence, now=self.now)["revision"], 1)
        [stored] = self.edges()
        self.assertEqual((stored["owner_user_id"], stored["session_id"], stored["applicable_channel"]),
                         (ctx.user_id, ctx.session_id, "telegram"))

    def test_corrected_source_retires_relationship_at_supersession(self):
        first = self.curate("Vortex is hosted on Atlas.", "Vortex",
                            relationships=[{"predicate": "hosted_on", "object": "Atlas", "evidence": "Vortex is hosted on Atlas."}])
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
            result = self.curate(content, entity, relationships=[{**edge, "evidence": content}] if edge else [], attribute=attr)
            self.assertEqual(result["status"], "added")
        one = self.provider.prefetch("What SSH port is used for project Juniper?")
        two = self.provider.prefetch("What SSH port is used for project Vortex?")
        self.assertIn("3333", one)
        self.assertTrue(all(term in two for term in ("Vortex is hosted on Atlas", "Atlas uses gateway Cedar", "2222")))
        stats = self.store.get_diagnostics(ctx=self.ctx)["relationship_outcomes"]
        self.assertEqual((stats["recalled_1_hop"], stats["recalled_2_hop"]), (1, 1))
        denial = "Juniper is no longer hosted on Elm."
        self.curate(denial, "Juniper", memory_type="relationship",
                    relationships=[{"predicate": "hosted_on", "object": "Elm", "polarity": "negated", "evidence": denial}])
        self.assertNotIn("3333", self.provider.prefetch("What SSH port is used for project Juniper?"))

    def test_curator_extracts_natural_multilingual_and_multiword_relationships(self):
        cases = (
            (
                "Σημείωσε ότι το Nimbus φιλοξενείται στον Orion. Η πόρτα SSH είναι 2222.",
                "Το Nimbus φιλοξενείται στον Orion.",
                "Nimbus", "hosted_on", "Orion", "positive",
                "το Nimbus φιλοξενείται στον Orion", "hosted_on",
            ),
            (
                "Ο Kestrel χρησιμοποιεί το Beacon.",
                "Ο Kestrel χρησιμοποιεί το Beacon.",
                "Kestrel", "uses", "Beacon", "positive",
                "Ο Kestrel χρησιμοποιεί το Beacon.", "uses",
            ),
            (
                "Η υπηρεσία Solstice τρέχει στον Harbor!",
                "Το Solstice τρέχει στον Harbor.",
                "Solstice", "runs_on", "Harbor", "positive",
                "Η υπηρεσία Solstice τρέχει στον Harbor!", "runs_on",
            ),
            (
                "To Solstice trexei sto Harbor.",
                "To Solstice trexei sto Harbor.",
                "Solstice", "τρέχει_στο", "Harbor", "positive",
                "To Solstice trexei sto Harbor.", "runs_on",
            ),
            (
                "To Juniper filoxeneitai sto Elm.",
                "To Juniper filoxeneitai sto Elm.",
                "Juniper", "φιλοξενείται στο", "Elm", "positive",
                "To Juniper filoxeneitai sto Elm.", "hosted_on",
            ),
            (
                "To Kestrel den chrisimopoiei to Beacon.",
                "To Kestrel den chrisimopoiei to Beacon.",
                "Kestrel", "uses", "Beacon", "negated",
                "To Kestrel den chrisimopoiei to Beacon.", "uses",
            ),
            (
                "North Relay runs on Core Cluster.",
                "North Relay runs on Core Cluster.",
                "North Relay", "runs_on", "Core Cluster", "positive",
                "North Relay runs on Core Cluster.", "runs_on",
            ),
            (
                "Vortex is currently hosted on Atlas, and deploys every Monday.",
                "Vortex is currently hosted on Atlas.",
                "Vortex", "hosted_on", "Atlas", "positive",
                "Vortex is currently hosted on Atlas", "hosted_on",
            ),
            (
                "Το Nimbus δεν φιλοξενείται πια στη Vega.",
                "Το Nimbus δεν φιλοξενείται πια στη Vega.",
                "Nimbus", "hosted_on", "Vega", "negated",
                "Το Nimbus δεν φιλοξενείται πια στη Vega.", "hosted_on",
            ),
            (
                "Vortex doesn't use Cedar anymore.",
                "Vortex doesn't use Cedar anymore.",
                "Vortex", "uses", "Cedar", "negated",
                "Vortex doesn't use Cedar anymore.", "uses",
            ),
            (
                "Atlas connects to Cedar.",
                "Atlas connects to Cedar.",
                "Atlas", "connects_to", "Cedar", "positive",
                "Atlas connects to Cedar.", "connects_to",
            ),
            (
                "Το Nimbus φιλοξενείται στον Ορίωνα.",
                "Το Nimbus φιλοξενείται στον Ορίωνα.",
                "Nimbus", "hosted_on", "Ορίωνας", "positive",
                "Το Nimbus φιλοξενείται στον Ορίωνα.", "hosted_on",
            ),
        )
        for owner, fact, subj, pred, obj, pol, excerpt, expected_pred in cases:
            with self.subTest(owner=owner, expected_pred=expected_pred):
                res = self.curate(
                    fact, subj, user_text=owner,
                    relationships=[{"subject": subj, "predicate": pred, "object": obj,
                                    "polarity": pol, "evidence": excerpt}],
                )
                self.assertEqual(res["status"], "added")
                added = [e for e in self.edges() if e["source_fact_id"] == res["id"]]
                self.assertEqual(len(added), 1, f"Edge rejected for: {owner}")
                self.assertEqual((added[0]["predicate"], added[0]["polarity"]), (expected_pred, pol))

    def test_curator_rejects_false_positive_constructions_and_non_assertions(self):
        cases = (
            ("Atlas uses Docker to connect to Cedar.", "Atlas", "uses", "Cedar", "positive"),
            ("Atlas is used by Cedar.", "Atlas", "uses", "Cedar", "positive"),
            ("Το Atlas χρησιμοποιείται από το Cedar.", "Atlas", "uses", "Cedar", "positive"),
            ("Vortex is hosted on Orion, not Atlas.", "Vortex", "hosted_on", "Atlas", "positive"),
            ("Αν το Vortex φιλοξενείται στο Atlas, ενημέρωσέ με.", "Vortex", "hosted_on", "Atlas", "positive"),
            ("Μήπως το Vortex φιλοξενείται στο Atlas;", "Vortex", "hosted_on", "Atlas", "positive"),
            ("Το Vega και το Cedar είναι άσχετα.", "Vega", "τροφοδοτεί", "Cedar", "positive"),
            ("Atlas is fed by Vortex.", "Atlas", "feeds", "Vortex", "positive"),
        )
        for owner, subj, pred, obj, pol in cases:
            with self.subTest(owner=owner, pred=pred):
                self.curate(
                    owner, subj, user_text=owner,
                    relationships=[{"subject": subj, "predicate": pred, "object": obj,
                                    "polarity": pol, "evidence": owner}],
                )
                self.assertEqual(self.edges(), [], f"False positive accepted for: {owner}")

    def test_curator_split_update_retains_existing_parent_edge_without_re_stating_it(self):
        expiry = (self.now + timedelta(days=5)).isoformat()
        parent = self.store.add_fact(
            "Vortex is hosted on Atlas and deploys on Friday.", entity="Vortex", ctx=self.ctx,
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}],
            valid_until=expiry, now=self.now,
        )
        self.assertEqual(parent["status"], "added")
        res = self.curate(
            "", None, action="SPLIT_UPDATE", replaces_id=parent["id"],
            user_text="Actually Vortex deploys on Monday.",
            replacement_facts=[
                {
                    "content": "Vortex is hosted on Atlas.",
                    "entity": "Vortex",
                    "relationships": [
                        {"predicate": "hosted_on", "object": "Atlas"},
                        {"predicate": "uses", "object": "Cedar", "evidence": "Actually Vortex deploys on Monday."},
                    ],
                },
                {"content": "Vortex deploys on Monday.", "entity": "Vortex"},
            ],
        )
        self.assertEqual(res["status"], "split_updated", res)
        active_edges = [e for e in self.edges() if e["status"] == "active"]
        self.assertEqual(len(active_edges), 1)
        self.assertEqual((active_edges[0]["source_fact_id"], active_edges[0]["predicate"],
                          active_edges[0]["object_name"], active_edges[0]["valid_until"]),
                         (res["new_ids"][0], "hosted_on", "Atlas", expiry))

    def test_enrichment_preserves_fact_id_and_revision_with_unchanged_metadata_and_bridge_followup(self):
        plain_text = "Vortex is hosted on Atlas."
        plain = self.curate(plain_text, "Vortex")
        enriched_plain = self.curate(
            plain_text, "Vortex", action="UPDATE", replaces_id=plain["id"],
            memory_type="fact",
            relationships=[{"predicate": "hosted_on", "object": "Atlas", "evidence": plain_text}],
        )
        self.assertEqual((enriched_plain["status"], enriched_plain["id"], enriched_plain["revision"]),
                         ("updated", plain["id"], 1))

        fu_text = "Nimbus depends on Orion."
        envelope = {"followup_v1": {
            "category": "dependency", "status": "pending",
            "episode_key": "nimbus-orion", "responsibility": "owner",
        }}
        tracked = self.curate(fu_text, "Nimbus", structured_value=envelope)
        self.assertEqual(tracked["status"], "added")
        enriched_omitted = self.curate(
            fu_text, "Nimbus", action="UPDATE", replaces_id=tracked["id"],
            relationships=[{"predicate": "depends_on", "object": "Orion", "evidence": fu_text}],
        )
        self.assertEqual((enriched_omitted["status"], enriched_omitted["id"], enriched_omitted["revision"]),
                         ("updated", tracked["id"], 1))
        enriched_echoed = self.curate(
            fu_text, "Nimbus", action="UPDATE", replaces_id=tracked["id"],
            structured_value=envelope,
            relationships=[{"predicate": "depends_on", "object": "Orion", "evidence": fu_text}],
        )
        self.assertEqual((enriched_echoed["status"], enriched_echoed["id"], enriched_echoed["revision"]),
                         ("unchanged", tracked["id"], 1))
        self.assertEqual(len(self.store.history(ctx=self.ctx)), 2)

    def test_merge_preserves_edges_without_trailing_period_and_accepts_curated_clause_edge(self):
        a = self.store.add_fact(
            "Vortex is hosted on Atlas", entity="Vortex", ctx=self.ctx,
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}], now=self.now,
        )["id"]
        b = self.store.add_fact(
            "Vortex uses Cedar", entity="Vortex", ctx=self.ctx, now=self.now,
        )["id"]
        merged_text = "Vortex is hosted on Atlas. Vortex uses Cedar."
        res = self.curate(
            merged_text, "Vortex", action="MERGE", source_ids=[a, b],
            user_text="Vortex uses Cedar.",
            relationships=[{"predicate": "uses", "object": "Cedar", "evidence": "Vortex uses Cedar."}],
        )
        self.assertEqual(res["status"], "merged", res)
        active_edges = sorted((e["predicate"], e["object_name"]) for e in self.edges() if e["status"] == "active")
        self.assertEqual(active_edges, [("hosted_on", "Atlas"), ("uses", "Cedar")])

    def test_update_fact_with_identical_relationships_is_idempotent_and_rejects_opposite_polarity(self):
        sentence = "Vortex is hosted on Atlas."
        first = self.store.add_fact(
            sentence, entity="Vortex", ctx=self.ctx,
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}], now=self.now,
        )
        same = self.store.update_fact(
            sentence, entity="Vortex", ctx=self.ctx, replaces_id=first["id"],
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}], now=self.now,
        )
        self.assertEqual((same["status"], same["id"], same["revision"]), ("unchanged", first["id"], 1))
        conflict = self.store.update_fact(
            sentence, entity="Vortex", ctx=self.ctx, replaces_id=first["id"],
            relationships=[{"predicate": "hosted_on", "object": "Atlas", "polarity": "negated"}], now=self.now,
        )
        self.assertEqual((conflict["status"], conflict["id"], conflict["revision"]), ("unchanged", first["id"], 1))
        active = [e for e in self.edges() if e["status"] == "active"]
        self.assertEqual([(e["predicate"], e["polarity"]) for e in active], [("hosted_on", "positive")])
        metrics = self.store.get_diagnostics(ctx=self.ctx)["relationship_outcomes"]
        self.assertGreaterEqual(metrics.get("unchanged", 0), 1)
        self.assertGreaterEqual(metrics.get("rejected_conflict", 0), 1)

    def test_curated_edges_honor_steered_updates_and_reject_unconfirmed_split_or_merge(self):
        stmt = "Vortex is hosted on Atlas."
        judge = Mock(return_value=json.dumps({"ops": [{
            "action": "ADD", "content": stmt, "entity": "Vortex",
            "verification_state": "user_confirmed",
            "relationships": [{"predicate": "hosted_on", "object": "Atlas", "evidence": stmt}],
        }]}))
        steered = AstakosCurator(self.store, llm_fn=judge).curate_turn(
            "Hold on.", "Noted.", ctx=self.ctx, now=self.now, steering_updates=[stmt],
        )
        self.assertEqual(steered["results"][0]["status"], "added")
        self.assertEqual(len(self.edges()), 1)

        a = self.store.add_fact("Nimbus uses Atlas.", entity="Nimbus", ctx=self.ctx,
                                verification_state="assistant_inferred", now=self.now)["id"]
        b = self.store.add_fact("Nimbus uses Cedar.", entity="Nimbus", ctx=self.ctx,
                                verification_state="assistant_inferred", now=self.now)["id"]
        merged = self.curate(
            "Nimbus uses Atlas. Nimbus uses Cedar.", "Nimbus", action="MERGE", source_ids=[a, b],
            user_text="Nimbus uses Cedar.",
            relationships=[{"predicate": "uses", "object": "Cedar", "evidence": "Nimbus uses Cedar."}],
        )
        self.assertEqual(merged["status"], "merged")
        self.assertEqual(len(self.edges()), 1)

    def test_rejected_writes_do_not_inflate_validated_relationship_metrics(self):
        first = self.store.add_fact(
            "Vortex is hosted on Atlas.", entity="Vortex", slot_key="vortex.host", ctx=self.ctx, now=self.now,
        )
        self.assertEqual(first["status"], "added")
        conflict = self.store.add_fact(
            "Vortex is hosted on Orion.", entity="Vortex", slot_key="vortex.host", ctx=self.ctx,
            relationships=[{"predicate": "hosted_on", "object": "Orion"}], now=self.now,
        )
        self.assertEqual(conflict["status"], "conflict_active_slot")
        metrics = self.store.get_diagnostics(ctx=self.ctx)["relationship_outcomes"]
        self.assertEqual(metrics.get("validated", 0), 0)
        self.assertEqual(metrics.get("persisted", 0), 0)

    def test_enclosing_context_rejects_quotes_trailing_hypotheticals_and_denials(self):
        subjects = (
            "Alder", "Ash", "Aspen", "Banyan", "Birch", "Cedar", "Cypress",
            "Elder", "Elm", "Fir", "Hazel", "Holly", "Juniper", "Kestrel",
            "Larch", "Linden", "Maple", "Nimbus", "Oak", "Pine", "Rowan",
        )
        templates = (
            ("Ο Νίκος έγραψε «Χθες το {s} φιλοξενείται στο Atlas ακόμα».",
             "Το {s} φιλοξενείται στο Atlas.", "hosted_on", "Atlas", "το {s} φιλοξενείται στο Atlas"),
            ("Alex wrote 'Yesterday {s} is hosted on Atlas right now'.",
             "{s} is hosted on Atlas.", "hosted_on", "Atlas", "{s} is hosted on Atlas"),
            ("Alex wrote \u201cYesterday {s} is hosted on Atlas right now\u201d.",
             "{s} is hosted on Atlas.", "hosted_on", "Atlas", "{s} is hosted on Atlas"),
            ("The log had `prefix {s} is hosted on Atlas suffix`.",
             "{s} is hosted on Atlas.", "hosted_on", "Atlas", "{s} is hosted on Atlas"),
            ("{s} is hosted on Atlas, maybe.",
             "{s} is hosted on Atlas.", "hosted_on", "Atlas", "{s} is hosted on Atlas"),
            ("{s} is hosted on Atlas if the migration succeeds.",
             "{s} is hosted on Atlas.", "hosted_on", "Atlas", "{s} is hosted on Atlas"),
            ("{s} is hosted on Atlas, probably.",
             "{s} is hosted on Atlas.", "hosted_on", "Atlas", "{s} is hosted on Atlas"),
            ("Το {s} φιλοξενείται στο Atlas, ίσως.",
             "Το {s} φιλοξενείται στο Atlas.", "hosted_on", "Atlas", "Το {s} φιλοξενείται στο Atlas"),
            ("Το {s} φιλοξενείται στο Atlas αν πετύχει η μεταφορά.",
             "Το {s} φιλοξενείται στο Atlas.", "hosted_on", "Atlas", "Το {s} φιλοξενείται στο Atlas"),
            ("To {s} filoxeneitai sto Atlas, isws.",
             "To {s} filoxeneitai sto Atlas.", "hosted_on", "Atlas", "To {s} filoxeneitai sto Atlas"),
            ("To {s} filoxeneitai sto Atlas, mallon.",
             "To {s} filoxeneitai sto Atlas.", "hosted_on", "Atlas", "To {s} filoxeneitai sto Atlas"),
            ("I do not think {s} is hosted on Atlas.",
             "{s} is hosted on Atlas.", "hosted_on", "Atlas", "{s} is hosted on Atlas"),
            ("I don't think {s} is hosted on Atlas.",
             "{s} is hosted on Atlas.", "hosted_on", "Atlas", "{s} is hosted on Atlas"),
            ("Δεν ισχύει ότι το {s} φιλοξενείται στο Atlas.",
             "Το {s} φιλοξενείται στο Atlas.", "hosted_on", "Atlas", "το {s} φιλοξενείται στο Atlas"),
            ("Den isxyei oti to {s} filoxeneitai sto Atlas.",
             "To {s} filoxeneitai sto Atlas.", "hosted_on", "Atlas", "to {s} filoxeneitai sto Atlas"),
            ("No, {s} is hosted on Atlas.",
             "No, {s} is hosted on Atlas.", "hosted_on", "Atlas", "No, {s} is hosted on Atlas."),
            ("Όχι, το {s} φιλοξενείται στο Atlas.",
             "Όχι, το {s} φιλοξενείται στο Atlas.", "hosted_on", "Atlas", "Όχι, το {s} φιλοξενείται στο Atlas."),
            ("{s} is hosted on Atlas, not really.",
             "{s} is hosted on Atlas.", "hosted_on", "Atlas", "{s} is hosted on Atlas"),
            ("{s} is hosted on Atlas \u2014 no, it runs on Orion.",
             "{s} is hosted on Atlas.", "hosted_on", "Atlas", "{s} is hosted on Atlas"),
            ("{s} is hosted on Atlas is not true.",
             "{s} is hosted on Atlas.", "hosted_on", "Atlas", "{s} is hosted on Atlas"),
            ("{s} is hosted on Atlas is false.",
             "{s} is hosted on Atlas.", "hosted_on", "Atlas", "{s} is hosted on Atlas"),
        )
        for subj, (owner_t, fact_t, pred, obj, excerpt_t) in zip(subjects, templates):
            owner = owner_t.format(s=subj)
            fact = fact_t.format(s=subj)
            excerpt = excerpt_t.format(s=subj)
            with self.subTest(owner=owner):
                res = self.curate(fact, subj, user_text=owner, relationships=[
                    {"predicate": pred, "object": obj, "polarity": "positive", "evidence": excerpt},
                ])
                self.assertEqual(res["status"], "added")
                self.assertEqual(self.edges(), [], f"False positive accepted for: {owner}")

    def test_english_an_article_and_greeklish_conditional(self):
        from collections import Counter
        from astakos_memory.store import _normalize_relationships

        positive = (
            ("Vortex uses Cedar, an internal gateway.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar"),
            ("Lyra uses Vega, an API.",
             "Lyra uses Vega", "Lyra", "uses", "Vega"),
            ("Mira works at Northwind, an engineering company.",
             "Mira works at Northwind", "Mira", "works_at", "Northwind"),
            ("Alder runs on Atlas, an old server.",
             "Alder runs on Atlas", "Alder", "runs_on", "Atlas"),
            ("An engineer confirmed that Cedar uses Beacon.",
             "Cedar uses Beacon", "Cedar", "uses", "Beacon"),
            ("Elm uses an API Gateway.",
             "Elm uses an API Gateway", "Elm", "uses", "API Gateway"),
            ("To Juniper trexei sto Atlas, an internal gateway.",
             "To Juniper trexei sto Atlas", "Juniper", "runs_on", "Atlas"),
            ("An API Gateway uses Atlas.",
             "An API Gateway uses Atlas", "API Gateway", "uses", "Atlas"),
            ("Rowan uses Atlas, an endpoint to connect systems.",
             "Rowan uses Atlas", "Rowan", "uses", "Atlas"),
            ("Kestrel uses Cedar, an enterprise application.",
             "Kestrel uses Cedar", "Kestrel", "uses", "Cedar"),
        )
        negative = (
            ("To Vortex trexei sto Atlas an petyxei i metafora.",
             "To Vortex trexei sto Atlas", "Vortex", "runs_on", "Atlas"),
            ("Lyra runs on Vega, an exei diktyo.",
             "Lyra runs on Vega", "Lyra", "runs_on", "Vega"),
            ("Cedar uses Beacon an allaksei.",
             "Cedar uses Beacon", "Cedar", "uses", "Beacon"),
            ("An ola pane kala, Alder runs on Atlas.",
             "Alder runs on Atlas", "Alder", "runs_on", "Atlas"),
            ("Elm uses Atlas an einai etoimo.",
             "Elm uses Atlas", "Elm", "uses", "Atlas"),
            ("Juniper runs on Atlas an o server doulepsei.",
             "Juniper runs on Atlas", "Juniper", "runs_on", "Atlas"),
            ("To Mira trexei sto Northwind \u03b1\u03bd \u03c0\u03b5\u03c4\u03cd\u03c7\u03b5\u03b9.",
             "To Mira trexei sto Northwind", "Mira", "runs_on", "Northwind"),
            ("Vortex uses Cedar ean petyxei.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar"),
            ("Vortex uses Cedar an Atlas trexei.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar"),
            ("Vortex uses Cedar an erthei.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar"),
            ("Vortex uses Cedar an auto doulepsei.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar"),
        )
        for expected, cases in ((True, positive), (False, negative)):
            for owner, excerpt, subject, predicate, obj in cases:
                # Check both selected clause and whole-sentence evidence.
                for evidence in (excerpt, owner):
                    with self.subTest(owner=owner, evidence=evidence):
                        counts = Counter()
                        result = _normalize_relationships([{
                            "subject": subject, "predicate": predicate, "object": obj,
                            "polarity": "positive", "evidence": evidence,
                        }], supporting_text=owner, owner_statement=owner, diagnostics=counts)
                        self.assertEqual(bool(result), expected, counts)

    def test_final_audit_relationship_controls(self):
        from astakos_memory.store import _normalize_relationships

        cases = (
            ("Vortex uses Cedar an arxise to backup.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", False),
            ("Vortex uses Cedar an irthe o Nikos.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", False),
            ("Vortex uses Cedar an anoikse to port.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", False),
            ("Vortex uses Cedar an exete xrono.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", False),
            ("Vortex uses Cedar an exeis time.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", False),
            ("Vortex uses Cedar an eiste ready.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", False),
            ("Vortex uses Cedar an ekane update.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", False),
            ("Vortex uses Cedar an elave minima.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", False),
            ("Vortex uses Cedar an epese.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", False),
            ("Vortex uses Cedar, an overview service.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", True),
            ("Vortex uses Cedar, an airflow controller.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", True),
            ("Vortex uses Cedar, an LLM agent.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", True),
            ("Vortex uses Cedar, an S3 bucket.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", True),
            ("Vortex uses Cedar, an SQLite database.",
             "Vortex uses Cedar", "Vortex", "uses", "Cedar", "positive", True),
            ("Vortex uses Atlas, an `API` gateway.",
             "Vortex uses Atlas", "Vortex", "uses", "Atlas", "positive", True),
            ("`Vortex` uses `Atlas`.",
             "`Vortex` uses `Atlas`", "Vortex", "uses", "Atlas", "positive", True),
            ("Vortex uses `Atlas`",
             "Vortex uses `Atlas`", "Vortex", "uses", "Atlas", "positive", True),
            ("`Vortex uses Atlas`.",
             "`Vortex uses Atlas`", "Vortex", "uses", "Atlas", "positive", False),
            ("Alex quoted `Vortex uses Atlas`.",
             "`Vortex uses Atlas`", "Vortex", "uses", "Atlas", "positive", False),
            ("Vortex is not hosted on Atlas, not anymore.",
             "Vortex is not hosted on Atlas", "Vortex", "hosted_on", "Atlas", "negated", True),
            ("Vortex does not use Cedar \u2014 no longer.",
             "Vortex does not use Cedar", "Vortex", "uses", "Cedar", "negated", True),
            ("Vortex does not use Cedar, just kidding.",
             "Vortex does not use Cedar", "Vortex", "uses", "Cedar", "negated", False),
            ("Vortex runs on Atlas, wait no, it runs on Orion.",
             "Vortex runs on Atlas", "Vortex", "runs_on", "Atlas", "positive", False),
            ("Vortex runs on Atlas, actually no, it runs on Orion.",
             "Vortex runs on Atlas", "Vortex", "runs_on", "Atlas", "positive", False),
            ("It is false that Vortex runs on Atlas.",
             "Vortex runs on Atlas", "Vortex", "runs_on", "Atlas", "positive", False),
            ("\u039b\u03ac\u03b8\u03bf\u03c2 \u03cc\u03c4\u03b9 \u03c4\u03bf Vortex \u03c4\u03c1\u03ad\u03c7\u03b5\u03b9 \u03c3\u03c4\u03bf Atlas.",
             "\u03c4\u03bf Vortex \u03c4\u03c1\u03ad\u03c7\u03b5\u03b9 \u03c3\u03c4\u03bf Atlas", "Vortex", "runs_on", "Atlas", "positive", False),
        )
        for owner, excerpt, subject, predicate, obj, polarity, expected in cases:
            for evidence in (excerpt, owner):
                with self.subTest(owner=owner, evidence=evidence):
                    result = _normalize_relationships([{
                        "subject": subject, "predicate": predicate, "object": obj,
                        "polarity": polarity, "evidence": evidence,
                    }], supporting_text=owner, owner_statement=owner)
                    self.assertEqual(bool(result), expected)

    def test_whole_evidence_cannot_hide_denial_quote_or_retraction(self):
        cases = json.loads(r'''[["Δεν ισχύει ότι το Vortex φιλοξενείται στο Atlas.","Το Vortex φιλοξενείται στο Atlas.","Vortex","hosted_on","Atlas"],["Ο Νίκος είπε «Το Cedar τρέχει στον Atlas».","Το Cedar τρέχει στον Atlas.","Cedar","runs_on","Atlas"],["Lyra runs on Atlas, not really.","Lyra runs on Atlas.","Lyra","runs_on","Atlas"],["I don't think that the project Alder runs on Atlas.","Alder runs on Atlas.","Alder","runs_on","Atlas"],["Alex wrote 'Yesterday Birch runs on Atlas right now'.","Birch runs on Atlas.","Birch","runs_on","Atlas"],["The note says `prefix Elm uses Cedar suffix`.","Elm uses Cedar.","Elm","uses","Cedar"],["Juniper runs on Atlas — no, it runs on Orion.","Juniper runs on Atlas.","Juniper","runs_on","Atlas"],["Nimbus uses `Cedar`, not really.","Nimbus uses Cedar.","Nimbus","uses","Cedar"]]''')
        for owner, fact, subject, predicate, obj in cases:
            for saved in (fact, owner):
                with self.subTest(owner=owner, saved=saved):
                    before = len(self.edges())
                    res = self.curate(saved, subject, user_text=owner, relationships=[{
                        "subject": subject, "predicate": predicate, "object": obj,
                        "polarity": "positive", "evidence": owner,
                    }])
                    self.assertEqual(len(self.edges()), before, f"Unsupported positive edge: {owner}")

    def test_whole_evidence_preserves_natural_direct_assertions(self):
        cases = json.loads(r'''[["Το Vortex φιλοξενείται στον server Atlas.","Vortex","hosted_on","Atlas","positive"],["To Home Assistant trexei sto Synology NAS.","Home Assistant","runs_on","Synology NAS","positive"],["Το Cedar συνδέεται με το Beacon.","Cedar","συνδέεται_με","Beacon","positive"],["Mira works at Northwind.","Mira","works_at","Northwind","positive"],["The `Lyra` uses `Vega`.","Lyra","uses","Vega","positive"],["Juniper runs on Orion, not Atlas.","Juniper","runs_on","Orion","positive"],["Alder is not hosted on Orion, but Alder is hosted on Atlas.","Alder","hosted_on","Atlas","positive"],["No, Kestrel is not hosted on Atlas.","Kestrel","hosted_on","Atlas","negated"],["Users' note: Nimbus is hosted on Atlas.","Nimbus","hosted_on","Atlas","positive"],["Το Elm λειτουργεί στον Atlas.","Elm","λειτουργεί_στον","Atlas","positive"]]''')
        for statement, subject, predicate, obj, polarity in cases:
            before = len(self.edges())
            with self.subTest(statement=statement):
                res = self.curate(statement, subject, relationships=[{
                    "subject": subject, "predicate": predicate, "object": obj,
                    "polarity": polarity, "evidence": statement,
                }])
                self.assertEqual(res["status"], "added")
                self.assertEqual(len(self.edges()), before + 1)

    def test_enclosing_context_positive_controls_and_clause_language_predicates(self):
        cases = (
            ("It's confirmed: Vortex is hosted on Atlas.",
             "Vortex is hosted on Atlas.", "Vortex", "hosted_on", "Atlas", "positive", "Vortex is hosted on Atlas."),
            ("Users' note: Nimbus is hosted on Atlas.",
             "Nimbus is hosted on Atlas.", "Nimbus", "hosted_on", "Atlas", "positive", "Nimbus is hosted on Atlas."),
            ("Juniper is hosted on Orion, not Atlas.",
             "Juniper is hosted on Orion.", "Juniper", "hosted_on", "Orion", "positive", "Juniper is hosted on Orion"),
            ("Το Solstice φιλοξενείται στο Atlas, όχι στο Orion.",
             "Το Solstice φιλοξενείται στο Atlas.", "Solstice", "hosted_on", "Atlas", "positive", "Το Solstice φιλοξενείται στο Atlas"),
            ("Cedar is not hosted on Orion, but Cedar is hosted on Atlas.",
             "Cedar is hosted on Atlas.", "Cedar", "hosted_on", "Atlas", "positive", "Cedar is hosted on Atlas"),
            ("Το Elm δεν φιλοξενείται στο Orion, αλλά το Elm φιλοξενείται στο Atlas.",
             "Το Elm φιλοξενείται στο Atlas.", "Elm", "hosted_on", "Atlas", "positive", "το Elm φιλοξενείται στο Atlas"),
            ("Harbor is hosted on Atlas. Maybe we will migrate it next month.",
             "Harbor is hosted on Atlas.", "Harbor", "hosted_on", "Atlas", "positive", "Harbor is hosted on Atlas"),
            ("Beacon is hosted on Atlas. Maybe we will migrate it next month.",
             "Beacon is hosted on Atlas.", "Beacon", "hosted_on", "Atlas", "positive", "Beacon is hosted on Atlas."),
            ("No, Kestrel is not hosted on Atlas.",
             "No, Kestrel is not hosted on Atlas.", "Kestrel", "hosted_on", "Atlas", "negated", "No, Kestrel is not hosted on Atlas."),
            ("Το Atlas συνδέεται με το Cedar.",
             "Το Atlas συνδέεται με το Cedar.", "Atlas", "συνδέεται_με", "Cedar", "positive", "Το Atlas συνδέεται με το Cedar."),
            ("To Relay syndeetai me to Cedar.",
             "To Relay syndeetai me to Cedar.", "Relay", "syndeetai_me", "Cedar", "positive", "To Relay syndeetai me to Cedar."),
        )
        for owner, fact, subj, pred, obj, pol, excerpt in cases:
            with self.subTest(owner=owner):
                res = self.curate(fact, subj, user_text=owner, relationships=[
                    {"predicate": pred, "object": obj, "polarity": pol, "evidence": excerpt},
                ])
                self.assertEqual(res["status"], "added")
                added = [e for e in self.edges() if e["source_fact_id"] == res["id"]]
                self.assertEqual(len(added), 1, f"Valid assertion rejected for: {owner}")
                self.assertEqual(added[0]["polarity"], pol)

    def test_split_update_checks_supported_assertions_not_endpoint_cooccurrence(self):
        p1 = self.store.add_fact(
            "Vortex is hosted on Atlas and deploys on Friday.", entity="Vortex", ctx=self.ctx,
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}], now=self.now,
        )
        # Positive control: child still asserts the edge verbatim without assigning it -> must reject.
        unassigned = self.store.split_update_fact(
            p1["id"],
            [
                {"content": "Vortex is hosted on Atlas.", "entity": "Vortex"},
                {"content": "Vortex deploys on Monday.", "entity": "Vortex"},
            ],
            ctx=self.ctx, expected_revision=1, now=self.now + timedelta(minutes=1),
        )
        self.assertEqual(unassigned.get("reason"), "split_requires_relationship_assignment")

        # Negating split cleanly retires old edge without bogus assignment error.
        neg_split = self.store.split_update_fact(
            p1["id"],
            [
                {"content": "Vortex is no longer hosted on Atlas.", "entity": "Vortex"},
                {"content": "Vortex deploys on Monday.", "entity": "Vortex"},
            ],
            ctx=self.ctx, expected_revision=1,
            relationship_evidence="Vortex is no longer hosted on Atlas and deploys on Monday.",
            now=self.now + timedelta(minutes=1),
        )
        self.assertEqual(neg_split["status"], "split_updated", neg_split)
        self.assertEqual([(e["status"], e["valid_until"]) for e in self.edges() if e["source_fact_id"] == p1["id"]],
                         [("superseded", (self.now + timedelta(minutes=1)).isoformat())])

        # Migration split mentioning old object while asserting new relationship succeeds,
        # and cannot falsely retain the old hosted_on Atlas edge.
        p2 = self.store.add_fact(
            "Nimbus is hosted on Atlas and deploys on Friday.", entity="Nimbus", ctx=self.ctx,
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}], now=self.now,
        )
        mig_split = self.store.split_update_fact(
            p2["id"],
            [
                {
                    "content": "Nimbus runs on Orion (migrated from Atlas).",
                    "entity": "Nimbus",
                    "relationships": [
                        {"predicate": "runs_on", "object": "Orion", "evidence": "Nimbus runs on Orion"},
                        {"predicate": "hosted_on", "object": "Atlas"},
                    ],
                },
                {"content": "Nimbus deploys on Monday.", "entity": "Nimbus"},
            ],
            ctx=self.ctx, expected_revision=1,
            relationship_evidence="Nimbus runs on Orion (migrated from Atlas) and deploys on Monday.",
            now=self.now + timedelta(minutes=2),
        )
        self.assertEqual(mig_split["status"], "split_updated", mig_split)
        active = [(e["subject_name"], e["predicate"], e["object_name"])
                  for e in self.edges() if e["status"] == "active"]
        self.assertEqual(active, [("Nimbus", "runs_on", "Orion")])

    def test_chained_and_partial_multisource_merges_preserve_only_surviving_edges(self):
        a = self.store.add_fact(
            "Kestrel runs on Harbor.", entity="Kestrel", ctx=self.ctx,
            relationships=[{"predicate": "runs_on", "object": "Harbor"}], now=self.now,
        )["id"]
        b = self.store.add_fact(
            "Kestrel uses Beacon.", entity="Kestrel", ctx=self.ctx,
            relationships=[{"predicate": "uses", "object": "Beacon"}], now=self.now,
        )["id"]
        c = self.store.add_fact("Kestrel deploys on Mondays.", entity="Kestrel", ctx=self.ctx, now=self.now)["id"]

        m1 = self.store.merge_facts(
            [a, b], "Kestrel runs on Harbor. Kestrel uses Beacon.",
            entity="Kestrel", ctx=self.ctx, now=self.now + timedelta(minutes=1),
        )
        self.assertEqual(m1["status"], "merged")
        m2 = self.store.merge_facts(
            [m1["id"], c], "Kestrel runs on Harbor. Kestrel uses Beacon. Kestrel deploys on Mondays.",
            entity="Kestrel", ctx=self.ctx, now=self.now + timedelta(minutes=2),
        )
        self.assertEqual(m2["status"], "merged")
        active_m2 = sorted(
            (e["predicate"], e["object_name"])
            for e in self.edges() if e["source_fact_id"] == m2["id"] and e["status"] == "active"
        )
        self.assertEqual(active_m2, [("runs_on", "Harbor"), ("uses", "Beacon")])

        # Partial preservation from a multi-sentence source drops only the omitted sentence's edge.
        d = self.store.add_fact("Kestrel owns Elm.", entity="Kestrel", ctx=self.ctx, now=self.now)["id"]
        m3 = self.store.merge_facts(
            [m2["id"], d], "Kestrel runs on Harbor. Kestrel owns Elm.",
            entity="Kestrel", ctx=self.ctx, now=self.now + timedelta(minutes=3),
        )
        self.assertEqual(m3["status"], "merged")
        active_m3 = [
            (e["predicate"], e["object_name"])
            for e in self.edges() if e["source_fact_id"] == m3["id"] and e["status"] == "active"
        ]
        self.assertEqual(active_m3, [("runs_on", "Harbor")])
