"""Synthetic tests for conservative two-hop fallback."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext
from astakos_memory.embedder import HashEmbedder
from astakos_memory.gates import select_bounded_anchors, select_bounded_facts
from astakos_memory.store import AstakosStore


class TwoHopTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.store = AstakosStore(self.home / "facts.db", HashEmbedder(), profile_id="synthetic")
        self.addCleanup(self.store.close)
        self.ctx = AccessContext(profile_id="synthetic", user_id="owner", session_id="one",
                                 verified_channel="desktop")
        self.query = "What SSH port is used for project Vortex?"

    def add(self, content, entity, **kwargs):
        result = self.store.add_fact(content, entity=entity, ctx=kwargs.pop("ctx", self.ctx), **kwargs)
        self.assertEqual("added", result["status"], result)
        return result["id"]

    def seed(self, **second_kwargs):
        first = self.add("Project Vortex is hosted on Atlas.", "Vortex",
                         relationships=[{"predicate": "hosted_on", "object": "Atlas"}])
        second = self.add("Atlas uses gateway Cedar.", "Atlas",
                          relationships=[{"predicate": "uses", "object": "Cedar"}],
                          **second_kwargs)
        terminal = self.add("Gateway Cedar SSH port is 2222.", "Cedar", attribute="port")
        return [first, second, terminal]

    def select(self, query=None, ctx=None, now=None, limit=5):
        query = query or self.query
        ctx = ctx or self.ctx
        candidates, normalized = self.store.search_active(query, ctx=ctx, top_k=16)
        ents, aliases = self.store.active_entities_and_aliases(ctx=ctx)
        anchors = select_bounded_anchors(query, candidates, normalized_query=normalized,
                                         extra_entities=ents, alias_map=aliases)
        paths = self.store.expand_bounded_relationships(query, candidates, ctx=ctx, now=now, anchor_ids=anchors)
        return [f["id"] for f in select_bounded_facts(query, paths or [], ctx=ctx,
                 normalized_query=normalized, extra_entities=ents, alias_map=aliases, limit=limit)]

    def test_complete_evidence_chain(self):
        expected = self.seed()
        self.assertEqual(expected, self.select())
        self.assertEqual([], self.select(limit=2))
        self.assertEqual([], self.select("What is the price of Vortex?"))
        self.assertEqual([], self.select("What SSH port did Vortex use previously?"))

    def test_language_variants(self):
        expected = self.seed()
        for query in ("\u03a3\u03b5 \u03c0\u03bf\u03b9\u03b1 \u03b8\u03cd\u03c1\u03b1 SSH \u03c3\u03c5\u03bd\u03b4\u03ad\u03bf\u03bc\u03b1\u03b9 \u03b3\u03b9\u03b1 \u03c4\u03bf Vortex;",
                      "se poia thira SSH gia to project Vortex?"):
            with self.subTest(query=query):
                self.assertEqual(expected, self.select(query))

    def test_negative_edge_and_cycle(self):
        self.seed()
        self.add("Atlas no longer uses gateway Cedar.", "Atlas", memory_type="relationship",
                 relationships=[{"predicate": "uses", "object": "Cedar", "polarity": "negated"}])
        self.assertEqual([], self.select())
        self.add("Atlas links back to Vortex.", "Atlas", memory_type="relationship",
                 relationships=[{"predicate": "links_to", "object": "Vortex"}])
        self.assertEqual([], self.select())

    def test_second_edge_channel_boundary(self):
        expected = self.seed(applicable_channel="desktop")
        self.assertEqual(expected, self.select())
        stranger_channel = AccessContext(profile_id="synthetic", user_id="owner", session_id="one",
                                         verified_channel="telegram")
        self.assertEqual([], self.select(ctx=stranger_channel))

    def test_second_edge_owner_boundary(self):
        expected = self.seed(visibility="user_private")
        self.assertEqual(expected, self.select())
        for user in ("other", ""):
            with self.subTest(user=user):
                self.assertEqual([], self.select(ctx=AccessContext(profile_id="synthetic", user_id=user,
                                 session_id="one", verified_channel="desktop")))

    def test_second_edge_session_boundary(self):
        expected = self.seed(visibility="session")
        self.assertEqual(expected, self.select())
        self.assertEqual([], self.select(ctx=AccessContext(profile_id="synthetic", user_id="owner",
                         session_id="other", verified_channel="desktop")))

    def test_expired_edge(self):
        until = datetime.now(timezone.utc) + timedelta(days=1)
        self.seed(valid_until=until.isoformat())
        self.assertEqual([], self.select(now=until+timedelta(seconds=1)))

    def test_conflicting_targets_abstain(self):
        self.seed()
        self.add("Atlas also uses gateway Birch.", "Atlas", memory_type="relationship",
                 relationships=[{"predicate": "uses", "object": "Birch"}])
        self.add("Gateway Birch SSH port is 3333.", "Birch", attribute="port")
        self.assertEqual([], self.select())

    def test_unrelated_root_mention_cannot_expand(self):
        self.seed()
        self.add("Project Other mentions Vortex in a note.", "Other")
        self.assertEqual([], self.select("What SSH port is used for project Other?"))

    def test_superseded_support_and_stale_anchor(self):
        first, second, terminal = self.seed()
        old_candidates, _ = self.store.search_active(self.query, ctx=self.ctx, top_k=16)
        changed = self.store.update_fact("Atlas now uses gateway Birch.", ctx=self.ctx,
                                         replaces_id=second,
                                         relationships=[{"predicate": "uses", "object": "Birch"}])
        self.assertEqual("updated", changed["status"], changed)
        self.assertEqual([], self.select())
        updated = self.store.update_fact("Vortex is now hosted on Elm.", ctx=self.ctx,
                                         replaces_id=first,
                                         relationships=[{"predicate": "hosted_on", "object": "Elm"}])
        self.assertEqual("updated", updated["status"], updated)
        self.assertEqual([], self.store.expand_bounded_relationships(self.query, old_candidates, ctx=self.ctx, anchor_ids=[first]))

    def test_cross_profile_and_expired_terminal(self):
        self.seed()
        self.assertEqual([], self.select(ctx=AccessContext(profile_id="other", user_id="owner",
                         session_id="one", verified_channel="desktop")))
        terminal = next(f for f in self.store.list_active(ctx=self.ctx) if f["entity"] == "Cedar")
        changed = self.store.update_fact(terminal["content"], ctx=self.ctx,
                                         replaces_id=terminal["id"],
                                         valid_until=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat())
        self.assertEqual("updated", changed["status"], changed)
        self.assertEqual([], self.select(now=datetime.now(timezone.utc)+timedelta(days=2)))

    def test_exact_identifier_requires_evidence(self):
        self.seed()
        self.assertEqual([], self.select("What SSH port is used for project Vortex ABC-987?"))

    def test_budget_overflow_abstains(self):
        self.seed()
        for idx in range(8):
            self.add(f"Atlas also connects to synthetic relay {idx}.", "Atlas",
                     memory_type="relationship",
                     relationships=[{"predicate": "connects_to", "object": f"Relay {idx}"}])
        self.assertEqual([], self.select())

    def test_named_anchor_selected_before_semantic_limit(self):
        first, second, terminal = self.seed()
        for idx in range(4):
            self.add(f"Relay {idx} SSH port is {4000+idx}.", f"Relay {idx}", attribute="port")
        candidates, normalized = self.store.search_active(self.query, ctx=self.ctx, top_k=16)
        # Reproduce a ranked retrieval with the actual root below position 3.
        candidates.sort(key=lambda f: f["id"] == first)
        ents, aliases = self.store.active_entities_and_aliases(ctx=self.ctx)
        ids = select_bounded_anchors(self.query, candidates, normalized_query=normalized,
                                     extra_entities=ents, alias_map=aliases)
        self.assertEqual([first], ids)
        paths = self.store.expand_bounded_relationships(self.query, candidates, ctx=self.ctx, anchor_ids=ids)
        selected = select_bounded_facts(self.query, paths, ctx=self.ctx, normalized_query=normalized,
                                        extra_entities=ents, alias_map=aliases)
        self.assertEqual([first, second, terminal], [f["id"] for f in selected])

    def test_multiple_named_roots_abstain(self):
        self.seed()
        self.add("Project Juniper is a synthetic project.", "Juniper")
        self.assertEqual([], self.select("What SSH port is used for project Vortex or Juniper?"))

    def test_one_hop_named_root_below_legacy_cutoff(self):
        root = self.add("Project Juniper is hosted on Elm.", "Juniper",
                        relationships=[{"predicate": "hosted_on", "object": "Elm"}])
        target = self.add("Elm SSH port is 3333.", "Elm", attribute="port")
        for idx in range(3):
            self.add(f"Relay {idx} SSH port is {4000+idx}.", f"Relay {idx}", attribute="port")
        q = "What SSH port does project Juniper use?"
        candidates, normalized = self.store.search_active(q, ctx=self.ctx, top_k=16)
        candidates.sort(key=lambda f: f["id"] == root)
        ents, aliases = self.store.active_entities_and_aliases(ctx=self.ctx)
        self.assertNotIn(root, [f["id"] for f in candidates[:3]])
        legacy = self.store.expand_structured_relationships(q, candidates, ctx=self.ctx)
        self.assertFalse(any(f.get("_bridge_via") == root for f in legacy))
        anchors = select_bounded_anchors(q, candidates, normalized_query=normalized,
                                         extra_entities=ents, alias_map=aliases)
        self.assertEqual([root], anchors)
        paths = self.store.expand_bounded_relationships(q, candidates, ctx=self.ctx,
                                                        anchor_ids=anchors, hops=1)
        selected = select_bounded_facts(q, paths, ctx=self.ctx, normalized_query=normalized,
                                        extra_entities=ents, alias_map=aliases)
        self.assertEqual([root, target], [f["id"] for f in selected])

    def test_ambiguous_shorter_paths_are_not_a_miss(self):
        self.seed()
        self.add("Atlas SSH port is 3333.", "Atlas", attribute="port")
        self.add("Vortex also uses Elm.", "Vortex", memory_type="relationship",
                 relationships=[{"predicate": "uses", "object": "Elm"}])
        self.add("Elm SSH port is 4444.", "Elm", attribute="port")
        candidates, normalized = self.store.search_active(self.query, ctx=self.ctx, top_k=16)
        ents, aliases = self.store.active_entities_and_aliases(ctx=self.ctx)
        anchors = select_bounded_anchors(self.query, candidates, normalized_query=normalized,
                                         extra_entities=ents, alias_map=aliases)
        paths = self.store.expand_bounded_relationships(self.query, candidates, ctx=self.ctx,
                                                        anchor_ids=anchors, hops=1)
        self.assertIsNotNone(paths)
        self.assertIsNone(select_bounded_facts(self.query, paths, ctx=self.ctx,
                          normalized_query=normalized, extra_entities=ents,
                          alias_map=aliases, abstain_on_ambiguity=True))

    def test_provider_prefetch_fallback(self):
        provider = AstakosMemoryProvider()
        self.addCleanup(provider.shutdown)
        provider.initialize("one", hermes_home=str(self.home/"profile"), db_path=str(self.store.db_path),
                            embedder=HashEmbedder(), user_id="owner", platform="desktop")
        ctx = provider._turn_ctx()
        for content, entity, rels, attr in (
            ("Project Vortex is hosted on Atlas.", "Vortex", [{"predicate":"hosted_on","object":"Atlas"}], ""),
            ("Atlas uses gateway Cedar.", "Atlas", [{"predicate":"uses","object":"Cedar"}], ""),
            ("Gateway Cedar SSH port is 2222.", "Cedar", [], "port"),
        ):
            self.add(content, entity, ctx=ctx, relationships=rels, attribute=attr)
        result = provider.prefetch(self.query)
        self.assertIn("related evidence, not a direct assertion", result)
        self.assertIn("Vortex is hosted on Atlas", result)
        self.assertIn("Atlas uses gateway Cedar", result)
        self.assertIn("SSH port is 2222", result)

    def test_two_hop_greeklish_terminal_scoring_uses_normalized_query(self):
        from astakos_memory.store import AstakosStore
        import numpy as np

        class NormAwareEmbedder(HashEmbedder):
            def embed_query(self, text: str):
                v = np.zeros(self.dim, dtype=np.float32)
                idx = 1 if "νίμπους" in text.lower() or "υπηρεσία" in text.lower() else 0
                v[idx] = 1.0
                return v

            def embed_documents(self, texts):
                out = []
                for t in texts:
                    v = np.zeros(self.dim, dtype=np.float32)
                    idx = 1 if "νίμπους" in t.lower() or "υπηρεσία" in t.lower() else 0
                    v[idx] = 1.0
                    out.append(v)
                return np.stack(out)

        store = AstakosStore(self.home / "grl_hop.db", NormAwareEmbedder(), profile_id="synthetic")
        self.addCleanup(store.close)
        store.add_fact("Το έργο Aurora τρέχει στον κόμβο Βέγα.", entity="Aurora",
                       relationships=[{"predicate": "runs_on", "object": "Βέγα"}], ctx=self.ctx)
        term = store.add_fact("Ο κόμβος Βέγα φιλοξενεί την υπηρεσία Νίμπους.", entity="Βέγα",
                              attribute="service", ctx=self.ctx)
        candidates, normalized = store.search_active("poia ypiresia exei to Aurora", ctx=self.ctx, top_k=1)
        # Ensure terminal is NOT in initial candidates so expand_bounded_relationships scores it directly.
        candidates = [c for c in candidates if c["id"] != term["id"]]
        if not candidates:
            candidates = [f for f in store.list_active(ctx=self.ctx) if f["entity"] == "Aurora"]
            candidates[0]["exact_id_hits"] = 1
        paths = store.expand_bounded_relationships(
            "poia ypiresia exei to Aurora",
            candidates,
            ctx=self.ctx,
            anchor_ids=[candidates[0]["id"]],
            hops=1,
            normalized_query="ποια υπηρεσία έχει το Aurora",
        )
        self.assertTrue(paths)
        self.assertEqual(paths[0]["target"]["dense_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
