"""Synthetic retrieval regressions using real SQLite/FTS, not MPNet."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext


class OrthogonalTestEmbedder:
    """Disable dense matches so lexical evidence must drive retrieval."""

    model_name = "synthetic-orthogonal-v1"
    dim = 64

    def __init__(self):
        self._indices = {}
        self._basis = np.eye(self.dim, dtype=np.float32)

    def embed_query(self, text):
        return self._basis[0]

    def embed_documents(self, texts):
        return [self._basis[self._indices.setdefault(text, len(self._indices) + 1)] for text in texts]

    def close(self):
        pass


class MultilingualRetrievalTest(unittest.TestCase):
    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.provider = AstakosMemoryProvider()
        self.provider.initialize(
            "synthetic-test", hermes_home=home,
            db_path=str(Path(home) / "memory.db"), embedder=OrthogonalTestEmbedder(),
        )
        self.addCleanup(self.provider.shutdown)
        self.store = self.provider._store

    def test_vocabulary_only_greeklish_uses_fts_in_recall(self):
        target = self.store.add_fact("Κήπου Τεύχος: οι ώρες είναι 09:00.", importance=0.1)
        distractor = self.store.add_fact("The museum closes at 17:00.", importance=1.0)

        hits, normalized = self.store.search_active("Kipou")
        self.assertEqual(normalized, "κήπου")
        self.assertEqual(hits[0]["id"], target["id"])
        self.assertEqual(hits[0]["dense_score"], 0.0)
        self.assertIsNotNone(hits[0]["fts_rank"])
        self.assertEqual(hits[1]["id"], distractor["id"])
        self.assertIsNone(hits[1]["fts_rank"])
        recall = json.loads(self.provider.handle_tool_call("astakos_recall", {"query": "Kipou", "limit": 1}))
        self.assertEqual(recall["results"][0]["id"], target["id"])

    def test_accent_and_diphthong_variants_match_fts(self):
        target = self.store.add_fact("Τείχος: η ξενάγηση ξεκινά στις 09:00.")
        variant = self.store.add_fact("Το τειχος κατασκευάστηκε από γρανίτη.")
        self.assertNotEqual(target["id"], variant["id"])

        for query in ("Tichos", "Teichos", "ΤΕΙΧΟΣ", "Τει\u0301χος"):
            with self.subTest(query=query):
                hits, _ = self.store.search_active(query)
                self.assertIsNotNone(next(h for h in hits if h["id"] == target["id"])["fts_rank"])

    def test_distinct_homophones_are_not_disambiguated_from_vocabulary_alone(self):
        self.store.add_fact("Η φόρμα ζητάει τον τύπο του εισιτηρίου.")
        self.store.add_fact("Η ομάδα αποκαλεί τον χαρακτήρα Τίπο.")

        _, normalized = self.store.search_active("Tipo")
        self.assertEqual(normalized, "Tipo")

    def test_scoped_entity_names_and_aliases_supply_vocabulary(self):
        owner = AccessContext(profile_id=self.provider._turn_ctx().profile_id, user_id="synthetic-owner")
        self.store.add_fact("Public workshop opens at noon.")
        private = self.store.add_fact(
            "Private workshop opens at dusk.", ctx=owner, visibility="user_private",
            entity="Δελφίνι", aliases=["Τρίαινα"],
        )

        for latin, greek in (("Delfini", "δελφίνι"), ("Triaina", "τρίαινα")):
            with self.subTest(query=latin):
                owner_hits, owner_query = self.store.search_active(latin, ctx=owner)
                self.assertEqual(owner_query, greek)
                self.assertIn(private["id"], {row["id"] for row in owner_hits})
                public_hits, public_query = self.store.search_active(latin)
                self.assertEqual(public_query, latin)
                self.assertNotIn(private["id"], {row["id"] for row in public_hits})

    def test_prefetch_matches_inflected_greek_entity_and_greeklish_alias(self):
        self.store.add_fact(
            "Gymnastics practice runs at dusk.", entity="Νικόλαος", aliases=["Τρίαινα"],
        )
        self.store.add_fact("Gymnastics practice runs at dawn.", entity="Νικολάτος")
        self.store.add_fact("Gymnastics practice runs at noon.", entity="Νικόλη")

        for query in ("Πότε είναι το gymnastics practice του Νικολάου;", "Triaina gymnastics practice"):
            with self.subTest(query=query):
                prefetch = self.provider.prefetch(query)
                self.assertIn("at dusk", prefetch)
                self.assertNotIn("at dawn", prefetch)
                self.assertNotIn("at noon", prefetch)

    def test_prefetch_does_not_lose_greeklish_attribute_cue_on_normalization(self):
        target = self.store.add_fact("Atlas node uses UTC.", entity="Atlas", attribute="timezone")
        distractor = self.store.add_fact("Atlas node runs Indigo.", entity="Atlas", attribute="version")
        self.assertNotEqual(target["id"], distractor["id"])

        for query in ("Ποια ζώνη ώρας έχει το Atlas node;", "To Atlas node poia zoni oras exei?"):
            with self.subTest(query=query):
                prefetch = self.provider.prefetch(query)
                self.assertIn("uses UTC", prefetch)
                self.assertNotIn("runs Indigo", prefetch)

    def test_expired_greek_fts_matches_do_not_consume_live_candidate_slots(self):
        then = datetime(2030, 5, 3, 10, tzinfo=timezone.utc)
        now = datetime(2030, 5, 4, 10, tzinfo=timezone.utc)
        for n in range(40):
            self.store.add_fact(f"Προβολή ταινίας {n}.", now=then, valid_until="2030-05-04T00:00:00+00:00")
        current = self.store.add_fact("Η προβολή της ταινίας αρχίζει μετά το διάλειμμα.", now=then)

        hits, _ = self.store.search_active("Προβολή ταινίας", now=now)
        self.assertEqual([row["id"] for row in hits], [current["id"]])
        self.assertEqual(hits[0]["fts_rank"], 0)

    def test_mixed_greeklish_preserves_technical_identifiers(self):
        path = r"X:\Fable\worker_main.ps1"
        target = self.store.add_fact(f"Το ticket FABLE-271 αφορά το {path}.", importance=0.4)
        neighbor = self.store.add_fact(f"Το ticket FABLE-272 αφορά το {path}.", importance=0.9)
        query = f"Poio einai to ticket FABLE-271 gia to {path};"

        hits, normalized = self.store.search_active(query)
        self.assertIn("FABLE-271", normalized)
        self.assertIn(path, normalized)
        self.assertEqual(hits[0]["id"], target["id"])
        partial_hit = next(h for h in hits if h["id"] == neighbor["id"])
        self.assertGreater(hits[0]["exact_id_hits"], partial_hit["exact_id_hits"])
        prefetch = self.provider.prefetch(query)
        self.assertIn("FABLE-271", prefetch)
        self.assertNotIn("FABLE-272", prefetch)
