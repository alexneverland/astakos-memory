"""Synthetic retrieval regressions using real SQLite/FTS, not MPNet."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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

    def test_explicit_telegram_greeklish_recall_prioritizes_full_entity_match(self):
        profile = self.provider._turn_ctx().profile_id
        desktop = AccessContext(profile_id=profile, user_id="synthetic-owner", verified_channel="desktop")
        telegram = AccessContext(profile_id=profile, user_id="synthetic-owner", verified_channel="telegram")
        entity = "Αρχείο Ζέφυρος Βήτα"
        content = "Το δοκιμαστικό Αρχείο Ζέφυρος Βήτα ακούει στη θύρα 4817 και κρατά αντίγραφα για 19 ημέρες."
        target = self.store.add_fact(content, entity=entity, ctx=desktop)["id"]
        restricted = self.store.add_fact(
            "Το Αρχείο Ζέφυρος Βήτα έχει θυρίδα ελέγχου.",
            entity=entity, ctx=desktop, applicable_channel="desktop",
        )["id"]
        distractors = [
            f"Το Αρχείο Ζέφυρος {suffix} ακούει στη θύρα {port}."
            for port, suffix in enumerate(("Άλφα", "Γάμμα", "Δέλτα", "Εψιλον", "Ζήτα", "Ήτα"), start=5300)
        ]
        embedder = self.store.embedder
        query_vector = np.zeros(embedder.dim, dtype=np.float32)
        query_vector[embedder._indices[content]] = 0.22
        for distractor in distractors:
            self.store.add_fact(distractor, importance=0.9)
            query_vector[embedder._indices[distractor]] = 0.34

        query = "Se poia thira akouei to Arxeio Zefyros Vita?"
        with patch.object(embedder, "embed_query", return_value=query_vector), patch.object(
            self.provider, "_turn_ctx", return_value=telegram,
        ):
            recall = json.loads(self.provider.handle_tool_call("astakos_recall", {"query": query}))
            self.assertEqual(recall["results"][0]["id"], target)
            self.assertNotIn(restricted, {row["id"] for row in recall["results"]})
            _, normalized = self.store.search_active(query, ctx=telegram)
            self.assertIn("αρχείο ζέφυρος βήτα", normalized)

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

    def test_greeklish_x_fallback_respects_xi_precedence_ambiguity_and_protected_ids(self):
        from astakos_memory.text_norm import build_phonetic_vocab_from_texts, normalize_greeklish_query

        # 1. ξ keeps precedence when both ξ and χ exist unambiguously in authorized vocab
        v_both = build_phonetic_vocab_from_texts(["Το τάξι είναι έτοιμο.", "Το ταχύ δίκτυο τρέχει."])
        self.assertEqual(normalize_greeklish_query("Poio einai to taxi?", v_both), "ποιο είναι το τάξι?")

        # 2. Ambiguous ξ homophones block x -> χ fallback even when unambiguous χ word matches
        #    (and metadata survives .copy() or explicit ambiguous_keys on a plain dict copy)
        v_ambig_xi = build_phonetic_vocab_from_texts(["Η τάξη άρχισε.", "Το τάξι ήρθε.", "Το ταχύ ρεύμα."])
        self.assertEqual(normalize_greeklish_query("Poio einai to taxi?", v_ambig_xi), "ποιο ειναι το taxi?")
        self.assertEqual(normalize_greeklish_query("Poio einai to taxi?", v_ambig_xi.copy()), "ποιο ειναι το taxi?")
        self.assertEqual(
            normalize_greeklish_query("Poio einai to taxi?", dict(v_ambig_xi), ambiguous_keys=v_ambig_xi.ambiguous_keys),
            "ποιο ειναι το taxi?",
        )

        # 3. Ambiguous χ homophones are not disambiguated even inside a recognized Greeklish query
        v_ambig_chi = build_phonetic_vocab_from_texts(["Ο χήρος έφυγε.", "Ο χοίρος έφαγε."])
        chi_norm = normalize_greeklish_query("Pou einai o xiros?", v_ambig_chi)
        self.assertIn("που", chi_norm)
        self.assertNotIn("χήρος", chi_norm)
        self.assertNotIn("χοίρος", chi_norm)

        # 4. Protected technical IDs containing x or "arxeio" remain verbatim
        v_prot = build_phonetic_vocab_from_texts(["Το Αρχείο Ζέφυρος Βήτα. Χρήση codex και nginx."])
        path_q = r"Se poio fakelo einai to C:\work\arxeio\test.txt?"
        self.assertIn(r"C:\work\arxeio\test.txt", normalize_greeklish_query(path_q, v_prot))
        slug_q = "Se poia thira trexei to arxeio_service kai to nginx kai to codex?"
        slug_norm = normalize_greeklish_query(slug_q, v_prot)
        self.assertIn("arxeio_service", slug_norm)
        self.assertIn("nginx", slug_norm)
        self.assertIn("codex", slug_norm)
        tech_q = "Ti egine me to ticket XRAY-4812 kai to x86_64 kai to 0xdeadbeef?"
        tech_norm = normalize_greeklish_query(tech_q, v_prot)
        self.assertIn("XRAY-4812", tech_norm)
        self.assertIn("x86_64", tech_norm)
        self.assertIn("0xdeadbeef", tech_norm)

    def test_greeklish_entity_boost_requires_full_multiword_entity_and_defers_to_strong_ids(self):
        profile = self.provider._turn_ctx().profile_id
        desktop = AccessContext(profile_id=profile, user_id="synthetic-owner", verified_channel="desktop")
        telegram = AccessContext(profile_id=profile, user_id="synthetic-owner", verified_channel="telegram")
        stranger = AccessContext(profile_id=profile, user_id="other-user", verified_channel="telegram")

        target = self.store.add_fact(
            "Το Αρχείο Ζέφυρος Βήτα ακούει στη θύρα 4829.", entity="Αρχείο Ζέφυρος Βήτα", ctx=desktop,
        )["id"]
        sibling = self.store.add_fact(
            "Το Αρχείο Ζέφυρος Άλφα ακούει στη θύρα 5300.", entity="Αρχείο Ζέφυρος Άλφα", ctx=desktop,
        )["id"]
        single = self.store.add_fact(
            "Ο Ζέφυρος έχει θύρα 5301.", entity="Ζέφυρος", ctx=desktop,
        )["id"]
        ticket = self.store.add_fact(
            "Το ticket ORION-4812 αφορά το Αρχείο Ζέφυρος Βήτα.", entity="Αρχείο Ζέφυρος Βήτα", ctx=desktop,
        )["id"]
        desk_only = self.store.add_fact(
            "Στο Desktop το Αρχείο Ζέφυρος Βήτα έχει ιδιωτική θύρα 9998.",
            entity="Αρχείο Ζέφυρος Βήτα", ctx=desktop, applicable_channel="desktop",
        )["id"]

        # Full multiword entity gets +0.20 boost whereas sibling / single-word entity do not
        hits_tg, norm_tg = self.store.search_active("Se poia thira akouei to Arxeio Zefyros Vita?", ctx=telegram)
        self.assertIn("αρχείο ζέφυρος βήτα", norm_tg)
        by_id = {h["id"]: h for h in hits_tg}
        self.assertNotIn(desk_only, by_id)
        self.assertGreaterEqual(by_id[target]["score"] - by_id[sibling]["score"], 0.15)
        self.assertGreater(by_id[target]["score"], by_id[single]["score"])

        # strong_ids precedence overrides AND suppresses full multiword entity boost on non-ID siblings
        hits_id, _ = self.store.search_active(
            "Se poia thira akouei to Arxeio Zefyros Vita gia ORION-4812?", ctx=telegram,
        )
        self.assertEqual(hits_id[0]["id"], ticket)
        self.assertEqual(hits_id[0]["exact_id_hits"], 1)
        by_id_id = {h["id"]: h for h in hits_id}
        self.assertEqual(by_id_id[target]["exact_id_hits"], 0)
        self.assertEqual(by_id_id[sibling]["exact_id_hits"], 0)
        self.assertLess(abs(by_id_id[target]["score"] - by_id_id[sibling]["score"]), 0.05)

        # Unauthorized caller gets empty hits and no vocab leakage
        q = "Se poia thira akouei to Arxeio Zefyros Vita?"
        other_hits, other_norm = self.store.search_active(q, ctx=stranger)
        self.assertEqual(other_hits, [])
        self.assertEqual(other_norm, q)
