"""Red->Green regression tests for Phase 2.1 — Explainable & Token-Efficient Recall."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from typing import Any, Dict, List

import numpy as np

from astakos_memory import AstakosMemoryProvider
from astakos_memory.gates import select_prefetch_facts
from astakos_memory.recall_trace import (
    RecallTraceCollector,
    set_recall_tracing_authorized,
)


class _DeterministicEmbedder:
    model_name = "dummy-p21-embed"
    dim = 64

    def __init__(self, overrides: Dict[str, List[float]] | None = None) -> None:
        self._overrides = overrides or {}

    def embed_documents(self, texts: List[str]) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for text in texts:
            if text in self._overrides:
                v = np.asarray(self._overrides[text], dtype=np.float32)
                n = float(np.linalg.norm(v))
                out.append(v / n if n else v)
                continue
            vec = np.zeros(self.dim, dtype=np.float32)
            for tok in text.lower().split():
                h = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(h[:2], "big") % self.dim
                sign = 1.0 if (h[2] & 1) == 0 else -1.0
                vec[idx] += sign
            norm = float(np.linalg.norm(vec))
            out.append(vec / norm if norm else vec)
        return out

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def cache_stats(self) -> Dict[str, Any]:
        return {"l1_hits": 0, "l2_hits": 0, "misses": 0}

    def close(self) -> None:
        pass


class _HighCosineEmbedder(_DeterministicEmbedder):
    """Assigns high cosine similarity so gate/dedup/fanout logic is tested deterministically."""

    def embed_documents(self, texts: List[str]) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for _ in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            v[0] = 0.9
            v[1] = 0.4358899
            out.append(v)
        return out

    def embed_query(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        v[0] = 0.95
        v[1] = 0.3122499
        return v


class TestPhase2ExplainableRecall(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

    def _make_provider(self, *, embedder=None, tracing: bool = False, **kwargs: Any) -> AstakosMemoryProvider:
        emb = embedder or _HighCosineEmbedder()
        p = AstakosMemoryProvider()
        p.initialize(
            "sess-p21",
            hermes_home=str(self.home),
            user_id="owner-p21",
            platform="desktop",
            gateway_session_key="agent:main:local:dm:owner-p21",
            embedder=emb,
            llm_fn=lambda _s, _u: '{"ops": []}',
            allow_fallback=False,
            **kwargs,
        )
        if tracing:
            set_recall_tracing_authorized(self.home, True)
            p.shutdown()
            p = AstakosMemoryProvider()
            p.initialize(
                "sess-p21",
                hermes_home=str(self.home),
                user_id="owner-p21",
                platform="desktop",
                gateway_session_key="agent:main:local:dm:owner-p21",
                embedder=emb,
                llm_fn=lambda _s, _u: '{"ops": []}',
                allow_fallback=False,
                **kwargs,
            )
        self.addCleanup(p.shutdown)
        return p

    def test_explainable_trace_signals_specific_reasons_and_read_api(self) -> None:
        p = self._make_provider(tracing=True)
        f_ok = p._store.add_fact("Server Atlas SSH port is 2222.", entity="Atlas", attribute="port", ctx=p._ctx, now=self.t0)
        f_miss_ent = p._store.add_fact("Server Borealis SSH port is 2200.", entity="Borealis", attribute="port", ctx=p._ctx, now=self.t0)
        f_miss_attr = p._store.add_fact("Server Atlas runs Ubuntu 24.04 LTS.", entity="Atlas", ctx=p._ctx, now=self.t0)

        query = "What SSH port does server Atlas use?"
        p.on_turn_start(1, query, session_id="sess-p21", author_id="owner-p21", platform="desktop")
        out = p.prefetch(query, session_id="sess-p21")
        self.assertIn("2222", out)
        # Never inject diagnostic explanations into normal LLM context
        self.assertNotIn("semantic_dense", out)
        self.assertNotIn("precision_missing", out)

        with closing(sqlite3.connect(str(self.home / "astakos_memory" / "astakos_memory.db"))) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM recall_traces ORDER BY seq DESC LIMIT 1").fetchone()
        cands = json.loads(row["candidates_json"])
        rejs = json.loads(row["rejections_json"])
        by_fid = {c["fact_id"]: c for c in cands}
        self.assertIn("signals", by_fid[f_ok["id"]])
        self.assertIn("semantic_dense", by_fid[f_ok["id"]]["signals"])
        self.assertIn("entity_match", by_fid[f_ok["id"]]["signals"])
        self.assertEqual(by_fid[f_ok["id"]]["decision"], "selected")
        self.assertEqual(by_fid[f_ok["id"]]["eligibility"]["vis"], "global")

        rej_codes = {r["fact_id"]: r["reason_code"] for r in rejs}
        self.assertEqual(rej_codes[f_miss_ent["id"]], "precision_missing_entity")
        self.assertEqual(rej_codes[f_miss_attr["id"]], "precision_missing_attribute")

        # Zero-PII check in persisted trace JSON
        raw_trace = json.dumps(dict(row))
        for forbidden in ("Atlas", "Borealis", "2222", "Ubuntu", "SSH"):
            self.assertNotIn(forbidden, raw_trace)

        # Read-only explanation API live-filters revoked/forgotten facts
        expls = p._store.get_recent_recall_explanations(ctx=p._ctx, limit=5)
        self.assertEqual(len(expls), 1)
        self.assertEqual(expls[0]["summary_counts"]["selected_count"], 1)
        self.assertIn(f_ok["id"], [c["fact_id"] for c in expls[0]["candidates"]])
        p._store.revoke_fact(f_miss_attr["id"], ctx=p._ctx, reason="test_revoke")
        expls2 = p._store.get_recent_recall_explanations(ctx=p._ctx, limit=5)
        self.assertNotIn(f_miss_attr["id"], [r["fact_id"] for r in expls2[0]["rejections"]])

    def test_greek_near_duplicate_stem_dedup_preserves_distinct_numbers(self) -> None:
        p = self._make_provider(tracing=True)
        p._store.add_fact(
            "Ο ιδιοκτήτης προτιμά σύντομες απαντήσεις στα ελληνικά σε τεχνικά θέματα.",
            entity="Owner", memory_type="preference", ctx=p._ctx, now=self.t0,
        )
        p._store.add_fact(
            "Προτιμά σύντομες ελληνικές απαντήσεις για τεχνικά θέματα.",
            entity="Owner", memory_type="preference", provenance_source="hermes_native_memory",
            ctx=p._ctx, now=self.t0 + timedelta(hours=1),
        )
        query = "Πώς προτιμάει τις απαντήσεις σε τεχνικά θέματα;"
        p.on_turn_start(1, query, session_id="sess-p21", author_id="owner-p21", platform="desktop")
        out = p.prefetch(query, session_id="sess-p21")
        lines = [ln for ln in out.splitlines() if ln.strip().startswith("[")]
        self.assertEqual(len(lines), 1, f"expected 1 deduped preference line, got: {lines}")

        # Distinct numbers (ports 2222 vs 8080) MUST both remain
        p2_home = Path(self.tmp.name) / "ports"
        p2_home.mkdir()
        p2 = AstakosMemoryProvider()
        p2.initialize(
            "s2", hermes_home=str(p2_home), user_id="owner-p21", platform="desktop",
            gateway_session_key="agent:main:local:dm:owner-p21", embedder=_HighCosineEmbedder(),
            llm_fn=lambda _s, _u: '{"ops": []}', allow_fallback=False,
        )
        self.addCleanup(p2.shutdown)
        p2._store.add_fact("Server Atlas SSH port is 2222.", entity="Atlas", attribute="port", ctx=p2._ctx, now=self.t0)
        p2._store.add_fact("Server Atlas HTTP port is 8080.", entity="Atlas", attribute="port", ctx=p2._ctx, now=self.t0 + timedelta(minutes=1))
        out2 = p2.prefetch("Which ports are open on server Atlas?", session_id="s2")
        self.assertIn("2222", out2)
        self.assertIn("8080", out2)

    def test_subsumed_subset_keeps_richer_superset_and_preserves_episodes(self) -> None:
        p = self._make_provider(tracing=True)
        # Shorter subset inserted newer so it ranks #1 before subsumption
        p._store.add_fact(
            "Για το Cedar NAS το backup τρέχει με Borg στις 03:45 στο /mnt/vault με retention 30 ημέρες.",
            entity="Cedar NAS", ctx=p._ctx, now=self.t0,
        )
        f_short = p._store.add_fact(
            "Το backup του Cedar NAS τρέχει στις 03:45.",
            entity="Cedar NAS", ctx=p._ctx, now=self.t0 + timedelta(hours=1),
        )
        query = "Πότε και πώς τρέχει το backup του Cedar NAS;"
        p.on_turn_start(1, query, session_id="sess-p21", author_id="owner-p21", platform="desktop")
        out = p.prefetch(query, session_id="sess-p21")
        lines = [ln for ln in out.splitlines() if ln.strip().startswith("[")]
        self.assertEqual(len(lines), 1, f"expected richer superset only, got: {lines}")
        self.assertIn("Borg", out)
        self.assertIn("/mnt/vault", out)
        self.assertIn("30 ημέρες", out)
        expls = p._store.get_recent_recall_explanations(ctx=p._ctx, limit=1)
        rej_map = {r["fact_id"]: r["reason_code"] for r in expls[0]["rejections"]}
        self.assertEqual(rej_map.get(f_short["id"]), "dedup_subsumed")

    def test_one_hop_scores_targets_before_max_bridges_and_controls_fanout(self) -> None:
        # Older SSH port behind 5 newer unrelated Atlas facts must still be surfaced by 1-hop expansion!
        p = self._make_provider(embedder=_DeterministicEmbedder(), tracing=True)
        f_port = p._store.add_fact("Server Atlas SSH port is 2222.", entity="Atlas", attribute="port", ctx=p._ctx, now=self.t0)
        f_vortex = p._store.add_fact(
            "Project Vortex is hosted on server Atlas.", entity="Vortex", ctx=p._ctx, now=self.t0 + timedelta(days=1),
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}],
        )
        for i, txt in enumerate([
            "Server Atlas runs Ubuntu 24.04 LTS.",
            "Server Atlas has 64 GB ECC RAM.",
            "Server Atlas uses AMD EPYC 16-core CPU.",
            "Server Atlas sits in Frankfurt datacenter.",
            "Server Atlas monitors metrics with Prometheus.",
        ], start=2):
            p._store.add_fact(txt, entity="Atlas", ctx=p._ctx, now=self.t0 + timedelta(days=i))

        cands, norm_q = p._store.search_active("What SSH port is used for project Vortex?", ctx=p._ctx, top_k=16)
        v_first = [cands[cands.index(next(c for c in cands if c["id"] == f_vortex["id"]))]]
        # Direct 1-hop expansion with max_bridges=2 must pick the matching port target, NOT first 2 newer Atlas rows
        expanded = p._store.expand_structured_relationships(
            "What SSH port is used for project Vortex?",
            v_first,
            ctx=p._ctx,
            max_bridges=2,
            normalized_query=norm_q,
        )
        bridge_ids = [b["id"] for b in expanded if b.get("_bridge_via")]
        self.assertIn(f_port["id"], bridge_ids)

        # Broad query fanout cap: 3 tangential Atlas facts must be capped
        p2_home = Path(self.tmp.name) / "fanout"
        p2_home.mkdir()
        p2 = AstakosMemoryProvider()
        p2.initialize(
            "s-fan", hermes_home=str(p2_home), user_id="owner-p21", platform="desktop",
            gateway_session_key="agent:main:local:dm:owner-p21", embedder=_HighCosineEmbedder(),
            llm_fn=lambda _s, _u: '{"ops": []}', allow_fallback=False,
        )
        self.addCleanup(p2.shutdown)
        p2._store.add_fact(
            "Project Vortex is hosted on server Atlas.", entity="Vortex", ctx=p2._ctx, now=self.t0,
            relationships=[{"predicate": "hosted_on", "object": "Atlas"}],
        )
        p2._store.add_fact("Project Vortex uses Python 3.12 and FastAPI.", entity="Vortex", ctx=p2._ctx, now=self.t0)
        p2._store.add_fact("Server Atlas runs Ubuntu 24.04 LTS for hosting deployments.", entity="Atlas", ctx=p2._ctx, now=self.t0 + timedelta(minutes=1))
        p2._store.add_fact("Server Atlas has 64 GB ECC RAM for hosting workloads.", entity="Atlas", ctx=p2._ctx, now=self.t0 + timedelta(minutes=2))
        p2._store.add_fact("Server Atlas sits in Frankfurt datacenter for hosting.", entity="Atlas", ctx=p2._ctx, now=self.t0 + timedelta(minutes=3))
        out2 = p2.prefetch("How is project Vortex hosted and configured?", session_id="s-fan")
        atlas_lines = [ln for ln in out2.splitlines() if "Ubuntu 24.04" in ln or "64 GB ECC" in ln or "Frankfurt" in ln]
        self.assertLessEqual(len(atlas_lines), 1, f"expected <=1 tangential bridge fact, got: {atlas_lines}")

    def test_prefetch_context_budget_caps_verbose_output_and_records_rejection(self) -> None:
        p = self._make_provider(tracing=True, max_prefetch_chars=650)
        excerpts = [
            "Meridian ingress layer terminates TLS 1.3 via Envoy edge proxies with HTTP/3 QUIC listeners, automatic OCSP stapling, strict HSTS preload headers, and per-tenant mTLS client certificate pinning rotated every 30 days through an internal Vault PKI hierarchy.",
            "Meridian storage tier uses sharded PostgreSQL 16 clusters with synchronous streaming replication across three availability zones, Patroni automatic leader election, PgBouncer transaction pooling, and continuous WAL archiving to encrypted object buckets.",
            "Meridian background job scheduler orchestrates idempotent worker pools over Redis Streams with dead-letter inspection, exponential jittered backoff, lease heartbeats every 15 seconds, and strict per-queue concurrency quotas enforced at enqueue time.",
            "Meridian observability pipeline exports OpenTelemetry traces, Prometheus RED metrics, and structured JSON audit logs through regional Collector relays with tail-based error sampling, 14-day hot retention, and automated SLO burn-rate paging.",
            "Meridian CI/CD release train builds reproducible container images with SBOM attestations, runs deterministic schema migration dry-runs against ephemeral clones, verifies canary latency budgets over 15 minutes, and rolls back automatically on 5xx spikes.",
        ]
        for i, body in enumerate(excerpts):
            p._store.add_fact(body, entity="Meridian", ctx=p._ctx, importance=0.95 - i * 0.05, now=self.t0 + timedelta(minutes=i))
        query = "What is the Meridian architecture?"
        p.on_turn_start(1, query, session_id="sess-p21", author_id="owner-p21", platform="desktop")
        out = p.prefetch(query, session_id="sess-p21")
        self.assertTrue(out)
        self.assertLessEqual(len(out), 650)
        expls = p._store.get_recent_recall_explanations(ctx=p._ctx, limit=1)
        self.assertGreaterEqual(expls[0]["summary_counts"]["budget_excluded_count"], 1)
        self.assertTrue(any(r["reason_code"] == "context_budget_cutoff" for r in expls[0]["rejections"]))

    def test_distinct_structured_values_and_episodes_never_deduped(self) -> None:
        p = self._make_provider()
        f1 = p._store.add_fact(
            "Waiting for Alex reply on invoice INV-101.", entity="Alex", memory_type="fact",
            verification_state="user_confirmed", ctx=p._ctx, now=self.t0,
            structured_value={"followup_v1": {"category": "waiting_for_reply", "status": "pending", "responsibility": "owner", "episode_key": "inv-101"}},
        )
        f2 = p._store.add_fact(
            "Waiting for Alex reply on invoice INV-202.", entity="Alex", memory_type="fact",
            verification_state="user_confirmed", ctx=p._ctx, now=self.t0 + timedelta(minutes=1),
            structured_value={"followup_v1": {"category": "waiting_for_reply", "status": "pending", "responsibility": "owner", "episode_key": "inv-202"}},
        )
        rows = p._store.list_active(ctx=p._ctx)
        kept, _ = select_prefetch_facts(
            "What invoices am I waiting for from Alex?",
            [{**r, "dense_score": 0.9 - idx * 0.01} for idx, r in enumerate(rows)],
            ctx=p._ctx,
            verified_session_channel="desktop",
        )
        self.assertEqual(len(kept), 2)

    def test_canonical_slot_dedup_preserves_owner_and_multivalue_preferences(self) -> None:
        p = self._make_provider(embedder=_DeterministicEmbedder())
        # 1. Profile-shared (owner_user_id='') vs owner-specific fact sharing the same slot_key
        f_shared = p._store.add_fact(
            "Shared default timezone is UTC.",
            slot_key="tz.pref",
            entity="Timezone",
            visibility="global",
            ctx=p._ctx.with_turn(user_id=""),
            now=self.t0,
        )
        f_owned = p._store.add_fact(
            "Alice preferred timezone is EET.",
            slot_key="tz.pref",
            entity="Timezone",
            visibility="global",
            ctx=p._ctx,
            now=self.t0 + timedelta(minutes=1),
        )
        active_by_id = {f["id"]: f for f in p._store.list_active(ctx=p._ctx)}
        kept_owners, _ = select_prefetch_facts(
            "What is the timezone preference?",
            [
                {**active_by_id[f_shared["id"]], "dense_score": 0.9},
                {**active_by_id[f_owned["id"]], "dense_score": 0.89},
            ],
            ctx=p._ctx,
            verified_session_channel="desktop",
        )
        self.assertEqual(len(kept_owners), 2)

        # 2. Distinct multi-value preferences sharing the same slot_key must both survive
        p_tea = p._store.add_fact(
            "Alice prefers green tea in the morning.",
            slot_key="drinks.pref",
            entity="Alice",
            memory_type="preference",
            ctx=p._ctx,
            now=self.t0,
        )
        p_esp = p._store.add_fact(
            "Alice prefers double espresso after dinner.",
            slot_key="drinks.pref",
            entity="Alice",
            memory_type="preference",
            ctx=p._ctx,
            now=self.t0 + timedelta(minutes=1),
        )
        active2 = {f["id"]: f for f in p._store.list_active(ctx=p._ctx)}
        kept_prefs, _ = select_prefetch_facts(
            "What are Alice's drink preferences?",
            [
                {**active2[p_tea["id"]], "dense_score": 0.9},
                {**active2[p_esp["id"]], "dense_score": 0.88},
            ],
            ctx=p._ctx,
            verified_session_channel="desktop",
        )
        self.assertEqual(len(kept_prefs), 2)

    def test_polarity_mismatch_never_subsumed_or_deduped(self) -> None:
        p = self._make_provider(embedder=_DeterministicEmbedder())
        f_pos = p._store.add_fact(
            "Ο χρήστης θέλει καφέ.",
            entity="User",
            memory_type="preference",
            ctx=p._ctx,
            now=self.t0,
        )
        f_neg = p._store.add_fact(
            "Ο χρήστης δεν θέλει ζεστό καφέ το πρωί.",
            entity="User",
            memory_type="preference",
            ctx=p._ctx,
            now=self.t0 + timedelta(minutes=1),
        )
        active = {f["id"]: f for f in p._store.list_active(ctx=p._ctx)}
        kept, _ = select_prefetch_facts(
            "Τι προτιμάει ο χρήστης για καφέ;",
            [
                {**active[f_pos["id"]], "dense_score": 0.9},
                {**active[f_neg["id"]], "dense_score": 0.88},
            ],
            ctx=p._ctx,
            verified_session_channel="desktop",
        )
        self.assertEqual(len(kept), 2)


if __name__ == "__main__":
    unittest.main()
