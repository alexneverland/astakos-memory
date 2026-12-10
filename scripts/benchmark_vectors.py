"""Reproducible benchmark: VectorSearchBackend (NumPy vs optional sqlite-vec) + synthetic MPNet retrieval eval."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import time

import numpy as np

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT))

from astakos_memory import AstakosMemoryProvider  # noqa: E402
from astakos_memory.authz import AccessContext, canonical_profile_id  # noqa: E402
from astakos_memory.embedder import DEFAULT_MODEL, FastEmbedMultilingualEmbedder  # noqa: E402
from astakos_memory.store import AstakosStore  # noqa: E402


class DeterministicBenchEmbedder:
    """Fast 768-dim deterministic embedder for 200/1000/3000 vector-backend latency comparison."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.model_name = "bench-768"

    def embed_query(self, text: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        v = rng.standard_normal(self.dim, dtype=np.float32)
        return v / np.linalg.norm(v)

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def cache_stats(self):
        return {"model_name": self.model_name, "dim": self.dim}

    def close(self):
        pass


def benchmark_vector_backends() -> dict:
    try:
        import sqlite_vec  # noqa: F401
        has_sqlite_vec = True
    except Exception:
        has_sqlite_vec = False

    scales = [200, 1000, 3000]
    results = {}
    for n in scales:
        tmp = Path(tempfile.mkdtemp(prefix=f"astakos_vecbench_{n}_"))
        try:
            emb = DeterministicBenchEmbedder(768)
            db_np = tmp / "np.db"
            ctx = AccessContext(profile_id=canonical_profile_id(tmp), session_id="vb")
            st_np = AstakosStore(db_np, emb, profile_id=ctx.profile_id, use_sqlite_vec=False)
            st_sv = (
                AstakosStore(tmp / "sv.db", emb, profile_id=ctx.profile_id, use_sqlite_vec=True)
                if has_sqlite_vec
                else None
            )

            rng = np.random.default_rng(42)
            mats = rng.standard_normal((n, 768)).astype(np.float32)
            mats /= np.linalg.norm(mats, axis=1, keepdims=True)
            rows = []
            now_iso = datetime.now(timezone.utc).isoformat()
            for i in range(n):
                rows.append((
                    f"id-{i:05d}", ctx.profile_id, "", "global", "global", "", None, "",
                    "fact", "", f"Entity{i}", f"entity{i}", "note", "", "{}",
                    f"Fact number {i} configuration detail.", f"fact number {i} configuration detail.",
                    "bench", "", "user_confirmed", 0.9, 0.7, "active", None, "[]", "[]", 1,
                    now_iso, now_iso, None, "", "[]", mats[i].tobytes(), emb.model_name,
                    0, None, now_iso, now_iso,
                ))
            targets = (st_np, st_sv) if st_sv is not None else (st_np,)
            for st in targets:
                st._conn.executemany(
                    """
                    INSERT INTO facts (
                        id, profile_id, owner_user_id, visibility, scope, session_id,
                        applicable_channel, origin_channel, memory_type, slot_key, entity, entity_id,
                        attribute, domain, structured_value_json, content, content_folded,
                        provenance_source, provenance_ref, verification_state, confidence, importance,
                        status, superseded_by, superseded_by_ids_json, merged_from_json, revision,
                        observed_at, valid_from, valid_until, relation_type, state_markers_json,
                        embedding, embed_model, recall_count, last_recalled_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            if st_sv is not None:
                cnt = st_sv._write_tx("sv_rebuild", lambda c: st_sv.vector_backend.rebuild_index(c, 768, emb.model_name))
                assert cnt == n, f"Expected {n} indexed in facts_vec, got {cnt}"

            active_np = st_np.list_active(ctx=ctx)
            tok_np = st_np._current_cache_token(ctx)
            qvecs = [emb.embed_query(f"query_{j}") for j in range(15)]
            _ = st_np.vector_backend.score_query([qvecs[0]], active_np, model_name=emb.model_name, expected_dim=768, cache_token=tok_np, conn=st_np._conn)

            active_sv = st_sv.list_active(ctx=ctx) if st_sv is not None else []
            tok_sv = st_sv._current_cache_token(ctx) if st_sv is not None else ()
            if st_sv is not None:
                _ = st_sv.vector_backend.score_query([qvecs[0]], active_sv, model_name=emb.model_name, expected_dim=768, cache_token=tok_sv, conn=st_sv._conn)

            np_ms, sv_ms, top5_agreements = [], [], []
            for qv in qvecs:
                t0 = time.perf_counter()
                s_np = st_np.vector_backend.score_query([qv], active_np, model_name=emb.model_name, expected_dim=768, cache_token=tok_np, conn=st_np._conn)
                np_ms.append((time.perf_counter() - t0) * 1000.0)
                if st_sv is not None:
                    t1 = time.perf_counter()
                    s_sv = st_sv.vector_backend.score_query([qv], active_sv, model_name=emb.model_name, expected_dim=768, cache_token=tok_sv, conn=st_sv._conn)
                    sv_ms.append((time.perf_counter() - t1) * 1000.0)
                    top_np = [k for k, _ in sorted(s_np.items(), key=lambda x: -x[1])[:5]]
                    top_sv = [k for k, _ in sorted(s_sv.items(), key=lambda x: -x[1])[:5]]
                    top5_agreements.append(len(set(top_np) & set(top_sv)) / 5.0)

            entry = {
                "numpy_p50_ms": round(statistics.median(np_ms), 3),
                "numpy_p95_ms": round(max(np_ms), 3),
                "sqlite_vec_available": has_sqlite_vec,
            }
            if st_sv is not None:
                agr = round(statistics.mean(top5_agreements), 3)
                assert agr >= 0.99, f"sqlite-vec vs NumPy top5_agreement too low at n={n}: {agr}"
                entry["sqlite_vec_p50_ms"] = round(statistics.median(sv_ms), 3)
                entry["sqlite_vec_p95_ms"] = round(max(sv_ms), 3)
                entry["top5_agreement"] = agr
                st_sv.close()
            results[str(n)] = entry
            st_np.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return results


def run_everyday_retrieval_eval(cache_dir: Path, allow_download: bool) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="astakos_eval_"))
    try:
        emb = FastEmbedMultilingualEmbedder(
            model_name=DEFAULT_MODEL,
            cache_dir=cache_dir,
            cache_db_path=tmp / "emb.db",
            local_files_only=not allow_download,
        )
        _ = emb.embed_query("warmup")
        pv = AstakosMemoryProvider()
        pv.initialize(
            "eval-main",
            hermes_home=str(tmp),
            db_path=str(tmp / "astakos.db"),
            embedder=emb,
            gateway_session_key="agent:main:telegram:dm:eval",
            platform="telegram",
        )
        st = pv._store
        assert st is not None
        ctx = pv._turn_ctx()

        st.add_fact("Ο Νικόλαος έχει προπόνηση ποδοσφαίρου κάθε Τετάρτη στις 18:00.", ctx=ctx, entity="Νικόλαος", attribute="schedule", importance=0.9)
        st.add_fact("Η Ελένη προτιμά ελληνικό καφέ μέτριο χωρίς κανέλα.", ctx=ctx, entity="Ελένη", memory_type="preference", attribute="preference", importance=0.85)
        st.add_fact("Η γιατρός Μαρία (οδοντίατρος) δέχεται κάθε Δευτέρα 10:00 στο Ιατρείο Αμπελοκήπων.", ctx=ctx, entity="Μαρία", attribute="schedule", importance=0.85)
        st.add_fact("Στον υπολογιστή HeliosNAS (alias: ο υπολογιστής μου) το backup τρέχει στις 03:00.", ctx=ctx, entity="HeliosNAS", aliases=["ο υπολογιστής μου"], attribute="schedule", importance=0.9)
        old_car = st.add_fact("Το σέρβις του αυτοκινήτου γινόταν στο συνεργείο Άλφα.", ctx=ctx, slot_key="car.service", entity="Αυτοκίνητο", importance=0.8)
        st.update_fact("Το σέρβις του αυτοκινήτου γίνεται πλέον στο συνεργείο Δέλτα.", ctx=ctx, replaces_id=old_car["id"], slot_key="car.service", entity="Αυτοκίνητο", importance=0.9)
        st.add_fact("Η θέρμανση σπιτιού ρυθμίζεται στους 21 βαθμούς τον χειμώνα.", ctx=ctx, entity="Θέρμανση", attribute="setting", importance=0.8)
        st.add_fact(
            "Το σύστημα Phoenix βασίζεται στον server Orion-Core.",
            ctx=ctx,
            entity="Phoenix",
            relationships=[{"subject": "Phoenix", "predicate": "hosted_on", "object": "Orion-Core", "polarity": "positive"}],
            importance=0.9,
        )
        st.add_fact("Ο server Orion-Core ακούει για SSH στη θύρα 2299.", ctx=ctx, entity="Orion-Core", attribute="port", importance=0.9)

        cases = [
            ("ev_nik_inflection", "pos", "Τι πρόγραμμα έχει η προπόνηση του Νικολάου;", "18:00", None),
            ("ev_nik_mixed_greeklish", "pos", "pote exei o nikolaos podosfairo?", "Τετάρτη", None),
            ("ev_eleni_inflection_pref", "pos", "Τι καφέ πίνει η Ελένη;", "μέτριο", None),
            ("ev_dentist_schedule", "pos", "Πότε δέχεται η οδοντίατρος Μαρία;", "Αμπελοκήπων", None),
            ("ev_helios_alias", "pos", "Τι ώρα τρέχει το backup στον υπολογιστή μου;", "03:00", None),
            ("ev_car_temporal_current", "pos", "Πού πάμε πλέον το αυτοκίνητο για σέρβις;", "Δέλτα", "Άλφα"),
            ("ev_house_heating", "pos", "Σε ποια θερμοκρασία βάζουμε τη θέρμανση τον χειμώνα;", "21", None),
            ("ev_phoenix_bridge", "pos", "Σε ποια θύρα συνδέομαι με SSH για το Phoenix;", "2299", None),
            ("neg_eleni_port", "neg", "Σε ποια θύρα ακούει η Ελένη;", None, "καφέ"),
            ("neg_phoenix_cost", "neg", "Πόσο κοστίζει η συνδρομή του Phoenix;", None, "2299"),
            ("neg_car_history_abstain", "neg", "Πού πηγαίναμε παλιά το αυτοκίνητο πριν αλλάξει;", None, "Δέλτα"),
            ("neg_unknown_entity", "neg", "Ποιος είναι ο κωδικός πρόσβασης του Router-Z;", None, "21|03:00|2299"),
        ]

        latencies, hits, pos_n, neg_n, leaks, fp_neg = [], 0, 0, 0, 0, 0
        for _cid, pol, q, exp, forb in cases:
            t0 = time.perf_counter()
            out = pv.prefetch(q)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            if pol == "pos":
                pos_n += 1
                if exp and exp in out:
                    hits += 1
                if forb and forb in out:
                    leaks += 1
            else:
                neg_n += 1
                if out.strip():
                    fp_neg += 1
                if forb and any(tok in out for tok in forb.split("|")):
                    leaks += 1

        pv.shutdown()
        emb.close()
        return {
            "recall_at_5": round(hits / pos_n, 4),
            "positive_hits": hits,
            "positive_n": pos_n,
            "negative_abstention_rate": round((neg_n - fp_neg) / neg_n, 4),
            "false_positives_in_negatives": fp_neg,
            "forbidden_leaks": leaks,
            "p50_ms": round(statistics.median(latencies), 2),
            "p95_ms": round(max(latencies), 2),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark vector backends and optional MPNet retrieval.")
    parser.add_argument("--skip-mpnet", action="store_true", help="Run only deterministic NumPy vs sqlite-vec latency parity.")
    parser.add_argument("--allow-download", action="store_true", help="Allow fastembed to download MPNet if not already cached.")
    parser.add_argument("--cache-dir", default="", help="FastEmbed cache directory.")
    args = parser.parse_args()

    out = {"vector_backends": benchmark_vector_backends()}
    ok = True
    if not args.skip_mpnet:
        cache_dir = Path(args.cache_dir) if args.cache_dir else (
            Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")) / "cache" / "fastembed"
        )
        ev = run_everyday_retrieval_eval(cache_dir, args.allow_download)
        out["everyday_retrieval_eval"] = ev
        ok = (ev["positive_hits"] == ev["positive_n"] and ev["forbidden_leaks"] == 0 and ev["false_positives_in_negatives"] == 0)

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
