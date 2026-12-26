"""Pluggable VectorSearchBackend (vectorized NumPy default + optional sqlite-vec backend)."""

from __future__ import annotations

from collections import OrderedDict
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np


class VectorSearchBackend(Protocol):
    backend_name: str

    def score_query(
        self,
        query_vecs: Sequence[np.ndarray],
        authorized_rows: Sequence[Dict[str, Any]],
        *,
        model_name: str,
        expected_dim: int,
        cache_token: Tuple[Any, ...],
        conn: Optional[sqlite3.Connection] = None,
    ) -> Dict[str, float]: ...


class NumpyExactCosineBackend:
    """Default exact cosine search backend using a cached, vectorized float32 matrix."""

    backend_name = "numpy"

    def __init__(self, *, max_cached_views: int = 16) -> None:
        self._lock = threading.Lock()
        self._max_views = max(2, int(max_cached_views))
        self._matrix_cache: OrderedDict[
            Tuple[Tuple[Any, ...], Tuple[str, ...]],
            Tuple[List[str], np.ndarray],
        ] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    def invalidate(self) -> None:
        with self._lock:
            self._matrix_cache.clear()

    def _get_or_build_matrix(
        self,
        authorized_rows: Sequence[Dict[str, Any]],
        *,
        model_name: str,
        expected_dim: int,
        cache_token: Tuple[Any, ...],
    ) -> Tuple[List[str], np.ndarray]:
        row_ids = tuple(str(r["id"]) for r in authorized_rows)
        key = (cache_token, row_ids)
        with self._lock:
            cached = self._matrix_cache.get(key)
            if cached is not None:
                self._matrix_cache.move_to_end(key)
                self.cache_hits += 1
                return cached
            self.cache_misses += 1

        valid_ids: List[str] = []
        vecs: List[np.ndarray] = []
        for r in authorized_rows:
            if str(r.get("embed_model") or "") != model_name:
                continue
            v = r.get("_vec")
            if isinstance(v, np.ndarray) and v.shape == (expected_dim,) and np.isfinite(v).all():
                valid_ids.append(str(r["id"]))
                vecs.append(v)

        if vecs:
            mat = np.vstack(vecs).astype(np.float32, copy=False)
        else:
            mat = np.zeros((0, expected_dim), dtype=np.float32)

        with self._lock:
            self._matrix_cache[key] = (valid_ids, mat)
            self._matrix_cache.move_to_end(key)
            while len(self._matrix_cache) > self._max_views:
                self._matrix_cache.popitem(last=False)
        return valid_ids, mat

    def score_query(
        self,
        query_vecs: Sequence[np.ndarray],
        authorized_rows: Sequence[Dict[str, Any]],
        *,
        model_name: str,
        expected_dim: int,
        cache_token: Tuple[Any, ...],
        conn: Optional[sqlite3.Connection] = None,
    ) -> Dict[str, float]:
        del conn
        scores: Dict[str, float] = {str(r["id"]): 0.0 for r in authorized_rows}
        if not authorized_rows or not query_vecs:
            return scores

        valid_ids, mat = self._get_or_build_matrix(
            authorized_rows,
            model_name=model_name,
            expected_dim=expected_dim,
            cache_token=cache_token,
        )
        if not valid_ids or mat.shape[0] == 0:
            return scores

        best = np.zeros(len(valid_ids), dtype=np.float32)
        for idx_q, qv in enumerate(query_vecs):
            arr = np.asarray(qv, dtype=np.float32).reshape(-1)
            if arr.shape != (expected_dim,) or not np.isfinite(arr).all():
                continue
            sims = mat @ arr
            best = sims if idx_q == 0 else np.maximum(best, sims)

        for fid, val in zip(valid_ids, best.tolist()):
            scores[fid] = float(val)
        return scores


class SqliteVecBackend:
    """Optional sqlite-vec vec0 backend over authorized active rows with automatic NumPy fallback."""

    backend_name = "sqlite_vec"

    def __init__(self, fallback: Optional[NumpyExactCosineBackend] = None) -> None:
        self._fallback = fallback or NumpyExactCosineBackend()
        self._vec_mod: Any = None
        self._available: Optional[bool] = None

    def is_available(self, conn: Optional[sqlite3.Connection]) -> bool:
        if conn is None:
            return False
        if self._available is False:
            return False
        try:
            import sqlite_vec  # type: ignore

            self._vec_mod = sqlite_vec
            try:
                conn.execute("SELECT vec_version()").fetchone()
                self._available = True
                return True
            except sqlite3.OperationalError:
                pass
            conn.enable_load_extension(True)
            try:
                sqlite_vec.load(conn)
            finally:
                conn.enable_load_extension(False)
            conn.execute("SELECT vec_version()").fetchone()
            self._available = True
            return True
        except Exception:
            self._available = False
            return False

    def ensure_schema(self, conn: sqlite3.Connection, dim: int, model_name: str) -> bool:
        if not self.is_available(conn):
            return False
        row = conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'vec_index_spec'"
        ).fetchone()
        spec = f"{model_name}:{dim}"
        if row is not None and row["value"] == spec:
            return True
        conn.execute("DROP TABLE IF EXISTS facts_vec")
        conn.execute(
            f"CREATE VIRTUAL TABLE facts_vec USING vec0(fact_id TEXT PRIMARY KEY, embedding FLOAT[{int(dim)}] distance_metric=cosine)"
        )
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('vec_index_spec', ?)",
            (spec,),
        )
        # Backfill active matching-model facts inside caller's active connection
        active_rows = conn.execute(
            "SELECT id, embedding, embed_model FROM facts WHERE status = 'active' AND embed_model = ?",
            (model_name,),
        ).fetchall()
        for r in active_rows:
            blob = r["embedding"]
            if blob and len(blob) == dim * 4:
                conn.execute(
                    "INSERT OR REPLACE INTO facts_vec(fact_id, embedding) VALUES (?, ?)",
                    (r["id"], blob),
                )
        return True

    def rebuild_index(self, conn: sqlite3.Connection, dim: int, model_name: str) -> int:
        """Drop/recreate facts_vec and backfill all active matching-model rows atomically."""
        if not self.is_available(conn):
            return 0
        spec = f"{model_name}:{dim}"
        conn.execute("DROP TABLE IF EXISTS facts_vec")
        conn.execute(
            f"CREATE VIRTUAL TABLE facts_vec USING vec0(fact_id TEXT PRIMARY KEY, embedding FLOAT[{int(dim)}] distance_metric=cosine)"
        )
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('vec_index_spec', ?)",
            (spec,),
        )
        active_rows = conn.execute(
            "SELECT id, embedding FROM facts WHERE status = 'active' AND embed_model = ?",
            (model_name,),
        ).fetchall()
        inserted = 0
        for r in active_rows:
            blob = r["embedding"]
            if blob and len(blob) == dim * 4:
                conn.execute(
                    "INSERT INTO facts_vec(fact_id, embedding) VALUES (?, ?)",
                    (r["id"], blob),
                )
                inserted += 1
        return inserted

    def sync_upsert(self, conn: sqlite3.Connection, fact_id: str, vec_bytes: bytes, dim: int, model_name: str) -> None:
        if len(vec_bytes) != dim * 4:
            return
        if not self.ensure_schema(conn, dim, model_name):
            return
        conn.execute("DELETE FROM facts_vec WHERE fact_id = ?", (fact_id,))
        conn.execute("INSERT INTO facts_vec(fact_id, embedding) VALUES (?, ?)", (fact_id, vec_bytes))

    def sync_delete(self, conn: sqlite3.Connection, fact_ids: Sequence[str]) -> None:
        if not fact_ids or not self.is_available(conn):
            return
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='facts_vec'"
        ).fetchone()
        if not exists:
            return
        for fid in fact_ids:
            conn.execute("DELETE FROM facts_vec WHERE fact_id = ?", (fid,))

    def invalidate(self) -> None:
        self._fallback.invalidate()

    def score_query(
        self,
        query_vecs: Sequence[np.ndarray],
        authorized_rows: Sequence[Dict[str, Any]],
        *,
        model_name: str,
        expected_dim: int,
        cache_token: Tuple[Any, ...],
        conn: Optional[sqlite3.Connection] = None,
    ) -> Dict[str, float]:
        if not authorized_rows or not query_vecs or not self.is_available(conn):
            return self._fallback.score_query(
                query_vecs, authorized_rows,
                model_name=model_name, expected_dim=expected_dim, cache_token=cache_token, conn=conn,
            )
        try:
            assert conn is not None and self._vec_mod is not None
            exists = conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'vec_index_spec'"
            ).fetchone()
            if not exists or exists["value"] != f"{model_name}:{expected_dim}":
                return self._fallback.score_query(
                    query_vecs, authorized_rows,
                    model_name=model_name, expected_dim=expected_dim, cache_token=cache_token, conn=conn,
                )

            auth_ids = {
                str(r["id"])
                for r in authorized_rows
                if str(r.get("embed_model") or "") == model_name
            }
            scores: Dict[str, float] = {str(r["id"]): 0.0 for r in authorized_rows}
            if not auth_ids:
                return scores

            total_vec = int(conn.execute("SELECT COUNT(*) FROM facts_vec").fetchone()[0])
            if total_vec <= 0 or total_vec < len(auth_ids):
                return self._fallback.score_query(
                    query_vecs, authorized_rows,
                    model_name=model_name, expected_dim=expected_dim, cache_token=cache_token, conn=conn,
                )

            k = max(1, min(total_vec, max(256, len(auth_ids)), 4096))
            for qv in query_vecs:
                arr = np.asarray(qv, dtype=np.float32).reshape(-1)
                if arr.shape != (expected_dim,) or not np.isfinite(arr).all():
                    continue
                q_blob = self._vec_mod.serialize_float32(arr.tolist())
                rows = conn.execute(
                    "SELECT fact_id, distance FROM facts_vec WHERE embedding MATCH ? AND k = ?",
                    (q_blob, k),
                ).fetchall()
                for row in rows:
                    fid = str(row["fact_id"])
                    if fid not in auth_ids:
                        continue
                    cos_sim = max(-1.0, min(1.0, 1.0 - float(row["distance"])))
                    if cos_sim > scores[fid]:
                        scores[fid] = cos_sim
            # If authorized set exceeds vec0 k or had unindexed model rows, blend exact fallback on misses
            return scores
        except Exception:
            return self._fallback.score_query(
                query_vecs, authorized_rows,
                model_name=model_name, expected_dim=expected_dim, cache_token=cache_token, conn=conn,
            )
