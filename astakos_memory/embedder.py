"""Thread-safe shared ONNX embedding runtime + bounded L1 LRU / L2 SQLite WAL cache."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .text_norm import contains_private_marker, contains_secret

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed_query(self, text: str) -> np.ndarray: ...
    def embed_documents(self, texts: Iterable[str]) -> List[np.ndarray]: ...
    def invalidate_texts(self, items: Sequence[Tuple[str, int, str]]) -> Dict[str, Any]:
        if self._cache is None:
            return {"deleted_rows": 0, "l1_removed": 0, "wal_checkpoint": None}
        return self._cache.delete_texts(items)

    def clear_cache(self) -> Dict[str, Any]:
        if self._cache is None:
            return {"cleared_rows": 0, "wal_checkpoint": None}
        return self._cache.clear_all()

    def cache_stats(self) -> Dict[str, Any]: ...
    def close(self) -> None: ...


def _l2_normalize(vec: np.ndarray, *, expected_dim: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if expected_dim is not None and arr.shape != (expected_dim,):
        raise ValueError(f"Embedding dimension mismatch: expected {expected_dim}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Embedding contains non-finite values")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32, copy=False)


@dataclass
class _SharedModelHandle:
    model: Any
    dim: int
    semaphore: threading.Semaphore


_POOL_LOCK = threading.Lock()
_SHARED_MODEL_POOL: Dict[Tuple[str, str, bool], _SharedModelHandle] = {}


def clear_shared_model_pool() -> None:
    """Clear process-wide shared ONNX runtime handles (primarily for controlled tests)."""
    with _POOL_LOCK:
        _SHARED_MODEL_POOL.clear()


class SqliteEmbeddingsCache:
    """Bounded L1 LRU dict + bounded L2 SQLite WAL table keyed by model|dim|role|text."""

    def __init__(self, db_path: Path, *, max_l1: int = 2048, max_l2: int = 20000) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_l1 = max(64, int(max_l1))
        self.max_l2 = max(256, int(max_l2))
        self._lock = threading.Lock()
        self._l1: OrderedDict[str, Tuple[int, np.ndarray]] = OrderedDict()
        self._l1_specs: set[Tuple[str, int]] = set()
        self._l1_hits = 0
        self._l2_hits = 0
        self._misses = 0
        self._closed = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10, isolation_level=None, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA secure_delete=ON")
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings_cache (
                    key          TEXT PRIMARY KEY,
                    model        TEXT NOT NULL,
                    role         TEXT NOT NULL,
                    dim          INTEGER NOT NULL,
                    vec          BLOB NOT NULL,
                    created_at   TEXT NOT NULL,
                    last_used_at REAL NOT NULL DEFAULT 0
                )
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(embeddings_cache)").fetchall()}
            if "last_used_at" not in cols:
                conn.execute("ALTER TABLE embeddings_cache ADD COLUMN last_used_at REAL NOT NULL DEFAULT 0")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_emb_cache_lru ON embeddings_cache(last_used_at)")
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    @staticmethod
    def make_key(model: str, dim: int, role: str, text: str) -> str:
        raw = f"{model}|{dim}|{role}|{text}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _l1_put(self, key: str, dim: int, vec: np.ndarray) -> None:
        self._l1[key] = (dim, vec)
        self._l1.move_to_end(key)
        while len(self._l1) > self.max_l1:
            self._l1.popitem(last=False)

    def get(self, model: str, dim: int, role: str, text: str) -> Optional[np.ndarray]:
        if self._closed or contains_secret(text) or contains_private_marker(text):
            return None
        key = self.make_key(model, dim, role, text)
        with self._lock:
            hit = self._l1.get(key)
            if hit is not None and hit[0] == dim and hit[1].shape == (dim,):
                self._l1.move_to_end(key)
                self._l1_hits += 1
                return hit[1]
        conn = None
        try:
            conn = self._connect()
            row = conn.execute(
                "SELECT dim, vec FROM embeddings_cache WHERE key = ? AND model = ? AND dim = ?",
                (key, model, dim),
            ).fetchone()
            if row is not None:
                blob = row[1]
                arr = np.frombuffer(blob, dtype=np.float32).copy()
                if arr.shape == (dim,) and np.isfinite(arr).all():
                    try:
                        conn.execute(
                            "UPDATE embeddings_cache SET last_used_at = ? WHERE key = ?",
                            (time.time(), key),
                        )
                    except Exception:
                        pass
                    with self._lock:
                        self._l1_put(key, dim, arr)
                        self._l1_specs.add((str(model), int(dim)))
                        self._l2_hits += 1
                    return arr
        except Exception:
            pass
        finally:
            if conn is not None:
                conn.close()
        with self._lock:
            self._misses += 1
        return None

    def put_many(self, model: str, dim: int, role: str, items: List[Tuple[str, np.ndarray]]) -> None:
        if self._closed or not items:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        now_ts = time.time()
        rows = []
        with self._lock:
            for text, vec in items:
                if contains_secret(text) or contains_private_marker(text):
                    continue
                norm_vec = _l2_normalize(vec, expected_dim=dim)
                key = self.make_key(model, dim, role, text)
                self._l1_put(key, dim, norm_vec)
                self._l1_specs.add((str(model), int(dim)))
                rows.append((key, model, role, int(dim), norm_vec.tobytes(), now_iso, now_ts))
        if not rows:
            return
        conn = None
        try:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            conn.executemany(
                "INSERT OR REPLACE INTO embeddings_cache (key, model, role, dim, vec, created_at, last_used_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            cnt = int(conn.execute("SELECT COUNT(*) FROM embeddings_cache").fetchone()[0])
            if cnt > self.max_l2:
                excess = cnt - self.max_l2
                conn.execute(
                    "DELETE FROM embeddings_cache WHERE key IN ("
                    "SELECT key FROM embeddings_cache ORDER BY last_used_at ASC LIMIT ?)",
                    (excess,),
                )
            conn.execute("COMMIT")
        except Exception:
            if conn is not None:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
        finally:
            if conn is not None:
                conn.close()

    def clear_l1(self) -> None:
        with self._lock:
            self._l1.clear()
            self._l1_specs.clear()

    def checkpoint_wal(self) -> Dict[str, int]:
        if self._closed or not self.db_path.exists():
            return {"busy": 0, "log": 0, "checkpointed": 0}
        conn = None
        try:
            conn = self._connect()
            row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if row is None:
                return {"busy": 0, "log": 0, "checkpointed": 0}
            return {"busy": int(row[0]), "log": int(row[1]), "checkpointed": int(row[2])}
        except Exception:
            return {"busy": 1, "log": 0, "checkpointed": 0}
        finally:
            if conn is not None:
                conn.close()

    def delete_texts(self, items: Sequence[Tuple[str, int, str]]) -> Dict[str, Any]:
        if self._closed or not items:
            return {"deleted_rows": 0, "l1_removed": 0, "wal_checkpoint": None}
        specs: set[Tuple[str, int]] = set()
        texts: List[str] = []
        seen_texts: set[str] = set()
        for model, dim, text in items:
            specs.add((str(model), int(dim)))
            clean_text = str(text)
            if clean_text and clean_text not in seen_texts:
                seen_texts.add(clean_text)
                texts.append(clean_text)
        with self._lock:
            specs.update(self._l1_specs)
        conn = None
        if self.db_path.exists():
            try:
                conn = self._connect()
                for row in conn.execute("SELECT DISTINCT model, dim FROM embeddings_cache").fetchall():
                    specs.add((str(row[0]), int(row[1])))
            except Exception:
                pass
            finally:
                if conn is not None:
                    conn.close()
                    conn = None
        keys: List[str] = []
        seen: set[str] = set()
        for spec_model, spec_dim in specs:
            for text in texts:
                for role in ("document", "query"):
                    key = self.make_key(spec_model, spec_dim, role, text)
                    if key not in seen:
                        seen.add(key)
                        keys.append(key)
        l1_removed = 0
        with self._lock:
            for key in keys:
                if self._l1.pop(key, None) is not None:
                    l1_removed += 1
        deleted_rows = 0
        if self.db_path.exists() and keys:
            try:
                conn = self._connect()
                conn.execute("BEGIN IMMEDIATE")
                for i in range(0, len(keys), 200):
                    chunk = keys[i : i + 200]
                    ph = ",".join("?" for _ in chunk)
                    cur = conn.execute(f"DELETE FROM embeddings_cache WHERE key IN ({ph})", tuple(chunk))
                    deleted_rows += max(0, int(cur.rowcount or 0))
                conn.execute("COMMIT")
            except Exception:
                if conn is not None:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                raise
            finally:
                if conn is not None:
                    conn.close()
        wal_report = self.checkpoint_wal()
        return {"deleted_rows": deleted_rows, "l1_removed": l1_removed, "wal_checkpoint": wal_report}

    def clear_all(self) -> Dict[str, Any]:
        if self._closed:
            return {"cleared_rows": 0, "wal_checkpoint": None}
        with self._lock:
            self._l1.clear()
            self._l1_specs.clear()
        cleared_rows = 0
        if self.db_path.exists():
            conn = None
            try:
                conn = self._connect()
                conn.execute("BEGIN IMMEDIATE")
                cur = conn.execute("DELETE FROM embeddings_cache")
                cleared_rows = max(0, int(cur.rowcount or 0))
                conn.execute("COMMIT")
            except Exception:
                if conn is not None:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                raise
            finally:
                if conn is not None:
                    conn.close()
        wal_report = self.checkpoint_wal()
        return {"cleared_rows": cleared_rows, "wal_checkpoint": wal_report}

    def stats(self) -> Dict[str, Any]:
        l2_rows = 0
        if not self._closed and self.db_path.exists():
            conn = None
            try:
                conn = self._connect()
                l2_rows = int(conn.execute("SELECT COUNT(*) FROM embeddings_cache").fetchone()[0])
            except Exception:
                pass
            finally:
                if conn is not None:
                    conn.close()
        with self._lock:
            return {
                "l1_size": len(self._l1),
                "l1_max": self.max_l1,
                "l2_rows": l2_rows,
                "l2_max": self.max_l2,
                "l1_hits": self._l1_hits,
                "l2_hits": self._l2_hits,
                "misses": self._misses,
            }

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._l1.clear()
            self._l1_specs.clear()


class FastEmbedMultilingualEmbedder:
    """FastEmbed ONNX embedder sharing runtime handles safely per (model, cache_dir, local_only)."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        cache_dir: Optional[Path] = None,
        cache_db_path: Optional[Path] = None,
        local_files_only: bool = False,
        max_concurrency: int = 2,
        max_l1: int = 2048,
        max_l2: int = 20000,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.local_files_only = bool(local_files_only)
        self.max_concurrency = max(1, int(max_concurrency))
        self._cache = (
            SqliteEmbeddingsCache(cache_db_path, max_l1=max_l1, max_l2=max_l2)
            if cache_db_path
            else None
        )
        self._closed = False
        self.dim = 768 if "mpnet" in model_name.lower() else (1024 if "e5-large" in model_name.lower() else 384)

    def _pool_key(self) -> Tuple[str, str, bool]:
        resolved = str(self.cache_dir.resolve()) if self.cache_dir else ""
        return (self.model_name, resolved, self.local_files_only)

    def _get_handle(self) -> _SharedModelHandle:
        if self._closed:
            raise RuntimeError("Embedder has been closed")
        key = self._pool_key()
        with _POOL_LOCK:
            handle = _SHARED_MODEL_POOL.get(key)
            if handle is not None:
                self.dim = handle.dim
                return handle
            from fastembed import TextEmbedding

            kwargs: Dict[str, Any] = {"model_name": self.model_name}
            if self.cache_dir is not None:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                kwargs["cache_dir"] = str(self.cache_dir)
            if self.local_files_only:
                kwargs["local_files_only"] = True
            model = TextEmbedding(**kwargs)
            probe = _l2_normalize(np.asarray(next(iter(model.embed(["probe"]))), dtype=np.float32))
            dim = int(probe.shape[0])
            self.dim = dim
            handle = _SharedModelHandle(
                model=model,
                dim=dim,
                semaphore=threading.Semaphore(self.max_concurrency),
            )
            _SHARED_MODEL_POOL[key] = handle
            return handle

    def _format_text(self, text: str, role: str) -> str:
        clean = (text or "").strip()
        if "e5" in self.model_name.lower():
            prefix = "query: " if role == "query" else "passage: "
            return prefix + clean
        return clean

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_batch([text], role="query")[0]

    def embed_documents(self, texts: Iterable[str]) -> List[np.ndarray]:
        items = list(texts)
        if not items:
            return []
        return self._embed_batch(items, role="document")

    def _embed_batch(self, texts: List[str], *, role: str) -> List[np.ndarray]:
        if self._closed:
            raise RuntimeError("Embedder has been closed")
        out: List[Optional[np.ndarray]] = [None] * len(texts)
        missing_indices: List[int] = []
        missing_inputs: List[str] = []

        for idx, raw in enumerate(texts):
            if self._cache is not None:
                cached = self._cache.get(self.model_name, self.dim, role, raw)
                if cached is not None:
                    out[idx] = cached
                    continue
            missing_indices.append(idx)
            missing_inputs.append(self._format_text(raw, role))

        if missing_indices:
            handle = self._get_handle()
            with handle.semaphore:
                raw_vecs = list(handle.model.embed(missing_inputs))
            vecs = [_l2_normalize(np.asarray(v, dtype=np.float32), expected_dim=handle.dim) for v in raw_vecs]
            to_cache: List[Tuple[str, np.ndarray]] = []
            for idx, vec in zip(missing_indices, vecs):
                out[idx] = vec
                to_cache.append((texts[idx], vec))
            if self._cache is not None:
                self._cache.put_many(self.model_name, handle.dim, role, to_cache)

        return [v for v in out if v is not None]

    def invalidate_texts(self, items: Sequence[Tuple[str, int, str]]) -> Dict[str, Any]:
        if self._cache is None:
            return {"deleted_rows": 0, "l1_removed": 0, "wal_checkpoint": None}
        return self._cache.delete_texts(items)

    def clear_cache(self) -> Dict[str, Any]:
        if self._cache is None:
            return {"cleared_rows": 0, "wal_checkpoint": None}
        return self._cache.clear_all()

    def cache_stats(self) -> Dict[str, Any]:
        base = {
            "model_name": self.model_name,
            "dim": self.dim,
            "shared_runtime_loaded": self._pool_key() in _SHARED_MODEL_POOL,
        }
        if self._cache is not None:
            base.update(self._cache.stats())
        return base

    def close(self) -> None:
        self._closed = True
        if self._cache is not None:
            self._cache.close()


class HashEmbedder:
    """Fast 100% deterministic offline embedder for fast unit tests (zero ML dependencies)."""

    def __init__(self, dim: int = 128, model_name: str = "hash-test-embedder") -> None:
        self.dim = int(dim)
        self.model_name = model_name
        self._closed = False

    def _embed_one(self, text: str) -> np.ndarray:
        from .text_norm import folded_tokens, greek_stem

        if self._closed:
            raise RuntimeError("HashEmbedder closed")
        vec = np.zeros(self.dim, dtype=np.float32)
        toks = folded_tokens(text)
        for tok in toks:
            for form in {tok, greek_stem(tok)}:
                h = int(hashlib.md5(form.encode("utf-8")).hexdigest()[:8], 16)
                vec[h % self.dim] += 1.0
            for i in range(max(0, len(tok) - 2)):
                tri = tok[i : i + 3]
                h3 = int(hashlib.md5(tri.encode("utf-8")).hexdigest()[:8], 16)
                vec[h3 % self.dim] += 0.35
        return _l2_normalize(vec, expected_dim=self.dim)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_one(text)

    def embed_documents(self, texts: Iterable[str]) -> List[np.ndarray]:
        return [self._embed_one(t) for t in texts]

    def invalidate_texts(self, items: Sequence[Tuple[str, int, str]]) -> Dict[str, Any]:
        if self._cache is None:
            return {"deleted_rows": 0, "l1_removed": 0, "wal_checkpoint": None}
        return self._cache.delete_texts(items)

    def clear_cache(self) -> Dict[str, Any]:
        if self._cache is None:
            return {"cleared_rows": 0, "wal_checkpoint": None}
        return self._cache.clear_all()

    def cache_stats(self) -> Dict[str, Any]:
        return {"model_name": self.model_name, "dim": self.dim, "shared_runtime_loaded": True}

    def close(self) -> None:
        self._closed = True
