"""Opt-in, bounded, local recall trace diagnostics inside astakos_memory.db.

Design invariants:
- Disabled by default; the optional auxiliary `recall_traces` table is never
  created unless `recall_tracing_enabled=True` and a positively verified owner
  executes a non-empty recall.
- Preserves primary Astakos Memory `schema_meta.schema_version == '3'` (zero
  breakage to unmodified Bridge or older v3 readers); tracks its own auxiliary
  key `schema_meta('recall_trace_schema_version', '2')`.
- Zero independent telemetry write transactions: trace persistence runs strictly
  inside the existing `AstakosStore.mark_recalled()` transaction (via a
  `SAVEPOINT` so telemetry errors never break recall bookkeeping). Zero-result
  recalls perform zero DB writes and are not persisted (honestly reported as
  untracked by Explorer rather than misreported as `0%`).
- Single-database ACID forgetting & purge consistency:
  - `AstakosStore.forget_fact()` and `purge_forgotten_facts()` scrub
    `recall_traces` inside the exact same `BEGIN IMMEDIATE ... COMMIT`
    transaction on `astakos_memory.db`.
  - Any malformed or structurally invalid trace row is atomically deleted
    during forgetting (never skipped).
  - Trace insertion checks live non-forgotten `facts` and
    `entity_relationships` inside the same transaction before inserting.
- Privacy:
  - Positive verified-owner allowlist only (unknown/unverified transports are
    never traced).
  - Strictly zero raw query text, normalized query text, prompts, fact content,
    readable entity identifiers, textual relationship predicates, credentials,
    recipient identifiers, or embeddings. Only opaque `fact_id` / `rel_id`
    references and structural metadata are persisted.
- Exact ranked path identity:
  - Edges are keyed by `(rel_id, hop_depth, anchor_fact_id, target_fact_id)`.
  - Bounded traversal tracks ordered relationship IDs per ranked path index
    (`(stage, path_idx)`), so competing relationships between the same facts
    (e.g., `hosted_on` vs `depends_on`) preserve exact winner attribution.
- Mandatory cleanup on upgrade & rollback:
  - `cleanup_legacy_v1_trace_files()` removes abandoned legacy `recall_traces.db*`
    files safely (refusing symlinks/reparse points).
  - `rollback_recall_tracing()` disables tracing in `config.json`, removes
    legacy v1 files, and drops the optional v2 table while keeping schema v3.
- Hard caps: max 500 traces per profile, max 16 KB serialized payload per trace.
- Symlink / reparse-point safety: refuses symlinked or Windows reparse-point
  DB paths, companion WAL/SHM/journal files, or parent dir.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

TRACE_SCHEMA_VERSION = "2"
TRACE_SCHEMA_META_KEY = "recall_trace_schema_version"
TRACE_ROLLBACK_SEQ_META_KEY = "recall_trace_rollback_seq"
TRACE_AUTHZ_META_KEY = "recall_trace_authorized"
LEGACY_V1_TRACE_FILENAME = "recall_traces.db"
DEFAULT_MAX_TRACES_PER_PROFILE = 500
HARD_MAX_TRACES_PER_PROFILE = 500
MAX_TRACE_JSON_BYTES = 16384
MAX_CANDIDATES = 32
MAX_REJECTIONS = 32
MAX_EDGES = 16
MAX_SELECTED = 16
_MAX_COLLECTED_CANDIDATES = 256
_MAX_COLLECTED_EDGES = 256
MAX_ID_LEN = 128

SCORE_DEFINITIONS: Dict[str, str] = {
    "score": (
        "Hybrid retrieval composite: dense_score * 0.72 + min(0.20, rrf * 6.0) "
        "+ importance * 0.05 (+ exact_id boost 0.35 * hits / n or +0.20 Greeklish "
        "entity phrase boost). Not a calibrated confidence percentage."
    ),
    "dense_score": (
        "Raw cosine similarity between query embedding and fact embedding "
        "(multilingual MPNet ONNX). Not normalized across queries."
    ),
    "fts_rank": (
        "Zero-based FTS5 BM25 rank within the top 40 lexical matches "
        "(null when fact was not matched by FTS5)."
    ),
    "exact_id_hits": (
        "Count of strong literal identifier tokens from the query found verbatim "
        "in the fact (0 when none)."
    ),
}

_KNOWN_STAGE_TIMINGS = (
    "query_prep_ms",
    "dense_fts_ms",
    "structured_expand_ms",
    "gate_select_ms",
    "bounded_expand_ms",
    "format_ms",
)

_SAFE_REASON_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("bridge_anchor_channel", "bridge_anchor_channel"),
    ("bridge_anchor_missing_exact_id", "bridge_anchor_missing_exact_id"),
    ("bridge_anchor_entity_mismatch", "bridge_anchor_entity_mismatch"),
    ("bridge_anchor_low_confidence", "bridge_anchor_low_confidence"),
    ("bridge_no_attribute_or_confidence", "bridge_no_attribute_or_confidence"),
    ("bridge_precision:missing_exact_identifier", "bridge_precision_missing_exact_id"),
    ("bridge_precision:missing_bridge_entity", "bridge_precision_missing_bridge_entity"),
    ("bridge_precision:missing_requested_attribute", "bridge_precision_missing_attribute"),
    ("bridge_precision:missing_requested_domain", "bridge_precision_missing_domain"),
    ("bridge_precision:historical_query_abstained_in_prefetch", "bridge_precision_historical_abstain"),
    ("bridge_precision:ambiguous_date_abstained_in_prefetch", "bridge_precision_ambiguous_date_abstain"),
    ("bridge_precision", "bridge_precision"),
    ("bridge_channel", "bridge_channel_mismatch"),
    ("bridge_authz", "bridge_authz"),
    ("bridge_fanout_cutoff", "bridge_fanout_cutoff"),
    ("bridge:missing_anchor", "bridge_missing_anchor"),
    ("bridge", "bridge_gate"),
    ("below_confidence_floor", "below_confidence_floor"),
    ("feedback_irrelevant_suppressed", "feedback_irrelevant_suppressed"),
    ("dedup_canonical_slot", "dedup_canonical_slot"),
    ("dedup_stem_overlap", "dedup_stem_overlap"),
    ("dedup_subsumed", "dedup_subsumed"),
    ("dedup_jaccard", "dedup_jaccard"),
    ("context_budget_cutoff", "context_budget_cutoff"),
    ("limit_cutoff", "limit_cutoff"),
    ("bounded_ambiguous", "bounded_ambiguous"),
    ("bounded_overflow", "bounded_overflow"),
    ("bounded_low_confidence", "bounded_low_confidence"),
    ("bounded_no_paths", "bounded_no_paths"),
    ("authz", "authz_denied"),
    ("channel:channel_mismatch_explicit", "channel_mismatch_explicit"),
    ("channel:channel_mismatch_session", "channel_mismatch_session"),
    ("channel:channel_unverified_or_absent", "channel_unverified"),
    ("channel:channel_metadata_unlabeled_in_text", "channel_metadata_mismatch"),
    ("channel", "channel"),
    ("precision:missing_exact_identifier", "precision_missing_exact_id"),
    ("precision:missing_query_entity", "precision_missing_entity"),
    ("precision:missing_bridge_entity", "precision_missing_bridge_entity"),
    ("precision:missing_requested_attribute", "precision_missing_attribute"),
    ("precision:missing_requested_domain", "precision_missing_domain"),
    ("precision:historical_query_abstained_in_prefetch", "precision_historical_abstain"),
    ("precision:ambiguous_date_abstained_in_prefetch", "precision_ambiguous_date_abstain"),
    ("precision", "precision"),
)

_ALLOWED_SIGNALS = frozenset({
    "semantic_dense",
    "lexical_fts",
    "exact_id",
    "greeklish_entity_boost",
    "temporal_match",
    "owner_verified",
    "feedback_helpful",
    "feedback_demoted",
    "entity_match",
    "attribute_match",
    "domain_match",
    "relationship_1hop",
    "bounded_1hop",
    "bounded_2hop",
    "bridge_anchor_rescued",
})

_SIGNAL_SUMMARIES: Dict[str, str] = {
    "semantic_dense": "semantic similarity match",
    "lexical_fts": "FTS5 lexical match",
    "exact_id": "exact literal identifier match",
    "greeklish_entity_boost": "Greeklish entity phrase boost",
    "temporal_match": "explicit or relative future date match",
    "owner_verified": "owner-confirmed or verified memory",
    "feedback_helpful": "boosted by explicit owner helpful feedback",
    "feedback_demoted": "demoted by explicit owner irrelevance feedback",
    "entity_match": "query entity match",
    "attribute_match": "requested attribute match",
    "domain_match": "requested domain match",
    "relationship_1hop": "1-hop relationship bridge",
    "bounded_1hop": "bounded 1-hop evidence chain",
    "bounded_2hop": "bounded 2-hop evidence chain",
    "bridge_anchor_rescued": "anchor retained to support a valid bridge",
}

_REASON_SUMMARIES: Dict[str, str] = {
    "precision_missing_exact_id": "missing exact identifier from query",
    "precision_missing_entity": "does not match queried entity",
    "precision_missing_bridge_entity": "does not match bridged target entity",
    "precision_missing_attribute": "missing requested attribute",
    "precision_missing_domain": "missing requested domain",
    "precision_historical_abstain": "historical query deferred to astakos_history",
    "precision_ambiguous_date_abstain": "ambiguous numeric date deferred until clarified",
    "bridge_precision_missing_exact_id": "bridge target missing exact identifier",
    "bridge_precision_missing_bridge_entity": "bridge target entity mismatch",
    "bridge_precision_missing_attribute": "bridge target missing requested attribute",
    "bridge_precision_missing_domain": "bridge target missing requested domain",
    "bridge_precision_historical_abstain": "bridge skipped for historical query",
    "bridge_precision_ambiguous_date_abstain": "bridge skipped for ambiguous numeric date",
    "bridge_anchor_channel": "bridge anchor failed channel check",
    "bridge_anchor_missing_exact_id": "bridge anchor missing exact identifier",
    "bridge_anchor_entity_mismatch": "bridge anchor entity mismatch",
    "bridge_anchor_low_confidence": "bridge anchor below confidence floor",
    "bridge_no_attribute_or_confidence": "bridge target lacked requested attribute and confidence",
    "bridge_channel_mismatch": "bridge target failed channel boundary",
    "bridge_authz": "bridge failed authorization check",
    "bridge_fanout_cutoff": "excluded by 1-hop bridge fan-out cap",
    "bridge_missing_anchor": "bridge anchor unavailable",
    "channel_mismatch_explicit": "explicit query channel mismatch",
    "channel_mismatch_session": "active session channel mismatch",
    "channel_unverified": "channel unverified or absent",
    "channel_metadata_mismatch": "channel-bound fact not attested for active channel",
    "authz_denied": "failed authorization check",
    "below_confidence_floor": "below semantic and lexical confidence floor",
    "feedback_irrelevant_suppressed": "suppressed by repeated owner irrelevance feedback",
    "dedup_canonical_slot": "deduplicated by canonical slot_key",
    "dedup_stem_overlap": "deduplicated by multilingual stem overlap",
    "dedup_subsumed": "subsumed by a richer fact",
    "dedup_jaccard": "deduplicated by lexical overlap",
    "context_budget_cutoff": "excluded by prefetch character budget",
    "limit_cutoff": "excluded by result count cap",
    "bounded_ambiguous": "bounded traversal abstained on ambiguity",
    "bounded_overflow": "bounded traversal exceeded path budget",
    "bounded_low_confidence": "bounded chain target below confidence floor",
    "bounded_no_paths": "no valid bounded relationship paths",
}

_DEDUP_REASONS = frozenset({
    "dedup_canonical_slot",
    "dedup_stem_overlap",
    "dedup_subsumed",
    "dedup_jaccard",
})

_VALID_ELIGIBILITY_VIS = frozenset({"global", "session", "user_private"})
_VALID_ELIGIBILITY_VER = frozenset({"user_confirmed", "assistant_inferred", "uncertain"})

_ALLOWED_REASON_RE = re.compile(r"^[a-z0-9_]{1,48}$")
_ALLOWED_STRATEGY_RE = re.compile(r"^[a-z0-9_]{1,32}$")
_ALLOWED_CONTEXT_INCLUSIONS = frozenset({"prefetch_injected", "tool_returned"})
_REPARSE_FLAG = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_NATIVE_ACTOR_PREFIXES = ("bot:", "tg:", "tg-", "wa:", "wa-", "telegram:", "whatsapp:", "+")

EdgeKey = Tuple[str, int, str, str]  # (rel_id, hop_depth, anchor_fact_id, target_fact_id)


def _is_plausible_native_actor_id(user_id: Any) -> bool:
    """Return True if user_id is empty, bot-scoped, or resembles a raw native messaging actor ID."""
    uid = str(user_id or "").strip()
    if not uid:
        return True
    low = uid.lower()
    if low.startswith(_NATIVE_ACTOR_PREFIXES):
        return True
    if "@" in uid:
        return True
    if uid.isascii() and uid.isdigit():
        return True
    return False


def _is_reparse_or_symlink(p: Path) -> bool:
    try:
        if p.is_symlink():
            return True
        st = os.lstat(p)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    if attrs and (attrs & _REPARSE_FLAG):
        return True
    return False


def is_unsafe_trace_path(db_path: Path) -> bool:
    """Reject symlinks, Windows reparse points/junctions, and non-regular files."""
    path = Path(db_path)
    try:
        if _is_reparse_or_symlink(path.parent):
            return True
        if _is_reparse_or_symlink(path):
            return True
        if path.exists() and not path.is_file():
            return True
        for suffix in ("-wal", "-shm", "-journal"):
            comp = Path(str(path) + suffix)
            if _is_reparse_or_symlink(comp):
                return True
            if comp.exists() and not comp.is_file():
                return True
        return False
    except OSError:
        return True


def cleanup_legacy_v1_trace_files(db_dir: Path, *, dry_run: bool = False) -> List[str]:
    """Remove abandoned legacy v1 recall_traces.db and sidecars safely.

    Refuses symlinks / Windows reparse points on the directory or target files.
    """
    target_dir = Path(db_dir)
    if not target_dir.exists() and not _is_reparse_or_symlink(target_dir):
        return []
    if _is_reparse_or_symlink(target_dir) or not target_dir.is_dir():
        raise ValueError(f"Unsafe Astakos data directory: {target_dir}")

    base = target_dir / LEGACY_V1_TRACE_FILENAME
    candidates = [base, *(Path(str(base) + s) for s in ("-wal", "-shm", "-journal"))]
    removed: List[str] = []
    for path in candidates:
        if _is_reparse_or_symlink(path):
            raise ValueError(f"Refusing symlink/reparse-point legacy trace file: {path}")
        if not path.exists():
            continue
        if not path.is_file():
            raise ValueError(f"Refusing non-regular legacy trace file: {path}")
        if not dry_run:
            path.unlink()
        removed.append(str(path))
    return removed


def _acquire_exclusive_quiescence(db_path: Path) -> sqlite3.Connection:
    """Acquire an immediate exclusive lock with zero wait to verify provider/gateway quiescence."""
    conn = sqlite3.connect(str(db_path), timeout=0.0, isolation_level=None)
    try:
        conn.execute("PRAGMA busy_timeout=0")
        conn.execute("PRAGMA locking_mode=EXCLUSIVE")
        conn.execute("BEGIN EXCLUSIVE")
        return conn
    except sqlite3.OperationalError as exc:
        try:
            conn.close()
        except Exception:
            pass
        raise RuntimeError(
            "Astakos Memory database is currently open by an active provider or process; "
            "stop Hermes/providers before running rollback."
        ) from exc
    except Exception:
        try:
            conn.close()
        except Exception:
            pass
        raise


def atomic_write_json_file(path: Path, data: Dict[str, Any]) -> None:
    """Atomically write a JSON object via sibling temp file + fsync + os.replace; refuse symlinks/reparse points."""
    target = Path(path)
    parent = target.parent
    if _is_reparse_or_symlink(parent):
        raise ValueError(f"Unsafe config directory: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    if _is_reparse_or_symlink(target):
        raise ValueError(f"Unsafe config path: {target}")
    if target.exists() and not target.is_file():
        raise ValueError(f"Config path is not a regular file: {target}")

    payload = json.dumps(data, indent=2, ensure_ascii=False)
    tmp_path = parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        if _is_reparse_or_symlink(target):
            raise ValueError(f"Unsafe config path: {target}")
        os.replace(tmp_path, target)
    except Exception:
        try:
            if tmp_path.exists() or _is_reparse_or_symlink(tmp_path):
                tmp_path.unlink()
        except OSError:
            pass
        raise


def read_tracing_config_under_lock(cfg_path: Optional[Path]) -> Tuple[Optional[bool], Optional[int], bool]:
    """Validate config.json safety and read non-authoritative trace settings while holding a SQLite read lock.

    Tracing authorization itself is strictly SQLite-authoritative (`schema_meta('recall_trace_authorized')`);
    `enabled` is always returned as None (ignored). Fails closed (False, None, False) on symlinks,
    Windows reparse points, corrupt/non-object JSON, or non-bool legacy fields.
    """
    if cfg_path is None:
        return None, None, True
    target = Path(cfg_path)
    try:
        if _is_reparse_or_symlink(target.parent):
            return False, None, False
        if _is_reparse_or_symlink(target):
            return False, None, False
        if not target.exists():
            return None, None, True
        if not target.is_file():
            return False, None, False
        raw_data = json.loads(target.read_text(encoding="utf-8-sig"))
    except Exception:
        return False, None, False
    if not isinstance(raw_data, dict):
        return False, None, False

    max_traces: Optional[int] = None
    if "recall_trace_max_per_profile" in raw_data:
        max_traces = clamp_max_traces(raw_data["recall_trace_max_per_profile"])

    return None, max_traces, True


def rollback_recall_tracing(hermes_home: Path, *, dry_run: bool = False) -> Dict[str, Any]:
    """Mandatory quiesced pre-downgrade cleanup: revoke SQLite authz, delete v1 files, drop v2 table.

    Never reads or modifies config.json (SQLite is the sole authority).
    Fails closed if any provider/process holds an open connection to astakos_memory.db.
    """
    home = Path(hermes_home).expanduser()
    data_dir = home / "astakos_memory"
    if data_dir.exists() or _is_reparse_or_symlink(data_dir):
        if _is_reparse_or_symlink(data_dir) or not data_dir.is_dir():
            raise ValueError(f"Unsafe Astakos data directory: {data_dir}")

    db_path = data_dir / "astakos_memory.db"
    db_exists = db_path.exists() or _is_reparse_or_symlink(db_path)
    if db_exists and is_unsafe_trace_path(db_path):
        raise ValueError(f"Unsafe Astakos DB path: {db_path}")

    # Pre-validate legacy v1 paths before mutating anything.
    planned_v1 = cleanup_legacy_v1_trace_files(data_dir, dry_run=True)

    if dry_run:
        dropped_v2 = False
        authz_revoked = False
        if db_exists:
            conn = sqlite3.connect(str(db_path), timeout=0.0, isolation_level=None)
            try:
                conn.execute("PRAGMA busy_timeout=0")
                dropped_v2 = has_recall_trace_table(conn)
                has_meta = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_meta'"
                ).fetchone() is not None
                authz_revoked = has_meta
            finally:
                conn.close()
        return {
            "dry_run": True,
            "authz_revoked": authz_revoked,
            "removed_v1_files": planned_v1,
            "dropped_v2_table": dropped_v2,
            "rollback_seq": None,
        }

    removed_v1: List[str] = []
    authz_revoked = False
    dropped_v2 = False
    rollback_seq: Optional[int] = None

    if db_exists:
        conn = _acquire_exclusive_quiescence(db_path)
        tx_open = True
        try:
            dropped_v2 = drop_recall_trace_schema(conn)
            has_meta = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_meta'"
            ).fetchone() is not None
            if has_meta:
                authz_revoked = get_recall_trace_authorized_state(conn) == "0"
                rollback_seq = get_recall_trace_rollback_seq(conn)
            removed_v1 = cleanup_legacy_v1_trace_files(data_dir, dry_run=False)
            conn.execute("COMMIT")
            tx_open = False
            # Flush WAL completely while still holding exclusive lock so old frames cannot retain dropped rows.
            chk = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if chk is not None and int(chk[0]) != 0:
                raise RuntimeError("WAL checkpoint remained busy during rollback")
            if has_recall_trace_table(conn):
                raise RuntimeError("Failed to drop recall_traces table during rollback")
            if has_meta and get_recall_trace_authorized_state(conn) != "0":
                raise RuntimeError("Failed to revoke recall_trace_authorized during rollback")
        except Exception:
            if tx_open:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
            raise
        finally:
            try:
                conn.execute("PRAGMA locking_mode=NORMAL")
            except Exception:
                pass
            conn.close()
    else:
        removed_v1 = cleanup_legacy_v1_trace_files(data_dir, dry_run=False)

    remaining_v1 = cleanup_legacy_v1_trace_files(data_dir, dry_run=True)
    if remaining_v1:
        raise RuntimeError(f"Legacy v1 trace files still present after rollback: {remaining_v1}")

    return {
        "dry_run": False,
        "authz_revoked": authz_revoked,
        "removed_v1_files": removed_v1,
        "dropped_v2_table": dropped_v2,
        "rollback_seq": rollback_seq,
    }


def clamp_max_traces(value: Any) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return DEFAULT_MAX_TRACES_PER_PROFILE
    if n < 1:
        return 1
    return min(n, HARD_MAX_TRACES_PER_PROFILE)


def _safe_id(raw: Any) -> str:
    val = str(raw or "").strip()
    return val[:MAX_ID_LEN]


def _safe_float(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    try:
        f = float(raw)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return round(f, 5)


def _safe_int(raw: Any) -> Optional[int]:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _sanitize_reason_code(raw_reason: str) -> str:
    low = str(raw_reason or "").strip().lower()
    if not low:
        return "filtered"
    for prefix, code in _SAFE_REASON_PREFIXES:
        if low.startswith(prefix):
            return code
    head = low.split(":", 1)[0].split("(", 1)[0].strip()
    if _ALLOWED_REASON_RE.match(head):
        return head
    return "filtered"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _compute_unique_hops(edges: Sequence[Dict[str, Any]]) -> Tuple[int, int, int]:
    seen_1: Set[str] = set()
    seen_2: Set[str] = set()
    for e in edges:
        if not isinstance(e, dict):
            continue
        rid = str(e.get("rel_id") or "")
        if not rid:
            continue
        depth = int(e.get("hop_depth") or 1)
        if depth >= 2:
            seen_2.add(rid)
        else:
            seen_1.add(rid)
    h1 = len(seen_1)
    h2 = len(seen_2)
    mx = 2 if h2 > 0 else (1 if h1 > 0 else 0)
    return h1, h2, mx


def _edge_key_of(e: Dict[str, Any]) -> EdgeKey:
    return (
        _safe_id(e.get("rel_id")),
        2 if int(e.get("hop_depth") or 1) >= 2 else 1,
        _safe_id(e.get("anchor_fact_id")),
        _safe_id(e.get("target_fact_id")),
    )


def _merge_edge_list(edges: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate strictly by (rel_id, hop_depth, anchor_fact_id, target_fact_id) keeping opaque IDs only."""
    merged: List[Dict[str, Any]] = []
    idx_map: Dict[EdgeKey, int] = {}
    for e in edges:
        if not isinstance(e, dict):
            continue
        rid = _safe_id(e.get("rel_id"))
        if not rid:
            continue
        key = _edge_key_of(e)
        _, depth, anchor_fid, target_fid = key
        raw_stages = e.get("stages")
        if isinstance(raw_stages, list):
            st_list = [str(s)[:32] for s in raw_stages if s]
        else:
            st_single = str(e.get("stage") or "structured_1hop")[:32]
            st_list = [st_single] if st_single else []
        if key not in idx_map:
            idx_map[key] = len(merged)
            merged.append({
                "rel_id": rid,
                "source_fact_id": _safe_id(e.get("source_fact_id")),
                "anchor_fact_id": anchor_fid,
                "target_fact_id": target_fid,
                "direction": "incoming" if e.get("direction") == "incoming" else "outgoing",
                "hop_depth": depth,
                "stage": st_list[0] if st_list else str(e.get("stage") or "structured_1hop")[:32],
                "stages": list(dict.fromkeys(st_list)),
                "selected": bool(e.get("selected")),
                "selected_stage": str(e.get("selected_stage"))[:32] if e.get("selected_stage") else (
                    (st_list[0] if st_list else None) if e.get("selected") else None
                ),
            })
        else:
            cur = merged[idx_map[key]]
            for st_name in st_list:
                if st_name not in cur["stages"]:
                    cur["stages"].append(st_name)
            if e.get("selected"):
                sel_st = str(e.get("selected_stage") or (st_list[0] if st_list else cur["stage"]))[:32]
                cur["selected"] = True
                cur["selected_stage"] = sel_st
                cur["stage"] = sel_st
    return merged


@dataclass
class PreparedRecallTrace:
    """Fully serialized trace prepared strictly outside the SQLite write transaction."""

    record: Dict[str, Any]
    cands: List[Dict[str, Any]]
    rejs: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]
    sels: List[str]
    fact_ids: Tuple[str, ...]
    rel_ids: Tuple[str, ...]


@dataclass
class TraceInsertResult:
    """Outcome of attempting bounded trace persistence inside an existing transaction."""

    inserted: bool
    fenced: bool = False
    schema_ready: bool = False


class RecallTraceCollector:
    """Ephemeral per-recall collector (instantiated only when tracing is enabled for a verified owner)."""

    def __init__(
        self,
        *,
        profile_id: str,
        owner_user_id: str,
        authorized_channel: str,
        entry_point: str,
    ) -> None:
        self.profile_id = str(profile_id or "")
        self.owner_user_id = str(owner_user_id or "")
        self.authorized_channel = str(authorized_channel or "").strip().lower()
        self.entry_point = str(entry_point or "prefetch").strip().lower()
        self.ts_utc = _utc_now_iso()
        self.strategies: List[str] = []
        self._strategy_set: Set[str] = set()
        self.stage_timings_ms: Dict[str, Optional[float]] = {k: None for k in _KNOWN_STAGE_TIMINGS}
        self.candidates: List[Dict[str, Any]] = []
        self._seen_candidate_ids: Set[str] = set()
        self.rejections: List[Dict[str, Any]] = []
        self.traversed_edges: List[Dict[str, Any]] = []
        self._edge_index: Dict[EdgeKey, int] = {}
        self.selected_fact_ids: List[str] = []
        self.has_session_facts = False
        self.context_inclusion: Optional[str] = None
        # Auxiliary exact path lookups kept out of returned candidate dicts to preserve parity
        self.bridge_path_to_rel_id: Dict[Tuple[str, str], str] = {}
        self.bounded_path_edge_keys: Dict[Tuple[str, int], List[EdgeKey]] = {}
        self._direct_score_map: Dict[str, Dict[str, Any]] = {}
        self._extra_signals: Dict[str, List[str]] = {}

    def add_strategy(self, name: str) -> None:
        clean = str(name or "").strip().lower()
        if clean and _ALLOWED_STRATEGY_RE.match(clean) and clean not in self._strategy_set:
            self._strategy_set.add(clean)
            self.strategies.append(clean)

    def set_stage_timing(self, stage: str, elapsed_ms: float) -> None:
        if stage in self.stage_timings_ms:
            val = _safe_float(elapsed_ms)
            if val is not None and val >= 0.0:
                self.stage_timings_ms[stage] = round(val, 3)

    def add_candidate_signal(self, fact_id: str, signal: str) -> None:
        """Attach an allowlisted opaque retrieval signal to a candidate entry."""
        fid = _safe_id(fact_id)
        sig = str(signal or "").strip().lower()
        if not fid or sig not in _ALLOWED_SIGNALS:
            return
        bucket = self._extra_signals.setdefault(fid, [])
        if sig not in bucket:
            bucket.append(sig)
        for entry in self.candidates:
            if entry.get("fact_id") == fid:
                sigs = entry.setdefault("signals", [])
                if sig not in sigs:
                    sigs.append(sig)
                break

    def record_candidates(
        self,
        items: Sequence[Dict[str, Any]],
        *,
        stage: str,
        is_bridge: bool = False,
        hop: int = 0,
    ) -> None:
        stage_clean = str(stage or "dense_fts")[:32]
        for rank_idx, item in enumerate(items, start=1):
            fid = _safe_id(item.get("id"))
            if not fid or fid in self._seen_candidate_ids:
                continue
            dense_val = _safe_float(item.get("dense_score"))
            fts_val = _safe_int(item.get("fts_rank"))
            exact_val = _safe_int(item.get("exact_id_hits")) or 0
            signals: List[str] = []
            if dense_val is not None and dense_val >= 0.30:
                signals.append("semantic_dense")
            if fts_val is not None:
                signals.append("lexical_fts")
            if exact_val > 0:
                signals.append("exact_id")
            if item.get("_greeklish_entity_boost"):
                signals.append("greeklish_entity_boost")
            if item.get("_temporal_match"):
                signals.append("temporal_match")
            if str(item.get("verification_state") or "").strip().lower() in {"user_confirmed", "verified"}:
                signals.append("owner_verified")
            if item.get("_feedback_boosted"):
                signals.append("feedback_helpful")
            if item.get("_feedback_demoted"):
                signals.append("feedback_demoted")
            if is_bridge:
                signals.append("bounded_2hop" if int(hop) >= 2 else ("bounded_1hop" if stage_clean == "bounded_1hop" else "relationship_1hop"))
            for extra_sig in self._extra_signals.get(fid, ()):
                if extra_sig not in signals:
                    signals.append(extra_sig)
            raw_vis = str(item.get("visibility") or "global").strip().lower()
            vis = raw_vis if raw_vis in _VALID_ELIGIBILITY_VIS else "global"
            raw_ch = str(item.get("applicable_channel") or "").strip().lower()
            ch_state = "verified_match" if raw_ch else "neutral"
            raw_ver = str(item.get("verification_state") or "uncertain").strip().lower()
            ver = raw_ver if raw_ver in _VALID_ELIGIBILITY_VER else "uncertain"
            entry = {
                "fact_id": fid,
                "rank": rank_idx if not is_bridge else None,
                "score": _safe_float(item.get("score")),
                "dense_score": dense_val,
                "fts_rank": fts_val,
                "exact_id_hits": exact_val,
                "is_bridge": bool(is_bridge),
                "hop": int(hop),
                "stage": stage_clean,
                "signals": signals,
                "eligibility": {"vis": vis, "channel": ch_state, "verified": ver},
            }
            if not is_bridge:
                self._direct_score_map[fid] = entry
            if len(self.candidates) < _MAX_COLLECTED_CANDIDATES:
                self._seen_candidate_ids.add(fid)
                self.candidates.append(entry)

    def record_rejection(
        self,
        fact_id: str,
        raw_reason: str,
        *,
        stage: str,
        rescued: bool = False,
    ) -> None:
        if len(self.rejections) >= MAX_REJECTIONS:
            return
        self.rejections.append({
            "fact_id": _safe_id(fact_id),
            "reason_code": _sanitize_reason_code(raw_reason),
            "stage": str(stage or "gate_select")[:32],
            "rescued": bool(rescued),
        })

    def record_traversed_edge(
        self,
        *,
        rel_id: str,
        source_fact_id: str,
        anchor_fact_id: str = "",
        target_fact_id: str = "",
        direction: str = "outgoing",
        hop_depth: int = 1,
        stage: str = "structured_1hop",
        selected: bool = False,
    ) -> None:
        rid = _safe_id(rel_id)
        if not rid:
            return
        sfid = _safe_id(source_fact_id)
        afid = _safe_id(anchor_fact_id)
        tfid = _safe_id(target_fact_id)
        depth = 2 if int(hop_depth) >= 2 else 1
        stage_clean = str(stage or "structured_1hop")[:32]
        if stage_clean == "structured_1hop" and afid and tfid:
            self.bridge_path_to_rel_id[(afid, tfid)] = rid
        key: EdgeKey = (rid, depth, afid, tfid)
        if key in self._edge_index:
            cur = self.traversed_edges[self._edge_index[key]]
            if stage_clean and stage_clean not in cur["stages"]:
                cur["stages"].append(stage_clean)
            if selected:
                cur["selected"] = True
                cur["selected_stage"] = stage_clean
                cur["stage"] = stage_clean
            return
        if len(self.traversed_edges) >= _MAX_COLLECTED_EDGES:
            return
        self._edge_index[key] = len(self.traversed_edges)
        self.traversed_edges.append({
            "rel_id": rid,
            "source_fact_id": sfid,
            "anchor_fact_id": afid,
            "target_fact_id": tfid,
            "direction": "incoming" if direction == "incoming" else "outgoing",
            "hop_depth": depth,
            "stage": stage_clean,
            "stages": [stage_clean],
            "selected": bool(selected),
            "selected_stage": stage_clean if selected else None,
        })

    def mark_selected_edge_keys(self, keys: Iterable[EdgeKey], *, stage: Optional[str] = None) -> None:
        target_keys = {
            (_safe_id(rid), 2 if int(depth) >= 2 else 1, _safe_id(afid), _safe_id(tfid))
            for rid, depth, afid, tfid in keys
            if rid
        }
        if not target_keys:
            return
        for edge in self.traversed_edges:
            if _edge_key_of(edge) not in target_keys:
                continue
            if stage is None or stage in edge.get("stages", (edge.get("stage"),)):
                edge["selected"] = True
                chosen_stage = str(stage)[:32] if stage else edge.get("stage")
                edge["selected_stage"] = chosen_stage
                if chosen_stage:
                    edge["stage"] = chosen_stage

    def mark_selected_bridge_paths(self, paths: Iterable[Tuple[str, str]]) -> None:
        keys: List[EdgeKey] = []
        for raw_anchor, raw_target in paths:
            afid = _safe_id(raw_anchor)
            tfid = _safe_id(raw_target)
            rid = self.bridge_path_to_rel_id.get((afid, tfid))
            if rid:
                keys.append((rid, 1, afid, tfid))
        if keys:
            self.mark_selected_edge_keys(keys, stage="structured_1hop")

    def record_bounded_path_edges(
        self,
        stage: str,
        path_idx: int,
        edge_keys: Sequence[EdgeKey],
    ) -> None:
        pkey = (str(stage or "")[:32], int(path_idx))
        self.bounded_path_edge_keys[pkey] = [
            (_safe_id(rid), 2 if int(depth) >= 2 else 1, _safe_id(afid), _safe_id(tfid))
            for rid, depth, afid, tfid in edge_keys
            if rid
        ]

    def set_selected(self, fact_ids: Sequence[str], *, has_session_facts: bool = False) -> None:
        seen: Set[str] = set()
        out: List[str] = []
        for raw in fact_ids:
            fid = _safe_id(raw)
            if fid and fid not in seen:
                seen.add(fid)
                out.append(fid)
                if len(out) >= MAX_SELECTED:
                    break
        self.selected_fact_ids = out
        self.has_session_facts = bool(has_session_facts)

    def set_context_inclusion(self, status: Optional[str]) -> None:
        if status in _ALLOWED_CONTEXT_INCLUSIONS:
            self.context_inclusion = status
        else:
            self.context_inclusion = None

    def prepare_for_persistence(self, total_latency_ms: float) -> PreparedRecallTrace:
        """Apply post-selection priority truncation, size bounding, and JSON serialization outside write locks."""
        sel = list(self.selected_fact_ids[:MAX_SELECTED])
        sel_set = set(sel)

        # Partition selected items BEFORE truncating so winning facts/paths are never evicted by exploration order.
        rescued_set = {str(r.get("fact_id") or "") for r in self.rejections if r.get("rescued") and r.get("fact_id")}
        annotated_cands: List[Dict[str, Any]] = []
        for c in self.candidates:
            fid = str(c.get("fact_id") or "")
            merged_sigs = list(c.get("signals") or [])
            for extra_sig in self._extra_signals.get(fid, ()):
                if extra_sig not in merged_sigs:
                    merged_sigs.append(extra_sig)
            if fid in sel_set:
                decision = "rescued" if fid in rescued_set else "selected"
            else:
                decision = "rejected"
            copy_c = dict(c)
            copy_c["signals"] = merged_sigs
            copy_c["decision"] = decision
            annotated_cands.append(copy_c)
        sel_cands = [c for c in annotated_cands if c.get("fact_id") in sel_set]
        other_cands = [c for c in annotated_cands if c.get("fact_id") not in sel_set]
        cands = (sel_cands + other_cands)[:MAX_CANDIDATES]

        rejs = list(self.rejections[:MAX_REJECTIONS])

        merged_edges = _merge_edge_list(self.traversed_edges)
        for edge in merged_edges:
            if not edge.get("selected"):
                continue
            tfid = str(edge.get("target_fact_id") or "")
            afid = str(edge.get("anchor_fact_id") or "")
            if (tfid and tfid not in sel_set) or (afid and afid not in sel_set):
                edge["selected"] = False
                edge["selected_stage"] = None
        sel_edges = [e for e in merged_edges if e.get("selected")]
        other_edges = [e for e in merged_edges if not e.get("selected")]
        edges = (sel_edges + other_edges)[:MAX_EDGES]

        strategies_json = _json_dumps(self.strategies)
        stage_timings_json = _json_dumps(self.stage_timings_ms)

        def _payload_dict() -> Dict[str, str]:
            return {
                "strategies_json": strategies_json,
                "candidates_json": _json_dumps(cands),
                "rejections_json": _json_dumps(rejs),
                "traversed_edges_json": _json_dumps(edges),
                "selected_fact_ids_json": _json_dumps(sel),
                "stage_timings_ms_json": stage_timings_json,
            }

        encoded = _payload_dict()
        total_bytes = sum(len(v.encode("utf-8")) for v in encoded.values())

        # Hard 16 KB ceiling: trim rejections, unselected candidates, unselected edges first.
        while total_bytes > MAX_TRACE_JSON_BYTES and (rejs or cands or edges):
            if rejs:
                rejs.pop()
            else:
                drop_cand = next((i for i in range(len(cands) - 1, -1, -1) if cands[i].get("fact_id") not in sel_set), None)
                if drop_cand is not None:
                    cands.pop(drop_cand)
                else:
                    drop_edge = next((i for i in range(len(edges) - 1, -1, -1) if not edges[i].get("selected")), None)
                    if drop_edge is not None:
                        edges.pop(drop_edge)
                    elif edges:
                        edges.pop()
                    elif cands:
                        cands.pop()
            encoded = _payload_dict()
            total_bytes = sum(len(v.encode("utf-8")) for v in encoded.values())

        hop_1, hop_2, max_hop = _compute_unique_hops(edges)
        lat = _safe_float(total_latency_ms)
        if lat is None or lat < 0.0:
            lat = 0.0

        fact_ids: Set[str] = set()
        rel_ids: Set[str] = set()
        for c in cands:
            if c.get("fact_id"):
                fact_ids.add(str(c["fact_id"]))
        for r in rejs:
            if r.get("fact_id"):
                fact_ids.add(str(r["fact_id"]))
        for s in sel:
            if s:
                fact_ids.add(str(s))
        for e in edges:
            if e.get("rel_id"):
                rel_ids.add(str(e["rel_id"]))
            for key in ("source_fact_id", "anchor_fact_id", "target_fact_id"):
                val = str(e.get(key) or "")
                if val:
                    fact_ids.add(val)

        record = {
            "trace_id": f"rt_{secrets.token_hex(8)}",
            "ts_utc": self.ts_utc,
            "profile_id": self.profile_id,
            "owner_user_id": self.owner_user_id,
            "authorized_channel": self.authorized_channel,
            "session_scoped": 1 if self.has_session_facts else 0,
            "entry_point": self.entry_point,
            "scoring_version": "hybrid_v1",
            **encoded,
            "hop_1_count": hop_1,
            "hop_2_count": hop_2,
            "max_hop": max_hop,
            "context_inclusion": self.context_inclusion,
            "total_latency_ms": round(lat, 3),
            "redacted_fact_count": 0,
            "payload_bytes": total_bytes,
        }
        return PreparedRecallTrace(
            record=record,
            cands=cands,
            rejs=rejs,
            edges=edges,
            sels=sel,
            fact_ids=tuple(sorted(fact_ids)),
            rel_ids=tuple(sorted(rel_ids)),
        )

    def build_record(self, total_latency_ms: float) -> Dict[str, Any]:
        return self.prepare_for_persistence(total_latency_ms).record


def has_recall_trace_table(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_traces'"
    ).fetchone()
    return row is not None


def ensure_recall_trace_schema(conn: sqlite3.Connection) -> None:
    """Create optional auxiliary recall_traces table inside astakos_memory.db without touching schema_version."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS recall_traces (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT NOT NULL UNIQUE,
            ts_utc TEXT NOT NULL,
            profile_id TEXT NOT NULL,
            owner_user_id TEXT NOT NULL DEFAULT '',
            authorized_channel TEXT NOT NULL DEFAULT '',
            session_scoped INTEGER NOT NULL DEFAULT 0,
            entry_point TEXT NOT NULL,
            scoring_version TEXT NOT NULL DEFAULT 'hybrid_v1',
            strategies_json TEXT NOT NULL,
            candidates_json TEXT NOT NULL,
            rejections_json TEXT NOT NULL,
            traversed_edges_json TEXT NOT NULL,
            selected_fact_ids_json TEXT NOT NULL,
            hop_1_count INTEGER NOT NULL DEFAULT 0,
            hop_2_count INTEGER NOT NULL DEFAULT 0,
            max_hop INTEGER NOT NULL DEFAULT 0,
            context_inclusion TEXT,
            stage_timings_ms_json TEXT NOT NULL,
            total_latency_ms REAL NOT NULL,
            redacted_fact_count INTEGER NOT NULL DEFAULT 0,
            payload_bytes INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_rt_profile_seq ON recall_traces(profile_id, seq DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_rt_profile_owner ON recall_traces(profile_id, owner_user_id, seq DESC)"
    )
    conn.execute(
        "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
        (TRACE_SCHEMA_META_KEY, TRACE_SCHEMA_VERSION),
    )


def get_recall_trace_rollback_seq(conn: sqlite3.Connection) -> int:
    """Read the monotonic rollback fence sequence from schema_meta (0 if absent)."""
    try:
        row = conn.execute(
            "SELECT value FROM schema_meta WHERE key = ?",
            (TRACE_ROLLBACK_SEQ_META_KEY,),
        ).fetchone()
    except sqlite3.OperationalError:
        return 0
    if not row:
        return 0
    try:
        return int(row[0])
    except (TypeError, ValueError):
        return 0


def get_recall_trace_authorized_state(conn: sqlite3.Connection) -> Optional[str]:
    """Read authoritative SQLite tracing state: '1' (enabled), '0' (revoked), or None (unset)."""
    try:
        row = conn.execute(
            "SELECT value FROM schema_meta WHERE key = ?",
            (TRACE_AUTHZ_META_KEY,),
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    if not row:
        return None
    val = str(row[0])
    if val in ("0", "1"):
        return val
    # Unexpected/corrupt value fails closed as revoked.
    return "0"


def get_recall_trace_state(conn: sqlite3.Connection) -> Tuple[int, Optional[str]]:
    """Read (rollback_seq, authorized_state) in one SQLite query."""
    try:
        rows = conn.execute(
            "SELECT key, value FROM schema_meta WHERE key IN (?, ?)",
            (TRACE_ROLLBACK_SEQ_META_KEY, TRACE_AUTHZ_META_KEY),
        ).fetchall()
    except sqlite3.OperationalError:
        return 0, None
    seq = 0
    authz: Optional[str] = None
    for k, v in rows:
        if k == TRACE_ROLLBACK_SEQ_META_KEY:
            try:
                seq = int(v)
            except (TypeError, ValueError):
                seq = 0
        elif k == TRACE_AUTHZ_META_KEY:
            sv = str(v)
            authz = sv if sv in ("0", "1") else "0"
    return seq, authz


def set_recall_trace_authorized_on_conn(conn: sqlite3.Connection, enabled: bool) -> int:
    """Atomically set authoritative SQLite tracing state inside caller's write transaction.

    Disabling revokes authorization ('0') and advances rollback_seq to fence stale providers.
    """
    has_meta = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_meta'"
    ).fetchone() is not None
    if not has_meta:
        raise RuntimeError("Astakos Memory schema_meta table is missing; initialize the store first.")
    cur_seq = get_recall_trace_rollback_seq(conn)
    if enabled:
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
            (TRACE_AUTHZ_META_KEY, "1"),
        )
        return cur_seq
    new_seq = cur_seq + 1
    conn.execute(
        "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
        (TRACE_AUTHZ_META_KEY, "0"),
    )
    conn.execute(
        "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
        (TRACE_ROLLBACK_SEQ_META_KEY, str(new_seq)),
    )
    return new_seq


def set_recall_tracing_authorized(
    hermes_home: Path,
    enabled: bool,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Explicit operator action to enable or disable authoritative SQLite recall tracing.

    Never reads or modifies config.json (SQLite schema_meta is the sole authority).
    """
    home = Path(hermes_home).expanduser()
    data_dir = home / "astakos_memory"
    if _is_reparse_or_symlink(data_dir) or not data_dir.is_dir():
        raise ValueError(f"Unsafe or missing Astakos data directory: {data_dir}")
    db_path = data_dir / "astakos_memory.db"
    if not db_path.exists() and not _is_reparse_or_symlink(db_path):
        raise RuntimeError(f"Astakos Memory database does not exist yet: {db_path}")
    if is_unsafe_trace_path(db_path):
        raise ValueError(f"Unsafe Astakos DB path: {db_path}")

    if dry_run:
        conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            cur_seq, cur_authz = get_recall_trace_state(conn)
        finally:
            conn.close()
        return {
            "dry_run": True,
            "recall_trace_authorized": bool(enabled),
            "previous_authorized": cur_authz,
            "rollback_seq": cur_seq if enabled else cur_seq + 1,
        }

    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
    tx_open = False
    try:
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("BEGIN IMMEDIATE")
        tx_open = True
        seq = set_recall_trace_authorized_on_conn(conn, bool(enabled))
        conn.execute("COMMIT")
        tx_open = False
    except Exception:
        if tx_open:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
        raise
    finally:
        conn.close()

    return {
        "dry_run": False,
        "recall_trace_authorized": bool(enabled),
        "rollback_seq": seq,
    }


def enable_recall_tracing(hermes_home: Path, *, dry_run: bool = False) -> Dict[str, Any]:
    return set_recall_tracing_authorized(hermes_home, True, dry_run=dry_run)


def disable_recall_tracing(hermes_home: Path, *, dry_run: bool = False) -> Dict[str, Any]:
    return set_recall_tracing_authorized(hermes_home, False, dry_run=dry_run)


def drop_recall_trace_schema(conn: sqlite3.Connection) -> bool:
    """Clean rollback helper: drop recall_traces table, revoke authz, and advance fence."""
    existed = has_recall_trace_table(conn)
    conn.execute("DROP TABLE IF EXISTS recall_traces")
    has_meta = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_meta'"
    ).fetchone() is not None
    if has_meta:
        new_seq = get_recall_trace_rollback_seq(conn) + 1
        conn.execute("DELETE FROM schema_meta WHERE key = ?", (TRACE_SCHEMA_META_KEY,))
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
            (TRACE_AUTHZ_META_KEY, "0"),
        )
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
            (TRACE_ROLLBACK_SEQ_META_KEY, str(new_seq)),
        )
    return existed


def _edge_refs_any(edge: Dict[str, Any], fact_id_set: Set[str], rel_id_set: Set[str]) -> bool:
    if str(edge.get("rel_id") or "") in rel_id_set:
        return True
    for key in ("source_fact_id", "anchor_fact_id", "target_fact_id"):
        val = str(edge.get(key) or "")
        if val and val in fact_id_set:
            return True
    return False


def _is_valid_list_of_dicts(val: Any) -> bool:
    return isinstance(val, list) and all(isinstance(item, dict) for item in val)


def _is_valid_list_of_strs(val: Any) -> bool:
    return isinstance(val, list) and all(isinstance(item, str) for item in val)


def scrub_recall_traces_on_conn(
    conn: sqlite3.Connection,
    profile_id: str,
    fact_ids: Iterable[str],
    rel_ids: Iterable[str] = (),
) -> int:
    """Atomically scrub forgotten/purged IDs inside the caller's BEGIN IMMEDIATE transaction.

    Malformed or structurally invalid trace rows are atomically DELETED (never skipped).
    """
    fid_set = {_safe_id(f) for f in fact_ids if f}
    rid_set = {_safe_id(r) for r in rel_ids if r}
    if (not fid_set and not rid_set) or not has_recall_trace_table(conn):
        return 0
    rows = conn.execute(
        """
        SELECT seq, candidates_json, rejections_json, traversed_edges_json,
               selected_fact_ids_json, strategies_json, stage_timings_ms_json,
               redacted_fact_count, context_inclusion
        FROM recall_traces
        WHERE profile_id = ?
        """,
        (str(profile_id or ""),),
    ).fetchall()
    scrubbed_items_total = 0
    for row in rows:
        seq = row[0]
        try:
            cands = json.loads(row[1])
            rejs = json.loads(row[2])
            edges = json.loads(row[3])
            sels = json.loads(row[4])
        except Exception:
            conn.execute("DELETE FROM recall_traces WHERE seq = ?", (seq,))
            scrubbed_items_total += 1
            continue
        if not (
            _is_valid_list_of_dicts(cands)
            and _is_valid_list_of_dicts(rejs)
            and _is_valid_list_of_dicts(edges)
            and _is_valid_list_of_strs(sels)
        ):
            conn.execute("DELETE FROM recall_traces WHERE seq = ?", (seq,))
            scrubbed_items_total += 1
            continue
        try:
            # Keep validation/data conversions separate from SQLite writes. A corrupt
            # diagnostic row must not veto an otherwise authorized forget or purge.
            for value in (cands, rejs, edges, sels):
                _json_dumps(value).encode("utf-8")
            new_cands = [c for c in cands if str(c.get("fact_id") or "") not in fid_set]
            new_rejs = [r for r in rejs if str(r.get("fact_id") or "") not in fid_set]
            # Validate hop conversion before filtering, including edges being removed.
            for edge in edges:
                _edge_key_of(edge)
            new_edges = _merge_edge_list([
                e for e in edges if not _edge_refs_any(e, fid_set, rid_set)
            ])
            new_sels = [s for s in sels if s not in fid_set]
            removed = (
                (len(cands) - len(new_cands))
                + (len(rejs) - len(new_rejs))
                + (len(edges) - len(new_edges))
                + (len(sels) - len(new_sels))
            )
            redacted_count = int(row[7] or 0) + removed
            cj = _json_dumps(new_cands)
            rj = _json_dumps(new_rejs)
            ej = _json_dumps(new_edges)
            sj = _json_dumps(new_sels)
            h1, h2, mx = _compute_unique_hops(new_edges)
            ctx_inc = row[8]
            if len(sels) > 0 and len(new_sels) == 0 and ctx_inc in _ALLOWED_CONTEXT_INCLUSIONS:
                ctx_inc = None
            pbytes = (
                len(str(row[5] or "").encode("utf-8"))
                + len(cj.encode("utf-8"))
                + len(rj.encode("utf-8"))
                + len(ej.encode("utf-8"))
                + len(sj.encode("utf-8"))
                + len(str(row[6] or "").encode("utf-8"))
            )
        except (ValueError, TypeError, OverflowError, UnicodeError):
            conn.execute("DELETE FROM recall_traces WHERE seq = ?", (seq,))
            scrubbed_items_total += 1
            continue
        if removed <= 0:
            continue
        scrubbed_items_total += removed
        conn.execute(
            """
            UPDATE recall_traces
            SET candidates_json = ?,
                rejections_json = ?,
                traversed_edges_json = ?,
                selected_fact_ids_json = ?,
                hop_1_count = ?,
                hop_2_count = ?,
                max_hop = ?,
                context_inclusion = ?,
                redacted_fact_count = ?,
                payload_bytes = ?
            WHERE seq = ?
            """,
            (cj, rj, ej, sj, h1, h2, mx, ctx_inc, redacted_count, pbytes, seq),
        )
    return scrubbed_items_total


def _fetch_live_ids(
    conn: sqlite3.Connection,
    profile_id: str,
    fact_ids: Iterable[str],
    rel_ids: Iterable[str],
) -> Tuple[Set[str], Set[str]]:
    live_fids: Set[str] = set()
    live_rids: Set[str] = set()
    fl = list(fact_ids)
    if fl:
        for i in range(0, len(fl), 200):
            chunk = fl[i : i + 200]
            ph = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT id FROM facts WHERE profile_id = ? AND status NOT IN ('forgotten', 'revoked') AND id IN ({ph})",
                (profile_id, *chunk),
            ).fetchall()
            live_fids.update(str(r[0]) for r in rows)
    rl = list(rel_ids)
    if rl:
        for i in range(0, len(rl), 200):
            chunk = rl[i : i + 200]
            ph = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT id FROM entity_relationships WHERE profile_id = ? AND status NOT IN ('forgotten', 'revoked') AND id IN ({ph})",
                (profile_id, *chunk),
            ).fetchall()
            live_rids.update(str(r[0]) for r in rows)
    return live_fids, live_rids


def _filter_lists_against_live_ids(
    record: Dict[str, Any],
    cands: Sequence[Dict[str, Any]],
    rejs: Sequence[Dict[str, Any]],
    edges: Sequence[Dict[str, Any]],
    sels: Sequence[str],
    live_fids: Set[str],
    live_rids: Set[str],
) -> Dict[str, Any]:
    def _edge_live(e: Dict[str, Any]) -> bool:
        if str(e.get("rel_id") or "") not in live_rids:
            return False
        if str(e.get("source_fact_id") or "") not in live_fids:
            return False
        for key in ("anchor_fact_id", "target_fact_id"):
            val = str(e.get(key) or "")
            if val and val not in live_fids:
                return False
        return True

    new_cands = [c for c in cands if isinstance(c, dict) and str(c.get("fact_id") or "") in live_fids]
    new_rejs = [
        r for r in rejs
        if isinstance(r, dict) and (not r.get("fact_id") or str(r.get("fact_id")) in live_fids)
    ]
    new_edges = [e for e in edges if isinstance(e, dict) and _edge_live(e)]
    new_sels = [s for s in sels if str(s or "") in live_fids]

    removed = (
        (len(cands) - len(new_cands))
        + (len(rejs) - len(new_rejs))
        + (len(edges) - len(new_edges))
        + (len(sels) - len(new_sels))
    )
    if removed <= 0:
        return record

    ctx_inc = record.get("context_inclusion")
    if len(sels) > 0 and len(new_sels) == 0 and ctx_inc in _ALLOWED_CONTEXT_INCLUSIONS:
        ctx_inc = None

    cj = _json_dumps(new_cands)
    rj = _json_dumps(new_rejs)
    ej = _json_dumps(new_edges)
    sj = _json_dumps(new_sels)
    h1, h2, mx = _compute_unique_hops(new_edges)
    pbytes = (
        len(str(record["strategies_json"]).encode("utf-8"))
        + len(cj.encode("utf-8"))
        + len(rj.encode("utf-8"))
        + len(ej.encode("utf-8"))
        + len(sj.encode("utf-8"))
        + len(str(record["stage_timings_ms_json"]).encode("utf-8"))
    )
    updated = dict(record)
    updated.update({
        "candidates_json": cj,
        "rejections_json": rj,
        "traversed_edges_json": ej,
        "selected_fact_ids_json": sj,
        "hop_1_count": h1,
        "hop_2_count": h2,
        "max_hop": mx,
        "context_inclusion": ctx_inc,
        "redacted_fact_count": int(record.get("redacted_fact_count") or 0) + removed,
        "payload_bytes": pbytes,
    })
    return updated


def _insert_record_and_prune(conn: sqlite3.Connection, eff_record: Dict[str, Any], cap: int) -> None:
    conn.execute(
        """
        INSERT INTO recall_traces (
            trace_id, ts_utc, profile_id, owner_user_id, authorized_channel,
            session_scoped, entry_point, scoring_version, strategies_json,
            candidates_json, rejections_json, traversed_edges_json,
            selected_fact_ids_json, hop_1_count, hop_2_count, max_hop,
            context_inclusion, stage_timings_ms_json, total_latency_ms,
            redacted_fact_count, payload_bytes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            eff_record["trace_id"],
            eff_record["ts_utc"],
            eff_record["profile_id"],
            eff_record["owner_user_id"],
            eff_record["authorized_channel"],
            int(eff_record.get("session_scoped") or 0),
            eff_record["entry_point"],
            eff_record.get("scoring_version") or "hybrid_v1",
            eff_record["strategies_json"],
            eff_record["candidates_json"],
            eff_record["rejections_json"],
            eff_record["traversed_edges_json"],
            eff_record["selected_fact_ids_json"],
            int(eff_record.get("hop_1_count") or 0),
            int(eff_record.get("hop_2_count") or 0),
            int(eff_record.get("max_hop") or 0),
            eff_record.get("context_inclusion"),
            eff_record["stage_timings_ms_json"],
            float(eff_record.get("total_latency_ms") or 0.0),
            int(eff_record.get("redacted_fact_count") or 0),
            int(eff_record.get("payload_bytes") or 0),
        ),
    )
    prof = eff_record["profile_id"]
    # Covering-index seek prune on idx_rt_profile_seq(profile_id, seq DESC): retains exact `cap` newest rows.
    conn.execute(
        """
        DELETE FROM recall_traces
        WHERE profile_id = ?
          AND seq <= (
              SELECT seq FROM recall_traces
              WHERE profile_id = ?
              ORDER BY seq DESC
              LIMIT 1 OFFSET ?
          )
        """,
        (prof, prof, cap),
    )


def insert_prepared_trace_on_conn(
    conn: sqlite3.Connection,
    prepared: PreparedRecallTrace,
    *,
    max_traces_per_profile: int = DEFAULT_MAX_TRACES_PER_PROFILE,
    expected_rollback_seq: Optional[int] = None,
    schema_ready: bool = False,
    fault_hook: Optional[Callable[[str], None]] = None,
) -> TraceInsertResult:
    """Persist a pre-serialized trace inside an existing write tx with minimal in-lock work."""
    record = prepared.record
    if _is_plausible_native_actor_id(record.get("owner_user_id")):
        return TraceInsertResult(inserted=False, fenced=False, schema_ready=schema_ready)
    cap = clamp_max_traces(max_traces_per_profile)
    sp = "astakos_recall_trace"
    sp_open = False
    eff_schema_ready = bool(schema_ready)
    try:
        conn.execute(f"SAVEPOINT {sp}")
        sp_open = True
        if fault_hook is not None:
            fault_hook("record_trace")
        cur_seq, cur_authz = get_recall_trace_state(conn)
        if (expected_rollback_seq is not None and cur_seq != expected_rollback_seq) or cur_authz == "0":
            conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
            conn.execute(f"RELEASE SAVEPOINT {sp}")
            sp_open = False
            return TraceInsertResult(inserted=False, fenced=True, schema_ready=False)
        if not eff_schema_ready:
            ensure_recall_trace_schema(conn)
            eff_schema_ready = True
        if prepared.fact_ids or prepared.rel_ids:
            live_fids, live_rids = _fetch_live_ids(
                conn, str(record.get("profile_id") or ""), prepared.fact_ids, prepared.rel_ids
            )
            if len(live_fids) == len(prepared.fact_ids) and len(live_rids) == len(prepared.rel_ids):
                # Fast path: zero JSON parse/dumps inside the SQLite write lock.
                eff_record = record
            else:
                eff_record = _filter_lists_against_live_ids(
                    record, prepared.cands, prepared.rejs, prepared.edges, prepared.sels, live_fids, live_rids
                )
        else:
            eff_record = record
        _insert_record_and_prune(conn, eff_record, cap)
        conn.execute(f"RELEASE SAVEPOINT {sp}")
        sp_open = False
        return TraceInsertResult(inserted=True, fenced=False, schema_ready=True)
    except Exception:
        if sp_open:
            try:
                conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                conn.execute(f"RELEASE SAVEPOINT {sp}")
            except Exception:
                pass
        return TraceInsertResult(inserted=False, fenced=False, schema_ready=schema_ready)


def _filter_record_against_live_memory(
    record: Dict[str, Any],
    conn: sqlite3.Connection,
) -> Dict[str, Any]:
    """Strip forgotten/purged fact or relationship IDs inside the caller's transaction."""
    profile_id = str(record.get("profile_id") or "")
    cands = json.loads(record["candidates_json"])
    rejs = json.loads(record["rejections_json"])
    edges = _merge_edge_list(json.loads(record["traversed_edges_json"]))
    sels = json.loads(record["selected_fact_ids_json"])

    fact_ids: Set[str] = set()
    rel_ids: Set[str] = set()
    for c in cands:
        if isinstance(c, dict) and c.get("fact_id"):
            fact_ids.add(str(c["fact_id"]))
    for r in rejs:
        if isinstance(r, dict) and r.get("fact_id"):
            fact_ids.add(str(r["fact_id"]))
    for s in sels:
        if s:
            fact_ids.add(str(s))
    for e in edges:
        if isinstance(e, dict):
            if e.get("rel_id"):
                rel_ids.add(str(e["rel_id"]))
            for key in ("source_fact_id", "anchor_fact_id", "target_fact_id"):
                val = str(e.get(key) or "")
                if val:
                    fact_ids.add(val)

    if not fact_ids and not rel_ids:
        return record

    live_fids, live_rids = _fetch_live_ids(conn, profile_id, fact_ids, rel_ids)
    return _filter_lists_against_live_ids(record, cands, rejs, edges, sels, live_fids, live_rids)


def insert_recall_trace_on_conn(
    conn: sqlite3.Connection,
    record: Dict[str, Any],
    *,
    max_traces_per_profile: int = DEFAULT_MAX_TRACES_PER_PROFILE,
    fault_hook: Optional[Callable[[str], None]] = None,
) -> bool:
    """Persist one bounded opaque trace inside an existing write transaction using a SAVEPOINT.

    Never opens an independent connection or acquires an extra write lock.
    Rolls back only the savepoint on error so caller recall bookkeeping always succeeds.
    """
    if _is_plausible_native_actor_id(record.get("owner_user_id")):
        return False
    cap = clamp_max_traces(max_traces_per_profile)
    sp = "astakos_recall_trace"
    sp_open = False
    try:
        conn.execute(f"SAVEPOINT {sp}")
        sp_open = True
        if fault_hook is not None:
            fault_hook("record_trace")
        ensure_recall_trace_schema(conn)
        eff_record = _filter_record_against_live_memory(record, conn)
        _insert_record_and_prune(conn, eff_record, cap)
        conn.execute(f"RELEASE SAVEPOINT {sp}")
        sp_open = False
        return True
    except Exception:
        if sp_open:
            try:
                conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                conn.execute(f"RELEASE SAVEPOINT {sp}")
            except Exception:
                pass
        return False


def build_recall_explanation(
    row: Dict[str, Any],
    *,
    authorized_fact_ids: Optional[Set[str]] = None,
    authorized_rel_ids: Optional[Set[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Build a deterministic, zero-LLM, zero-PII explanation view from a persisted recall_traces row.

    When ``authorized_fact_ids`` / ``authorized_rel_ids`` are supplied, live-filters out any
    revoked, forgotten, erased, or unauthorized references.
    """
    try:
        strategies = json.loads(row.get("strategies_json") or "[]")
        raw_cands = json.loads(row.get("candidates_json") or "[]")
        raw_rejs = json.loads(row.get("rejections_json") or "[]")
        raw_edges = json.loads(row.get("traversed_edges_json") or "[]")
        raw_sels = json.loads(row.get("selected_fact_ids_json") or "[]")
        timings = json.loads(row.get("stage_timings_ms_json") or "{}")
    except (TypeError, ValueError):
        return None
    if not (
        _is_valid_list_of_dicts(raw_cands)
        and _is_valid_list_of_dicts(raw_rejs)
        and _is_valid_list_of_dicts(raw_edges)
        and _is_valid_list_of_strs(raw_sels)
        and isinstance(strategies, list)
        and isinstance(timings, dict)
    ):
        return None

    def _fact_ok(fid: str) -> bool:
        return authorized_fact_ids is None or fid in authorized_fact_ids

    def _rel_ok(rid: str) -> bool:
        return authorized_rel_ids is None or rid in authorized_rel_ids

    sels = [fid for fid in raw_sels if _fact_ok(fid)]
    sel_set = set(sels)
    rejs_out: List[Dict[str, Any]] = []
    deduped_count = 0
    fanout_excluded_count = 0
    budget_excluded_count = 0
    rescued_count = 0

    for r in raw_rejs:
        fid = str(r.get("fact_id") or "")
        if fid and not _fact_ok(fid):
            continue
        code = str(r.get("reason_code") or "filtered")
        rescued = bool(r.get("rescued"))
        if rescued:
            rescued_count += 1
        elif code in _DEDUP_REASONS:
            deduped_count += 1
        elif code == "bridge_fanout_cutoff":
            fanout_excluded_count += 1
        elif code == "context_budget_cutoff":
            budget_excluded_count += 1
        rejs_out.append({
            "fact_id": fid,
            "reason_code": code,
            "reason_label": _REASON_SUMMARIES.get(code, code.replace("_", " ")),
            "stage": str(r.get("stage") or "gate_select"),
            "rescued": rescued,
        })

    cands_out: List[Dict[str, Any]] = []
    for c in raw_cands:
        fid = str(c.get("fact_id") or "")
        if not fid or not _fact_ok(fid):
            continue
        sigs = [str(s) for s in (c.get("signals") or []) if s in _ALLOWED_SIGNALS]
        sig_labels = [_SIGNAL_SUMMARIES[s] for s in sigs if s in _SIGNAL_SUMMARIES]
        decision = str(c.get("decision") or ("selected" if fid in sel_set else "rejected"))
        if fid in sel_set and decision == "rejected":
            decision = "selected"
        elif fid not in sel_set and decision in {"selected", "rescued"}:
            decision = "rejected"
        if decision in {"selected", "rescued"}:
            summary = f"{decision}: " + (", ".join(sig_labels) if sig_labels else "eligible candidate")
        else:
            cand_rejs = [r["reason_label"] for r in rejs_out if r["fact_id"] == fid and not r["rescued"]]
            summary = "rejected: " + ("; ".join(dict.fromkeys(cand_rejs)) if cand_rejs else "not selected")
        cands_out.append({
            "fact_id": fid,
            "rank": c.get("rank"),
            "score": c.get("score"),
            "dense_score": c.get("dense_score"),
            "fts_rank": c.get("fts_rank"),
            "exact_id_hits": int(c.get("exact_id_hits") or 0),
            "is_bridge": bool(c.get("is_bridge")),
            "hop": int(c.get("hop") or 0),
            "stage": str(c.get("stage") or "dense_fts"),
            "signals": sigs,
            "signal_labels": sig_labels,
            "eligibility": c.get("eligibility") if isinstance(c.get("eligibility"), dict) else None,
            "decision": decision,
            "summary": summary,
        })

    edges_out = [
        e for e in raw_edges
        if _rel_ok(str(e.get("rel_id") or ""))
        and _fact_ok(str(e.get("source_fact_id") or ""))
        and (not e.get("anchor_fact_id") or _fact_ok(str(e.get("anchor_fact_id"))))
        and (not e.get("target_fact_id") or _fact_ok(str(e.get("target_fact_id"))))
    ]

    return {
        "trace_id": str(row.get("trace_id") or ""),
        "ts_utc": str(row.get("ts_utc") or ""),
        "entry_point": str(row.get("entry_point") or "prefetch"),
        "scoring_version": str(row.get("scoring_version") or "hybrid_v1"),
        "strategies": [str(s) for s in strategies if isinstance(s, str)],
        "context_inclusion": row.get("context_inclusion"),
        "total_latency_ms": float(row.get("total_latency_ms") or 0.0),
        "stage_timings_ms": timings,
        "summary_counts": {
            "candidate_count": len(cands_out),
            "selected_count": len(sels),
            "rejected_count": sum(1 for r in rejs_out if not r["rescued"]),
            "rescued_count": rescued_count,
            "deduped_count": deduped_count,
            "fanout_excluded_count": fanout_excluded_count,
            "budget_excluded_count": budget_excluded_count,
            "traversed_edges": len(edges_out),
            "selected_edges": sum(1 for e in edges_out if e.get("selected")),
        },
        "selected_fact_ids": sels,
        "candidates": cands_out,
        "rejections": rejs_out,
        "traversed_edges": edges_out,
    }
