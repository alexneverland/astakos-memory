"""Optional, explicitly owner-authorized, read-only Markdown / Obsidian export (Phase 3.2).

Security and privacy contract:
- Strictly read-only SQLite snapshot (``mode=ro``, ``PRAGMA query_only=ON``, ``PRAGMA trusted_schema=OFF``).
  Never instantiates ``AstakosStore``, runs migrations, or writes to any database.
- Fail-closed owner verification via ``owner-links.json`` (no unknown/ambiguous owners or profiles).
- Never exports forgotten, revoked, erased, session-private, unauthorized, secret, or ``<private>`` rows.
- Never reads or exports embeddings, internal prompts, recovery queues, recall traces, raw conversations,
  ``last_feedback_by``, or Bridge scheduling data (``structured_value_json`` is never selected).
- Exported Markdown is a **static external copy**. Later forgetting, revocation, or erasure in Astakos
  cannot automatically revoke, update, or delete files already written to disk.
- No automatic exports, no background jobs, no import/sync, zero LLM calls, zero new dependencies.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import stat
import sys
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple
import unicodedata

from .authz import (
    AccessContext,
    can_read_fact,
    canonical_profile_id,
    sql_read_filter,
    sql_retrieval_filter,
)
from .recall_trace import _is_reparse_or_symlink
from .recovery import parse_iso_utc
from .reminder_context import _safe_profile_file_status
from .store import SCHEMA_VERSION
from .text_norm import (
    contains_private_marker,
    contains_secret,
    fold_greek,
    strip_dangerous_unicode,
)

OWNER_LINK_TRANSPORTS = frozenset({"local", "desktop", "telegram", "whatsapp"})
CHANNEL_SCOPES = frozenset({"neutral", "desktop", "telegram", "whatsapp", "all-verified"})
VERIFIED_EXTRA_CHANNELS = ("telegram", "whatsapp")
_WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
_WIN_SID_RE = re.compile(r"^S-1-\d+(?:-\d+)+$")
_WIN_FILE_PERSISTENT_ACLS = 0x00000008
_WIN_ALLOW_ACE_TYPES = frozenset({"A", "OA", "XA"})
_WIN_KNOWN_DACL_ACE_TYPES = _WIN_ALLOW_ACE_TYPES | frozenset({"D", "OD", "XD"})
_WIN_WELL_KNOWN_ADMIN_SIDS = {"S-1-5-18": "SY", "S-1-5-32-544": "BA"}
_WIN_API_CACHE: Optional[Tuple[Any, Any, Any]] = None
_NON_SLUG_RE = re.compile(r"[^\w]+", re.UNICODE)
_MULTI_DASH_RE = re.compile(r"-{2,}")
_INVALID_TAG_RE = re.compile(r"[^\w-]+", re.UNICODE)
_MAX_SLUG_LEN = 48
_STATIC_COPY_NOTICE = (
    "This Markdown export is a static external copy of authorized Astakos Memory records. "
    "Later forgetting, revocation, or permanent erasure inside Astakos Memory will NOT "
    "automatically update, redact, or delete files already written to this folder."
)


class ExportAuthorizationError(ValueError):
    """Raised when owner, profile, channel, or source verification fails closed."""


class ExportDestinationError(ValueError):
    """Raised when the output destination is missing, unsafe, non-empty, or symlinked."""


@dataclass(frozen=True)
class ExportScope:
    """Verified read-only export authorization scope (session_id is always empty)."""

    profile_id: str
    owner_user_id: str
    channel_scope: str
    allowed_channels: FrozenSet[str]
    verified_channels: FrozenSet[str]
    access_context: AccessContext

    @property
    def public_label(self) -> str:
        if self.channel_scope == "neutral":
            return "verified-owner / channel-neutral"
        if self.channel_scope == "all-verified":
            return "verified-owner / all-verified (" + ", ".join(sorted(self.allowed_channels)) + ")"
        return f"verified-owner / channel:{self.channel_scope}"


@dataclass
class ExportReport:
    """Zero-PII aggregate summary of a completed or dry-run Markdown export."""

    dry_run: bool
    destination: str
    as_of: str
    scope_label: str
    include_historical: bool
    facts_exported: int = 0
    entities_exported: int = 0
    categories_exported: int = 0
    relationships_exported: int = 0
    files_planned: int = 0
    files_written: int = 0
    skipped_historical_or_non_current: int = 0
    excluded_secret_or_private: int = 0
    by_status: Dict[str, int] = field(default_factory=dict)
    by_memory_type: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "destination": self.destination,
            "as_of": self.as_of,
            "scope": self.scope_label,
            "include_historical": self.include_historical,
            "facts_exported": self.facts_exported,
            "entities_exported": self.entities_exported,
            "categories_exported": self.categories_exported,
            "relationships_exported": self.relationships_exported,
            "files_planned": self.files_planned,
            "files_written": self.files_written,
            "skipped_historical_or_non_current": self.skipped_historical_or_non_current,
            "excluded_secret_or_private": self.excluded_secret_or_private,
            "by_status": self.by_status,
            "by_memory_type": self.by_memory_type,
            "static_copy_notice": _STATIC_COPY_NOTICE,
            "warnings": self.warnings,
        }


def _check_home_dir(hermes_home: Path) -> Path:
    raw = Path(hermes_home).expanduser()
    if not str(hermes_home or "").strip():
        raise ExportAuthorizationError("Missing Hermes home directory.")
    if _is_reparse_or_symlink(raw) or not raw.exists() or not raw.is_dir():
        raise ExportAuthorizationError("Hermes home must be an existing non-symlink directory.")
    return raw.resolve()


def _load_owner_links(home: Path) -> Tuple[Dict[str, Dict[str, str]], str]:
    links_path, missing = _safe_profile_file_status(home, "astakos_memory", "owner-links.json")
    if links_path is None:
        if missing:
            raise ExportAuthorizationError("Missing owner-links.json; explicit verified owner is required.")
        raise ExportAuthorizationError("Unsafe owner-links.json path (symlink/reparse point rejected).")
    try:
        raw = json.loads(links_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ExportAuthorizationError("Unreadable or invalid owner-links.json.") from exc
    if not isinstance(raw, dict):
        raise ExportAuthorizationError("owner-links.json must be a JSON object.")

    cleaned: Dict[str, Dict[str, str]] = {}
    for transport, mapping in raw.items():
        if transport not in OWNER_LINK_TRANSPORTS or not isinstance(mapping, dict):
            raise ExportAuthorizationError(f"Unsupported owner-links transport: {transport!r}")
        ch_map: Dict[str, str] = {}
        for actor, owner in mapping.items():
            if (
                not isinstance(actor, str)
                or not actor
                or actor != actor.strip()
                or actor.startswith("bot:")
                or not isinstance(owner, str)
                or not owner
                or owner != owner.strip()
            ):
                raise ExportAuthorizationError("Invalid identity entry in owner-links.json.")
            ch_map[actor] = owner
        cleaned[transport] = ch_map

    desktop = cleaned.get("desktop")
    local = cleaned.get("local")
    primary_map = desktop if desktop is not None else local
    if not primary_map or len(primary_map) != 1 or len(set(primary_map.values())) != 1:
        raise ExportAuthorizationError("A single unambiguous desktop/local owner mapping is required.")
    primary_owner = next(iter(primary_map.values()))
    if desktop is not None and local is not None:
        if not local or set(local.values()) != {primary_owner}:
            raise ExportAuthorizationError("Conflicting desktop and local owner mappings.")
    return cleaned, primary_owner


def resolve_export_scope(
    hermes_home: Path,
    *,
    owner_id: Optional[str] = None,
    channel_scope: str = "neutral",
) -> ExportScope:
    """Resolve and validate the fail-closed owner authorization scope for export."""
    home = _check_home_dir(hermes_home)
    profile_id = canonical_profile_id(home)
    if not profile_id:
        raise ExportAuthorizationError("Cannot resolve canonical profile ID.")

    cleaned_links, primary_owner = _load_owner_links(home)
    if owner_id is not None:
        supplied = str(owner_id).strip()
        if not supplied or supplied != primary_owner:
            raise ExportAuthorizationError("Supplied owner identity does not match verified profile owner.")

    verified_channels = {"desktop"}
    for ch in VERIFIED_EXTRA_CHANNELS:
        if primary_owner in cleaned_links.get(ch, {}).values():
            verified_channels.add(ch)
    verified_frozen = frozenset(verified_channels)

    norm_scope = str(channel_scope or "neutral").strip().lower()
    if norm_scope not in CHANNEL_SCOPES:
        raise ExportAuthorizationError(f"Unsupported channel scope: {channel_scope!r}")

    if norm_scope == "neutral":
        ctx = AccessContext(profile_id=profile_id, user_id=primary_owner, verified_channel=None, session_id="")
        allowed = frozenset()
    elif norm_scope == "all-verified":
        ctx = AccessContext(profile_id=profile_id, user_id=primary_owner, verified_channel=None, session_id="")
        allowed = verified_frozen
    else:
        if norm_scope not in verified_frozen:
            raise ExportAuthorizationError(f"Channel {norm_scope!r} is not verified for this owner.")
        ctx = AccessContext(profile_id=profile_id, user_id=primary_owner, verified_channel=norm_scope, session_id="")
        allowed = frozenset({norm_scope})

    return ExportScope(
        profile_id=profile_id,
        owner_user_id=primary_owner,
        channel_scope=norm_scope,
        allowed_channels=allowed,
        verified_channels=verified_frozen,
        access_context=ctx,
    )


def _scope_sql_filter(scope: ExportScope, *, alias: str = "f") -> Tuple[str, Tuple[Any, ...]]:
    if scope.channel_scope == "all-verified":
        id_sql, id_args = sql_read_filter(scope.access_context, alias=alias)
        prefix = f"{alias}." if alias else ""
        ch_list = tuple(sorted(scope.allowed_channels))
        if ch_list:
            ph = ",".join("?" for _ in ch_list)
            ch_sql = f"(COALESCE(TRIM({prefix}applicable_channel), '') = '' OR LOWER(TRIM({prefix}applicable_channel)) IN ({ph}))"
            return f"({id_sql}) AND {ch_sql}", (*id_args, *ch_list)
        return f"({id_sql}) AND COALESCE(TRIM({prefix}applicable_channel), '') = ''", id_args
    return sql_retrieval_filter(scope.access_context, alias=alias)


def _effective_status(status: str, valid_from: Any, valid_until: Any, now_dt: datetime) -> str:
    st = str(status or "").strip().lower()
    if st != "active":
        return st
    vf_dt = parse_iso_utc(valid_from)
    if vf_dt is None:
        return "invalid_timestamp"
    if valid_until is not None:
        vu_dt = parse_iso_utc(valid_until)
        if vu_dt is None:
            return "invalid_timestamp"
    else:
        vu_dt = None
    if vf_dt > now_dt:
        return "future"
    if vu_dt is not None and now_dt >= vu_dt:
        return "expired"
    return "active"


def _parse_id_list(raw: Any) -> List[str]:
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    out: List[str] = []
    seen = set()
    for item in parsed:
        if isinstance(item, str):
            val = item.strip()
            if val and val not in seen:
                seen.add(val)
                out.append(val)
    return out


def _has_blocked_text(values: Sequence[Any]) -> bool:
    for val in values:
        if not val:
            continue
        text = str(val)
        if contains_secret(text) or contains_private_marker(text):
            return True
    return False


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return strip_dangerous_unicode(str(value)).strip()


def _rel_row_authorized(rel: Mapping[str, Any], scope: ExportScope) -> bool:
    ctx = scope.access_context
    if not ctx.profile_id or str(rel.get("profile_id") or "") != ctx.profile_id:
        return False
    vis = str(rel.get("visibility") or "").strip().lower()
    owner = str(rel.get("owner_user_id") or "")
    if vis == "session":
        return False
    if vis == "user_private":
        if not ctx.user_id or not owner or owner != ctx.user_id:
            return False
    elif vis == "global":
        if owner and (not ctx.user_id or owner != ctx.user_id):
            return False
    else:
        return False
    app_ch = str(rel.get("applicable_channel") or "").strip().lower()
    if app_ch and app_ch not in scope.allowed_channels:
        return False
    return True


def _check_source_db_path(home: Path) -> Path:
    db_path, missing = _safe_profile_file_status(home, "astakos_memory", "astakos_memory.db")
    if db_path is None:
        if missing:
            raise ExportAuthorizationError("Source astakos_memory.db not found.")
        raise ExportAuthorizationError("Unsafe astakos_memory.db path (symlink/reparse point rejected).")
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(str(db_path) + suffix)
        if _is_reparse_or_symlink(sidecar) or (sidecar.exists() and not sidecar.is_file()):
            raise ExportAuthorizationError(f"Unsafe SQLite sidecar path: {sidecar.name}")
    return db_path


def _read_authorized_snapshot(
    home: Path,
    scope: ExportScope,
    *,
    include_historical: bool,
    now_dt: datetime,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, int]:
    """Read authorized, privacy-screened facts and relationships in a single read-only SQLite snapshot."""
    db_path = _check_source_db_path(home)
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    skipped_non_current = 0
    excluded_sensitive = 0
    facts: List[Dict[str, Any]] = []
    relationships: List[Dict[str, Any]] = []

    with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("BEGIN")
        ver_row = conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
        if not ver_row or str(ver_row["value"]) != str(SCHEMA_VERSION):
            raise ExportAuthorizationError(
                f"Unsupported memory schema version; expected {SCHEMA_VERSION}."
            )

        fact_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(facts)").fetchall()}
        # Strictly exclude embeddings, structured_value_json (Bridge followup_v1), provenance_ref,
        # content_folded, and state_markers_json from the SELECT list.
        select_cols = [
            "id", "profile_id", "owner_user_id", "visibility", "scope", "session_id",
            "applicable_channel", "origin_channel", "memory_type", "slot_key",
            "entity", "entity_id", "attribute", "domain", "content",
            "provenance_source", "verification_state", "confidence", "importance",
            "status", "superseded_by", "revision", "valid_from", "valid_until",
            "created_at", "updated_at",
        ]
        for opt in ("observed_at", "superseded_by_ids_json", "merged_from_json"):
            if opt in fact_cols:
                select_cols.append(opt)

        where, args = _scope_sql_filter(scope, alias="f")
        statuses_sql = "('active','superseded','archived')" if include_historical else "('active')"
        rows = conn.execute(
            f"SELECT {', '.join(f'f.{c}' for c in select_cols)} FROM facts f "
            f"WHERE ({where}) AND f.status IN {statuses_sql} "
            "ORDER BY f.id ASC",
            args,
        ).fetchall()

        ctx = scope.access_context
        for row in rows:
            raw = dict(row)
            ok_read, _ = can_read_fact(ctx, raw)
            if not ok_read:
                continue
            app_ch = str(raw.get("applicable_channel") or "").strip().lower()
            if app_ch and app_ch not in scope.allowed_channels:
                continue
            # Remove internal authz/identity columns immediately.
            for priv in ("profile_id", "owner_user_id", "visibility", "scope", "session_id"):
                raw.pop(priv, None)

            eff_status = _effective_status(raw.get("status", ""), raw.get("valid_from"), raw.get("valid_until"), now_dt)
            if not include_historical and eff_status != "active":
                skipped_non_current += 1
                continue

            if _has_blocked_text((
                raw.get("content"),
                raw.get("entity"),
                raw.get("attribute"),
                raw.get("domain"),
                raw.get("slot_key"),
                raw.get("provenance_source"),
                raw.get("origin_channel"),
            )):
                excluded_sensitive += 1
                continue

            sup_ids = _parse_id_list(raw.pop("superseded_by_ids_json", None))
            merged_from = _parse_id_list(raw.pop("merged_from_json", None))
            facts.append({
                "id": str(raw["id"]),
                "applicable_channel": app_ch,
                "origin_channel": _clean_text(raw.get("origin_channel")),
                "memory_type": _clean_text(raw.get("memory_type")) or "fact",
                "slot_key": _clean_text(raw.get("slot_key")),
                "entity": _clean_text(raw.get("entity")),
                "entity_id": _clean_text(raw.get("entity_id")),
                "attribute": _clean_text(raw.get("attribute")),
                "domain": _clean_text(raw.get("domain")),
                "content": _clean_text(raw.get("content")),
                "provenance_source": _clean_text(raw.get("provenance_source")),
                "verification_state": _clean_text(raw.get("verification_state")),
                "confidence": raw.get("confidence"),
                "importance": raw.get("importance"),
                "status": str(raw.get("status") or "").strip().lower(),
                "effective_status": eff_status,
                "superseded_by": str(raw.get("superseded_by") or "").strip() or None,
                "superseded_by_ids": sup_ids,
                "merged_from": merged_from,
                "revision": int(raw.get("revision") or 1),
                "observed_at": _clean_text(raw.get("observed_at")),
                "valid_from": _clean_text(raw.get("valid_from")),
                "valid_until": _clean_text(raw.get("valid_until")) if raw.get("valid_until") is not None else "",
                "valid_until_raw_is_none": raw.get("valid_until") is None,
                "created_at": _clean_text(raw.get("created_at")),
                "updated_at": _clean_text(raw.get("updated_at")),
            })

        exported_ids = {f["id"] for f in facts}
        for f in facts:
            if f["superseded_by"] not in exported_ids:
                f["superseded_by"] = None
            f["superseded_by_ids"] = [fid for fid in f["superseded_by_ids"] if fid in exported_ids]
            f["merged_from"] = [fid for fid in f["merged_from"] if fid in exported_ids]

        has_rel_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entity_relationships'"
        ).fetchone() is not None
        if has_rel_table and exported_ids:
            rel_where, rel_args = _scope_sql_filter(scope, alias="r")
            rel_rows = conn.execute(
                f"SELECT r.id, r.profile_id, r.owner_user_id, r.visibility, r.session_id, "
                f"r.applicable_channel, r.subject_entity_id, r.subject_name, r.predicate, "
                f"r.object_entity_id, r.object_name, r.source_fact_id, r.confidence, "
                f"r.polarity, r.status, r.valid_from, r.valid_until "
                f"FROM entity_relationships r "
                f"JOIN facts f ON f.id = r.source_fact_id "
                f"WHERE ({rel_where}) AND r.status IN {statuses_sql} AND f.status IN {statuses_sql} "
                "ORDER BY r.id ASC",
                rel_args,
            ).fetchall()
            for rrow in rel_rows:
                rel = dict(rrow)
                if not _rel_row_authorized(rel, scope):
                    continue
                sfid = str(rel.get("source_fact_id") or "")
                if sfid not in exported_ids:
                    continue
                r_eff = _effective_status(rel.get("status", ""), rel.get("valid_from"), rel.get("valid_until"), now_dt)
                if not include_historical and r_eff != "active":
                    continue
                if _has_blocked_text((rel.get("subject_name"), rel.get("predicate"), rel.get("object_name"))):
                    excluded_sensitive += 1
                    continue
                relationships.append({
                    "id": str(rel["id"]),
                    "subject_entity_id": _clean_text(rel.get("subject_entity_id")),
                    "subject_name": _clean_text(rel.get("subject_name")),
                    "predicate": _clean_text(rel.get("predicate")),
                    "object_entity_id": _clean_text(rel.get("object_entity_id")),
                    "object_name": _clean_text(rel.get("object_name")),
                    "source_fact_id": sfid,
                    "confidence": rel.get("confidence"),
                    "polarity": _clean_text(rel.get("polarity")) or "positive",
                    "status": str(rel.get("status") or "").strip().lower(),
                    "effective_status": r_eff,
                    "applicable_channel": str(rel.get("applicable_channel") or "").strip().lower(),
                    "valid_from": _clean_text(rel.get("valid_from")),
                    "valid_until": _clean_text(rel.get("valid_until")) if rel.get("valid_until") is not None else "",
                })

    return facts, relationships, skipped_non_current, excluded_sensitive


def _safe_slug(label: str, *, fallback: str = "note", max_len: int = _MAX_SLUG_LEN) -> str:
    norm = unicodedata.normalize("NFKC", strip_dangerous_unicode(str(label or "")))
    replaced = _NON_SLUG_RE.sub("-", norm)
    replaced = _MULTI_DASH_RE.sub("-", replaced).strip("-_")
    if len(replaced) > max_len:
        replaced = replaced[:max_len].strip("-_")
    if not replaced:
        replaced = fallback
    if replaced.upper() in _WINDOWS_RESERVED_NAMES:
        replaced = f"note-{replaced}"
    return replaced


def _note_stem(label: str, canonical_key: str, *, fallback: str = "note") -> str:
    digest = hashlib.sha256(canonical_key.encode("utf-8")).hexdigest()[:8]
    return f"{_safe_slug(label, fallback=fallback)}--{digest}"


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return json.dumps(value)
    return json.dumps(strip_dangerous_unicode(str(value)), ensure_ascii=False)


def _escape_md_inline(text: str) -> str:
    cleaned = strip_dangerous_unicode(str(text or "")).replace("\r", " ").replace("\n", " ").strip()
    for ch in ("\\", "[", "]", "|", "<", ">"):
        cleaned = cleaned.replace(ch, f"\\{ch}")
    cleaned = re.sub(r"^(#+)", r"\\\1", cleaned)
    return cleaned


def _wikilink(target_stem: str, alias: str) -> str:
    safe_alias = _escape_md_inline(alias) or target_stem
    return f"[[{target_stem}|{safe_alias}]]"


def _sanitize_tag(raw: str) -> str:
    norm = unicodedata.normalize("NFKC", strip_dangerous_unicode(str(raw or ""))).lower()
    norm = _INVALID_TAG_RE.sub("-", norm)
    norm = _MULTI_DASH_RE.sub("-", norm).strip("-_")
    return norm


def _entity_key(entity_id: str, name: str) -> str:
    if entity_id:
        return f"id:{entity_id}"
    return f"name:{fold_greek(name) or name.lower()}"


def _category_of(fact: Mapping[str, Any]) -> str:
    return fact.get("domain") or fact.get("memory_type") or "uncategorized"


def _build_export_files(
    facts: List[Dict[str, Any]],
    relationships: List[Dict[str, Any]],
    scope: ExportScope,
    *,
    include_historical: bool,
    as_of_iso: str,
    skipped_non_current: int,
    excluded_sensitive: int,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Build deterministic Obsidian-compatible Markdown file contents keyed by POSIX relative paths."""
    sorted_facts = sorted(
        facts,
        key=lambda f: (
            fold_greek(f["entity"]),
            fold_greek(f["domain"]),
            f["memory_type"],
            f["observed_at"],
            f["valid_from"],
            f["id"],
        ),
    )
    sorted_rels = sorted(
        relationships,
        key=lambda r: (
            fold_greek(r["subject_name"]),
            r["predicate"],
            fold_greek(r["object_name"]),
            r["polarity"],
            r["valid_from"],
            r["id"],
        ),
    )

    fact_stems: Dict[str, str] = {}
    fact_by_id: Dict[str, Dict[str, Any]] = {}
    for f in sorted_facts:
        label = f"{f['entity']} {f['attribute']}".strip() or f["memory_type"]
        fact_stems[f["id"]] = f"memories/{_note_stem(label, 'fact:' + f['id'], fallback='memory')}"
        fact_by_id[f["id"]] = f

    # Collect entities from facts and authorized relationships.
    entities: Dict[str, Dict[str, Any]] = {}

    def _ensure_entity(eid: str, name: str) -> Optional[str]:
        disp = name or eid
        if not disp:
            return None
        key = _entity_key(eid, disp)
        if key not in entities:
            entities[key] = {
                "key": key,
                "name": disp,
                "stem": f"entities/{_note_stem(disp, 'entity:' + key, fallback='entity')}",
                "facts": [],
                "outgoing": [],
                "incoming": [],
            }
        return key

    categories: Dict[str, Dict[str, Any]] = {}
    for f in sorted_facts:
        cat_name = _category_of(f)
        cat_key = fold_greek(cat_name) or cat_name.lower()
        if cat_key not in categories:
            categories[cat_key] = {
                "key": cat_key,
                "name": cat_name,
                "stem": f"categories/{_note_stem(cat_name, 'category:' + cat_key, fallback='category')}",
                "facts": [],
            }
        categories[cat_key]["facts"].append(f)
        ek = _ensure_entity(f["entity_id"], f["entity"])
        if ek is not None:
            entities[ek]["facts"].append(f)

    rels_by_source: Dict[str, List[Dict[str, Any]]] = {}
    for r in sorted_rels:
        sk = _ensure_entity(r["subject_entity_id"], r["subject_name"])
        ok = _ensure_entity(r["object_entity_id"], r["object_name"])
        if sk is not None:
            entities[sk]["outgoing"].append((r, ok))
        if ok is not None:
            entities[ok]["incoming"].append((r, sk))
        rels_by_source.setdefault(r["source_fact_id"], []).append(r)

    files: Dict[str, str] = {}
    by_status: Dict[str, int] = {}
    by_type: Dict[str, int] = {}
    for f in sorted_facts:
        by_status[f["effective_status"]] = by_status.get(f["effective_status"], 0) + 1
        by_type[f["memory_type"]] = by_type.get(f["memory_type"], 0) + 1

    # Memory notes
    for f in sorted_facts:
        cat_name = _category_of(f)
        cat_key = fold_greek(cat_name) or cat_name.lower()
        cat_entry = categories[cat_key]
        ek = _entity_key(f["entity_id"], f["entity"]) if (f["entity"] or f["entity_id"]) else None
        ent_entry = entities.get(ek) if ek else None

        tags = ["astakos-memory", _sanitize_tag(f["memory_type"]), _sanitize_tag(f["effective_status"])]
        if f["domain"]:
            tags.append(_sanitize_tag(f["domain"]))
        dedup_tags = [t for i, t in enumerate(tags) if t and t not in tags[:i]]

        vu_meta = None if f["valid_until_raw_is_none"] else f["valid_until"]
        fm_lines = [
            "---",
            "astakos_export: true",
            'note_type: "memory"',
            f"fact_id: {_yaml_scalar(f['id'])}",
            f"status: {_yaml_scalar(f['effective_status'])}",
            f"raw_status: {_yaml_scalar(f['status'])}",
            f"memory_type: {_yaml_scalar(f['memory_type'])}",
            f"category: {_yaml_scalar(cat_name)}",
            f"entity: {_yaml_scalar(f['entity'])}",
            f"attribute: {_yaml_scalar(f['attribute'])}",
            f"slot_key: {_yaml_scalar(f['slot_key'])}",
            f"verification_state: {_yaml_scalar(f['verification_state'])}",
            f"confidence: {_yaml_scalar(f['confidence'])}",
            f"importance: {_yaml_scalar(f['importance'])}",
            f"revision: {_yaml_scalar(f['revision'])}",
            f"observed_at: {_yaml_scalar(f['observed_at'] or None)}",
            f"valid_from: {_yaml_scalar(f['valid_from'] or None)}",
            f"valid_until: {_yaml_scalar(vu_meta)}",
            f"provenance_source: {_yaml_scalar(f['provenance_source'])}",
            f"origin_channel: {_yaml_scalar(f['origin_channel'])}",
            f"channel_scope: {_yaml_scalar(f['applicable_channel'] or 'channel-neutral')}",
            "tags:",
            *(f"  - {_yaml_scalar(t)}" for t in dedup_tags),
            "---",
        ]

        title = _escape_md_inline(
            f"{f['entity']} — {f['attribute']}" if (f["entity"] and f["attribute"])
            else (f["entity"] or f["memory_type"])
        )
        vu_display = (
            "unset (does not imply permanent validity)"
            if f["valid_until_raw_is_none"]
            else (f["valid_until"] or "invalid timestamp")
        )
        lines = [
            *fm_lines,
            "",
            f"# {title}",
            "",
            f["content"],
            "",
            "## Metadata",
            "",
            f"- Category: {_wikilink(cat_entry['stem'], cat_name)}",
            f"- Entity: {_wikilink(ent_entry['stem'], ent_entry['name']) if ent_entry else '—'}",
            f"- Status: `{f['effective_status']}` (raw: `{f['status']}`, revision: `{f['revision']}`)",
            f"- Verification: `{f['verification_state'] or 'unknown'}`",
            f"- Provenance: `{f['provenance_source'] or 'unknown'}` (origin channel: `{f['origin_channel'] or 'unknown'}`, scope: `{f['applicable_channel'] or 'channel-neutral'}`)",
            f"- Observed at: `{f['observed_at'] or '—'}`",
            f"- Valid from: `{f['valid_from'] or '—'}`",
            f"- Valid until: `{vu_display}`",
        ]

        lineage_links: List[str] = []
        if f["superseded_by"] and f["superseded_by"] in fact_stems:
            lineage_links.append(f"- Superseded by: {_wikilink(fact_stems[f['superseded_by']], f['superseded_by'])}")
        for sid in f["superseded_by_ids"]:
            if sid != f["superseded_by"] and sid in fact_stems:
                lineage_links.append(f"- Replaced by (split): {_wikilink(fact_stems[sid], sid)}")
        for mid in f["merged_from"]:
            if mid in fact_stems:
                lineage_links.append(f"- Merged from: {_wikilink(fact_stems[mid], mid)}")
        if lineage_links:
            lines.extend(["", "## Lineage", "", *lineage_links])

        src_rels = rels_by_source.get(f["id"], [])
        if src_rels:
            lines.extend(["", "## Authorized Relationships", ""])
            for r in src_rels:
                sk = _entity_key(r["subject_entity_id"], r["subject_name"])
                ok = _entity_key(r["object_entity_id"], r["object_name"])
                s_link = _wikilink(entities[sk]["stem"], r["subject_name"]) if sk in entities else _escape_md_inline(r["subject_name"])
                o_link = _wikilink(entities[ok]["stem"], r["object_name"]) if ok in entities else _escape_md_inline(r["object_name"])
                pol = " [negated]" if r["polarity"] == "negated" else ""
                lines.append(f"- {s_link} —`{_escape_md_inline(r['predicate'])}`→ {o_link}{pol} (`{r['effective_status']}`)")

        lines.append("")
        files[f"{fact_stems[f['id']]}.md"] = "\n".join(lines)

    # Entity notes
    sorted_entities = sorted(entities.values(), key=lambda e: (fold_greek(e["name"]), e["key"]))
    for ent in sorted_entities:
        ent_tag = _sanitize_tag(ent["name"])
        tags = ["astakos-memory", "entity", *([ent_tag] if ent_tag else [])]
        lines = [
            "---",
            "astakos_export: true",
            'note_type: "entity"',
            f"entity: {_yaml_scalar(ent['name'])}",
            "tags:",
            *(f"  - {_yaml_scalar(t)}" for t in tags),
            "---",
            "",
            f"# {_escape_md_inline(ent['name'])}",
            "",
            "## Memories",
            "",
        ]
        if ent["facts"]:
            for f in ent["facts"]:
                preview = _escape_md_inline(f["content"][:96])
                lines.append(f"- {_wikilink(fact_stems[f['id']], preview)} (`{f['effective_status']}`, `{f['memory_type']}`)")
        else:
            lines.append("- None in exported scope.")

        if ent["outgoing"]:
            lines.extend(["", "## Outgoing Relationships", ""])
            for r, ok in ent["outgoing"]:
                o_link = _wikilink(entities[ok]["stem"], r["object_name"]) if ok and ok in entities else _escape_md_inline(r["object_name"])
                src_link = _wikilink(fact_stems[r["source_fact_id"]], "source") if r["source_fact_id"] in fact_stems else "—"
                pol = " [negated]" if r["polarity"] == "negated" else ""
                lines.append(f"- —`{_escape_md_inline(r['predicate'])}`→ {o_link}{pol} ({src_link}, `{r['effective_status']}`)")

        if ent["incoming"]:
            lines.extend(["", "## Incoming Relationships", ""])
            for r, sk in ent["incoming"]:
                s_link = _wikilink(entities[sk]["stem"], r["subject_name"]) if sk and sk in entities else _escape_md_inline(r["subject_name"])
                src_link = _wikilink(fact_stems[r["source_fact_id"]], "source") if r["source_fact_id"] in fact_stems else "—"
                pol = " [negated]" if r["polarity"] == "negated" else ""
                lines.append(f"- ←`{_escape_md_inline(r['predicate'])}`— {s_link}{pol} ({src_link}, `{r['effective_status']}`)")

        lines.append("")
        files[f"{ent['stem']}.md"] = "\n".join(lines)

    # Category notes
    sorted_cats = sorted(categories.values(), key=lambda c: (fold_greek(c["name"]), c["key"]))
    for cat in sorted_cats:
        cat_tag = _sanitize_tag(cat["name"])
        tags = ["astakos-memory", "category", *([cat_tag] if cat_tag else [])]
        lines = [
            "---",
            "astakos_export: true",
            'note_type: "category"',
            f"category: {_yaml_scalar(cat['name'])}",
            "tags:",
            *(f"  - {_yaml_scalar(t)}" for t in tags),
            "---",
            "",
            f"# {_escape_md_inline(cat['name'])}",
            "",
            "## Memories",
            "",
        ]
        for f in cat["facts"]:
            preview = _escape_md_inline(f["content"][:96])
            lines.append(f"- {_wikilink(fact_stems[f['id']], preview)} (`{f['effective_status']}`, `{f['memory_type']}`)")
        lines.append("")
        files[f"{cat['stem']}.md"] = "\n".join(lines)

    # Master index README.md
    idx_lines = [
        "---",
        "astakos_export: true",
        'note_type: "index"',
        f"exported_as_of: {_yaml_scalar(as_of_iso)}",
        f"scope: {_yaml_scalar(scope.public_label)}",
        f"include_historical: {_yaml_scalar(include_historical)}",
        f"facts_exported: {_yaml_scalar(len(sorted_facts))}",
        f"relationships_exported: {_yaml_scalar(len(sorted_rels))}",
        "tags:",
        '  - "astakos-memory"',
        '  - "index"',
        "---",
        "",
        "# Astakos Memory Export",
        "",
        f"> **Static External Copy Notice:** {_STATIC_COPY_NOTICE}",
        "",
        "## Summary",
        "",
        f"- As of: `{as_of_iso}`",
        f"- Scope: `{scope.public_label}`",
        f"- Historical included: `{include_historical}`",
        f"- Memories exported: `{len(sorted_facts)}`",
        f"- Entities exported: `{len(sorted_entities)}`",
        f"- Categories exported: `{len(sorted_cats)}`",
        f"- Relationships exported: `{len(sorted_rels)}`",
        f"- Skipped non-current: `{skipped_non_current}`",
        f"- Excluded sensitive/private: `{excluded_sensitive}`",
        "",
        "## Categories",
        "",
    ]
    if sorted_cats:
        for cat in sorted_cats:
            idx_lines.append(f"- {_wikilink(cat['stem'], cat['name'])} ({len(cat['facts'])})")
    else:
        idx_lines.append("- None.")

    idx_lines.extend(["", "## Entities", ""])
    if sorted_entities:
        for ent in sorted_entities:
            idx_lines.append(f"- {_wikilink(ent['stem'], ent['name'])} ({len(ent['facts'])})")
    else:
        idx_lines.append("- None.")

    idx_lines.extend(["", "## Memories", ""])
    if sorted_facts:
        for f in sorted_facts:
            label = f"{f['entity']}: {f['content'][:80]}" if f["entity"] else f["content"][:96]
            idx_lines.append(f"- {_wikilink(fact_stems[f['id']], label)} (`{f['effective_status']}`, `{f['memory_type']}`)")
    else:
        idx_lines.append("- None.")
    idx_lines.append("")
    files["README.md"] = "\n".join(idx_lines)

    meta = {
        "entities_exported": len(sorted_entities),
        "categories_exported": len(sorted_cats),
        "by_status": by_status,
        "by_memory_type": by_type,
    }
    return files, meta


def _check_no_reparse_ancestors(target: Path) -> None:
    """Reject symlinks/reparse points on every existing component from anchor down to target."""
    if not target.is_absolute():
        raise ExportDestinationError("Destination path must be absolute after expansion.")
    anchor = Path(target.anchor) if target.anchor else Path("/")
    cur = anchor
    for part in target.parts[len(anchor.parts):]:
        if part in ("", "."):
            continue
        if part == "..":
            raise ExportDestinationError("Path traversal segments are not allowed in destination.")
        cur = cur / part
        if _is_reparse_or_symlink(cur):
            raise ExportDestinationError(f"Refusing symlink/reparse point in destination path: {cur}")


def _win_api() -> Tuple[Any, Any, Any]:
    """Lazily initialize Win32 advapi32/kernel32 bindings (stdlib ctypes only)."""
    global _WIN_API_CACHE
    if _WIN_API_CACHE is not None:
        return _WIN_API_CACHE
    import ctypes
    from ctypes import wintypes

    class _SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", wintypes.LPVOID),
            ("bInheritHandle", wintypes.BOOL),
        ]

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    kernel32.LocalFree.restype = wintypes.HLOCAL
    kernel32.GetVolumePathNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    kernel32.GetVolumePathNameW.restype = wintypes.BOOL
    kernel32.GetVolumeInformationW.argtypes = [
        wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR, wintypes.DWORD,
    ]
    kernel32.GetVolumeInformationW.restype = wintypes.BOOL
    kernel32.CreateDirectoryW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(_SECURITY_ATTRIBUTES)]
    kernel32.CreateDirectoryW.restype = wintypes.BOOL

    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    advapi32.ConvertSidToStringSidW.argtypes = [wintypes.LPVOID, ctypes.POINTER(wintypes.LPWSTR)]
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.LPVOID),
        ctypes.POINTER(wintypes.ULONG),
    ]
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = wintypes.BOOL
    advapi32.GetSecurityDescriptorDacl.argtypes = [
        wintypes.LPVOID, ctypes.POINTER(wintypes.BOOL),
        ctypes.POINTER(wintypes.LPVOID), ctypes.POINTER(wintypes.BOOL),
    ]
    advapi32.GetSecurityDescriptorDacl.restype = wintypes.BOOL
    advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPWSTR, ctypes.c_int, wintypes.DWORD,
        wintypes.LPVOID, wintypes.LPVOID, wintypes.LPVOID, wintypes.LPVOID,
    ]
    advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR, ctypes.c_int, wintypes.DWORD,
        ctypes.POINTER(wintypes.LPVOID), ctypes.POINTER(wintypes.LPVOID),
        ctypes.POINTER(wintypes.LPVOID), ctypes.POINTER(wintypes.LPVOID),
        ctypes.POINTER(wintypes.LPVOID),
    ]
    advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
        wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
        ctypes.POINTER(wintypes.LPWSTR), ctypes.POINTER(wintypes.ULONG),
    ]
    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = wintypes.BOOL

    _WIN_API_CACHE = (advapi32, kernel32, _SECURITY_ATTRIBUTES)
    return _WIN_API_CACHE


def _win_current_user_sid() -> str:
    import ctypes
    from ctypes import wintypes

    advapi32, kernel32, _ = _win_api()
    token_query = 0x0008
    token_user = 1
    h_tok = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), token_query, ctypes.byref(h_tok)):
        raise ExportDestinationError(f"Cannot inspect Windows process token (err={ctypes.get_last_error()}).")
    try:
        needed = wintypes.DWORD(0)
        advapi32.GetTokenInformation(h_tok, token_user, None, 0, ctypes.byref(needed))
        if needed.value == 0:
            raise ExportDestinationError("Cannot determine Windows current user SID buffer size.")
        buf = ctypes.create_string_buffer(needed.value)
        if not advapi32.GetTokenInformation(h_tok, token_user, buf, needed.value, ctypes.byref(needed)):
            raise ExportDestinationError(f"Cannot read Windows current user SID (err={ctypes.get_last_error()}).")
        sid_ptr = ctypes.cast(buf, ctypes.POINTER(wintypes.LPVOID)).contents
        s_ptr = wintypes.LPWSTR()
        if not advapi32.ConvertSidToStringSidW(sid_ptr, ctypes.byref(s_ptr)):
            raise ExportDestinationError(f"Cannot format Windows current user SID (err={ctypes.get_last_error()}).")
        try:
            sid = str(s_ptr.value or "")
        finally:
            kernel32.LocalFree(s_ptr)
    finally:
        kernel32.CloseHandle(h_tok)
    if not _WIN_SID_RE.fullmatch(sid):
        raise ExportDestinationError("Unexpected Windows user SID format; refusing private export.")
    return sid


def _win_supports_persistent_acls(path: Path) -> bool:
    import ctypes
    from ctypes import wintypes

    _, kernel32, _ = _win_api()
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    vol_buf = ctypes.create_unicode_buffer(1024)
    if not kernel32.GetVolumePathNameW(str(probe), vol_buf, len(vol_buf)):
        return False
    flags = wintypes.DWORD(0)
    if not kernel32.GetVolumeInformationW(
        vol_buf.value, None, 0, None, None, ctypes.byref(flags), None, 0
    ):
        return False
    return bool(flags.value & _WIN_FILE_PERSISTENT_ACLS)


def _win_make_protected_sddl(user_sid: str, *, is_dir: bool) -> str:
    if not _WIN_SID_RE.fullmatch(user_sid):
        raise ExportDestinationError("Invalid Windows user SID.")
    trustees = ["SY", "BA"]
    if user_sid not in _WIN_WELL_KNOWN_ADMIN_SIDS:
        trustees.append(user_sid)
    ace_flags = "OICI" if is_dir else ""
    return "D:P" + "".join(f"(A;{ace_flags};FA;;;{t})" for t in trustees)


def _win_read_dacl_sddl(path: Path) -> str:
    import ctypes
    from ctypes import wintypes

    advapi32, kernel32, _ = _win_api()
    se_file_object = 1
    dacl_security_information = 0x00000004
    sddl_revision_1 = 1
    sd = wintypes.LPVOID()
    err = advapi32.GetNamedSecurityInfoW(
        str(path), se_file_object, dacl_security_information,
        None, None, None, None, ctypes.byref(sd),
    )
    if err != 0:
        raise ExportDestinationError(f"Cannot read Windows NTFS ACL for {path} (err={err}).")
    try:
        s_ptr = wintypes.LPWSTR()
        if not advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW(
            sd, sddl_revision_1, dacl_security_information, ctypes.byref(s_ptr), None
        ):
            raise ExportDestinationError(
                f"Cannot inspect Windows NTFS ACL SDDL for {path} (err={ctypes.get_last_error()})."
            )
        try:
            return str(s_ptr.value or "")
        finally:
            kernel32.LocalFree(s_ptr)
    finally:
        kernel32.LocalFree(sd)


def _win_verify_private_dacl_sddl(sddl: str, user_sid: str) -> None:
    """Validate that an NTFS DACL SDDL blocks inheritance and grants allow access only to SY/BA/owner."""
    if not _WIN_SID_RE.fullmatch(user_sid):
        raise ExportDestinationError("Invalid Windows user SID for ACL verification.")
    if not isinstance(sddl, str) or not sddl.startswith("D:"):
        raise ExportDestinationError("Windows NTFS DACL is missing or invalid; refusing private export.")
    body = sddl[2:]
    idx = body.find("(")
    if idx == -1:
        raise ExportDestinationError("Windows NTFS DACL contains no access control entries.")
    flags = body[:idx]
    if "P" not in flags:
        raise ExportDestinationError("Windows NTFS DACL is not protected against inheritance.")
    aces_raw = body[idx:]
    aces = re.findall(r"\(([^()]*)\)", aces_raw)
    if not aces or "".join(f"({a})" for a in aces) != aces_raw:
        raise ExportDestinationError("Windows NTFS DACL ACE list could not be parsed strictly.")
    owner_alias = _WIN_WELL_KNOWN_ADMIN_SIDS.get(user_sid)
    allowed_trustees = {"SY", "BA", "OW", user_sid}
    has_owner_grant = False
    for ace in aces:
        parts = ace.split(";")
        if len(parts) != 6:
            raise ExportDestinationError(f"Unsupported Windows NTFS ACE format: {ace!r}")
        ace_type, _ace_flags, _rights, _obj_guid, _inh_guid, trustee = parts
        if ace_type not in _WIN_KNOWN_DACL_ACE_TYPES:
            raise ExportDestinationError(f"Unsupported Windows NTFS ACE type: {ace_type!r}")
        if ace_type in _WIN_ALLOW_ACE_TYPES:
            if trustee not in allowed_trustees:
                raise ExportDestinationError(
                    f"Windows NTFS ACL grants access to non-owner trustee {trustee!r}; refusing private export."
                )
            if trustee == user_sid or trustee == "OW" or (owner_alias is not None and trustee == owner_alias):
                has_owner_grant = True
    if not has_owner_grant:
        raise ExportDestinationError("Windows NTFS ACL does not grant access to the current owner.")


def _win_verify_private_path(path: Path, user_sid: str) -> None:
    if _is_reparse_or_symlink(path):
        raise ExportDestinationError(f"Refusing symlink/reparse point during ACL check: {path}")
    sddl = _win_read_dacl_sddl(path)
    _win_verify_private_dacl_sddl(sddl, user_sid)


def _win_mkdir_private(path: Path, user_sid: str) -> None:
    """Create a directory atomically with a protected owner-only NTFS DACL (Python 3.11-3.14 safe)."""
    import ctypes
    from ctypes import wintypes

    advapi32, kernel32, security_attrs_cls = _win_api()
    sddl_revision_1 = 1
    sddl = _win_make_protected_sddl(user_sid, is_dir=True)
    sd = wintypes.LPVOID()
    if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        sddl, sddl_revision_1, ctypes.byref(sd), None
    ):
        raise ExportDestinationError(
            f"Cannot build private Windows security descriptor (err={ctypes.get_last_error()})."
        )
    try:
        sa = security_attrs_cls()
        sa.nLength = ctypes.sizeof(security_attrs_cls)
        sa.lpSecurityDescriptor = sd
        sa.bInheritHandle = False
        if not kernel32.CreateDirectoryW(str(path), ctypes.byref(sa)):
            err = ctypes.get_last_error()
            raise ExportDestinationError(f"Cannot create private Windows directory {path} (err={err}).")
    finally:
        kernel32.LocalFree(sd)
    try:
        _win_verify_private_path(path, user_sid)
    except Exception:
        shutil.rmtree(path, ignore_errors=True)
        raise


def _win_set_private_dacl(path: Path, *, is_dir: bool, user_sid: str) -> None:
    """Apply and verify a protected owner-only NTFS DACL on an existing non-symlink file or directory."""
    import ctypes
    from ctypes import wintypes

    if _is_reparse_or_symlink(path):
        raise ExportDestinationError(f"Refusing to modify ACL on symlink/reparse point: {path}")
    advapi32, kernel32, _ = _win_api()
    se_file_object = 1
    dacl_security_information = 0x00000004
    protected_dacl_security_information = 0x80000000
    sddl_revision_1 = 1
    sddl = _win_make_protected_sddl(user_sid, is_dir=is_dir)
    sd = wintypes.LPVOID()
    if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        sddl, sddl_revision_1, ctypes.byref(sd), None
    ):
        raise ExportDestinationError(
            f"Cannot build private Windows security descriptor (err={ctypes.get_last_error()})."
        )
    try:
        dacl_present = wintypes.BOOL(0)
        dacl_defaulted = wintypes.BOOL(0)
        p_dacl = wintypes.LPVOID()
        if not advapi32.GetSecurityDescriptorDacl(
            sd, ctypes.byref(dacl_present), ctypes.byref(p_dacl), ctypes.byref(dacl_defaulted)
        ):
            raise ExportDestinationError(
                f"Cannot extract Windows DACL (err={ctypes.get_last_error()})."
            )
        if not dacl_present.value or not p_dacl.value:
            raise ExportDestinationError("Constructed Windows security descriptor is missing a DACL.")
        err = advapi32.SetNamedSecurityInfoW(
            str(path), se_file_object,
            dacl_security_information | protected_dacl_security_information,
            None, None, p_dacl, None,
        )
        if err != 0:
            raise ExportDestinationError(f"Cannot apply private Windows NTFS ACL to {path} (err={err}).")
    finally:
        kernel32.LocalFree(sd)
    _win_verify_private_path(path, user_sid)


def _posix_enforce_and_verify_mode(path: Path, required_mode: int) -> None:
    """Enforce and verify strict owner-only POSIX mode; fail closed if chmod or verification fails."""
    if _is_reparse_or_symlink(path):
        raise ExportDestinationError(f"Refusing symlink during permission enforcement: {path}")
    try:
        os.chmod(path, required_mode)
    except OSError as exc:
        raise ExportDestinationError(f"Cannot enforce owner-only permissions on {path}: {exc}") from exc
    actual = stat.S_IMODE(path.lstat().st_mode)
    if (actual & 0o077) != 0 or (actual & required_mode) != required_mode:
        raise ExportDestinationError(
            f"Owner-only POSIX permissions could not be guaranteed on {path} (mode={oct(actual)})."
        )


def _validate_output_destination(output_dir: Optional[Path], hermes_home: Path) -> Tuple[Path, bool]:
    if os.name not in ("posix", "nt"):
        raise ExportDestinationError(f"Unsupported OS for private Markdown export: {os.name!r}")
    if output_dir is None or not str(output_dir).strip():
        raise ExportDestinationError("An explicit --output directory is required.")
    raw = Path(str(output_dir)).expanduser()
    # Reject explicit '..' traversal segments before normalization.
    if ".." in raw.parts:
        raise ExportDestinationError("Path traversal ('..') is not allowed in --output.")
    abs_target = Path(os.path.abspath(str(raw)))
    _check_no_reparse_ancestors(abs_target)

    if os.name == "nt" and not _win_supports_persistent_acls(abs_target):
        raise ExportDestinationError(
            "Export destination filesystem does not support persistent Windows NTFS ACLs; "
            "refusing private export."
        )

    resolved_home = hermes_home.resolve()
    resolved_target = abs_target.resolve()
    if (
        resolved_target == resolved_home
        or resolved_target.is_relative_to(resolved_home)
        or resolved_home.is_relative_to(resolved_target)
    ):
        raise ExportDestinationError("Export destination must not overlap with Hermes home directory.")

    if abs_target.exists() or _is_reparse_or_symlink(abs_target):
        if _is_reparse_or_symlink(abs_target):
            raise ExportDestinationError("Refusing symlink/reparse-point export destination.")
        st = abs_target.lstat()
        if not stat.S_ISDIR(st.st_mode):
            raise ExportDestinationError("Export destination exists and is not a directory.")
        if any(abs_target.iterdir()):
            raise ExportDestinationError("Export destination is not empty; refusing to overwrite existing files.")
        return abs_target, True
    return abs_target, False


def _validate_relative_export_path(staging_root: Path, rel_posix: str) -> Path:
    if not rel_posix or rel_posix.startswith("/") or "\\" in rel_posix or ":" in rel_posix:
        raise ExportDestinationError(f"Unsafe relative export path: {rel_posix!r}")
    parts = rel_posix.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ExportDestinationError(f"Unsafe relative export segment: {rel_posix!r}")
    dest = staging_root.joinpath(*parts)
    if not dest.resolve().is_relative_to(staging_root.resolve()):
        raise ExportDestinationError(f"Export path escapes staging directory: {rel_posix!r}")
    return dest


def _ensure_private_subdirs(staging_root: Path, parent_dir: Path, *, user_sid: Optional[str]) -> None:
    """Create missing subdirectories beneath staging_root with private permissions on every OS."""
    rel = parent_dir.relative_to(staging_root)
    cur = staging_root
    for part in rel.parts:
        cur = cur / part
        if _is_reparse_or_symlink(cur):
            raise ExportDestinationError("Refusing symlink inside staging directory.")
        if not cur.exists():
            if os.name == "nt":
                assert user_sid is not None
                _win_mkdir_private(cur, user_sid)
            else:
                cur.mkdir(mode=0o700, parents=False, exist_ok=False)
                _posix_enforce_and_verify_mode(cur, 0o700)
        elif os.name == "posix":
            _posix_enforce_and_verify_mode(cur, 0o700)


def _cleanup_failed_post_swap(target_dir: Path, target_existed_empty: bool) -> None:
    if not target_existed_empty:
        shutil.rmtree(target_dir, ignore_errors=True)
        return
    try:
        for child in list(target_dir.iterdir()):
            if child.is_dir() and not _is_reparse_or_symlink(child):
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink(missing_ok=True)
                except OSError:
                    pass
    except OSError:
        pass


def _write_staged_export(
    target_dir: Path,
    target_existed_empty: bool,
    files: Mapping[str, str],
) -> int:
    """Write all planned files into a sibling staging directory and atomically swap into place."""
    if os.name not in ("posix", "nt"):
        raise ExportDestinationError(f"Unsupported OS for private Markdown export: {os.name!r}")

    parent = target_dir.parent
    _check_no_reparse_ancestors(parent)
    parent.mkdir(parents=True, exist_ok=True)
    if _is_reparse_or_symlink(parent) or not parent.is_dir():
        raise ExportDestinationError("Unsafe export parent directory.")

    user_sid: Optional[str] = None
    if os.name == "nt":
        if not _win_supports_persistent_acls(parent):
            raise ExportDestinationError(
                "Export destination filesystem does not support persistent Windows NTFS ACLs; "
                "refusing private export."
            )
        user_sid = _win_current_user_sid()

    staging = parent / f".astakos-md-export-{secrets.token_hex(8)}"
    if staging.exists() or _is_reparse_or_symlink(staging):
        raise ExportDestinationError("Staging directory collision.")

    written = 0
    created_subdirs: List[Path] = []
    seen_rel_dirs = set()
    try:
        if os.name == "nt":
            assert user_sid is not None
            _win_mkdir_private(staging, user_sid)
        else:
            staging.mkdir(mode=0o700, parents=False, exist_ok=False)
            _posix_enforce_and_verify_mode(staging, 0o700)
        for rel_posix in sorted(files.keys()):
            dest = _validate_relative_export_path(staging, rel_posix)
            if dest.parent != staging:
                _ensure_private_subdirs(staging, dest.parent, user_sid=user_sid)
                rel_dir = dest.parent.relative_to(staging).as_posix()
                if rel_dir not in seen_rel_dirs:
                    seen_rel_dirs.add(rel_dir)
                    created_subdirs.append(Path(rel_dir))
            if _is_reparse_or_symlink(dest.parent):
                raise ExportDestinationError("Refusing symlink inside staging directory.")
            open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_NOFOLLOW"):
                open_flags |= os.O_NOFOLLOW
            fd = os.open(dest, open_flags, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(files[rel_posix])
            if os.name == "nt":
                assert user_sid is not None
                _win_set_private_dacl(dest, is_dir=False, user_sid=user_sid)
            else:
                _posix_enforce_and_verify_mode(dest, 0o600)
            written += 1

        safe_dir_mode = 0o700
        if target_existed_empty:
            if _is_reparse_or_symlink(target_dir) or not target_dir.is_dir():
                raise ExportDestinationError("Export destination changed during export.")
            if os.name == "posix":
                orig_mode = stat.S_IMODE(target_dir.lstat().st_mode)
                safe_dir_mode = (orig_mode & 0o700) or 0o700
            if any(target_dir.iterdir()):
                raise ExportDestinationError("Export destination became non-empty; aborting swap.")
            target_dir.rmdir()
            try:
                os.rename(staging, target_dir)
                if os.name == "posix" and safe_dir_mode != 0o700:
                    _posix_enforce_and_verify_mode(target_dir, safe_dir_mode)
            except OSError:
                if os.name == "nt":
                    assert user_sid is not None
                    try:
                        _win_mkdir_private(target_dir, user_sid)
                    except OSError:
                        pass
                else:
                    target_dir.mkdir(mode=safe_dir_mode, exist_ok=True)
                    try:
                        _posix_enforce_and_verify_mode(target_dir, safe_dir_mode)
                    except ExportDestinationError:
                        pass
                raise
        else:
            if target_dir.exists() or _is_reparse_or_symlink(target_dir):
                raise ExportDestinationError("Export destination appeared during export; aborting swap.")
            os.rename(staging, target_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    # Post-swap permission verification on the final target location.
    try:
        if os.name == "nt":
            assert user_sid is not None
            _win_verify_private_path(target_dir, user_sid)
            for rel_dir in created_subdirs:
                _win_verify_private_path(target_dir / rel_dir, user_sid)
            for rel_posix in sorted(files.keys()):
                _win_verify_private_path(target_dir / rel_posix, user_sid)
        else:
            actual_root = stat.S_IMODE(target_dir.lstat().st_mode)
            if (actual_root & 0o077) != 0:
                raise ExportDestinationError(
                    f"Owner-only POSIX permissions lost after swap on {target_dir} (mode={oct(actual_root)})."
                )
    except Exception:
        _cleanup_failed_post_swap(target_dir, target_existed_empty)
        raise

    return written


def export_markdown(
    *,
    hermes_home: Path,
    output_dir: Path,
    owner_id: Optional[str] = None,
    channel_scope: str = "neutral",
    include_historical: bool = False,
    dry_run: bool = False,
    as_of: Optional[datetime] = None,
) -> ExportReport:
    """Execute an owner-authorized, read-only Markdown/Obsidian export (or dry-run)."""
    home = _check_home_dir(hermes_home)
    scope = resolve_export_scope(home, owner_id=owner_id, channel_scope=channel_scope)
    target_dir, target_existed_empty = _validate_output_destination(output_dir, home)

    if as_of is None:
        now_dt = datetime.now(timezone.utc)
    elif as_of.tzinfo is None:
        now_dt = as_of.replace(tzinfo=timezone.utc)
    else:
        now_dt = as_of.astimezone(timezone.utc)
    as_of_iso = now_dt.replace(microsecond=0).isoformat()

    facts, relationships, skipped_non_current, excluded_sensitive = _read_authorized_snapshot(
        home,
        scope,
        include_historical=include_historical,
        now_dt=now_dt,
    )
    files, meta = _build_export_files(
        facts,
        relationships,
        scope,
        include_historical=include_historical,
        as_of_iso=as_of_iso,
        skipped_non_current=skipped_non_current,
        excluded_sensitive=excluded_sensitive,
    )

    warnings: List[str] = []
    if excluded_sensitive > 0:
        warnings.append("Some records were excluded by secret/<private> defense-in-depth screening.")

    written = 0
    if not dry_run:
        written = _write_staged_export(target_dir, target_existed_empty, files)

    return ExportReport(
        dry_run=dry_run,
        destination=str(target_dir),
        as_of=as_of_iso,
        scope_label=scope.public_label,
        include_historical=include_historical,
        facts_exported=len(facts),
        entities_exported=meta["entities_exported"],
        categories_exported=meta["categories_exported"],
        relationships_exported=len(relationships),
        files_planned=len(files),
        files_written=written,
        skipped_historical_or_non_current=skipped_non_current,
        excluded_secret_or_private=excluded_sensitive,
        by_status=meta["by_status"],
        by_memory_type=meta["by_memory_type"],
        warnings=warnings,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only, owner-authorized Markdown / Obsidian export for Astakos Memory."
    )
    default_home = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
    parser.add_argument("--hermes-home", default=default_home, help="Target Hermes home directory.")
    parser.add_argument("--output", required=True, help="Explicit non-existing or empty output directory.")
    parser.add_argument("--owner", default=None, help="Optional expected verified owner ID check.")
    parser.add_argument(
        "--channel",
        default="neutral",
        choices=sorted(CHANNEL_SCOPES),
        help="Authorized channel scope to export (default: neutral).",
    )
    parser.add_argument(
        "--include-historical",
        action="store_true",
        help="Opt in to exporting expired, future, superseded, and archived records (never forgotten/revoked).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate authorization, snapshot, and destination and print counts without writing files.",
    )
    parser.add_argument(
        "--as-of",
        default=None,
        help="Optional ISO 8601 timestamp for deterministic temporal evaluation.",
    )
    args = parser.parse_args(argv)

    as_of_dt: Optional[datetime] = None
    if args.as_of is not None:
        as_of_dt = parse_iso_utc(args.as_of)
        if as_of_dt is None:
            print("[ERROR] Invalid --as-of ISO 8601 timestamp.", file=sys.stderr)
            return 2

    try:
        report = export_markdown(
            hermes_home=Path(args.hermes_home),
            output_dir=Path(args.output),
            owner_id=args.owner,
            channel_scope=args.channel,
            include_historical=bool(args.include_historical),
            dry_run=bool(args.dry_run),
            as_of=as_of_dt,
        )
    except (ExportAuthorizationError, ExportDestinationError, sqlite3.Error, OSError) as exc:
        print(f"[ERROR] Markdown export aborted: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
