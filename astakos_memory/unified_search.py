"""On-demand Memory evidence with verified, read-only Bridge status."""

from contextlib import closing
from datetime import datetime
import hashlib
from itertools import zip_longest
import json
import re
import sqlite3

from .diagnostics import EXPECTED_BRIDGE_SCHEMA
from .document import KEY as DOCUMENT_KEY, has_document, project_document
from .recovery import parse_iso_utc
from .reminder_context import _safe_profile_file_status
from .text_norm import (
    contains_private_marker,
    contains_secret,
    has_ambiguous_numeric_date,
    parse_as_of_instant,
    payload_contains_private_marker,
)


_LIMIT = 8
_MAX_TEXT = 240
_MAX_OUTPUT = 3000
_SAFE_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_TERMINAL = frozenset({"cancelled", "completed", "expired"})
_BRIDGE_STATUSES = _TERMINAL | {"active", "proposed", "blocked", "needs_recheck",
                                "needs_rebind_review", "uncertain_sent"}
_FACT_STATUSES = frozenset({"active", "superseded", "archived"})


def _iso(value):
    if not isinstance(value, str) or len(value) > 40:
        return None
    parsed = parse_iso_utc(value)
    return parsed.isoformat() if parsed else None


def _current_state(row, now):
    if row["status"] != "active":
        return row["status"]
    until = parse_iso_utc(row.get("valid_until"))
    return "expired" if until and until <= now else "current"


def _projection(row, now, *, point_in_time):
    content = row["content"]
    if (row["status"] not in _FACT_STATUSES or not _SAFE_ID.fullmatch(row["id"])
            or contains_secret(content) or contains_private_marker(content)):
        return None
    text = " ".join(content.split())
    if not text:
        return None
    if len(text) > _MAX_TEXT:
        text = text[:_MAX_TEXT - 1].rstrip() + "…"
    item = {
        "source": "memory",
        "id": row["id"],
        "revision": row["revision"],
        "state": "as_of" if point_in_time else _current_state(row, now),
        "verification": row["verification_state"],
        "observed_at": _iso(row.get("observed_at")) or _iso(row.get("created_at")),
        "content": text,
    }
    if until := _iso(row.get("valid_until")):
        item["valid_until"] = until
    if row["provenance_source"] == "document" or has_document(row.get("structured_value")):
        reference = project_document(row)
        if reference is None or payload_contains_private_marker(reference):
            return None
        item["evidence_kind"] = "document_reported"
        item[DOCUMENT_KEY] = reference
    return item


def _bridge_status(home, ctx, evidence, now):
    """Project status for exact, authorized bindings. Never read Bridge labels or previews."""
    path, _ = _safe_profile_file_status(home, "plugin-data", "astakos-followup-bridge", "bridge.db")
    if path is None:
        return {}, "unavailable"
    candidates = {row["id"]: row for row in evidence
                  if row["owner_user_id"] == ctx.user_id and row["visibility"] in {"global", "user_private"}}
    if not candidates:
        return {}, "available"
    placeholders = ",".join("?" for _ in candidates)
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.25)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA trusted_schema=OFF")
            conn.execute("BEGIN")
            schema = conn.execute("SELECT value FROM cursor_meta WHERE key = 'schema_version'").fetchone()
            if schema is None or str(schema[0]) != str(EXPECTED_BRIDGE_SCHEMA):
                return {}, "unavailable"
            rows = conn.execute(
                f"""SELECT id, visibility, applicable_channel, bound_fact_id, bound_revision,
                           bound_content_sha256, bound_structured_sha256, status, next_eval_at_utc, updated_at_utc
                    FROM followups
                    WHERE profile_id = ? AND owner_user_id = ?
                      AND (applicable_channel IS NULL OR applicable_channel = ?)
                      AND bound_fact_id IN ({placeholders})
                    ORDER BY updated_at_utc DESC, id LIMIT 32""",
                (ctx.profile_id, ctx.user_id, ctx.verified_channel, *candidates),
            ).fetchall()
    except (sqlite3.Error, OSError):
        return {}, "unavailable"
    output = {}
    for row in rows:
        fact = candidates[row["bound_fact_id"]]
        status = row["status"]
        if (status not in _BRIDGE_STATUSES or not isinstance(row["id"], str)
                or not _SAFE_ID.fullmatch(row["id"]) or contains_secret(row["id"])
                or row["bound_revision"] != fact["revision"] or row["visibility"] != fact["visibility"]
                or row["applicable_channel"] != fact["applicable_channel"]
                or (status not in _TERMINAL and _current_state(fact, now) != "current")):
            continue
        try:
            struct = json.dumps(
                fact["structured_value"], sort_keys=True, separators=(",", ":"),
                ensure_ascii=False, allow_nan=False,
            )
        except (TypeError, ValueError):
            continue
        if (row["bound_content_sha256"] != hashlib.sha256(fact["content"].encode()).hexdigest()
                or row["bound_structured_sha256"] != hashlib.sha256(struct.encode()).hexdigest()):
            continue
        group = output.setdefault(fact["id"], [])
        if len(group) < 2:
            item = {"source": "bridge", "id": row["id"], "status": status, "updated_at": _iso(row["updated_at_utc"])}
            if status not in _TERMINAL and (due := _iso(row["next_eval_at_utc"])):
                item["next_eval_at"] = due
            group.append(item)
    return output, "available"


def search(store, home, ctx, args, now: datetime, *, host_local_time=False, allow_delegated_readonly: bool = False):
    session_key = ctx.gateway_session_key.split(":", 4)
    ctx_ok = ctx.is_primary_context or (
        allow_delegated_readonly and (ctx.agent_context or "").strip().lower() == "subagent"
    )
    if (not ctx_ok or not ctx.user_id or ctx.user_id.startswith("bot:") or not ctx.verified_channel
            or (ctx.gateway_session_key and (len(session_key) != 5 or session_key[3] != "dm"))):
        return {"status": "rejected", "reason": "verified_owner_required"}, []
    query = args.get("query")
    limit = args.get("limit", 5)
    if (not isinstance(query, str) or not query.strip() or len(query) > 400
            or contains_secret(query) or contains_private_marker(query)
            or type(limit) is not int or not 1 <= limit <= _LIMIT):
        return {"status": "rejected", "reason": "invalid_search"}, []
    requested_as_of = args.get("as_of")
    as_of = None
    if requested_as_of is not None:
        if isinstance(requested_as_of, str) and has_ambiguous_numeric_date(requested_as_of, store.date_order):
            return {"status": "rejected", "reason": "ambiguous_as_of", "date_format": "YYYY-MM-DD"}, []
        as_of = parse_as_of_instant(
            requested_as_of, tz=None if host_local_time else now.tzinfo,
            host_local_time=host_local_time, date_order=store.date_order,
        )
        if as_of is None:
            return {"status": "rejected", "reason": "invalid_as_of", "date_format": "YYYY-MM-DD"}, []
    elif has_ambiguous_numeric_date(query, store.date_order):
        return {"status": "rejected", "reason": "ambiguous_date", "date_format": "YYYY-MM-DD"}, []

    sources = {"memory": "available", "bridge": "unavailable", "conversation": "native_separate"}
    try:
        current = []
        if as_of is None:
            ranked, _ = store.search_active(query, ctx=ctx, top_k=limit * 2, now=now)
            current = [row for row in ranked if row["fts_rank"] is not None or row["exact_id_hits"]
                       or row["dense_score"] >= 0.36 or row.get("_temporal_match")]
        past = store.history(
            ctx=ctx, query=query, as_of=as_of.isoformat() if as_of else None,
            now=now, limit=limit * 2, historical_only=as_of is None, include_code=False,
        )
        # Alternate ranked current and historical rows. Their scores are not comparable.
        unique = {}
        for pair in zip_longest(current, past):
            for row in pair:
                if row is not None:
                    unique.setdefault(row["id"], row)
        rows = list(unique.values())
        statuses = {}
        if allow_delegated_readonly:
            sources["bridge"] = "restricted"
        elif as_of is None:
            statuses, sources["bridge"] = _bridge_status(home, ctx, rows, now)
        else:
            sources["bridge"] = "not_point_in_time"
        verified = store.revalidate_search_rows(rows, ctx=ctx)
    except (sqlite3.Error, OSError, RuntimeError):
        return {"results": [], "sources": {**sources, "memory": "unavailable", "bridge": "unavailable"}}, []

    output = {"results": [], "sources": sources}
    included = []
    for row in rows:
        if row["id"] not in verified:
            continue
        item = _projection(row, now, point_in_time=as_of is not None)
        if item is None:
            continue
        if matches := statuses.get(row["id"]):
            item["followups"] = matches
        output["results"].append(item)
        if len(json.dumps(output, ensure_ascii=False)) > _MAX_OUTPUT:
            output["results"].pop()
            break
        included.append(row)
        if len(included) == limit:
            break
    return output, included
