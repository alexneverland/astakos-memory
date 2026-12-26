"""Bounded, durable, privacy-screened recovery queue for transient curator outages.

Preserves strict ``allow_fallback=False`` semantics and schema-v3 compatibility by
storing compact screened turn payloads in auxiliary SQLite tables inside
``astakos_memory.db`` (inheriting ``PRAGMA secure_delete=ON``). Never stores raw
conversation transcripts, secrets, ``<private>`` blocks, or synthetic notices.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import re
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .followup import canonical_status, FOLLOWUP_RESOLVED, is_pending_tracked_followup
from .text_norm import (
    contains_private_marker,
    contains_secret,
    payload_contains_private_marker,
    payload_contains_secret,
    strip_private_blocks,
)

# Explicit justified defaults (all configurable and safely clamped):
# - 64 items: buffers multi-hour / multi-day outages at personal cadence without unbounded storage.
# - 72 hours TTL: spans typical multi-day quota resets without retaining stale turns indefinitely.
# - 5 attempts: with exponential backoff, spans hours without infinite retry loops.
# - 2 replays per turn: drains backlogs smoothly without stalling live conversation turns.
# - 120s lease: matches curator request timeout for crash-safe lease reclamation.
DEFAULT_MAX_QUEUE_ITEMS = 64
DEFAULT_TTL_HOURS = 72
DEFAULT_MAX_ATTEMPTS = 5
DEFAULT_MAX_REPLAY_PER_TURN = 2
DEFAULT_LEASE_SECONDS = 120
DEFAULT_SEEN_TURNS_MAX = 512

MAX_USER_CHARS = 2500
MAX_ASSISTANT_CHARS = 1200
MAX_PREV_ASSISTANT_CHARS = 600
MAX_STEERING_TOTAL_CHARS = 4000
MAX_RECALLED_ITEMS = 20
MAX_RECALLED_CONTENT_CHARS = 400
MAX_REMINDER_MESSAGE_CHARS = 600

TRANSIENT_CURATOR_OUTCOMES = frozenset({
    "quota_exhausted",
    "timeout",
    "provider_unavailable",
})

_SKIP_AGENT_CONTEXTS = frozenset({"cron", "subagent", "flush", "skill_loop"})
_DATE_ONLY_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")

_DEFAULT_FOLLOWUP_RECHECK_HOURS: Dict[str, int] = {
    "commitment": 24,
    "task": 24,
    "recheck": 24,
    "reply": 48,
    "confirmation": 48,
    "delivery": 48,
    "repair": 72,
    "dependency": 72,
    "administrative": 72,
    "job_application": 120,
}

_FOLLOWUP_SCHEDULE_KEYS = (
    "check_at",
    "recheck_at",
    "due_at",
    "deadline",
    "start_at",
    "eta",
    "end_at",
)

RECOVERY_META_DEFAULTS: Tuple[Tuple[str, str], ...] = (
    ("recovery_backoff_until", ""),
    ("recovery_consecutive_failures", "0"),
    ("recovery_last_failure_outcome", ""),
    ("recovery_erasure_epoch", "0"),
    ("recovery_recovered_count", "0"),
    ("recovery_expired_count", "0"),
    ("recovery_rejected_count", "0"),
)


def clamp_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(minimum, min(maximum, parsed))


def clamp_recovery_max_items(value: Any) -> int:
    return clamp_int(value, default=DEFAULT_MAX_QUEUE_ITEMS, minimum=1, maximum=256)


def clamp_recovery_ttl_hours(value: Any) -> int:
    return clamp_int(value, default=DEFAULT_TTL_HOURS, minimum=1, maximum=168)


def clamp_recovery_max_attempts(value: Any) -> int:
    return clamp_int(value, default=DEFAULT_MAX_ATTEMPTS, minimum=1, maximum=10)


def clamp_recovery_max_replay_per_turn(value: Any) -> int:
    return clamp_int(value, default=DEFAULT_MAX_REPLAY_PER_TURN, minimum=1, maximum=8)


def parse_iso_utc(raw: Any) -> Optional[datetime]:
    """Parse an ISO 8601 timestamp into a timezone-aware UTC datetime, or None."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except (ValueError, TypeError, OverflowError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_backoff_seconds(outcome: str, consecutive_failures: int) -> int:
    """Compute bounded exponential backoff in seconds for transient curator outages."""
    n = max(1, int(consecutive_failures or 1))
    exp = min(n - 1, 5)
    if str(outcome or "").strip().lower() == "quota_exhausted":
        return min(3600, 300 * (2 ** exp))
    return min(1800, 60 * (2 ** exp))


def derive_turn_id(
    *,
    profile_id: str,
    session_id: str,
    user_id: str,
    verified_channel: Optional[str],
    host_message_id: str = "",
    turn_slot_key: str = "",
    observed_at_iso: str = "",
    user_text: str = "",
    steering_updates: Sequence[str] = (),
) -> str:
    """Derive a stable opaque turn identifier (never embeds user prose)."""
    clean_mid = str(host_message_id or "").strip()
    if clean_mid:
        raw = f"host:{profile_id}:{session_id}:{user_id}:{clean_mid}"
    else:
        u_hash = hashlib.sha256((user_text or "").encode("utf-8")).hexdigest()[:16]
        s_hash = hashlib.sha256("\n".join(str(s or "") for s in steering_updates).encode("utf-8")).hexdigest()[:16]
        raw = (
            f"det:{profile_id}:{session_id}:{user_id}:{verified_channel or ''}:"
            f"{turn_slot_key}:{observed_at_iso}:{u_hash}:{s_hash}"
        )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _serialize_recalled_items(items: Sequence[Any]) -> List[Dict[str, Any]]:
    from .hygiene import RecalledMemoryItem, sanitize_for_curator_fence, strip_injected_memory_blocks

    out: List[Dict[str, Any]] = []
    for raw_item in items:
        if len(out) >= MAX_RECALLED_ITEMS:
            break
        if isinstance(raw_item, RecalledMemoryItem):
            content = str(raw_item.content or "")
            entry: Dict[str, Any] = {
                "content": content,
                "status": str(raw_item.status or "active").strip().lower(),
                "slot_key": str(raw_item.slot_key or "").strip(),
                "memory_type": str(raw_item.memory_type or "").strip().lower(),
                "relation_type": str(raw_item.relation_type or "").strip().lower(),
                "structured_value": dict(raw_item.structured_value) if isinstance(raw_item.structured_value, Mapping) else None,
                "valid_until": str(raw_item.valid_until or "").strip(),
                "applicable_channel": (str(raw_item.applicable_channel or "").strip().lower() or None),
                "visibility": str(raw_item.visibility or "").strip().lower(),
                "provenance_source": str(raw_item.provenance_source or "").strip().lower(),
                "owner_user_id": str(raw_item.owner_user_id or "").strip(),
            }
        elif isinstance(raw_item, Mapping):
            entry = {
                "content": str(raw_item.get("content") or ""),
                "status": str(raw_item.get("status") or "active").strip().lower(),
                "slot_key": str(raw_item.get("slot_key") or "").strip(),
                "memory_type": str(raw_item.get("memory_type") or "").strip().lower(),
                "relation_type": str(raw_item.get("relation_type") or "").strip().lower(),
                "structured_value": dict(raw_item["structured_value"]) if isinstance(raw_item.get("structured_value"), Mapping) else None,
                "valid_until": str(raw_item.get("valid_until") or "").strip(),
                "applicable_channel": (str(raw_item.get("applicable_channel") or "").strip().lower() or None),
                "visibility": str(raw_item.get("visibility") or "").strip().lower(),
                "provenance_source": str(raw_item.get("provenance_source") or "").strip().lower(),
                "owner_user_id": str(raw_item.get("owner_user_id") or "").strip(),
            }
        else:
            continue
        clean_c, had_p = strip_private_blocks(entry["content"])
        if had_p:
            continue
        clean_c, _ = strip_injected_memory_blocks(clean_c)
        clean_c = sanitize_for_curator_fence(clean_c)[:MAX_RECALLED_CONTENT_CHARS].strip()
        if not clean_c:
            continue
        if contains_secret(clean_c) or contains_private_marker(clean_c):
            continue
        if entry["structured_value"] is not None:
            if payload_contains_secret(entry["structured_value"]) or payload_contains_private_marker(entry["structured_value"]):
                entry["structured_value"] = None
        entry["content"] = clean_c
        out.append(entry)
    return out


def deserialize_recalled_items(raw_json: str) -> List[Any]:
    from .hygiene import RecalledMemoryItem

    if not raw_json:
        return []
    try:
        rows = json.loads(raw_json)
    except (TypeError, ValueError):
        return []
    if not isinstance(rows, list):
        return []
    out: List[RecalledMemoryItem] = []
    for row in rows[:MAX_RECALLED_ITEMS]:
        if not isinstance(row, Mapping):
            continue
        content = str(row.get("content") or "").strip()
        if not content:
            continue
        sv = row.get("structured_value")
        out.append(RecalledMemoryItem(
            content=content,
            status=str(row.get("status") or "active").strip().lower(),
            slot_key=str(row.get("slot_key") or "").strip(),
            memory_type=str(row.get("memory_type") or "").strip().lower(),
            relation_type=str(row.get("relation_type") or "").strip().lower(),
            structured_value=dict(sv) if isinstance(sv, Mapping) else None,
            valid_until=str(row.get("valid_until") or "").strip(),
            applicable_channel=(str(row.get("applicable_channel") or "").strip().lower() or None),
            visibility=str(row.get("visibility") or "").strip().lower(),
            provenance_source=str(row.get("provenance_source") or "").strip().lower(),
            owner_user_id=str(row.get("owner_user_id") or "").strip(),
        ))
    return out


def _screen_text_field(raw: Any, *, max_chars: int) -> Tuple[str, bool, bool]:
    """Return ``(cleaned_text, had_private, has_secret)``."""
    from .hygiene import sanitize_for_curator_fence, strip_injected_memory_blocks

    text, had_priv = strip_private_blocks(str(raw or ""))
    text, _ = strip_injected_memory_blocks(text)
    text = sanitize_for_curator_fence(text).strip()
    if contains_secret(text) or contains_private_marker(text):
        return "", had_priv, True
    return text[:max_chars], had_priv, False


def build_recovery_payload(
    *,
    turn_id: str,
    profile_id: str,
    agent_identity: str = "primary",
    owner_user_id: str = "",
    actor_id: str = "",
    session_id: str = "",
    gateway_session_key: str = "",
    origin_channel: str = "",
    verified_channel: Optional[str] = None,
    agent_context: str = "primary",
    is_multiplexed: bool = False,
    default_scope: str = "global",
    share_owner_channels: bool = False,
    user_text: str = "",
    assistant_text: str = "",
    previous_assistant_text: str = "",
    steering_updates: Sequence[str] = (),
    verified_steering: bool = False,
    had_recall_signal: bool = False,
    recalled_contents: Sequence[Any] = (),
    scheduling_handled: bool = False,
    followup_handled: bool = False,
    reminder_ref: Optional[Mapping[str, Any]] = None,
    committed_schedule: Optional[Tuple[str, int]] = None,
    committed_followup: Optional[Tuple[str, int]] = None,
    observed_at: datetime,
    request_time: Optional[datetime] = None,
    last_error: str = "",
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Screen and compact a turn into a durable queue payload.

    Returns ``(payload, "")`` when eligible, or ``(None, reject_reason)``.
    Never includes raw ``messages`` transcripts.
    """
    eff_agent_ctx = str(agent_context or "primary").strip().lower()
    if not profile_id or eff_agent_ctx in _SKIP_AGENT_CONTEXTS:
        return None, "non_primary_context"
    if not str(turn_id or "").strip():
        return None, "missing_turn_id"

    clean_user, u_priv, u_sec = _screen_text_field(user_text, max_chars=MAX_USER_CHARS)
    if u_sec:
        return None, "secret_or_private_marker"

    clean_steers: List[str] = []
    s_priv = False
    steer_chars = 0
    for raw_s in steering_updates:
        cs, sp, ss = _screen_text_field(raw_s, max_chars=MAX_STEERING_TOTAL_CHARS)
        if ss:
            return None, "secret_or_private_marker"
        if sp:
            s_priv = True
        if cs:
            if steer_chars + len(cs) > MAX_STEERING_TOTAL_CHARS:
                remaining = MAX_STEERING_TOTAL_CHARS - steer_chars
                if remaining <= 0:
                    break
                cs = cs[:remaining]
            clean_steers.append(cs)
            steer_chars += len(cs)

    if not clean_user and not clean_steers:
        return None, "private_excluded" if (u_priv or s_priv) else "empty_content"

    clean_asst = ""
    if not (u_priv or s_priv):
        clean_asst, _a_priv, a_sec = _screen_text_field(assistant_text, max_chars=MAX_ASSISTANT_CHARS)
        if a_sec:
            return None, "secret_or_private_marker"

    clean_prev = ""
    if previous_assistant_text:
        cp, p_priv, p_sec = _screen_text_field(previous_assistant_text, max_chars=MAX_PREV_ASSISTANT_CHARS)
        if not p_priv and not p_sec:
            clean_prev = cp

    safe_reminder_ref: Optional[Dict[str, Any]] = None
    if reminder_ref is not None:
        fid = str(reminder_ref.get("fact_id") or "").strip()
        rev = reminder_ref.get("revision")
        additional = reminder_ref.get("additional_facts") or ()
        if additional or not fid or type(rev) is not int or rev < 1:
            return None, "unsupported_reminder_ref"
        rmsg, r_priv, r_sec = _screen_text_field(reminder_ref.get("message") or "", max_chars=MAX_REMINDER_MESSAGE_CHARS)
        if r_priv or r_sec:
            return None, "secret_or_private_marker"
        safe_reminder_ref = {"fact_id": fid, "revision": rev, "message": rmsg}

    safe_sched: Optional[List[Any]] = None
    if committed_schedule is not None and len(committed_schedule) == 2:
        sfid, srev = committed_schedule
        if isinstance(sfid, str) and sfid.strip() and type(srev) is int and srev >= 1:
            safe_sched = [sfid.strip(), srev]

    safe_fu: Optional[List[Any]] = None
    if committed_followup is not None and len(committed_followup) == 2:
        ffid, frev = committed_followup
        if isinstance(ffid, str) and ffid.strip() and type(frev) is int and frev >= 1:
            safe_fu = [ffid.strip(), frev]

    safe_recalled = _serialize_recalled_items(recalled_contents)

    obs_utc = observed_at.replace(tzinfo=timezone.utc) if observed_at.tzinfo is None else observed_at.astimezone(timezone.utc)
    req_utc = None
    if request_time is not None:
        req_utc = request_time.replace(tzinfo=timezone.utc) if request_time.tzinfo is None else request_time.astimezone(timezone.utc)

    payload: Dict[str, Any] = {
        "turn_id": str(turn_id).strip()[:64],
        "profile_id": str(profile_id),
        "agent_identity": str(agent_identity or "primary"),
        "owner_user_id": str(owner_user_id or "").strip(),
        "actor_id": str(actor_id or "").strip(),
        "session_id": str(session_id or "").strip(),
        "gateway_session_key": str(gateway_session_key or "").strip(),
        "origin_channel": str(origin_channel or "").strip().lower(),
        "verified_channel": (str(verified_channel).strip().lower() if verified_channel else None),
        "agent_context": eff_agent_ctx,
        "is_multiplexed": bool(is_multiplexed),
        "default_scope": str(default_scope or "global").strip().lower(),
        "share_owner_channels": bool(share_owner_channels),
        "user_text": clean_user,
        "assistant_text": clean_asst,
        "previous_assistant_text": clean_prev,
        "steering_updates": clean_steers,
        "verified_steering": bool(verified_steering and clean_steers),
        "had_recall_signal": bool(had_recall_signal),
        "recalled_contents": safe_recalled,
        "scheduling_handled": bool(scheduling_handled),
        "followup_handled": bool(followup_handled),
        "reminder_ref": safe_reminder_ref,
        "committed_schedule": safe_sched,
        "committed_followup": safe_fu,
        "observed_at": obs_utc.isoformat(),
        "request_time": req_utc.isoformat() if req_utc is not None else "",
        "last_error": str(last_error or "")[:64],
    }

    if payload_has_secret_or_private(payload):
        return None, "secret_or_private_marker"
    return payload, ""


def payload_has_secret_or_private(payload: Mapping[str, Any]) -> bool:
    """Verify no secret or ``<private>`` marker exists in any queued payload text field."""
    text_fields = (
        payload.get("user_text"),
        payload.get("assistant_text"),
        payload.get("previous_assistant_text"),
        payload.get("last_error"),
    )
    for val in text_fields:
        if val is None:
            continue
        s = str(val)
        if contains_secret(s) or contains_private_marker(s):
            return True
    steers = payload.get("steering_updates")
    if isinstance(steers, (list, tuple)):
        for st in steers:
            if contains_secret(str(st or "")) or contains_private_marker(str(st or "")):
                return True
    elif isinstance(steers, str) and steers:
        try:
            parsed_steers = json.loads(steers)
        except (TypeError, ValueError):
            return True
        if isinstance(parsed_steers, list):
            for st in parsed_steers:
                if contains_secret(str(st or "")) or contains_private_marker(str(st or "")):
                    return True
    for key in ("reminder_ref", "recalled_contents"):
        val = payload.get(key)
        if val is not None:
            if payload_contains_secret(val) or payload_contains_private_marker(val):
                return True
    return False


def is_delayed_followup_overdue(
    structured_value: Optional[Mapping[str, Any]],
    valid_until: Optional[str],
    *,
    replay_observed_at: datetime,
    replay_now: datetime,
    memory_type: str = "fact",
    relation_type: str = "",
) -> Tuple[bool, str]:
    """Return ``(True, reason)`` if a delayed replay would create an overdue or expired pending follow-up."""
    if not isinstance(structured_value, Mapping):
        return False, ""
    if not is_pending_tracked_followup(memory_type, relation_type, structured_value):
        return False, ""
    env = structured_value.get("followup_v1")
    if not isinstance(env, Mapping):
        return False, ""
    if canonical_status(env.get("status") or env.get("state")) in FOLLOWUP_RESOLVED:
        return False, ""

    now_utc = replay_now.replace(tzinfo=timezone.utc) if replay_now.tzinfo is None else replay_now.astimezone(timezone.utc)
    obs_utc = (
        replay_observed_at.replace(tzinfo=timezone.utc)
        if replay_observed_at.tzinfo is None
        else replay_observed_at.astimezone(timezone.utc)
    )

    if valid_until:
        vu_dt = parse_iso_utc(valid_until)
        if vu_dt is not None and vu_dt <= now_utc:
            return True, "delayed_replay_expired_fact"

    candidates: List[Any] = [env.get(k) for k in _FOLLOWUP_SCHEDULE_KEYS if env.get(k) is not None]
    ev = env.get("event")
    if isinstance(ev, Mapping):
        for k in ("start_at", "end_at"):
            if ev.get(k) is not None:
                candidates.append(ev.get(k))

    saw_explicit = False
    for raw_val in candidates:
        if not isinstance(raw_val, str) or not raw_val.strip():
            continue
        val = raw_val.strip()
        if _DATE_ONLY_RE.fullmatch(val):
            saw_explicit = True
            try:
                day = datetime.strptime(val, "%Y-%m-%d").date()
            except ValueError:
                continue
            if day < now_utc.date():
                return True, "delayed_replay_followup_overdue"
            continue
        dt = parse_iso_utc(val)
        if dt is not None:
            saw_explicit = True
            if dt <= now_utc:
                return True, "delayed_replay_followup_overdue"

    if not saw_explicit:
        category = str(env.get("category") or env.get("kind") or env.get("type") or "").strip().lower()
        hours = _DEFAULT_FOLLOWUP_RECHECK_HOURS.get(category, 24)
        if obs_utc + timedelta(hours=hours) <= now_utc:
            return True, "delayed_replay_followup_overdue"

    return False, ""


def init_recovery_schema(conn: sqlite3.Connection) -> None:
    """Create schema-v3 auxiliary recovery tables and default ``schema_meta`` entries."""
    for key, val in RECOVERY_META_DEFAULTS:
        conn.execute("INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)", (key, val))

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS curator_recovery_queue (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            turn_id                 TEXT NOT NULL,
            profile_id              TEXT NOT NULL,
            agent_identity          TEXT NOT NULL DEFAULT 'primary',
            owner_user_id           TEXT NOT NULL DEFAULT '',
            actor_id                TEXT NOT NULL DEFAULT '',
            session_id              TEXT NOT NULL DEFAULT '',
            gateway_session_key     TEXT NOT NULL DEFAULT '',
            origin_channel          TEXT NOT NULL DEFAULT '',
            verified_channel        TEXT,
            agent_context           TEXT NOT NULL DEFAULT 'primary',
            is_multiplexed          INTEGER NOT NULL DEFAULT 0,
            default_scope           TEXT NOT NULL DEFAULT 'global',
            share_owner_channels    INTEGER NOT NULL DEFAULT 0,
            user_text               TEXT NOT NULL DEFAULT '',
            assistant_text          TEXT NOT NULL DEFAULT '',
            previous_assistant_text TEXT NOT NULL DEFAULT '',
            steering_updates_json   TEXT NOT NULL DEFAULT '[]',
            verified_steering       INTEGER NOT NULL DEFAULT 0,
            had_recall_signal       INTEGER NOT NULL DEFAULT 0,
            recalled_contents_json  TEXT NOT NULL DEFAULT '[]',
            scheduling_handled      INTEGER NOT NULL DEFAULT 0,
            followup_handled        INTEGER NOT NULL DEFAULT 0,
            reminder_ref_json       TEXT,
            committed_schedule_json TEXT,
            committed_followup_json TEXT,
            observed_at             TEXT NOT NULL,
            request_time            TEXT NOT NULL DEFAULT '',
            enqueued_at             TEXT NOT NULL,
            expires_at              TEXT NOT NULL,
            next_retry_at           TEXT NOT NULL,
            enqueued_mutation_seq   INTEGER NOT NULL DEFAULT 0,
            enqueued_erasure_epoch  INTEGER NOT NULL DEFAULT 0,
            status                  TEXT NOT NULL DEFAULT 'pending',
            attempts                INTEGER NOT NULL DEFAULT 0,
            last_error              TEXT NOT NULL DEFAULT '',
            lease_token             TEXT NOT NULL DEFAULT '',
            lease_expires_at        TEXT NOT NULL DEFAULT '',
            UNIQUE(profile_id, turn_id)
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_recovery_queue_pick "
        "ON curator_recovery_queue(profile_id, status, next_retry_at, observed_at, id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_recovery_queue_owner "
        "ON curator_recovery_queue(profile_id, owner_user_id, observed_at)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS recovery_seen_turns (
            profile_id      TEXT NOT NULL,
            turn_id         TEXT NOT NULL,
            terminal_status TEXT NOT NULL,
            finished_at     TEXT NOT NULL,
            expires_at      TEXT NOT NULL,
            PRIMARY KEY (profile_id, turn_id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS fact_replay_chronology (
            fact_id     TEXT PRIMARY KEY,
            evidence_at TEXT NOT NULL
        )
        """
    )
