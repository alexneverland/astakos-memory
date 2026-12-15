"""Optional read-only correlation of a recent delivered Bridge reminder.

A receipt is context, not evidence that the owner completed anything. No
dependency on the Bridge package, no new model call, no journal writes.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import logging
import math
import re
import sqlite3
from typing import Any, Mapping, Optional, Sequence

from .authz import AccessContext
from .text_norm import contains_secret

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReminderReference:
    fact_id: str
    revision: int
    message: str
    unresolved: bool = False
    additional_facts: tuple[tuple[str, int], ...] = ()

    @property
    def bindings(self) -> tuple[tuple[str, int], ...]:
        return ((self.fact_id, self.revision), *self.additional_facts)


def _text(value: Any) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _adjacent_assistant_row(messages: Optional[Sequence[Mapping[str, Any]]],
                               user: str, assistant: str) -> Optional[Mapping[str, Any]]:
    """Only the immediately preceding plain assistant turn, anchored to this turn."""
    if not messages or not _text(user) or not _text(assistant):
        return None
    # No transcript search, tool output, quoted user text or cross-turn guessing.
    tail = messages[-32:]
    current = None
    for i in range(len(tail) - 1, -1, -1):
        row = tail[i]
        if not isinstance(row, Mapping):
            return None
        if row.get("role") == "user":
            current = i
            break
    if current is None or current == 0:
        return None
    if _text(tail[current].get("content")) != _text(user):
        return None
    previous = tail[current - 1]
    if not isinstance(previous, Mapping) or previous.get("role") != "assistant" or previous.get("tool_calls"):
        return None
    # The host can hand off the transcript either before or after appending the
    # final assistant row. If it contains a later plain assistant, require it
    # to be this turn's final answer rather than a different completed turn.
    final_rows = [r for r in tail[current + 1:] if isinstance(r, Mapping)
                  and r.get("role") == "assistant" and not r.get("tool_calls")]
    if final_rows and _text(final_rows[-1].get("content")) != _text(assistant):
        return None
    raw = previous.get("content")
    if not isinstance(raw, str) or not raw:
        return None
    return previous



def adjacent_assistant_message(messages: Optional[Sequence[Mapping[str, Any]]],
                               user: str, assistant: str) -> str:
    row = _adjacent_assistant_row(messages, user, assistant)
    raw = row.get("content") if row else None
    return _text(raw) if isinstance(raw, str) and len(raw) < 240 and not contains_secret(raw) else ""


# This is the Bridge transport's fixed envelope prefix, not a language/intent
# matcher. It identifies a possible reminder even when its receipt is stale.
BRIDGE_PREFIX = "Astakos · "
_RECEIPT_WINDOW_SECONDS = 5
# Bridge validates max_batch_size in 1..20. Read one extra to detect overflow.
_MAX_RECEIPT_BATCH = 20
# Companion uses a 120s delivery lease and a 120s transport timeout.
# Retain a conservative five-minute overlap for unfinished claims only;
# completed/uncertain historical receipts are never excluded by claim age.
_UNFINISHED_CLAIM_WINDOW_SECONDS = 300


def _unresolved(reason: str) -> ReminderReference:
    logger.info("Bridge reminder correlation deferred: %s", reason)
    return ReminderReference("", 0, "", unresolved=True)


def _durable_stamp(home: Path, ctx: AccessContext, row: Mapping[str, Any]) -> Optional[float]:
    """Recover a canonical timestamp by exact host message identity, never text search.

    Some host history projections omit or restamp metadata. The durable message
    UID is a host field, not user prose. Require the exact active, uncompacted
    assistant row in this session and the same normalized content.
    """
    uid = row.get("message_uid")
    if not isinstance(uid, str) or re.fullmatch(r"[a-fA-F0-9]{32}", uid) is None:
        return None
    db = home / "state.db"
    try:
        if not db.is_file() or db.resolve() != db.absolute():
            return None
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=0.25)) as conn:
            conn.execute("PRAGMA query_only=ON")
            rows = conn.execute(
                """SELECT content, timestamp, tool_calls FROM messages
                   WHERE session_id=? AND message_uid=? AND role='assistant'
                     AND active=1 AND compacted=0 LIMIT 2""",
                (ctx.session_id, uid),
            ).fetchall()
        if len(rows) != 1:
            return None
        content, stamp, calls = rows[0]
        if _text(content) != _text(row.get("content")) or calls not in (None, "", "[]"):
            return None
        return float(stamp) if type(stamp) in (int, float) and math.isfinite(stamp) else None
    except (OSError, sqlite3.Error, ValueError, TypeError, OverflowError):
        return None


def resolve_reminder_reference(home: Path, ctx: AccessContext, *,
                               actor: str, messages: Optional[Sequence[Mapping[str, Any]]],
                               user: str, assistant: str,
                               now: Optional[datetime] = None) -> Optional[ReminderReference]:
    """Fail closed on missing, stale, ambiguous, or differently scoped receipts.

    Require a host or exact durable-UID timestamp and one successful
    transport receipt (possibly multiple batch members) in its bounded
    window, plus the exact current receipt and summary. Recognized
    but unresolved reminders are distinct from absent context. This is not
    native Telegram reply-to identity. The owner link is checked by the host
    provider and the recipient and scoped fact are checked again.
    """
    parts = ctx.gateway_session_key.split(":", 4)
    if (not ctx.profile_id or not ctx.user_id or not ctx.session_id
            or ctx.verified_channel != "telegram" or ctx.origin_channel != "telegram"
            or len(parts) != 5 or parts[0] != "agent" or not parts[1]
            or parts[2:4] != ["telegram", "dm"]
            or not actor or actor != parts[4]):
        return None
    row = _adjacent_assistant_row(messages, user, assistant)
    if row is None or contains_secret(user) or contains_secret(assistant):
        return None
    message = _text(row.get("content"))
    recognized = message.startswith(BRIDGE_PREFIX)
    if not recognized:
        return None
    if contains_secret(message):
        return _unresolved("secret_screen")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        return _unresolved("clock_unverified")
    now = now.astimezone(timezone.utc)
    cutoff = now - timedelta(hours=24)
    stamp = row.get("timestamp")
    if stamp is None:
        stamp = _durable_stamp(home, ctx, row)
    observed = None
    if type(stamp) in (int, float):
        try:
            if math.isfinite(stamp):
                observed = datetime.fromtimestamp(stamp, timezone.utc)
        except (ValueError, OverflowError, OSError):
            pass
    if observed is None or not cutoff <= observed <= now:
        return _unresolved("timestamp_unverified")
    db = home / "plugin-data" / "astakos-followup-bridge" / "bridge.db"
    try:
        # Count historical attempts before considering current labels/bindings.
        # An older reminder whose latest summary has since changed must not be
        # silently associated with a newer item having the same text.
        if not db.is_file() or db.resolve() != db.absolute():
            return _unresolved("journal_unavailable")
        window = timedelta(seconds=_RECEIPT_WINDOW_SECONDS)
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=0.25)) as conn:
            conn.execute("PRAGMA query_only=ON")
            rows = conn.execute(
                """
                SELECT f.bound_fact_id, f.bound_revision, f.last_sent_fact_id,
                       f.last_sent_revision, f.status, f.last_sent_at_utc,
                       a.bound_fact_id, a.bound_revision, a.finished_at_utc,
                       a.status, a.message_id, f.last_sent_msg_id,
                       f.last_sent_summary, f.visibility, f.applicable_channel
                FROM followups f JOIN delivery_attempts a ON a.followup_id=f.id
                WHERE f.profile_id=? AND f.owner_user_id=?
                  AND f.delivery_channel='telegram' AND a.target_channel='telegram'
                  AND a.target_recipient=?
                  AND a.status IN ('sent','uncertain','uncertain_sent','claimed')
                  AND julianday(a.created_at_utc)<=julianday(?)
                  AND (julianday(a.finished_at_utc)>=julianday(?)
                       OR (a.finished_at_utc IS NULL
                           AND julianday(a.created_at_utc)>=julianday(?)))
                LIMIT 21
                """, (ctx.profile_id, ctx.user_id, "telegram:" + actor,
                      (observed + window).isoformat(), (observed - window).isoformat(),
                      (observed - timedelta(seconds=_UNFINISHED_CLAIM_WINDOW_SECONDS)).isoformat()),
            ).fetchall()
        if not rows or len(rows) > _MAX_RECEIPT_BATCH:
            return _unresolved("receipt_count")
        # Multiple journal rows are one delivery only when every row proves
        # the same successful transport receipt. Separate sends with matching
        # text, uncertain attempts and partial/stale batches remain ambiguous.
        receipt_id = rows[0][10]
        bindings = []
        for (fid, rev, sent_id, sent_rev, status, sent_at, attempt_id, attempt_rev,
             finished, attempt_status, message_id, latest_id, summary, visibility, channel) in rows:
            if (len(row["content"]) >= 240 or message != summary
                    or attempt_status != "sent" or not message_id
                    or message_id != latest_id or message_id != receipt_id
                    or not isinstance(fid, str) or not fid or type(rev) is not int or rev < 1
                    or status != "active" or fid != sent_id or fid != attempt_id
                    or rev != sent_rev or rev != attempt_rev or sent_at != finished
                    or visibility not in {"global", "user_private"} or channel not in {None, "telegram"}):
                return _unresolved("receipt_mismatch")
            sent = datetime.fromisoformat(sent_at)
            if sent.tzinfo is None or not cutoff <= sent <= now or abs(sent-observed)>window:
                return _unresolved("receipt_time_mismatch")
            if sent_at != rows[0][5] or any(existing == fid for existing, _ in bindings):
                return _unresolved("batch_mismatch")
            bindings.append((fid, rev))
        # Deterministic order, without assuming the SQL order is the message order.
        bindings.sort()
        fid, rev = bindings[0]
        return ReminderReference(fid, rev, message, additional_facts=tuple(bindings[1:]))
    except (OSError, sqlite3.Error, ValueError, TypeError, OverflowError):
        return _unresolved("journal_read_failed")
