"""Optional read-only correlation of a recent delivered Bridge reminder.

A receipt is context, not evidence that the owner completed anything. No
dependency on the Bridge package, no new model call, no journal writes.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Optional, Sequence

from .authz import AccessContext
from .text_norm import contains_secret


@dataclass(frozen=True)
class ReminderReference:
    fact_id: str
    revision: int
    message: str


def _text(value: Any) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def adjacent_assistant_message(messages: Optional[Sequence[Mapping[str, Any]]],
                               user: str, assistant: str) -> str:
    """Only the immediately preceding plain assistant turn, anchored to this turn."""
    if not messages or not _text(user) or not _text(assistant):
        return ""
    # No transcript search, tool output, quoted user text or cross-turn guessing.
    tail = messages[-32:]
    current = None
    for i in range(len(tail) - 1, -1, -1):
        row = tail[i]
        if not isinstance(row, Mapping):
            return ""
        if row.get("role") == "user":
            current = i
            break
    if current is None or current == 0:
        return ""
    if _text(tail[current].get("content")) != _text(user):
        return ""
    previous = tail[current - 1]
    if not isinstance(previous, Mapping) or previous.get("role") != "assistant" or previous.get("tool_calls"):
        return ""
    # The host can hand off the transcript either before or after appending the
    # final assistant row. If it contains a later plain assistant, require it
    # to be this turn's final answer rather than a different completed turn.
    final_rows = [r for r in tail[current + 1:] if isinstance(r, Mapping)
                  and r.get("role") == "assistant" and not r.get("tool_calls")]
    if final_rows and _text(final_rows[-1].get("content")) != _text(assistant):
        return ""
    raw = previous.get("content")
    if not isinstance(raw, str) or not raw or len(raw) >= 240 or contains_secret(raw):
        return ""
    return _text(raw)


def resolve_reminder_reference(home: Path, ctx: AccessContext, *,
                               actor: str, messages: Optional[Sequence[Mapping[str, Any]]],
                               user: str, assistant: str,
                               now: Optional[datetime] = None) -> Optional[ReminderReference]:
    """Fail closed on missing, stale, ambiguous, or differently scoped receipts.

    Current bridge journal stores a bounded 240-character summary. Only a
    short exact previous message can be matched; truncated/long/batched
    receipts are deliberately not inferred. The owner link is checked by the
    provider before calling; recipient and scoped fact are checked again.
    """
    parts = ctx.gateway_session_key.split(":", 4)
    if (not ctx.profile_id or not ctx.user_id or not ctx.session_id
            or ctx.verified_channel != "telegram" or ctx.origin_channel != "telegram"
            or len(parts) != 5 or parts[0] != "agent" or not parts[1]
            or parts[2:4] != ["telegram", "dm"]
            or not actor or actor != parts[4]):
        return None
    message = adjacent_assistant_message(messages, user, assistant)
    if not message or len(message) >= 240 or contains_secret(user) or contains_secret(assistant):
        return None
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        return None
    now = now.astimezone(timezone.utc)
    cutoff = now - timedelta(hours=24)
    db = home / "plugin-data" / "astakos-followup-bridge" / "bridge.db"
    try:
        # Never create an absent database or follow an external redirected file.
        if not db.is_file() or db.resolve() != db.absolute():
            return None
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=0.25)) as conn:
            conn.execute("PRAGMA query_only=ON")
            # Match the durable receipt and the same exact owner/DM. Count
            # every matching item (including closed ones) to reject ambiguity.
            rows = conn.execute(
                """
                SELECT f.bound_fact_id, f.bound_revision, f.last_sent_fact_id,
                       f.last_sent_revision, f.status, f.last_sent_at_utc,
                       a.bound_fact_id, a.bound_revision, a.finished_at_utc
                FROM followups f JOIN delivery_attempts a ON a.followup_id=f.id
                WHERE f.profile_id=? AND f.owner_user_id=?
                  AND f.delivery_channel='telegram' AND a.target_channel='telegram'
                  AND a.target_recipient=? AND f.visibility IN ('global','user_private')
                  AND (f.applicable_channel IS NULL OR f.applicable_channel='telegram')
                  AND f.last_sent_summary=? AND a.status='sent'
                  AND a.message_id=f.last_sent_msg_id AND f.last_sent_msg_id<>''
                  AND f.last_sent_at_utc>=? AND f.last_sent_at_utc<=?
                LIMIT 2
                """, (ctx.profile_id, ctx.user_id, "telegram:" + actor,
                      message, cutoff.isoformat(), now.isoformat()),
            ).fetchall()
        if len(rows) != 1:
            return None
        fid, rev, sent_id, sent_rev, status, sent_at, attempt_id, attempt_rev, finished = rows[0]
        if (not isinstance(fid, str) or not fid or type(rev) is not int or rev < 1
                or status != "active" or fid != sent_id or fid != attempt_id
                or rev != sent_rev or rev != attempt_rev or sent_at != finished):
            return None
        sent = datetime.fromisoformat(sent_at)
        if sent.tzinfo is None or not cutoff <= sent <= now:
            return None
        return ReminderReference(fid, rev, message)
    except (OSError, sqlite3.Error, ValueError, TypeError, OverflowError):
        return None
