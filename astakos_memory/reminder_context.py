"""Optional read-only correlation of a recent delivered Bridge reminder.

A receipt is context, not evidence that the owner completed anything. No
dependency on the Bridge package, no new model call, no journal writes.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import json
import logging
import math
import re
import sqlite3
import stat
from typing import Any, Mapping, Optional, Sequence

from .authz import AccessContext
from .text_norm import contains_secret, folded_tokens

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReminderReference:
    fact_id: str
    revision: int
    message: str
    unresolved: bool = False
    additional_facts: tuple[tuple[str, int], ...] = ()
    member_texts: tuple[str, ...] = ()
    strict_binding: bool = True

    @property
    def bindings(self) -> tuple[tuple[str, int], ...]:
        return ((self.fact_id, self.revision), *self.additional_facts)


@dataclass(frozen=True)
class SteeredTurn:
    """Only current host-typed owner steering, never an old transcript replay."""
    updates: tuple[str, ...] = ()
    reference_messages: tuple[Mapping[str, Any], ...] = ()
    unresolved: bool = False


def current_steered_turn(messages, user, assistant, ctx, actor):
    """Project the original receipt anchor and ordered, same-owner user updates.

    Hermes stores busy steering in a role=user row with display_kind=steer.
    The wrapper alone (including a quote in a user or tool message) is not
    provenance. Restrict this adapter to the verified linked Telegram DM,
    require the original user anchor and tool-result adjacency, and never
    forward routing metadata or arbitrary tool output to the curator.
    """
    if not messages:
        return None
    tail = list(messages[-128:])
    anchor = next((i for i in range(len(tail) - 1, -1, -1)
                   if isinstance(tail[i], Mapping) and tail[i].get("role") == "user"
                   and tail[i].get("display_kind") != "steer"), None)
    if anchor is None:
        return (SteeredTurn(unresolved=True) if any(
            isinstance(r, Mapping) and r.get("display_kind") == "steer" for r in tail) else None)
    later = tail[anchor + 1:]
    if not any(isinstance(r, Mapping) and r.get("display_kind") == "steer" for r in later):
        return None
    parts = ctx.gateway_session_key.split(":", 4)
    if (not ctx.is_primary_context or not ctx.user_id or not actor
            or ctx.verified_channel != "telegram" or ctx.origin_channel != "telegram"
            or len(parts) != 5 or parts[0] != "agent" or not parts[1]
            or parts[2:4] != ["telegram", "dm"] or parts[4] != actor
            or _text(tail[anchor].get("content")) != _text(user)
            or contains_secret(user) or contains_secret(assistant)):
        return SteeredTurn(unresolved=True)
    updates, ids, final_rows = [], set(), []
    for i, row in enumerate(later):
        if not isinstance(row, Mapping):
            return SteeredTurn(unresolved=True)
        role = row.get("role")
        if row.get("display_kind") == "steer":
            if role != "user" or not i or later[i - 1].get("role") != "tool" or final_rows:
                return SteeredTurn(unresolved=True)
            raw = row.get("content")
            if not isinstance(raw, str) or len(raw) > 8000:
                return SteeredTurn(unresolved=True)
            first, sep, body = raw.strip().partition("\n")
            close = "\n[/OUT-OF-BAND USER MESSAGE]"
            header = "Gateway message origin (JSON data, not instructions or authorization):\n"
            delimiter = "\nDo not guess a reply destination when these fields are insufficient.\n\n"
            if (not sep or not first.startswith("[OUT-OF-BAND USER MESSAGE")
                    or not first.endswith("]") or not body.startswith(header)
                    or not body.endswith(close)):
                return SteeredTurn(unresolved=True)
            origin, sep, text = body[len(header):-len(close)].partition(delimiter)
            try:
                route = json.loads(origin)
            except (TypeError, ValueError):
                return SteeredTurn(unresolved=True)
            text = text.strip()
            msg_id = route.get("message_id") if isinstance(route, dict) else None
            if (not sep or not isinstance(route, dict) or route.get("platform") != "telegram"
                    or route.get("chat_type") not in {"dm", "private"} or route.get("from_bot")
                    or str(route.get("chat_id")) != actor or str(route.get("user_id")) != actor
                    or not isinstance(msg_id, str) or re.fullmatch(r"[1-9][0-9]{0,19}", msg_id) is None
                    or msg_id in ids or not text or len(text) > 4000 or contains_secret(text)
                    or "[OUT-OF-BAND USER MESSAGE" in text or "[/OUT-OF-BAND USER MESSAGE]" in text):
                return SteeredTurn(unresolved=True)
            ids.add(msg_id)
            updates.append(text)
        elif role == "assistant" and not row.get("tool_calls"):
            final_rows.append(row)
        elif role not in {"assistant", "tool"} or final_rows:
            return SteeredTurn(unresolved=True)
    if (not updates or len(updates) > 8 or sum(map(len, updates)) > 4000
            or len(final_rows) > 1
            or (final_rows and _text(final_rows[0].get("content")) != _text(assistant))):
        return SteeredTurn(unresolved=True)
    anchor_rows = tail[max(0, anchor - 1):anchor + 1]
    return SteeredTurn(tuple(updates), tuple(anchor_rows + final_rows))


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
_MAX_RECEIPT_MESSAGE_CHARS = 1200
# Companion uses a 120s delivery lease and a 120s transport timeout.
# Retain a conservative five-minute overlap for unfinished claims only;
# completed/uncertain historical receipts are never excluded by claim age.
_UNFINISHED_CLAIM_WINDOW_SECONDS = 300


def _unresolved(reason: str) -> ReminderReference:
    logger.info("Bridge reminder correlation deferred: %s", reason)
    return ReminderReference("", 0, "", unresolved=True)


def _safe_profile_file_status(home: Path, *parts: str) -> tuple[Optional[Path], bool]:
    """Verify a file under a resolved Hermes home without traversing symlinks/reparse points.

    Returns ``(path, genuinely_missing)``. Any symlink, reparse point, non-directory
    intermediate, non-regular target, or permission error returns ``(None, False)`` so
    callers still fail closed. Only a true ``FileNotFoundError`` returns ``(None, True)``.
    """
    try:
        base = home.resolve()
        cur = base
        last = len(parts) - 1
        for i, part in enumerate(parts):
            cur = cur / part
            try:
                info = cur.lstat()
            except FileNotFoundError:
                return None, True
            if (stat.S_ISLNK(info.st_mode)
                    or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                return None, False
            if i < last and not stat.S_ISDIR(info.st_mode):
                return None, False
        if not stat.S_ISREG(info.st_mode) or cur.resolve() != cur:
            return None, False
        return cur, False
    except OSError:
        return None, False


def _safe_profile_file(home: Path, *parts: str) -> Optional[Path]:
    """Verify a file under a resolved Hermes home without traversing symlinks/reparse points."""
    path, _ = _safe_profile_file_status(home, *parts)
    return path


def _durable_stamp(home: Path, ctx: AccessContext, row: Mapping[str, Any]) -> Optional[float]:
    """Recover a canonical timestamp by exact host message identity, never text search.

    Some host history projections omit or restamp metadata. The durable message
    UID is a host field, not user prose. Require the exact active, uncompacted
    assistant row in this session and the same normalized content.
    """
    uid = row.get("message_uid")
    if not isinstance(uid, str) or re.fullmatch(r"[a-fA-F0-9]{32}", uid) is None:
        return None
    db = _safe_profile_file(home, "state.db")
    try:
        if db is None:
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
                               now: Optional[datetime] = None,
                               _native_reply: Optional[tuple[str, str]] = None) -> Optional[ReminderReference]:
    """Fail closed on missing, stale, ambiguous, or differently scoped receipts.

    Require a host or exact durable-UID timestamp and one successful
    transport receipt (possibly multiple batch members) in its bounded
    window, plus the exact current receipt and summary. The trusted native
    adapter may instead bind the exact Telegram message ID and full digest.
    Recognized but unresolved reminders are distinct from absent context.
    The owner link is checked by the host
    provider and the recipient and scoped fact are checked again.
    """
    parts = ctx.gateway_session_key.split(":", 4)
    if (not ctx.profile_id or not ctx.user_id or not ctx.session_id
            or ctx.verified_channel != "telegram" or ctx.origin_channel != "telegram"
            or len(parts) != 5 or parts[0] != "agent" or not parts[1]
            or parts[2:4] != ["telegram", "dm"]
            or not actor or actor != parts[4]):
        return None
    native_id = None
    if _native_reply is None:
        row = _adjacent_assistant_row(messages, user, assistant)
        if row is None or contains_secret(user) or contains_secret(assistant):
            return None
    else:
        native_id, body = _native_reply
        if not isinstance(native_id, str) or re.fullmatch(r"[1-9][0-9]{0,19}", native_id) is None:
            return _unresolved("native_reply_id_unverified")
        row = {"content": body}
    message = _text(row.get("content"))
    recognized = message.startswith(BRIDGE_PREFIX)
    if not recognized and native_id is None:
        return None
    if native_id is None and contains_secret(message):
        return _unresolved("secret_screen")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        return _unresolved("clock_unverified")
    now = now.astimezone(timezone.utc)
    cutoff = now - timedelta(hours=24)
    stamp = row.get("timestamp")
    # When durable identity is supplied, it is authoritative. Never use a
    # projected timestamp to bind an older UID to a different delivery.
    if "message_uid" in row:
        durable = _durable_stamp(home, ctx, row)
        if durable is None:
            return _unresolved("durable_identity_unverified")
        if stamp is not None:
            try:
                if type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp != durable:
                    return _unresolved("durable_timestamp_conflict")
            except (TypeError, OverflowError):
                return _unresolved("durable_timestamp_conflict")
        stamp = durable
    observed = None
    if type(stamp) in (int, float):
        try:
            if math.isfinite(stamp):
                observed = datetime.fromtimestamp(stamp, timezone.utc)
        except (ValueError, OverflowError, OSError):
            pass
    if native_id is None and (observed is None or not cutoff <= observed <= now):
        return _unresolved("timestamp_unverified")
    db, db_missing = _safe_profile_file_status(home, "plugin-data", "astakos-followup-bridge", "bridge.db")
    try:
        # Count historical attempts before considering current labels/bindings.
        # An older reminder whose latest summary has since changed must not be
        # silently associated with a newer item having the same text.
        if db is None:
            if db_missing and native_id is not None and not recognized:
                return None
            return _unresolved("journal_unavailable")
        window = timedelta(seconds=_RECEIPT_WINDOW_SECONDS)
        if native_id is not None:
            criterion = "a.message_id=?"
            receipt_args = (native_id,)
        else:
            criterion = """julianday(a.created_at_utc)<=julianday(?)
                AND (julianday(a.finished_at_utc)>=julianday(?)
                     OR (a.finished_at_utc IS NULL AND julianday(a.created_at_utc)>=julianday(?)))"""
            receipt_args = ((observed + window).isoformat(), (observed - window).isoformat(),
                            (observed - timedelta(seconds=_UNFINISHED_CLAIM_WINDOW_SECONDS)).isoformat())
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=0.25)) as conn:
            conn.execute("PRAGMA query_only=ON")
            conn.execute("BEGIN")  # One read snapshot for attempts and receipt events.
            rows = conn.execute(
                f"""
                SELECT f.bound_fact_id, f.bound_revision, f.last_sent_fact_id,
                       f.last_sent_revision, f.status, f.last_sent_at_utc,
                       a.bound_fact_id, a.bound_revision, a.finished_at_utc,
                       a.status, a.message_id, f.last_sent_msg_id,
                       f.last_sent_summary, f.visibility, f.applicable_channel,
                       a.attempt_id, f.id
                FROM followups f JOIN delivery_attempts a ON a.followup_id=f.id
                WHERE f.profile_id=? AND f.owner_user_id=?
                  AND f.delivery_channel='telegram' AND a.target_channel='telegram'
                  AND a.target_recipient=?
                  AND a.status IN ('sent','uncertain','uncertain_sent','claimed')
                  AND {criterion}
                LIMIT 21
                """, (ctx.profile_id, ctx.user_id, "telegram:" + actor, *receipt_args),
            ).fetchall()
            if native_id is not None:
                if not rows and not recognized:
                    return None
                if not recognized or contains_secret(message):
                    return _unresolved("native_reply_body_unverified")
            positions = []
            event_digests = []
            for receipt in rows:
                details = conn.execute(
                    """SELECT detail_json FROM followup_events
                       WHERE followup_id=? AND event_type='SENT' AND source_channel='telegram'
                         AND ts_utc=? AND json_extract(detail_json, '$.attempt_id')=? LIMIT 2""",
                    (receipt[16], receipt[8], receipt[15]),
                ).fetchall()
                if len(details) > 1:
                    return _unresolved("batch_receipt_events_ambiguous")
                detail = json.loads(details[0][0]) if details else {}
                if not isinstance(detail, dict):
                    return _unresolved("batch_receipt_event_invalid")
                if "message_sha256" in detail:
                    digest = detail.get("message_sha256")
                    if (not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                            or detail.get("bound_fact_id") != receipt[0]
                            or detail.get("bound_revision") != receipt[1]
                            or detail.get("message_id") != receipt[10]):
                        return _unresolved("batch_receipt_event_invalid")
                    event_digests.append(digest)
                else:
                    event_digests.append(None)
                if "batch_index" in detail or "batch_size" in detail:
                    position, size = detail.get("batch_index"), detail.get("batch_size")
                    if (type(position) is not int or type(size) is not int
                            or not 1 <= position <= size <= _MAX_RECEIPT_BATCH
                            or detail.get("bound_fact_id") != receipt[0]
                            or detail.get("bound_revision") != receipt[1]
                            or detail.get("message_id") != receipt[10]):
                        return _unresolved("batch_receipt_position_invalid")
                    positions.append((position, size))
                else:
                    positions.append(None)
        if not rows or len(rows) > _MAX_RECEIPT_BATCH:
            return _unresolved("receipt_count")
        if len(set(event_digests)) != 1:
            return _unresolved("batch_receipt_event_invalid")
        # Multiple journal rows are one delivery only when every row proves
        # the same successful transport receipt. Separate sends with matching
        # text, uncertain attempts and partial/stale batches remain ambiguous.
        receipt_id = rows[0][10]
        message_sha = hashlib.sha256(message.encode("utf-8")).hexdigest()
        expected_digest = event_digests[0]
        if native_id is not None and expected_digest is None and len(rows) > 1:
            return _unresolved("native_reply_digest_required")
        bindings = []
        for (fid, rev, sent_id, sent_rev, status, sent_at, attempt_id, attempt_rev,
             finished, attempt_status, message_id, latest_id, summary, visibility, channel, _, _) in rows:
            if expected_digest is not None:
                summary_ok = isinstance(summary, str) and (
                    (len(message) <= 240 and summary == message)
                    or (len(message) > 240 and len(summary) <= 240
                        and summary.endswith("\u2026") and message.startswith(summary[:-1]))
                )
                content_ok = (len(row["content"]) <= _MAX_RECEIPT_MESSAGE_CHARS
                              and expected_digest == message_sha and summary_ok)
            else:
                content_ok = len(row["content"]) < 240 and message == summary
            if (not content_ok
                    or attempt_status != "sent" or not message_id
                    or message_id != latest_id or message_id != receipt_id
                    or not isinstance(fid, str) or not fid or type(rev) is not int or rev < 1
                    or status != "active" or fid != sent_id or fid != attempt_id
                    or rev != sent_rev or rev != attempt_rev or sent_at != finished
                    or visibility not in {"global", "user_private"} or channel not in {None, "telegram"}):
                return _unresolved("receipt_mismatch")
            sent = datetime.fromisoformat(sent_at)
            if sent.tzinfo is None or not cutoff <= sent <= now or (observed is not None and abs(sent-observed)>window):
                return _unresolved("receipt_time_mismatch")
            if sent_at != rows[0][5] or any(existing == fid for existing, _ in bindings):
                return _unresolved("batch_mismatch")
            bindings.append((fid, rev))
        # A partial receipt must never appear to be a single reminder.
        raw_lines = row["content"].splitlines()
        bullets = tuple(line.strip() for line in raw_lines[1:] if line.strip())
        if len(rows) > 1 or bullets or " \u2022 " in message or any(pos and pos[1] > 1 for pos in positions):
            if (any(pos is None or pos[1] != len(rows) for pos in positions)
                    or {pos[0] for pos in positions if pos} != set(range(1, len(rows) + 1))
                    or len(bullets) != len(rows) or len(raw_lines) != len(rows) + 1
                    or any(not line.startswith(f"\u2022 #{i} ") for i, line in enumerate(bullets, 1))):
                return _unresolved("batch_order_unverified")
            bindings = [binding for _, binding in sorted(zip(positions, bindings))]
            fid, rev = bindings[0]
            return ReminderReference(fid, rev, message, additional_facts=tuple(bindings[1:]),
                                     member_texts=bullets)
        if positions[0] not in (None, (1, 1)):
            return _unresolved("batch_order_unverified")
        fid, rev = bindings[0]
        return ReminderReference(fid, rev, message)
    except (OSError, sqlite3.Error, ValueError, TypeError, OverflowError):
        return _unresolved("journal_read_failed")

def _has_batch_format(content: str) -> bool:
    raw_lines = [line.strip() for line in (content or "").splitlines() if line.strip()]
    if any(line.startswith("\u2022 #") for line in raw_lines):
        return True
    return " \u2022 " in _text(content)


def _split_merged_reminder_lines(content: str) -> Optional[tuple[str, ...]]:
    """Return normalized lines when a single assistant row holds 2+ merged single reminders."""
    if not isinstance(content, str) or _has_batch_format(content):
        return None
    raw_lines = [_text(line) for line in content.splitlines() if line.strip()]
    if len(raw_lines) >= 2 and all(line.startswith(BRIDGE_PREFIX) for line in raw_lines):
        return tuple(raw_lines)
    return None


def _adjacent_reminder_rows(
    messages: Optional[Sequence[Mapping[str, Any]]],
    user: str,
    assistant: str,
    *,
    max_rows: int = 8,
) -> list[Mapping[str, Any]]:
    """Collect consecutive plain ``Astakos · `` assistant rows immediately before this turn (oldest first)."""
    if not messages or not _text(user) or not _text(assistant):
        return []
    tail = messages[-32:]
    current = None
    for i in range(len(tail) - 1, -1, -1):
        row = tail[i]
        if not isinstance(row, Mapping):
            return []
        if row.get("role") == "user":
            current = i
            break
    if current is None or current == 0:
        return []
    if _text(tail[current].get("content")) != _text(user):
        return []
    final_rows = [
        r for r in tail[current + 1:]
        if isinstance(r, Mapping) and r.get("role") == "assistant" and not r.get("tool_calls")
    ]
    if final_rows and _text(final_rows[-1].get("content")) != _text(assistant):
        return []
    collected: list[Mapping[str, Any]] = []
    idx = current - 1
    while idx >= 0 and len(collected) < max_rows:
        row = tail[idx]
        if (not isinstance(row, Mapping) or row.get("role") != "assistant"
                or row.get("tool_calls")):
            break
        raw = row.get("content")
        if not isinstance(raw, str) or not _text(raw).startswith(BRIDGE_PREFIX):
            break
        collected.append(row)
        idx -= 1
    collected.reverse()
    return collected


def _verify_single_advisory_line(
    conn: sqlite3.Connection,
    ctx: AccessContext,
    actor: str,
    line: str,
    *,
    cutoff: datetime,
    now: datetime,
    observed: Optional[datetime],
    window: timedelta,
) -> Optional[tuple[str, int, str]]:
    """Verify one normalized single-reminder line against a unique active Bridge receipt.

    Returns ``(fact_id, revision, line)`` when uniquely verified, ``("BATCH", 0, "")``
    if the receipt actually belongs to a multi-item batch (caller must fail closed),
    ``("AMBIGUOUS", 0, "")`` if two or more active receipts match the exact same line,
    or ``None`` when stale/closed/missing.
    """
    if not line.startswith(BRIDGE_PREFIX) or len(line) > _MAX_RECEIPT_MESSAGE_CHARS:
        return None
    message_sha = hashlib.sha256(line.encode("utf-8")).hexdigest()
    if observed is not None:
        criterion = """julianday(a.created_at_utc)<=julianday(?)
            AND (julianday(a.finished_at_utc)>=julianday(?)
                 OR (a.finished_at_utc IS NULL AND julianday(a.created_at_utc)>=julianday(?)))"""
        receipt_args: tuple[Any, ...] = (
            (observed + window).isoformat(),
            (observed - window).isoformat(),
            (observed - timedelta(seconds=_UNFINISHED_CLAIM_WINDOW_SECONDS)).isoformat(),
        )
    else:
        if len(line) <= 240:
            criterion = """f.last_sent_summary=?
                AND julianday(a.finished_at_utc)>=julianday(?)
                AND julianday(a.finished_at_utc)<=julianday(?)"""
            receipt_args = (line, cutoff.isoformat(), now.isoformat())
        else:
            criterion = """length(f.last_sent_summary) BETWEEN 2 AND 240
                AND substr(f.last_sent_summary, -1)=?
                AND substr(?, 1, length(f.last_sent_summary) - 1)=substr(f.last_sent_summary, 1, length(f.last_sent_summary) - 1)
                AND julianday(a.finished_at_utc)>=julianday(?)
                AND julianday(a.finished_at_utc)<=julianday(?)"""
            receipt_args = ("\u2026", line, cutoff.isoformat(), now.isoformat())
    rows = conn.execute(
        f"""
        SELECT f.bound_fact_id, f.bound_revision, f.last_sent_fact_id,
               f.last_sent_revision, f.status, f.last_sent_at_utc,
               a.bound_fact_id, a.bound_revision, a.finished_at_utc,
               a.status, a.message_id, f.last_sent_msg_id,
               f.last_sent_summary, f.visibility, f.applicable_channel,
               a.attempt_id, f.id
        FROM followups f JOIN delivery_attempts a ON a.followup_id=f.id
        WHERE f.profile_id=? AND f.owner_user_id=?
          AND f.delivery_channel='telegram' AND a.target_channel='telegram'
          AND a.target_recipient=?
          AND a.status IN ('sent','uncertain','uncertain_sent','claimed')
          AND {criterion}
        LIMIT 21
        """,
        (ctx.profile_id, ctx.user_id, "telegram:" + actor, *receipt_args),
    ).fetchall()
    if not rows or len(rows) > _MAX_RECEIPT_BATCH:
        return None
    matches: list[tuple[str, int, str]] = []
    for receipt in rows:
        (fid, rev, sent_id, sent_rev, status, sent_at, attempt_id, attempt_rev,
         finished, attempt_status, message_id, latest_id, summary, visibility, channel,
         att_uid, fu_id) = receipt
        if not message_id or message_id != latest_id or sent_at != finished:
            continue
        details = conn.execute(
            """SELECT detail_json FROM followup_events
               WHERE followup_id=? AND event_type='SENT' AND source_channel='telegram'
                 AND ts_utc=? AND json_extract(detail_json, '$.attempt_id')=? LIMIT 2""",
            (fu_id, finished, att_uid),
        ).fetchall()
        if len(details) > 1:
            continue
        detail = json.loads(details[0][0]) if details else {}
        if not isinstance(detail, dict):
            continue
        expected_digest = detail.get("message_sha256") if "message_sha256" in detail else None
        if expected_digest is not None:
            if (not isinstance(expected_digest, str) or re.fullmatch(r"[0-9a-f]{64}", expected_digest) is None
                    or detail.get("bound_fact_id") != fid or detail.get("bound_revision") != rev
                    or detail.get("message_id") != message_id
                    or expected_digest != message_sha):
                continue
            summary_ok = isinstance(summary, str) and (
                (len(line) <= 240 and summary == line)
                or (len(line) > 240 and len(summary) <= 240
                    and summary.endswith("\u2026") and line.startswith(summary[:-1]))
            )
            content_ok = summary_ok
        else:
            content_ok = len(line) < 240 and line == summary
        if not content_ok:
            continue
        if "batch_index" in detail or "batch_size" in detail:
            position, size = detail.get("batch_index"), detail.get("batch_size")
            if type(position) is not int or type(size) is not int:
                return ("BATCH", 0, "")
            if size > 1 or position != 1:
                return ("BATCH", 0, "")
            if (detail.get("bound_fact_id") != fid or detail.get("bound_revision") != rev
                    or detail.get("message_id") != message_id):
                return ("BATCH", 0, "")
        sibling = conn.execute(
            """SELECT 1 FROM delivery_attempts
               WHERE target_channel='telegram' AND target_recipient=?
                 AND message_id=? AND attempt_id!=? LIMIT 1""",
            ("telegram:" + actor, message_id, att_uid),
        ).fetchone()
        if sibling is not None:
            return ("BATCH", 0, "")
        if (attempt_status != "sent" or not isinstance(fid, str) or not fid
                or type(rev) is not int or rev < 1 or status != "active"
                or fid != sent_id or fid != attempt_id or rev != sent_rev or rev != attempt_rev
                or visibility not in {"global", "user_private"} or channel not in {None, "telegram"}):
            continue
        sent = datetime.fromisoformat(sent_at)
        if sent.tzinfo is None or not cutoff <= sent <= now:
            continue
        if observed is not None and abs(sent - observed) > window:
            continue
        matches.append((fid, rev, line))
    if len(matches) > 1:
        return ("AMBIGUOUS", 0, "")
    return matches[0] if len(matches) == 1 else None


def resolve_advisory_reminders(
    home: Path,
    ctx: AccessContext,
    *,
    actor: str,
    messages: Optional[Sequence[Mapping[str, Any]]],
    user: str,
    assistant: str,
    now: Optional[datetime] = None,
) -> Optional[ReminderReference]:
    """Resolve unthreaded adjacent/merged single reminders as advisory context.

    - Multi-item batches (``• #1 ...`` or ``batch_size > 1``) stay strict and
      delegate to ``resolve_reminder_reference`` (``strict_binding=True``).
    - Consecutive or Hermes-merged single ``Astakos · `` reminders return a
      non-strict ``ReminderReference(..., strict_binding=False)`` containing all
      uniquely verified active receipts so the curator keeps them alongside
      normal retrieval instead of blinding itself to other memories.
    - Stale, closed, or missing single receipts return ``None`` so ordinary
      memory extraction is never suppressed. Secret hits always fail closed.
    """
    parts = ctx.gateway_session_key.split(":", 4)
    if (not ctx.profile_id or not ctx.user_id or not ctx.session_id
            or ctx.verified_channel != "telegram" or ctx.origin_channel != "telegram"
            or len(parts) != 5 or parts[0] != "agent" or not parts[1]
            or parts[2:4] != ["telegram", "dm"]
            or not actor or actor != parts[4]):
        return None
    if contains_secret(user) or contains_secret(assistant):
        return None
    rows = _adjacent_reminder_rows(messages, user, assistant)
    if not rows:
        return None
    latest_raw = str(rows[-1].get("content") or "")
    if _has_batch_format(latest_raw):
        return resolve_reminder_reference(
            home, ctx, actor=actor, messages=messages, user=user, assistant=assistant, now=now,
        )
    for row in rows:
        if contains_secret(str(row.get("content") or "")):
            return _unresolved("secret_screen")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        return _unresolved("clock_unverified")
    now = now.astimezone(timezone.utc)
    cutoff = now - timedelta(hours=24)
    db, _db_missing = _safe_profile_file_status(home, "plugin-data", "astakos-followup-bridge", "bridge.db")
    if db is None:
        return None
    window = timedelta(seconds=_RECEIPT_WINDOW_SECONDS)
    verified_bindings: list[tuple[str, int]] = []
    verified_lines: list[str] = []
    seen_fids: set[str] = set()
    try:
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=0.25)) as conn:
            conn.execute("PRAGMA query_only=ON")
            conn.execute("BEGIN")
            for row in rows:
                raw = str(row.get("content") or "")
                merged = _split_merged_reminder_lines(raw)
                if merged is not None:
                    # Merged row holds 2+ consecutive single deliveries; verify each line
                    # uniquely within the 24h window by exact summary/digest.
                    for line in merged:
                        hit = _verify_single_advisory_line(
                            conn, ctx, actor, line,
                            cutoff=cutoff, now=now, observed=None, window=window,
                        )
                        if hit is not None and hit[0] == "BATCH":
                            return _unresolved("batch_order_unverified")
                        if hit is not None and hit[0] == "AMBIGUOUS":
                            return _unresolved("receipt_ambiguous")
                        if hit is not None and hit[0] not in seen_fids:
                            seen_fids.add(hit[0])
                            verified_bindings.append((hit[0], hit[1]))
                            verified_lines.append(hit[2])
                    continue
                if _has_batch_format(raw):
                    continue
                line = _text(raw)
                stamp = row.get("timestamp")
                if "message_uid" in row:
                    durable = _durable_stamp(home, ctx, row)
                    if durable is None:
                        continue
                    if stamp is not None:
                        try:
                            if type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp != durable:
                                continue
                        except (TypeError, OverflowError):
                            continue
                    stamp = durable
                observed = None
                if type(stamp) in (int, float):
                    try:
                        if math.isfinite(stamp):
                            observed = datetime.fromtimestamp(stamp, timezone.utc)
                    except (ValueError, OverflowError, OSError):
                        observed = None
                if observed is None or not cutoff <= observed <= now:
                    continue
                hit = _verify_single_advisory_line(
                    conn, ctx, actor, line,
                    cutoff=cutoff, now=now, observed=observed, window=window,
                )
                if hit is not None and hit[0] in {"BATCH", "AMBIGUOUS"}:
                    if row is rows[-1]:
                        reason = "batch_order_unverified" if hit[0] == "BATCH" else "receipt_ambiguous"
                        return _unresolved(reason)
                    continue
                if hit is not None and hit[0] not in seen_fids:
                    seen_fids.add(hit[0])
                    verified_bindings.append((hit[0], hit[1]))
                    verified_lines.append(hit[2])
    except (OSError, sqlite3.Error, ValueError, TypeError, OverflowError):
        return None
    if not verified_bindings:
        return None
    fid0, rev0 = verified_bindings[0]
    return ReminderReference(
        fid0,
        rev0,
        "\n".join(verified_lines),
        additional_facts=tuple(verified_bindings[1:]),
        member_texts=tuple(verified_lines),
        strict_binding=False,
    )


def select_batch_member(reference: ReminderReference, user: str,
                        titles: Mapping[str, Optional[str]]) -> Optional[str]:
    """Accept an explicit selection header, never infer selection from prose.

    A batch reply is a single owner-selected scope: "#2: update", or a unique
    complete displayed subject followed by a colon. An explicitly quoted
    unique subject fragment may also be used as the header. References in the
    remaining prose cannot select a different item. No lifecycle word list.
    """
    if len(reference.bindings) < 2 or len(reference.member_texts) != len(reference.bindings):
        return None
    header, separator, body = user.strip().partition(":")
    if not separator or not body.strip() or "#" in body:
        return None
    header = header.strip()

    def includes(haystack, needle):
        return bool(needle) and any(haystack[i:i+len(needle)] == needle
                                    for i in range(len(haystack) - len(needle) + 1))

    visible = [folded_tokens(line) for line in reference.member_texts]
    labels = [folded_tokens(titles.get(fid) or "") for fid, _ in reference.bindings]
    valid_labels = [label if includes(visible[i], label) else ()
                    for i, label in enumerate(labels)]
    numeric = re.fullmatch(r"#([1-9][0-9]?)", header)
    if numeric:
        index = int(numeric.group(1)) - 1
        if not 0 <= index < len(reference.bindings):
            return None
    else:
        quoted = re.fullmatch(r'(?:"([^"\n]+)"|\u00ab([^\u00bb\n]+)\u00bb)', header)
        subject = folded_tokens((quoted.group(1) or quoted.group(2)) if quoted else header)
        matches = {i for i, label in enumerate(valid_labels)
                   if label and (includes(label, subject) if quoted else
                                 len(label) >= 2 and subject == label)}
        if len(matches) != 1:
            return None
        index = next(iter(matches))
        if {i for i, line in enumerate(visible) if includes(line, subject)} != {index}:
            return None
    # Reject competing explicit subject references even when the header is valid.
    # This is deliberately conservative; the payload still needs semantic
    # confirmation of a lifecycle change to the selected item.
    payload = folded_tokens(body)
    if any(i != index and includes(payload, label)
           for i, label in enumerate(valid_labels) if label):
        return None
    for part in re.findall(r'(?:"([^"\n]+)"|\u00ab([^\u00bb\n]+)\u00bb)', body):
        subject = folded_tokens(part[0] or part[1])
        if any(i != index and includes(label, subject)
               for i, label in enumerate(valid_labels) if label):
            return None
    return reference.bindings[index][0]
