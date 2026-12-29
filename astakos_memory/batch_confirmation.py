"""Live-turn batch proposals and human approval, without auxiliary inference.

Only a linked Telegram DM's current durable transcript and the host's
in-turn form callback can authorize this path. The model never supplies the
receipt, owner identity, confirmation answer, or the displayed action text.
The card is ephemeral: no pending state survives a turn or process restart.
"""
from __future__ import annotations

from contextlib import closing
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
import json
import re
import sqlite3
import unicodedata

from .batch_intent import exact_future_time, parse_batch_intent
from .followup import clean_notification_title, is_pending_tracked_followup, project_followup_for_shortlist
from .store import lifecycle_schedule_allowed
from .reminder_context import (
    BRIDGE_PREFIX, ReminderReference, _has_batch_format, _safe_profile_file,
    _split_merged_reminder_lines, resolve_advisory_reminders, resolve_reminder_reference,
)
from .text_norm import contains_private_marker, contains_secret, strip_private_blocks

_CONFIRM = "Confirm all"
_CANCEL = "Cancel"
_MAX_ROUNDS = 2
_CONFIRM_TTL_SECONDS = 300


@dataclass(frozen=True)
class BatchTurn:
    reference: ReminderReference
    assistant_uid: str
    assistant_id: int
    user: str
    actor: str
    native: tuple[str, str, str] | None = None  # inbound ID, reply-to ID, complete body
    evidence: str = ""

    @property
    def requires_confirmation(self):
        return self.reference.strict_binding and (
            self.reference.unresolved or len(self.reference.bindings) > 1
        )


# Shared by the Memory provider and Bridge through Hermes's provider-module loader.
# Each value is scoped to the current host turn, not to an agent argument or global session cache.
_write_policy = ContextVar("astakos_interactive_write_policy", default=None)
_schedule_commit = ContextVar("astakos_explicit_schedule_commit", default=None)


def clear_schedule_commit():
    # Tool execution may run in a copied context on a worker thread. The
    # per-turn box is allocated before that copy and shared only by this turn.
    _schedule_commit.set({})


def publish_schedule_commit(ctx, receipt):
    """Ephemeral tool-to-tool evidence, never authority from model arguments."""
    session_id, message_id = _host_session_id(), _host_turn_message_id()
    box = _schedule_commit.get()
    if box is not None and session_id == ctx.session_id and message_id:
        box["receipt"] = (ctx.profile_id, ctx.gateway_session_key, ctx.user_id,
                          session_id, message_id, receipt["id"], receipt["revision"])


def current_schedule_commit(profile_id, session_key, owner, fact_id, revision):
    session_id, message_id = _host_session_id(), _host_turn_message_id()
    return bool(session_id and message_id and type(revision) is int and
                (_schedule_commit.get() or {}).get("receipt") ==
                (profile_id, session_key, owner, session_id, message_id, fact_id, revision))



def turn_allows_ordinary_write(turn):
    return turn is None or not turn.requires_confirmation


def publish_turn_policy(ctx, turn, *, available):
    _write_policy.set((ctx.profile_id, ctx.gateway_session_key, ctx.user_id,
                       ctx.session_id, _host_turn_message_id(),
                       bool(available and turn_allows_ordinary_write(turn))))


def ordinary_write_allowed(profile_id, session_key, owner):
    session_id, message_id = _host_session_id(), _host_turn_message_id()
    return bool(session_id and message_id and _write_policy.get() ==
                (profile_id, session_key, owner, session_id, message_id, True))


def _host_session_id():
    return _host_value("HERMES_SESSION_ID")


def _host_message_id():
    return _host_value("HERMES_SESSION_MESSAGE_ID")


def _local_turn_event():
    """Return the attested non-internal local MessageEvent, None if unbound, or False if invalid."""
    try:
        from gateway.session_context import _SESSION_TURN_EVENT
        from gateway.platforms.event import MessageEvent
        event = _SESSION_TURN_EVENT.get()
    except ImportError:
        return None
    if event is None:
        return None
    try:
        plat = _host_value("HERMES_SESSION_PLATFORM")
        chat_id = _host_value("HERMES_SESSION_CHAT_ID")
        user_id = _host_value("HERMES_SESSION_USER_ID")
        actor_id = _host_value("HERMES_SESSION_ACTOR_ID")
        src = event.source
        if (not isinstance(event, MessageEvent)
                or getattr(event, "internal", False)
                or getattr(src, "is_bot", False)
                or getattr(src.platform, "value", "") != plat
                or src.chat_type not in {"dm", "private"}
                or not chat_id or str(src.chat_id) != chat_id
                or not user_id or str(src.user_id) != user_id or actor_id != user_id
                or not str(event.message_id or "").strip()):
            return False
        return event
    except AttributeError:
        return False


def _viewer_telegram_event(ctx, actor):
    """Return the attested non-internal Viewer MessageEvent inside a Telegram DM session.

    Hermes's ``prompt.submit`` path constructs ``MessageEvent(message_id=admission_id)``
    while keeping ``live.source.message_id`` at the last Telegram message ID. Validate
    ``viewer_turn`` strictly so unattested native mismatches still fail closed.
    """
    try:
        from gateway.session_context import _SESSION_TURN_EVENT
        from gateway.session_ingress import viewer_turn
        from gateway.platforms.event import MessageEvent
        live = viewer_turn.get()
        event = _SESSION_TURN_EVENT.get()
        if (live is None or getattr(live, "route", None) != ctx.gateway_session_key
                or not isinstance(event, MessageEvent)
                or getattr(event, "internal", False)
                or getattr(event, "reply_to_message_id", None)
                or getattr(event.source.platform, "value", "") != "telegram"
                or getattr(event.source, "chat_type", "") not in {"dm", "private"}
                or getattr(event.source, "is_bot", False)
                or str(event.source.chat_id) != actor
                or str(event.source.user_id) != actor
                or not str(event.message_id or "").strip()):
            return None
        return event
    except (ImportError, AttributeError):
        return None


def _viewer_turn_active():
    try:
        from gateway.session_ingress import viewer_turn
        return viewer_turn.get() is not None
    except ImportError:
        return False


def _host_turn_message_id():
    """Turn message ID; accepts attested MessageEvent.message_id on local/desktop DM or Viewer Telegram turns."""
    msg_id = _host_message_id()
    plat = _host_value("HERMES_SESSION_PLATFORM")
    if plat in {"local", "desktop"}:
        event = _local_turn_event()
        if event is False:
            return ""
        if msg_id:
            if event is not None and str(event.message_id or "") != msg_id:
                return ""
            return msg_id
        return str(event.message_id or "") if event is not None else ""
    if plat == "telegram":
        try:
            from gateway.session_context import _SESSION_TURN_EVENT
            from gateway.session_ingress import viewer_turn
            from gateway.platforms.event import MessageEvent
            live = viewer_turn.get()
            if live is not None:
                event = _SESSION_TURN_EVENT.get()
                session_key = _host_value("HERMES_SESSION_KEY")
                chat_id = _host_value("HERMES_SESSION_CHAT_ID")
                user_id = _host_value("HERMES_SESSION_USER_ID")
                actor_id = _host_value("HERMES_SESSION_ACTOR_ID")
                if (not session_key or getattr(live, "route", None) != session_key
                        or not isinstance(event, MessageEvent)
                        or getattr(event, "internal", False)
                        or getattr(event.source.platform, "value", "") != "telegram"
                        or getattr(event.source, "chat_type", "") not in {"dm", "private"}
                        or getattr(event.source, "is_bot", False)
                        or not chat_id or str(event.source.chat_id) != chat_id
                        or not user_id or str(event.source.user_id) != user_id
                        or actor_id != user_id
                        or not str(event.message_id or "").strip()):
                    return ""
                return str(event.message_id)
        except (ImportError, AttributeError):
            pass
    return msg_id


def _host_value(name):
    try:
        from gateway.session_context import bound_session_env
        return bound_session_env(name)
    except ImportError:
        return ""


def _native_event(actor):
    """Read the installed Hermes turn event. Never use message text to discover an ID.

    Hermes currently exposes the MessageEvent in this private ContextVar in the gateway worker.
    If no event can be attested, callers use the conservative unavailable-turn policy.
    """
    try:
        from gateway.session_context import _SESSION_TURN_EVENT
        from gateway.platforms.event import MessageEvent
        event = _SESSION_TURN_EVENT.get()
        if (isinstance(event, MessageEvent) and _host_message_id()
                and str(event.message_id or "") == _host_message_id()
                and str(event.source.chat_id) == actor and str(event.source.user_id) == actor
                and getattr(event.source.platform, "value", "") == "telegram"
                and not event.source.is_bot):
            return event
    except (ImportError, AttributeError):
        pass
    return None


@dataclass(frozen=True)
class Proposal:
    bindings: tuple[tuple[str, int], ...]
    # (member, fact id, revision, category, episode, action, UTC check_at)
    changes: tuple[tuple, ...]
    question: str

    def updates(self):
        rows = []
        for _, fid, rev, category, episode, action, check_at in self.changes:
            patch = {"category": category, "episode_key": episode,
                     "status": {"complete": "completed", "cancel": "cancelled",
                                "reschedule": "scheduled"}[action]}
            if action == "reschedule":
                patch.update(responsibility="owner", check_at=check_at)
            rows.append({"replaces_id": fid, "expected_revision": rev, "followup_patch": patch})
        return rows


def host_dm_matches(ctx, actor, *, channel="telegram"):
    """No process-environment fallback, no LLM-provided identity."""
    try:
        from gateway.session_context import bound_session_env
        value = bound_session_env
        parts = ctx.gateway_session_key.split(":", 4)
        if channel == "desktop":
            plat = value("HERMES_SESSION_PLATFORM")
            chat_id = value("HERMES_SESSION_CHAT_ID")
            route_ok = (parts[2] == "local" if plat == "local" else parts[2] in {"local", "desktop"}) if len(parts) == 5 else False
            return bool(
                ctx.is_primary_context and ctx.verified_channel == "desktop"
                and ctx.origin_channel == "desktop" and actor
                and plat in {"local", "desktop"} and chat_id
                and len(parts) == 5 and parts[0] == "agent" and parts[1]
                and route_ok and parts[3] == "dm" and parts[4] == chat_id
                and value("HERMES_SESSION_KEY") == ctx.gateway_session_key
                and value("HERMES_SESSION_ACTOR_ID") == actor
                and value("HERMES_SESSION_USER_ID") == actor
                and value("HERMES_SESSION_CHAT_TYPE") in {"dm", "private"}
                and value("HERMES_SESSION_ID") in {"", ctx.session_id}
                and not value("HERMES_CRON_SESSION")
                and _host_turn_message_id()
            )
        if not (ctx.is_primary_context and ctx.verified_channel == channel
                    and ctx.origin_channel == channel and actor
                    and len(parts) == 5 and parts[0] == "agent" and parts[1]
                    and parts[2] == channel and parts[3] == "dm"
                    and value("HERMES_SESSION_PLATFORM") == channel
                    and value("HERMES_SESSION_KEY") == ctx.gateway_session_key
                    and value("HERMES_SESSION_ACTOR_ID") == actor
                    and value("HERMES_SESSION_CHAT_ID") == actor
                    and value("HERMES_SESSION_CHAT_TYPE") in {"dm", "private"}
                    and value("HERMES_SESSION_ID") in {"", ctx.session_id}
                    and not value("HERMES_CRON_SESSION")):
            return False
        if channel != "whatsapp" or (actor.isascii() and actor.isdigit() and parts[4] == actor):
            return parts[4] == actor
        from gateway.session_context import _SESSION_TURN_EVENT
        from gateway.platforms.event import MessageEvent
        from gateway.session_identity import receiving_bridge_home
        from gateway.whatsapp_identity import canonical_whatsapp_identifier
        event = _SESSION_TURN_EVENT.get()
        return bool(isinstance(event, MessageEvent)
                    and _host_message_id() and str(event.message_id or "") == _host_message_id()
                    and getattr(event.source.platform, "value", "") == channel
                    and not event.source.is_bot
                    and event.source.chat_type == "dm"
                    and str(event.source.chat_id) == str(event.source.user_id) == actor
                    and parts[4] == canonical_whatsapp_identifier(actor, receiving_bridge_home(event.source)))
    except (ImportError, AttributeError, TypeError):
        return False


def owner_link_matches(home, actor, owner, *, channel="telegram"):
    path = _safe_profile_file(home, "astakos_memory", "owner-links.json")
    try:
        if path is None or path.stat().st_size > 65536:
            return False
        links = json.loads(path.read_text(encoding="utf-8"))
        mapped = links.get(channel, {}).get(actor)
        if mapped is None and channel == "desktop":
            mapped = links.get("local", {}).get(actor)
        return mapped == owner
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _rows(home, ctx, *, after_user=False, native=False, current_steer=False):
    """Read the exact durable session tail; no text search or adjacent-turn guess."""
    path = _safe_profile_file(home, "state.db")
    if path is None:
        return None
    cols = "id, role, content, timestamp, message_uid, tool_calls"
    if native:
        cols += ", platform_message_id"
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=.25)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only=ON")
            conn.execute("BEGIN")
            where = "session_id=? AND active=1 AND compacted=0"
            if not after_user:
                row = conn.execute(f"SELECT {cols} FROM messages WHERE {where} ORDER BY id DESC LIMIT 1",
                                   (ctx.session_id,)).fetchone()
                return [dict(row)] if row is not None else []
            # Only the post-turn caller that verified the current host-typed
            # same-owner steer may exclude steering rows. Interactive batch
            # approval retains the stricter latest-user fence.
            user_where = where + " AND role='user'"
            if current_steer:
                user_where += " AND (display_kind IS NULL OR display_kind!='steer')"
            user = conn.execute(f"SELECT {cols} FROM messages WHERE {user_where} ORDER BY id DESC LIMIT 1",
                                (ctx.session_id,)).fetchone()
            if user is None:
                return []
            if native:
                return [dict(user)]
            prev = conn.execute(f"SELECT {cols} FROM messages WHERE {where} AND id<? ORDER BY id DESC LIMIT 1",
                                (ctx.session_id, user["id"])).fetchone()
            return [dict(prev), dict(user)] if prev is not None else []
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return None


def _consecutive_rows(home, ctx, *, max_rows=8):
    """Read consecutive plain ``Astakos · `` assistant rows at the tail of ``state.db`` (oldest first)."""
    path = _safe_profile_file(home, "state.db")
    if path is None:
        return None
    cols = "id, role, content, timestamp, message_uid, tool_calls"
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=.25)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only=ON")
            where = "session_id=? AND active=1 AND compacted=0"
            tail = conn.execute(
                f"SELECT {cols} FROM messages WHERE {where} ORDER BY id DESC LIMIT ?",
                (ctx.session_id, max_rows),
            ).fetchall()
        out = []
        for raw in tail:
            row = dict(raw)
            content = row.get("content")
            if (row.get("role") != "assistant" or row.get("tool_calls") not in (None, "", "[]")
                    or not isinstance(content, str) or not " ".join(content.split()).startswith(BRIDGE_PREFIX)):
                break
            out.append(row)
        out.reverse()
        return out
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return None


def capture_batch_turn(home, ctx, actor, user, now=None):
    """The host calls on_turn_start before it persists this turn's user row."""
    if not host_dm_matches(ctx, actor):
        if not _host_message_id():
            return None
        return BatchTurn(ReminderReference("", 0, "", unresolved=True), "", 0, user, actor)
    if not owner_link_matches(home, actor, ctx.user_id):
        return BatchTurn(ReminderReference("", 0, "", unresolved=True), "", 0, user, actor)
    event = _native_event(actor)
    if event is not None and event.reply_to_message_id:
        body = event.reply_to_text if isinstance(event.reply_to_text, str) else ""
        reply_id = str(event.reply_to_message_id)
        evidence = event.text if isinstance(event.text, str) else ""
        clean_evidence, ev_priv = strip_private_blocks(evidence)
        clean_user, u_priv = strip_private_blocks(user)
        if (ev_priv and not clean_evidence.strip()) or (u_priv and not clean_user.strip()):
            return BatchTurn(ReminderReference("", 0, "", unresolved=True), "", 0, user, actor)
        ref = resolve_reminder_reference(home, ctx, actor=actor, messages=None,
            user="", assistant="", now=now, _native_reply=(reply_id, body))
        if ref is None:
            return None  # An explicit unrelated native reply supersedes transcript adjacency.
        if (not event.reply_to_is_own_message or not clean_evidence.strip() or len(evidence) > 4000
                or contains_secret(evidence) or contains_secret(user)):
            ref = ReminderReference("", 0, "", unresolved=True)
        return BatchTurn(ref, "", 0, user, actor, (_host_message_id(), reply_id, body), evidence)
    viewer_event = _viewer_telegram_event(ctx, actor) if event is None else None
    rows = _consecutive_rows(home, ctx)
    if rows is None or ((_host_message_id() or _viewer_turn_active()) and event is None and viewer_event is None):
        return BatchTurn(ReminderReference("", 0, "", unresolved=True), "", 0, user, actor)
    if not rows:
        return None
    prev = rows[-1]
    content = prev.get("content")
    if not isinstance(content, str) or not " ".join(content.split()).startswith(BRIDGE_PREFIX):
        return None
    if not isinstance(user, str) or not user.strip() or len(user) > 4000 or contains_secret(user):
        return BatchTurn(ReminderReference("", 0, "", unresolved=True),
                         str(prev.get("message_uid") or ""), prev["id"], "", actor)
    clean_user, user_had_private = strip_private_blocks(user)
    if user_had_private and not clean_user.strip():
        return BatchTurn(ReminderReference("", 0, "", unresolved=True),
                         str(prev.get("message_uid") or ""), prev["id"], "", actor)
    if _has_batch_format(content):
        ref = resolve_reminder_reference(home, ctx, actor=actor,
            messages=[prev, {"role": "user", "content": clean_user}],
            user=clean_user, assistant="Host pre-turn context", now=now)
        if ref is None:
            ref = ReminderReference("", 0, "", unresolved=True)
        return BatchTurn(ref, str(prev.get("message_uid") or ""), prev["id"], user, actor)
    ref = resolve_advisory_reminders(home, ctx, actor=actor,
        messages=[*rows, {"role": "user", "content": clean_user}],
        user=clean_user, assistant="Host pre-turn context", now=now)
    if ref is None:
        return None
    return BatchTurn(ref, str(prev.get("message_uid") or ""), prev["id"], user, actor)


def recheck_batch_turn(home, ctx, turn, *, user_uid=None, now=None, current_steer=False):
    """Bind the same prior assistant and current persisted user row on both sides of UI."""
    if (current_steer and turn.requires_confirmation):
        return None
    if (turn.reference.unresolved or (not turn.native and not re.fullmatch(r"[a-fA-F0-9]{32}", turn.assistant_uid))
            or not host_dm_matches(ctx, turn.actor)
            or not owner_link_matches(home, turn.actor, ctx.user_id)):
        return None
    if turn.native:
        inbound_id, reply_id, body = turn.native
        event = _native_event(turn.actor)
        if (event is None or not event.reply_to_is_own_message or _host_message_id() != inbound_id
                or str(event.reply_to_message_id or "") != reply_id or event.reply_to_text != body
                or event.text != turn.evidence):
            return None
        rows = _rows(home, ctx, after_user=True, native=True, current_steer=current_steer)
        current = rows[0] if rows else {}
        uid = current.get("message_uid")
        if (current.get("platform_message_id") != inbound_id or not isinstance(uid, str)
                or re.fullmatch(r"[a-fA-F0-9]{32}", uid) is None
                or (user_uid is not None and uid != user_uid)):
            return None
        ref = resolve_reminder_reference(home, ctx, actor=turn.actor, messages=None,
            user="", assistant="", now=now, _native_reply=(reply_id, body))
        return uid if ref == turn.reference else None
    if not turn.reference.strict_binding:
        rows = _rows(home, ctx, after_user=True, current_steer=current_steer)
        if not rows or len(rows) != 2:
            return None
        previous, current = rows
        uid = current.get("message_uid")
        if (previous.get("id") != turn.assistant_id or previous.get("message_uid") != turn.assistant_uid
                or current.get("role") != "user" or not isinstance(uid, str)
                or not re.fullmatch(r"[a-fA-F0-9]{32}", uid)
                or (user_uid is not None and uid != user_uid)
                or current.get("content") != turn.user):
            return None
        return uid
    rows = _rows(home, ctx, after_user=True, current_steer=current_steer)
    if not rows or len(rows) != 2:
        return None
    previous, current = rows
    uid = current.get("message_uid")
    if (previous.get("id") != turn.assistant_id or previous.get("message_uid") != turn.assistant_uid
            or current.get("role") != "user" or not isinstance(uid, str)
            or not re.fullmatch(r"[a-fA-F0-9]{32}", uid)
            or (user_uid is not None and uid != user_uid)
            or current.get("content") != turn.user):
        return None
    ref = resolve_reminder_reference(home, ctx, actor=turn.actor, messages=rows,
        user=turn.user, assistant="Host pre-turn context", now=now)
    return uid if ref == turn.reference else None


def verified_batch_facts(store, reference, ctx, now):
    facts = {}
    for fid, rev in reference.bindings:
        fact = store._active_fact_by_id(fid, ctx, now=now)
        if (fact is None or fact.get("owner_user_id") != ctx.user_id
                or fact.get("revision") != rev or fact.get("visibility") not in {"global", "user_private"}
                or fact.get("verification_state") != "user_confirmed"
                or not is_pending_tracked_followup(fact.get("memory_type"), fact.get("relation_type"), fact.get("structured_value"))):
            return None
        facts[fid] = fact
    return facts


def confirmation_subjects(facts):
    subjects = {}
    for fid, fact in facts.items():
        prior = project_followup_for_shortlist(fact["structured_value"]) or {}
        title = clean_notification_title(prior.get("notification_title")) or clean_notification_title(fact.get("entity"))
        if title:
            key = "".join(c for c in unicodedata.normalize("NFKC", title).casefold() if c.isalnum())
            subjects[fid] = (title, key)
    return {fid: title for fid, (title, key) in subjects.items()
            if key and sum(other == key for _, other in subjects.values()) == 1}


def prepare_proposal(store, reference, raw, user, ctx, now, *, clauses=None, max_ops=8):
    """Compile model fields into a fixed immutable proposal; no side effects."""
    if reference.unresolved or not 2 <= len(reference.bindings) <= 20 or len(reference.member_texts) != len(reference.bindings):
        return None
    clean_user, user_had_private = strip_private_blocks(user)
    if user_had_private and not clean_user.strip():
        return None
    clean_clauses = None
    if clauses is not None:
        clean_clauses = {}
        for member, clause_text in clauses.items():
            cleaned_c, c_priv = strip_private_blocks(clause_text)
            if c_priv and not cleaned_c.strip():
                continue
            clean_clauses[member] = cleaned_c
        if not clean_clauses:
            return None
    decisions = parse_batch_intent(raw, user=clean_user, member_count=len(reference.bindings),
                                   now=now, max_ops=max_ops, clause_texts=clean_clauses)
    if not decisions:
        return None
    if clean_clauses is not None and set(decisions) != set(clean_clauses):
        return None
    facts = verified_batch_facts(store, reference, ctx, now)
    if facts is None:
        return None
    subjects = confirmation_subjects(facts)
    changes = []
    lines = ["Astakos: confirm these exact reminder changes:"]
    for member, (action, check_at) in sorted(decisions.items()):
        fid, rev = reference.bindings[member - 1]
        prior = project_followup_for_shortlist(facts[fid]["structured_value"])
        if prior is None or prior.get("responsibility", "owner") != "owner":
            return None
        title = subjects.get(fid)
        if not title:
            return None
        label = f"#{member}: {title}"
        if action == "reschedule":
            if not lifecycle_schedule_allowed(facts[fid], check_at, now):
                return None
            # Use the host's local zone on the actual requested date, not today's offset.
            local = datetime.fromisoformat(check_at).astimezone()
            detail = "Reschedule: " + local.isoformat(sep=" ", timespec="seconds") + " (local time)"
        else:
            detail = {"complete": "Mark completed", "cancel": "Cancel reminder"}[action]
        lines.append(label + "\n  " + detail)
        changes.append((member, fid, rev, prior["category"], prior["episode_key"], action, check_at))
    question = "\n\n".join(lines)
    if len(question) > 3000 or contains_secret(question) or contains_private_marker(question):
        return None
    return Proposal(reference.bindings, tuple(changes), question)


def host_interrupted():
    try:
        from tools.context import is_interrupted
        return bool(is_interrupted())
    except ImportError:
        return True


def ask_human(proposal, ctx, actor):
    """Trust the native in-turn Hermes form authorization, not model input.

    The host may authorize an attached viewer as well as a Telegram responder.
    Its text-only result does not attest the individual responder or input kind.
    """
    try:
        from tools.mcp.elicitation import current_form_asker
        from tools.context import is_interrupted
        from agent.redact import redact_approval_display
        from approval.human_input_hooks import human_input_request
        asker = current_form_asker()
        if asker is None or is_interrupted():
            return "unavailable", ""
        if redact_approval_display(proposal.question, prose=True) != proposal.question:
            return "unavailable", ""
        choices = [_CANCEL, _CONFIRM]
        questions = [{"qid": "q0", "question": proposal.question, "choices": choices,
                      "choices_offered": choices, "multi_select": False}]
        with human_input_request("clarify", prompt=proposal.question) as human:
            reply = asker(questions)
            human.outcome = str(reply.get("outcome") or "") if isinstance(reply, dict) else "error"
        if is_interrupted() or not isinstance(reply, dict) or reply.get("outcome") != "submitted":
            return "cancelled", ""
        answers = reply.get("answers")
        if not isinstance(answers, dict) or set(answers) != {"q0"}:
            return "cancelled", ""
        response = answers["q0"]
        if response == _CONFIRM:
            return "approved", ""
        if response == _CANCEL:
            return "cancelled", ""
        if isinstance(response, str) and response.strip() and len(response) <= 4000 and not contains_secret(response):
            return "correction", response
        return "cancelled", ""
    except Exception:
        return "unavailable", ""


def commit_proposal(store, proposal, ctx, now, *, expires):
    """A trusted caller invokes only after approval and fresh receipt/actor checks."""
    for change in proposal.changes:
        if change[5] == "reschedule" and exact_future_time(change[6], now) is None:
            return {"status": "rejected", "reason": "confirmation_time_passed", "ops_applied": 0}
    result = store.update_followup_lifecycles(proposal.updates(), ctx=ctx, now=now,
                                              expected_bindings=proposal.bindings,
                                              confirmation_deadline=expires, interrupted=host_interrupted)
    return {"ops_applied": 0, **result, "delivery_enrollment": "not_verified"}
