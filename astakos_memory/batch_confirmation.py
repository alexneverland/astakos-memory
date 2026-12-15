"""Live-turn batch proposals and human approval, without auxiliary inference.

Only a linked Telegram DM's current durable transcript and the host's
in-turn form callback can authorize this path. The model never supplies the
receipt, owner identity, confirmation answer, or the displayed action text.
The card is ephemeral: no pending state survives a turn or process restart.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import json
import re
import sqlite3

from .batch_intent import exact_future_time, parse_batch_intent
from .followup import is_pending_tracked_followup, project_followup_for_shortlist
from .reminder_context import (
    BRIDGE_PREFIX, ReminderReference, _safe_profile_file, resolve_reminder_reference,
)
from .text_norm import contains_secret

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


def host_dm_matches(ctx, actor):
    """No process-environment fallback, no LLM-provided identity."""
    try:
        from gateway.session_context import bound_session_env
        value = bound_session_env
        return bool(ctx.is_primary_context and ctx.verified_channel == "telegram"
                    and ctx.origin_channel == "telegram" and actor
                    and ctx.gateway_session_key.split(":", 4)[-1] == actor
                    and value("HERMES_SESSION_PLATFORM") == "telegram"
                    and value("HERMES_SESSION_KEY") == ctx.gateway_session_key
                    and value("HERMES_SESSION_ACTOR_ID") == actor
                    and value("HERMES_SESSION_CHAT_ID") == actor
                    and value("HERMES_SESSION_CHAT_TYPE") in {"dm", "private"}
                    and value("HERMES_SESSION_ID") in {"", ctx.session_id}
                    and not value("HERMES_CRON_SESSION"))
    except (ImportError, AttributeError, TypeError):
        return False


def owner_link_matches(home, actor, owner):
    path = _safe_profile_file(home, "astakos_memory", "owner-links.json")
    try:
        if path is None or path.stat().st_size > 65536:
            return False
        return json.loads(path.read_text(encoding="utf-8"))["telegram"][actor] == owner
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _rows(home, ctx, *, after_user=False):
    """Read the exact durable session tail; no text search or adjacent-turn guess."""
    path = _safe_profile_file(home, "state.db")
    if path is None:
        return None
    cols = "id, role, content, timestamp, message_uid, tool_calls"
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
            user = conn.execute(f"SELECT {cols} FROM messages WHERE {where} AND role='user' ORDER BY id DESC LIMIT 1",
                                (ctx.session_id,)).fetchone()
            if user is None:
                return []
            prev = conn.execute(f"SELECT {cols} FROM messages WHERE {where} AND id<? ORDER BY id DESC LIMIT 1",
                                (ctx.session_id, user["id"])).fetchone()
            return [dict(prev), dict(user)] if prev is not None else []
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return None


def capture_batch_turn(home, ctx, actor, user, now=None):
    """The host calls on_turn_start before it persists this turn's user row."""
    if not host_dm_matches(ctx, actor) or not owner_link_matches(home, actor, ctx.user_id):
        return None
    rows = _rows(home, ctx)
    if not rows:
        return None
    prev = rows[0]
    content = prev.get("content")
    if prev.get("role") != "assistant" or not isinstance(content, str) or not content.startswith(BRIDGE_PREFIX):
        return None
    if not isinstance(user, str) or not user.strip() or len(user) > 4000 or contains_secret(user):
        return BatchTurn(ReminderReference("", 0, "", unresolved=True),
                         str(prev.get("message_uid") or ""), prev["id"], "", actor)
    ref = resolve_reminder_reference(home, ctx, actor=actor,
        messages=[prev, {"role": "user", "content": user}],
        user=user, assistant="Host pre-turn context", now=now)
    # A recognized unresolved receipt also suppresses direct memory mutations.
    if ref is None:
        ref = ReminderReference("", 0, "", unresolved=True)
    if not ref.unresolved and len(ref.bindings) == 1:
        return None
    return BatchTurn(ref, str(prev.get("message_uid") or ""), prev["id"], user, actor)


def recheck_batch_turn(home, ctx, turn, *, user_uid=None, now=None):
    """Bind the same prior assistant and current persisted user row on both sides of UI."""
    if (turn.reference.unresolved or not re.fullmatch(r"[a-fA-F0-9]{32}", turn.assistant_uid)
            or not host_dm_matches(ctx, turn.actor)
            or not owner_link_matches(home, turn.actor, ctx.user_id)):
        return None
    rows = _rows(home, ctx, after_user=True)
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


def prepare_proposal(store, reference, raw, user, ctx, now, *, clauses=None, max_ops=8):
    """Compile model fields into a fixed immutable proposal; no side effects."""
    if reference.unresolved or not 2 <= len(reference.bindings) <= 20 or len(reference.member_texts) != len(reference.bindings):
        return None
    decisions = parse_batch_intent(raw, user=user, member_count=len(reference.bindings),
                                   now=now, max_ops=max_ops, clause_texts=clauses)
    if not decisions:
        return None
    if clauses is not None and set(decisions) != set(clauses):
        return None
    facts = {}
    for fid, rev in reference.bindings:
        fact = store._active_fact_by_id(fid, ctx, now=now)
        if (fact is None or fact.get("owner_user_id") != ctx.user_id
                or fact.get("revision") != rev or fact.get("visibility") not in {"global", "user_private"}
                or fact.get("verification_state") != "user_confirmed"
                or not is_pending_tracked_followup(fact.get("memory_type"), fact.get("relation_type"), fact.get("structured_value"))):
            return None
        facts[fid] = fact
    changes = []
    lines = ["Astakos: confirm these exact reminder changes:"]
    for member, (action, check_at) in sorted(decisions.items()):
        fid, rev = reference.bindings[member - 1]
        prior = project_followup_for_shortlist(facts[fid]["structured_value"])
        if prior is None or prior.get("responsibility", "owner") != "owner":
            return None
        label = reference.member_texts[member - 1]
        if not isinstance(label, str) or not label or any(not c.isprintable() for c in label):
            return None
        if action == "reschedule":
            # Use the host's local zone on the actual requested date, not today's offset.
            local = datetime.fromisoformat(check_at).astimezone()
            detail = "Reschedule: " + local.isoformat(sep=" ", timespec="seconds") + " (local time)"
        else:
            detail = {"complete": "Mark completed", "cancel": "Cancel reminder"}[action]
        lines.append(label + "\n  " + detail)
        changes.append((member, fid, rev, prior["category"], prior["episode_key"], action, check_at))
    question = "\n\n".join(lines)
    if len(question) > 3000 or contains_secret(question):
        return None
    return Proposal(reference.bindings, tuple(changes), question)


def host_interrupted():
    try:
        from tools.context import is_interrupted
        return bool(is_interrupted())
    except ImportError:
        return True


def ask_human(proposal):
    """Use only the host's live bound form callback, not a model tool result.

    Hermes authenticates the native card response. Its callback currently
    returns the selected text, not the responder's transport actor. The
    plugin therefore relies on Hermes's DM/card and privileged host-viewer
    authorization contract, not a stronger independent callback signature.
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
        # The host adds an Other/free-text choice. It is a correction, not approval.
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


def commit_proposal(store, proposal, ctx, now):
    """A trusted caller invokes only after approval and fresh receipt/actor checks."""
    for change in proposal.changes:
        if change[5] == "reschedule" and exact_future_time(change[6], now) is None:
            return {"status": "rejected", "reason": "confirmation_time_passed", "ops_applied": 0}
    result = store.update_followup_lifecycles(proposal.updates(), ctx=ctx, now=now,
                                              expected_bindings=proposal.bindings)
    return {"ops_applied": 0, **result}
