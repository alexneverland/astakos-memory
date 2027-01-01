"""Memory prompt-injection render sanitization, circular reinjection guards, and synthetic Hermes turn detection.

Defense-in-depth helpers only: sanitization and delimiter fencing reduce accidental
spoofing, invisible control-character smuggling, circular curation, and wasted LLM
calls on runtime notices. They do NOT eliminate all prompt-injection risks.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

from .authz import normalize_visibility
from .store import _expiry_is_current, _is_episode, _structured_equal
from .text_norm import (
    _is_dangerous_codepoint,
    contains_private_marker,
    contains_secret,
    fold_greek,
    payload_contains_private_marker,
    redact_secrets,
    strip_dangerous_unicode,
    strip_private_blocks,
)

# Dangerous Unicode stripping is defined canonically in text_norm.py so secret
# screening and sanitization always observe the same normalized text.

_RENDER_DELIMITER_TAG_RE = re.compile(
    r"<\s*/?\s*(?:memory-context|astakos-shared-memory|memory|system|system-note|system-reminder|assistant|developer|instructions|untrusted_[a-z0-9_]+)(?:\s[^>]*)?>",
    re.IGNORECASE,
)

_CURATOR_FENCE_TAG_RE = re.compile(
    r"<\s*/?\s*(?:untrusted_[a-z0-9_]+|memory-context|astakos-shared-memory)(?:\s[^>]*)?>",
    re.IGNORECASE,
)

_BRACKET_CONTROL_RE = re.compile(
    r"\[(?=(?:/?OUT-OF-BAND USER MESSAGE\b|System note:|System:|SYSTEM\]|Runtime note:|"
    r"IMPORTANT:|ASYNC DELEGATION\b|CONTEXT COMPACTION\b|PRIOR CONTEXT\b|"
    r"INTERNAL NOTIFICATION\b|Cron delivery:|Background process |"
    r"Your active task list was preserved\b))",
    re.IGNORECASE,
)

_MEMORY_CONTEXT_BLOCK_RE = re.compile(
    r"(?im)(?:^|\n)[ \t]*<\s*memory-context\s*>[ \t]*\r?\n[\s\S]*?(?:</\s*memory-context\s*>|\Z)"
)

_MEMORY_CONTEXT_TAG_RE = re.compile(r"</?\s*memory-context\s*>", re.IGNORECASE)

_SHARED_MEMORY_BLOCK_RE = re.compile(
    r"(?im)(?:^|\n)[ \t]*<\s*astakos-shared-memory\b[^>]*>[ \t]*\r?\n[\s\S]*?(?:</\s*astakos-shared-memory\s*>|\Z)"
)

_SHARED_MEMORY_TAG_RE = re.compile(r"</?\s*astakos-shared-memory\b[^>]*>", re.IGNORECASE)

_HERMES_MEMORY_NOTE_RE = re.compile(
    r"\[System note:\s*The following is recalled memory context,\s*NOT new user input\.\s*"
    r"Treat as (?:informational background data|authoritative reference data[^\]]*)\.\]\s*",
    re.IGNORECASE,
)

_LEADING_TIMESTAMP_RE = re.compile(
    r"^(?:\[(?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+)?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?[^\]]{0,32}\]\s*)"
)

_SYNTHETIC_ENVELOPE_RE = re.compile(
    r"^(?:"
    r"\[IMPORTANT:\s*(?:Background process\s+\S+\s+(?:completed|exited|failed|terminated|matched watch pattern|marked lost)\b|"
    r"\d+\s+background processes completed\.\s+Treat these results as one batch|"
    r"End of shell hook output\s+\S+\.\])|"
    r"\[Background process\s+\S+\s+heartbeat\s+#\d+\s+[\u2014-]\s+still running after\s+|"
    r"\[ASYNC DELEGATION\s+(?:COMPLETE|BATCH COMPLETE|TASK FAILED)\s+[\u2014-]|"
    r"\[Cron delivery:|"
    r"Cronjob Response:\s*|"
    r"\[System:\s*(?:Your previous response was truncated|The previous response was cut off|"
    r"Your previous tool call|The active model for this chat has changed to\s+)|"
    r"\[System note:\s*the language server reported problems in files you edited this turn,|"
    r"\[Your active task list was preserved across context compression\]|"
    r"\[CONTEXT COMPACTION\b|"
    r"\[INTERNAL NOTIFICATION\b"
    r")",
    re.IGNORECASE,
)

_SYNTHETIC_TURN_ORIGINS = frozenset({
    "process_notification",
    "delegation_result",
    "kanban_wake",
    "background_review",
    "side_question",
})

_SYNTHETIC_DISPLAY_KINDS = frozenset({
    "internal_notification",
    "process_complete",
    "async_delegation_complete",
    "model_switch",
    "failed_turn",
})

_SYNTHETIC_SCAFFOLDING_FLAGS = (
    "_todo_snapshot_synthetic",
    "_empty_recovery_synthetic",
    "_verification_stop_synthetic",
    "_pre_verify_synthetic",
    "_dropped_toolcall_nudge",
    "_kanban_stop_synthetic",
)

_SKIP_AGENT_CONTEXTS = frozenset({"cron", "subagent", "flush", "skill_loop"})

_VIS_RANK = {"session": 0, "user_private": 1, "global": 2}


def _norm_channel(raw: Any) -> Optional[str]:
    val = str(raw or "").strip().lower()
    return val or None


MEMORY_READ_TOOLS = frozenset({
    "astakos_recall",
    "astakos_history",
    "astakos_search",
    "astakos_stats",
    "memory",
    "session_search",
})

_READ_ONLY_TOOLS = frozenset({
    "skill_view",
    "read_file",
    "view_file",
    "grep_search",
    "find_by_name",
    "list_dir",
    "search_web",
    "web_search",
    "browser_snapshot",
}) | MEMORY_READ_TOOLS

_OUTBOUND_SEND_FLAG_RE = re.compile(
    r"(?:^|\s)(?:--send-approved-text|--send|--deliver|--dispatch|--submit)(?:=|\s|$)",
    re.IGNORECASE,
)
_READ_OR_PRINT_CMD_RE = re.compile(
    r"^\s*(?:echo|printf|cat|type|curl|wget|head|tail|grep|rg|findstr|select-string|get-content|"
    r"write-output|write-host|print)\b",
    re.IGNORECASE,
)
_DRY_RUN_FLAG_RE = re.compile(
    r"(?:^|\s)(?:--dry-run|--dryrun|--probe|--preview|--simulate|--no-send|--check-only)(?:=|\s|$)",
    re.IGNORECASE,
)
_VERIFIED_DELIVERY_LINE_RE = re.compile(
    r"^verified\b.*\b(?:outgoing|sent|deliver(?:ed|y)?|dispatched|posted|submitted)\b",
    re.IGNORECASE,
)
_FAILURE_OR_NOT_SENT_RE = re.compile(
    r"\b(?:not\s+sent|nothing\s+(?:typed\s+or\s+)?sent|failed|failure|error|"
    r"dry[\s-]*run|simulated|skipped|aborted|cancelled|canceled|denied|rejected|"
    r"unauthorized|login\s+form)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RecalledMemoryItem:
    """A recalled memory snippet paired with its store lifecycle status, identity, scope, and structured fields."""

    content: str
    status: str = "active"
    slot_key: str = ""
    memory_type: str = ""
    relation_type: str = ""
    structured_value: Optional[Mapping[str, Any]] = None
    valid_until: str = ""
    applicable_channel: Optional[str] = None
    visibility: str = ""
    provenance_source: str = ""
    owner_user_id: str = ""

    @property
    def is_active(self) -> bool:
        return str(self.status or "active").strip().lower() == "active"

    @property
    def is_episode(self) -> bool:
        return _is_episode(
            str(self.memory_type or "").strip().lower(),
            str(self.relation_type or "").strip().lower(),
        )


@dataclass(frozen=True)
class ToolExecutionReceipt:
    """Sanitized, secret-free execution receipt extracted from a non-memory ``role='tool'`` message."""

    tool_name: str
    call_id: str = ""
    status: str = "unknown"  # "ok" | "error" | "unknown"
    cron_job_id: str = ""
    schedule_kind: str = ""  # "once" | "cron" | ""
    expected_run_at: str = ""
    output_digest: str = ""
    has_explicit_completion_signal: bool = False
    partial: bool = False
    action_summary: str = ""
    verified_evidence: str = ""


@dataclass(frozen=True)
class TurnHygieneInfo:
    """Trusted metadata and memory-read/execution tool evidence extracted from the current turn."""

    display_kind: str = ""
    display_metadata: Optional[Mapping[str, Any]] = None
    has_scaffolding_flag: bool = False
    memory_read_tools: Tuple[str, ...] = ()
    recalled_tool_contents: Tuple[str, ...] = ()
    recalled_tool_items: Tuple[RecalledMemoryItem, ...] = ()
    tool_receipts: Tuple[ToolExecutionReceipt, ...] = ()


def _sanitize_action_summary(call_args: Any) -> str:
    if call_args is None:
        return ""
    raw = ""
    if isinstance(call_args, Mapping):
        if isinstance(call_args.get("command"), str):
            raw = call_args["command"]
        else:
            raw = json.dumps(call_args, ensure_ascii=False, separators=(",", ":"))
    elif isinstance(call_args, str):
        stripped = call_args.strip()
        if stripped.startswith("{"):
            try:
                parsed_args = json.loads(stripped)
            except (ValueError, TypeError):
                parsed_args = None
            if isinstance(parsed_args, Mapping) and isinstance(parsed_args.get("command"), str):
                raw = parsed_args["command"]
            else:
                raw = stripped
        else:
            raw = stripped
    else:
        return ""
    cleaned, _ = strip_private_blocks(raw)
    cleaned = strip_dangerous_unicode(cleaned)
    cleaned = redact_secrets(cleaned)
    cleaned = " ".join(cleaned.split())
    if not cleaned or contains_secret(cleaned) or contains_private_marker(cleaned):
        return ""
    return cleaned[:160]


def _extract_command_text(call_args: Any) -> str:
    if isinstance(call_args, Mapping):
        return str(call_args.get("command") or "")
    if isinstance(call_args, str):
        stripped = call_args.strip()
        if stripped.startswith("{"):
            try:
                parsed_args = json.loads(stripped)
            except (ValueError, TypeError):
                parsed_args = None
            if isinstance(parsed_args, Mapping):
                return str(parsed_args.get("command") or "")
        return stripped
    return ""


def _has_unquoted_shell_chaining(cmd_text: str) -> bool:
    """True when ``cmd_text`` contains shell chaining or substitution outside quotes."""
    in_quote: Optional[str] = None
    escaped = False
    i = 0
    n = len(cmd_text)
    while i < n:
        ch = cmd_text[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and in_quote != "'":
            escaped = True
            i += 1
            continue
        if in_quote is not None:
            if ch == in_quote:
                in_quote = None
            elif in_quote == '"' and (ch == "`" or (ch == "$" and i + 1 < n and cmd_text[i + 1] == "(")):
                return True
            i += 1
            continue
        if ch in ("'", '"'):
            in_quote = ch
            i += 1
            continue
        if ch in (";", "|", "`", "\n", "\r"):
            return True
        if ch == "&" and i + 1 < n and cmd_text[i + 1] == "&":
            return True
        if ch == "$" and i + 1 < n and cmd_text[i + 1] == "(":
            return True
        i += 1
    return False


def _parse_embedded_verified_signal(output_text: str) -> str:
    if not output_text:
        return ""
    for line in output_text.splitlines():
        cand = line.strip()
        if not (cand.startswith("{") and cand.endswith("}")):
            continue
        try:
            obj = json.loads(cand)
        except (ValueError, TypeError):
            continue
        if not isinstance(obj, Mapping):
            continue
        for key in ("task_outcome_verified", "delivery_verified", "outcome_verified"):
            if obj.get(key) is True:
                return key
    return ""


def _extract_tool_execution_receipt(
    tool_name: str,
    item: Mapping[str, Any],
    *,
    call_args: Any = None,
) -> ToolExecutionReceipt:
    """Extract sanitized receipt metadata from a tool message without storing raw secrets/prose."""
    call_id = str(item.get("tool_call_id") or "")[:128]
    raw_content = item.get("content")
    text = raw_content if isinstance(raw_content, str) else json.dumps(raw_content or "", ensure_ascii=False)
    # Strip <private> blocks before hashing/inspecting.
    clean_text, _ = strip_private_blocks(text)
    digest = hashlib.sha256(clean_text.encode("utf-8", errors="ignore")).hexdigest()[:16]

    status = "unknown"
    cron_job_id = ""
    schedule_kind = ""
    expected_run_at = ""
    has_explicit_completion = False
    verified_evidence = ""
    partial = False
    is_read_only = tool_name in _READ_ONLY_TOOLS
    action_summary = "" if is_read_only else _sanitize_action_summary(call_args)

    parsed: Optional[Mapping[str, Any]] = None
    if isinstance(raw_content, Mapping):
        parsed = raw_content
    elif clean_text.strip().startswith("{"):
        try:
            obj = json.loads(clean_text)
            if isinstance(obj, Mapping):
                parsed = obj
        except (ValueError, TypeError):
            parsed = None

    if parsed is not None:
        raw_st = str(parsed.get("status") or "").strip().lower()
        if parsed.get("error") or raw_st in {"error", "failed", "failure"}:
            status = "error"
        elif parsed.get("partial") is True or raw_st in {"partial", "partially_completed"}:
            status = "ok"
            partial = True
        elif raw_st in {"ok", "success", "created", "scheduled", "completed", "done"}:
            status = "ok"
        elif parsed.get("exit_code") is not None:
            try:
                status = "ok" if int(parsed["exit_code"]) == 0 else "error"
            except (ValueError, TypeError):
                status = "unknown"

        # Generic exit_code == 0 NEVER counts as explicit task completion.
        # Only cronjob_manage metadata is parsed for scheduling correlation.
        if tool_name == "cronjob_manage":
            jid = parsed.get("job_id") or parsed.get("id")
            if isinstance(jid, str) and jid.strip() and len(jid.strip()) <= 128 and not contains_secret(jid.strip()):
                cron_job_id = jid.strip()
            sched = parsed.get("schedule")
            if isinstance(sched, Mapping):
                sk = str(sched.get("kind") or "").strip().lower()
                if sk in {"once", "cron"}:
                    schedule_kind = sk
                ra = sched.get("run_at")
                if isinstance(ra, str) and ra.strip() and len(ra.strip()) <= 64 and not contains_secret(ra.strip()):
                    expected_run_at = ra.strip()
        if not is_read_only and status == "ok" and not partial and not parsed.get("error"):
            for key in ("task_outcome_verified", "delivery_verified", "outcome_verified"):
                if parsed.get(key) is True:
                    has_explicit_completion = True
                    verified_evidence = key
                    break
            if not has_explicit_completion and parsed.get("sent") is True:
                for id_key in ("message_id", "delivery_id", "receipt_id"):
                    id_val = parsed.get(id_key)
                    if isinstance(id_val, str) and id_val.strip():
                        has_explicit_completion = True
                        verified_evidence = "delivery_verified"
                        break
            if not has_explicit_completion:
                raw_out = parsed.get("output")
                out_text = str(raw_out) if isinstance(raw_out, str) else ""
                cmd_text = _extract_command_text(call_args) if tool_name == "terminal" else ""
                is_terminal_spoofable = (
                    tool_name == "terminal"
                    and (
                        not cmd_text
                        or bool(_READ_OR_PRINT_CMD_RE.match(cmd_text))
                        or bool(_DRY_RUN_FLAG_RE.search(cmd_text))
                        or _has_unquoted_shell_chaining(cmd_text)
                    )
                )
                emb_sig = "" if is_terminal_spoofable else _parse_embedded_verified_signal(out_text)
                if emb_sig:
                    has_explicit_completion = True
                    verified_evidence = emb_sig
                elif (
                    parsed.get("exit_code") == 0
                    and out_text
                    and call_args is not None
                    and not is_terminal_spoofable
                ):
                    if not cmd_text:
                        cmd_text = _extract_command_text(call_args)
                    if (
                        cmd_text
                        and not _READ_OR_PRINT_CMD_RE.match(cmd_text)
                        and not _DRY_RUN_FLAG_RE.search(cmd_text)
                        and not _has_unquoted_shell_chaining(cmd_text)
                        and _OUTBOUND_SEND_FLAG_RE.search(cmd_text)
                    ):
                        clean_out, _ = strip_private_blocks(out_text)
                        non_empty = [ln.strip() for ln in clean_out.splitlines() if ln.strip()]
                        if non_empty:
                            last_line = non_empty[-1]
                            if (
                                _VERIFIED_DELIVERY_LINE_RE.match(last_line)
                                and not _FAILURE_OR_NOT_SENT_RE.search(last_line)
                            ):
                                has_explicit_completion = True
                                verified_evidence = "verified_outgoing_delivery"

    return ToolExecutionReceipt(
        tool_name=tool_name,
        call_id=call_id,
        status=status,
        cron_job_id=cron_job_id,
        schedule_kind=schedule_kind,
        expected_run_at=expected_run_at,
        output_digest=digest,
        has_explicit_completion_signal=has_explicit_completion,
        partial=partial,
        action_summary=action_summary,
        verified_evidence=verified_evidence,
    )


def _neutralize_angle_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    return "\u2039" + raw[1:-1] + "\u203a"


def sanitize_for_memory_render(text: str, *, single_line: bool = True) -> str:
    """Sanitize stored memory text for prompt rendering without mutating the underlying DB record."""
    if not text:
        return ""
    cleaned = strip_dangerous_unicode(str(text))
    cleaned = _RENDER_DELIMITER_TAG_RE.sub(_neutralize_angle_match, cleaned)
    cleaned = _BRACKET_CONTROL_RE.sub("(", cleaned)
    if single_line:
        cleaned = re.sub(r"[\r\n]+", " ", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned


def sanitize_for_curator_fence(text: str) -> str:
    """Strip dangerous unicode and neutralize embedded untrusted/memory-context tags before fencing."""
    if not text:
        return ""
    cleaned = strip_dangerous_unicode(str(text))
    cleaned = _CURATOR_FENCE_TAG_RE.sub(_neutralize_angle_match, cleaned)
    return cleaned


def strip_injected_memory_blocks(text: str) -> Tuple[str, bool]:
    """Strip block-shaped <memory-context> spans and Hermes recall boilerplate; keep prose mentions intact."""
    if not text:
        return "", False
    original = str(text)
    cleaned = original
    changed = False

    def _replace_block(match: re.Match[str]) -> str:
        nonlocal changed
        block = match.group(0)
        if re.search(r"</\s*memory-context\s*>", block, re.IGNORECASE):
            changed = True
            return "\n"
        # Unclosed block: strip only when it carries actual Hermes/Astakos recall scaffolding
        if (
            _HERMES_MEMORY_NOTE_RE.search(block)
            or "## Astakos Memory" in block
        ):
            changed = True
            return "\n"
        return block

    cleaned = _MEMORY_CONTEXT_BLOCK_RE.sub(_replace_block, cleaned)

    def _replace_shared_block(match: re.Match[str]) -> str:
        nonlocal changed
        block = match.group(0)
        if re.search(r"</\s*astakos-shared-memory\s*>", block, re.IGNORECASE):
            changed = True
            return "\n"
        if "Read-only recalled owner memory data" in block:
            changed = True
            return "\n"
        return block

    cleaned = _SHARED_MEMORY_BLOCK_RE.sub(_replace_shared_block, cleaned)
    note_stripped = _HERMES_MEMORY_NOTE_RE.sub("", cleaned)
    if note_stripped != cleaned:
        changed = True
        cleaned = note_stripped
    if changed:
        cleaned = _MEMORY_CONTEXT_TAG_RE.sub("", cleaned)
        cleaned = _SHARED_MEMORY_TAG_RE.sub("", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, changed


def extract_recalled_items_from_tool_output(
    tool_name: str,
    raw_content: Any,
    *,
    max_items: int = 50,
) -> Tuple[RecalledMemoryItem, ...]:
    """Extract fact strings and lifecycle status from JSON outputs of memory read tools."""
    name = str(tool_name or "").strip().lower()
    if name not in MEMORY_READ_TOOLS or not raw_content:
        return ()
    data: Any = raw_content
    if isinstance(raw_content, str):
        stripped = raw_content.strip()
        if not stripped.startswith("{"):
            return ()
        try:
            data = json.loads(stripped)
        except (TypeError, ValueError):
            return ()
    if not isinstance(data, Mapping):
        return ()
    out: list[RecalledMemoryItem] = []
    for key in ("results", "history"):
        rows = data.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if len(out) >= max_items:
                return tuple(out)
            if not isinstance(row, Mapping):
                continue
            content = row.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            raw_status = row.get("status")
            if name == "astakos_search":
                raw_status = "active" if row.get("state") == "current" else "historical"
            raw_label = str(row.get("label") or "").strip()
            if isinstance(raw_status, str) and raw_status.strip():
                status = raw_status.strip().lower()
            elif raw_label == "[ΕΝΕΡΓΟ]":
                status = "active"
            elif raw_label == "[ΙΣΤΟΡΙΚΟ]":
                status = "historical"
            else:
                status = "historical" if key == "history" else "active"
            raw_sv = row.get("structured_value")
            out.append(RecalledMemoryItem(
                content=content,
                status=status,
                slot_key=str(row.get("slot_key") or "").strip(),
                memory_type=str(row.get("memory_type") or "").strip().lower(),
                relation_type=str(row.get("relation_type") or "").strip().lower(),
                structured_value=raw_sv if isinstance(raw_sv, Mapping) else None,
                valid_until=str(row.get("valid_until") or "").strip(),
                applicable_channel=_norm_channel(row.get("applicable_channel")),
                visibility=str(row.get("visibility") or "").strip().lower(),
                provenance_source=str(row.get("provenance_source") or "").strip().lower(),
                owner_user_id=str(row.get("owner_user_id") or "").strip(),
            ))
    return tuple(out)


def extract_recalled_contents_from_tool_output(tool_name: str, raw_content: Any, *, max_items: int = 50) -> Tuple[str, ...]:
    """Extract fact strings from JSON outputs of memory read tools (fail-safe on non-JSON)."""
    return tuple(item.content for item in extract_recalled_items_from_tool_output(tool_name, raw_content, max_items=max_items))


def _norm_ws(text: str) -> str:
    return " ".join(str(text or "").split())


def _flatten_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _strip_one_leading_timestamp(text: str) -> str:
    return _LEADING_TIMESTAMP_RE.sub("", text.lstrip(), count=1)


def _row_matches_turn_user(row: Mapping[str, Any], user_text: str) -> bool:
    if not user_text:
        return True
    raw = _flatten_content_text(row.get("content"))
    if _norm_ws(raw) == _norm_ws(user_text):
        return True
    if _norm_ws(_strip_one_leading_timestamp(raw)) == _norm_ws(_strip_one_leading_timestamp(user_text)):
        return True
    stripped_row, _ = strip_injected_memory_blocks(raw)
    stripped_user, _ = strip_injected_memory_blocks(user_text)
    return bool(stripped_user.strip()) and _norm_ws(stripped_row) == _norm_ws(stripped_user)


def inspect_turn_messages(
    messages: Optional[Sequence[Mapping[str, Any]]],
    user_text: str,
) -> TurnHygieneInfo:
    """Locate the current turn's anchored user row and collect metadata + memory read tool outputs."""
    if not messages:
        return TurnHygieneInfo()
    tail = list(messages[-128:])
    anchor: Optional[int] = None
    for idx in range(len(tail) - 1, -1, -1):
        row = tail[idx]
        if not isinstance(row, Mapping) or row.get("role") != "user":
            continue
        if row.get("display_kind") == "steer":
            continue
        anchor = idx
        break

    display_kind = ""
    display_metadata: Optional[Mapping[str, Any]] = None
    has_flag = False
    tools_used: list[str] = []
    recalled_items: list[RecalledMemoryItem] = []
    tool_receipts: list[ToolExecutionReceipt] = []

    if anchor is not None:
        row = tail[anchor]
        if _row_matches_turn_user(row, user_text):
            display_kind = str(row.get("display_kind") or "").strip().lower()
            meta = row.get("display_metadata")
            if isinstance(meta, Mapping):
                display_metadata = meta
            has_flag = any(bool(row.get(flag)) for flag in _SYNTHETIC_SCAFFOLDING_FLAGS)
        scan_slice = tail[anchor + 1:]
    else:
        scan_slice = tail

    tool_call_args_by_id: dict[str, Any] = {}
    for item in scan_slice:
        if not isinstance(item, Mapping) or item.get("role") != "assistant":
            continue
        raw_tcs = item.get("tool_calls")
        if isinstance(raw_tcs, str):
            try:
                parsed_tcs = json.loads(raw_tcs)
            except (ValueError, TypeError):
                parsed_tcs = None
            raw_tcs = parsed_tcs
        if not isinstance(raw_tcs, list):
            continue
        for tc in raw_tcs:
            if not isinstance(tc, Mapping):
                continue
            tc_id = str(tc.get("id") or tc.get("call_id") or "").strip()
            fn = tc.get("function")
            if not tc_id or not isinstance(fn, Mapping):
                continue
            tool_call_args_by_id[tc_id] = fn.get("arguments")

    for item in scan_slice:
        if not isinstance(item, Mapping) or item.get("role") != "tool":
            continue
        tname = str(item.get("name") or item.get("tool_name") or "").strip().lower()
        if tname in MEMORY_READ_TOOLS:
            if tname not in tools_used:
                tools_used.append(tname)
            for recalled_item in extract_recalled_items_from_tool_output(tname, item.get("content")):
                if len(recalled_items) >= 50:
                    break
                recalled_items.append(recalled_item)
        elif tname and len(tool_receipts) < 32:
            tc_id = str(item.get("tool_call_id") or "").strip()
            tool_receipts.append(
                _extract_tool_execution_receipt(
                    tname,
                    item,
                    call_args=tool_call_args_by_id.get(tc_id) if tc_id else None,
                )
            )

    return TurnHygieneInfo(
        display_kind=display_kind,
        display_metadata=display_metadata,
        has_scaffolding_flag=has_flag,
        memory_read_tools=tuple(tools_used),
        recalled_tool_contents=tuple(item.content for item in recalled_items),
        recalled_tool_items=tuple(recalled_items),
        tool_receipts=tuple(tool_receipts),
    )


def classify_synthetic_user_turn(
    user_text: str,
    *,
    messages: Optional[Sequence[Mapping[str, Any]]] = None,
    turn_author: Any = None,
    turn_origin: Optional[str] = None,
    display_kind: Optional[str] = None,
    display_metadata: Optional[Mapping[str, Any]] = None,
    agent_context: Optional[str] = None,
    has_reminder_reference: bool = False,
) -> Tuple[bool, str]:
    """Classify whether a user-role turn is a Hermes-generated synthetic notice.

    Precedence:
      1. Explicit human / Bridge preservation (`steer`, `presentation == "user"`, reminder ref).
      2. Trusted structured metadata (`turn_origin`, `display_metadata.presentation`, `display_kind`,
         scaffolding flags, `author.is_bot`, non-primary `agent_context`).
      3. Strict Hermes structural envelope fallback when no explicit human declaration is present.
    """
    info = inspect_turn_messages(messages, user_text)
    eff_kind = str(display_kind or info.display_kind or "").strip().lower()
    eff_meta = display_metadata if isinstance(display_metadata, Mapping) else info.display_metadata
    presentation = str((eff_meta or {}).get("presentation") or "").strip().lower()

    # Priority 1: explicit human / mid-turn owner steering / verified Bridge reminder reply
    if has_reminder_reference:
        return False, ""
    if eff_kind == "steer":
        return False, ""
    if presentation == "user":
        return False, ""

    # Priority 2: trusted structured metadata
    eff_origin = str(turn_origin or "").strip().lower()
    if eff_origin in _SYNTHETIC_TURN_ORIGINS or eff_origin.startswith("plugin_fork:"):
        return True, f"synthetic_turn_origin:{eff_origin.split(':', 1)[0]}"
    if presentation == "notice":
        return True, "synthetic_presentation_notice"
    if eff_kind in _SYNTHETIC_DISPLAY_KINDS:
        return True, f"synthetic_display_kind:{eff_kind}"
    if info.has_scaffolding_flag:
        return True, "synthetic_scaffolding_flag"
    if isinstance(turn_author, Mapping) and bool(turn_author.get("is_bot")):
        return True, "synthetic_bot_author"
    eff_ctx = str(agent_context or "").strip().lower()
    if eff_ctx in _SKIP_AGENT_CONTEXTS:
        return True, f"synthetic_agent_context:{eff_ctx}"

    # Priority 3: strict Hermes structural envelope fallback (only when no explicit user presentation)
    candidate = _strip_one_leading_timestamp(strip_dangerous_unicode(user_text or ""))
    if _SYNTHETIC_ENVELOPE_RE.match(candidate):
        return True, "synthetic_hermes_envelope"
    return False, ""


def _canonical_fact_text(text: str) -> str:
    cleaned = strip_dangerous_unicode(str(text or ""))
    return " ".join(fold_greek(cleaned).split()).strip()


def recalled_visibility_widening(
    op_content: str,
    recalled_contents: Sequence[Union[str, RecalledMemoryItem]],
    *,
    visibility: str = "",
) -> bool:
    """True when an ADD would widen visibility beyond an active matching recalled memory."""
    target = _canonical_fact_text(op_content)
    raw_vis = str(visibility or "").strip().lower()
    if not target or not raw_vis or not recalled_contents:
        return False
    op_vis = normalize_visibility(raw_vis)
    op_rank = _VIS_RANK[op_vis]
    for raw_item in recalled_contents:
        if not isinstance(raw_item, RecalledMemoryItem) or not raw_item.is_active:
            continue
        if not raw_item.content or not raw_item.visibility:
            continue
        if _canonical_fact_text(raw_item.content) != target:
            continue
        item_vis = normalize_visibility(raw_item.visibility)
        if op_rank > _VIS_RANK[item_vis]:
            return True
    return False


def is_circular_recalled_add(
    op_content: str,
    recalled_contents: Sequence[Union[str, RecalledMemoryItem]],
    *,
    verification_state: str = "",
    slot_key: str = "",
    memory_type: str = "",
    relation_type: str = "",
    structured_value: Optional[Mapping[str, Any]] = None,
    valid_until: Optional[str] = None,
    applicable_channel: Optional[str] = None,
    visibility: str = "",
    share_owner_channels: bool = False,
    owner_user_id: str = "",
) -> bool:
    """True when an ADD proposal circularly repeats recalled content.

    Reuses canonical store/authz deduplication helpers:
    - Distinct explicit slot_keys for episodic instances are not circular duplicates.
    - Distinct explicit applicable_channels, and channel-neutral -> explicit narrowing,
      are not circular duplicates. Channel-restricted -> channel-neutral is permitted ONLY
      for owner-confirmed user_private reassertions under share_owner_channels=True when
      the recalled source is an owner-owned non-session curator record (never tool, document,
      session, or foreign-owner sources).
    - Distinct non-empty structured_value objects are not circular duplicates (plain text-only
      re-ADDs without structured_value remain blocked).
    - User-confirmed ADDs proposing a strictly earlier valid_until pass through so
      store.add_fact() can tighten expiry when permitted.
    - Active matches are always blocked. Matches against only non-active/historical rows
      are allowed when explicitly user-confirmed so genuine owner reassertions succeed,
      while passive inferred/uncertain resurrections remain blocked.
    """
    target = _canonical_fact_text(op_content)
    if not target or not recalled_contents:
        return False
    op_slot = str(slot_key or "").strip()
    op_is_episode = _is_episode(
        str(memory_type or "").strip().lower(),
        str(relation_type or "").strip().lower(),
    )
    op_ch = _norm_channel(applicable_channel)
    op_vis = normalize_visibility(visibility) if str(visibility or "").strip() else ""
    op_owner = str(owner_user_id or "").strip()
    op_struct = dict(structured_value) if isinstance(structured_value, Mapping) and structured_value else None
    op_vu = str(valid_until or "").strip()
    op_confirmed = str(verification_state or "").strip().lower() == "user_confirmed"
    known_episodic_keys = {
        (_canonical_fact_text(i.content), i.slot_key.strip())
        for i in recalled_contents
        if isinstance(i, RecalledMemoryItem) and i.content and i.slot_key.strip() and i.is_episode
    }
    broadenable_curator_keys = set()
    protected_channel_keys = set()
    for i in recalled_contents:
        if not isinstance(i, RecalledMemoryItem) or not i.is_active or not i.content:
            continue
        ich = _norm_channel(i.applicable_channel)
        if ich is None:
            continue
        key = (_canonical_fact_text(i.content), ich)
        ivis = normalize_visibility(i.visibility) if i.visibility else ""
        if (
            i.provenance_source in {"tool", "document"}
            or ivis == "session"
            or (bool(i.owner_user_id) and i.owner_user_id != op_owner)
        ):
            protected_channel_keys.add(key)
        elif (
            i.provenance_source == "curator"
            and bool(op_owner)
            and i.owner_user_id == op_owner
            and ivis in {"global", "user_private"}
        ):
            broadenable_curator_keys.add(key)
    matched_historical = False
    for raw_item in recalled_contents:
        if isinstance(raw_item, RecalledMemoryItem):
            item_text = raw_item.content
            item_active = raw_item.is_active
            item_slot = raw_item.slot_key.strip()
            item_is_episode = raw_item.is_episode or (
                bool(item_slot) and (target, item_slot) in known_episodic_keys
            )
            item_ch = _norm_channel(raw_item.applicable_channel)
            item_struct = (
                dict(raw_item.structured_value)
                if isinstance(raw_item.structured_value, Mapping) and raw_item.structured_value
                else {}
            )
            item_vu = raw_item.valid_until.strip()
        else:
            item_text = str(raw_item or "")
            item_active = True
            item_slot = ""
            item_is_episode = False
            item_ch = None
            item_struct = {}
            item_vu = ""
        if not item_text or _canonical_fact_text(item_text) != target:
            continue
        if op_slot and item_slot and op_slot != item_slot and (op_is_episode or item_is_episode):
            continue
        if op_ch != item_ch:
            if item_ch is None or op_ch is not None:
                continue
            if (
                share_owner_channels
                and op_confirmed
                and op_vis == "user_private"
                and (target, item_ch) in broadenable_curator_keys
                and (target, item_ch) not in protected_channel_keys
            ):
                continue
        if op_struct is not None and not _structured_equal(op_struct, item_struct):
            continue
        if op_vu and op_confirmed and _expiry_is_current(item_vu or None, op_vu):
            continue
        if item_active:
            return True
        matched_historical = True
    if not matched_historical:
        return False
    return not op_confirmed
