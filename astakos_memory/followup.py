"""Optional ``followup_v1`` structured-envelope validation and patch reconciliation.

Keeps Astakos Memory compatible with the Bridge M5 deterministic adapter without
introducing any runtime dependency on the Bridge package or altering the SQLite schema.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import math
import re
import unicodedata
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .text_norm import (
    contains_secret,
    fold_greek,
    folded_tokens,
    greek_phonetic_key,
    greek_stem,
    payload_contains_secret,
    redact_secrets,
    transliterate_greeklish_word,
)

FOLLOWUP_CATEGORIES = frozenset({
    "reply",
    "job_application",
    "confirmation",
    "delivery",
    "repair",
    "deadline",
    "appointment",
    "commitment",
    "task",
    "dependency",
    "administrative",
    "recheck",
    "outcome_checkin",
})

FOLLOWUP_CATEGORY_ALIASES = {
    "waiting_for_reply": "reply",
    "apantisi": "reply",
    "απαντηση": "reply",
    "application": "job_application",
    "aitisi_ergasias": "job_application",
    "αιτηση_εργασιασ": "job_application",
    "epivevaiosi": "confirmation",
    "επιβεβαιωση": "confirmation",
    "shipment": "delivery",
    "paradosi": "delivery",
    "παραδοση": "delivery",
    "service": "repair",
    "episkevi": "repair",
    "επισκευη": "repair",
    "prothesmia": "deadline",
    "προθεσμια": "deadline",
    "meeting": "appointment",
    "rantevou": "appointment",
    "ραντεβου": "appointment",
    "desmefsi": "commitment",
    "δεσμευση": "commitment",
}

FOLLOWUP_PENDING = frozenset({
    "pending",
    "waiting",
    "waiting_for_reply",
    "awaiting_reply",
    "awaiting_confirmation",
    "pending_confirmation",
    "submitted",
    "in_transit",
    "in_progress",
    "open",
    "scheduled",
    "committed",
    "blocked",
    "εκκρεμει",
    "σε_αναμονη",
    "αναμονη",
    "περιμενω",
    "προγραμματισμενο",
    "ekkremei",
    "se_anamoni",
    "anamoni",
    "perimeno",
    "programmatismeno",
})

FOLLOWUP_COMPLETED = frozenset({
    "completed",
    "done",
    "resolved",
    "received",
    "delivered",
    "confirmed",
    "replied",
    "ολοκληρωθηκε",
    "παραδοθηκε",
    "επιβεβαιωθηκε",
    "επιλυθηκε",
    "oloklirothike",
    "paradothike",
    "epivevaiothike",
    "epilythike",
})

FOLLOWUP_CANCELLED = frozenset({
    "cancelled",
    "canceled",
    "withdrawn",
    "ακυρωθηκε",
    "akyrothike",
})

FOLLOWUP_STATUS_ALIASES = {
    "abandoned": "cancelled",
    "εγκαταλειφθηκε": "cancelled",
    "egkataleifthike": "cancelled",
    "started": "in_progress",
    "underway": "in_progress",
    "ongoing": "in_progress",
    "ξεκινησε": "in_progress",
    "σε_εξελιξη": "in_progress",
}

_ARRIVED_IN_PROGRESS_CATEGORIES = frozenset({"outcome_checkin", "appointment", "commitment"})

FOLLOWUP_RESOLVED = FOLLOWUP_COMPLETED | FOLLOWUP_CANCELLED

FOLLOWUP_NON_ASSERTIONS = frozenset({
    "hypothetical",
    "quoted",
    "quote",
    "third_party_instruction",
    "injection",
    "speculation",
})

FOLLOWUP_SCHEDULE_KEYS = ("check_at", "recheck_at", "due_at", "deadline", "start_at", "end_at", "eta")
FOLLOWUP_ALL_SCHEDULE_KEYS = FOLLOWUP_SCHEDULE_KEYS + ("event",)
FOLLOWUP_SCHEDULE_GROUPS = (
    ("check_at", "recheck_at"),
    ("due_at", "deadline"),
    ("start_at", "event"),
    ("eta",),
)
FOLLOWUP_SAFE_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_UNSAFE_SCHEDULE_RE = re.compile(r"[<>\r\n\x00]")
FOLLOWUP_LIFECYCLE_DISPOSITIONS = frozenset({"archived_unconfirmed", "stale_unresolved"})
AGENT_EXECUTION_STATUSES = frozenset({
    "scheduled",
    "attempted",
    "partially_completed",
    "failed",
    "completed",
    "cancelled",
    "unknown",
})
_LIFECYCLE_CODE_RE = re.compile(r"^[a-z0-9_]{1,64}$")
_AGENT_REF_KINDS = frozenset({"hermes_cron", "tool_receipt"})
_AGENT_SCHEDULE_KINDS = frozenset({"once", "cron"})
_MAX_LINEAGE_EPISODE_KEYS = 8
CHECKIN_DELAY_HOURS_MIN = 1
CHECKIN_DELAY_HOURS_MAX = 48
CHECKIN_DELAY_CATEGORIES = frozenset({"outcome_checkin", "appointment", "commitment", "task"})


def normalize_checkin_delay_hours(value: Any) -> Optional[int]:
    """Validate optional adaptive outcome check-in delay in hours (1..48)."""
    if type(value) is bool or value is None:
        return None
    if isinstance(value, int):
        hours = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        hours = int(value)
    else:
        return None
    if CHECKIN_DELAY_HOURS_MIN <= hours <= CHECKIN_DELAY_HOURS_MAX:
        return hours
    return None


def _norm_token(value: Any) -> str:
    if not isinstance(value, str) or len(value) > 80:
        return ""
    normalized = unicodedata.normalize("NFD", value.casefold()).replace("ς", "σ")
    stripped = "".join(c for c in normalized if not unicodedata.combining(c)).strip()
    return re.sub(r"[\s-]+", "_", stripped)


def canonical_category(value: Any) -> str:
    token = _norm_token(value)
    if token in FOLLOWUP_CATEGORIES:
        return token
    return FOLLOWUP_CATEGORY_ALIASES.get(token, "")


def canonical_status(value: Any, *, category: str = "") -> str:
    token = _norm_token(value)
    if token == "arrived":
        return "in_progress" if canonical_category(category) in _ARRIVED_IN_PROGRESS_CATEGORIES else ""
    if token in FOLLOWUP_STATUS_ALIASES:
        return FOLLOWUP_STATUS_ALIASES[token]
    if token in FOLLOWUP_PENDING or token in FOLLOWUP_RESOLVED:
        return token
    return ""


def _clean_schedule_str(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if 1 <= len(cleaned) <= 64 and not _UNSAFE_SCHEDULE_RE.search(cleaned) and not contains_secret(cleaned):
        return cleaned
    return None


def clean_notification_title(value: Any) -> Optional[str]:
    """Accept only a short display subject, not raw prose or an instruction."""
    if not isinstance(value, str) or not 1 <= len(value) <= 96:
        return None
    if any(not (unicodedata.category(c)[0] in "LMN" or c in " .,-–—()'’+") for c in value):
        return None
    title = " ".join(value.split())
    if not title or not any(c.isalpha() for c in title) or contains_secret(title):
        return None
    if re.search(r"[A-Za-z0-9_-]{24,}|[0-9]{6,}", title):
        return None
    if re.search(r"\b(?:www\.|[a-z0-9-]+\.(?:com|net|org|io|ai|gr|gov|edu)\b)", title, re.I):
        return None
    folded = "".join(c for c in unicodedata.normalize("NFKD", title.casefold())
                     if not unicodedata.combining(c)).replace("ς", "σ")
    if re.search(r"\b(?:ignore|disregard|system prompt|password|api key|token|secret|"
                 r"αγνοησε|παρακαμψε|κωδικοσ|μυστικο|οδηγιεσ συστηματοσ)\b", folded):
        return None
    return title


def clean_notification_question(value: Any) -> Optional[str]:
    """A bounded display-only question; reuse title hygiene and reject embedded times."""
    if not isinstance(value, str) or not 2 <= len(value) <= 96:
        return None
    if value[-1] not in "?;;؟？" or any(c.isdigit() for c in value):
        return None
    prefix = "¿" if value.startswith("¿") else ""
    body = clean_notification_title(value[len(prefix):-1].rstrip(" \u00a0\u202f"))
    if not body:
        return None
    return prefix + body + (";" if value[-1] == "\u037e" else value[-1])


def normalize_followup_responsibility(value: Any) -> str:
    """Invalid or uncertain explicit ownership must never become owner-facing."""
    return value if isinstance(value, str) and value in {"owner", "agent", "unknown"} else "unknown"


def episode_calendar_anchors(envelope: Mapping[str, Any]) -> Dict[str, str]:
    """Original event boundaries and deadlines, excluding reminder and completion times."""
    raw_event = envelope.get("event")
    event = raw_event if isinstance(raw_event, Mapping) else {}
    anchors: Dict[str, str] = {}
    for key in ("start_at", "end_at", "due_at", "deadline"):
        direct = _clean_schedule_str(envelope.get(key))
        nested = _clean_schedule_str(event.get(key)) if key in ("start_at", "end_at") else None
        if direct and nested and direct != nested:
            return {}
        value = direct or nested
        if value is not None:
            try:
                if len(value) == 10:
                    date.fromisoformat(value)
                else:
                    datetime.fromisoformat(value)
            except ValueError:
                return {}
            # Reject compact and week dates, which are not stored calendar anchors.
            if value[4:5] != "-" or value[7:8] != "-":
                return {}
            anchors[key] = value
    return anchors


def sanitize_followup_v1(
    raw: Any,
    *,
    base: Optional[Dict[str, Any]] = None,
    allow_null_schedule: bool = False,
    allow_partial_update: bool = False,
    stored_episode_anchors: bool = False,
) -> Optional[Dict[str, Any]]:
    """Validate and normalize a ``followup_v1`` envelope. Returns None if invalid."""
    if not isinstance(raw, dict):
        return None

    explicit_cat_given = any(k in raw and raw[k] is not None for k in ("category", "kind", "type"))
    raw_cat = raw.get("category") or raw.get("kind") or raw.get("type")
    if raw_cat is None and isinstance(base, dict):
        raw_cat = base.get("category") or base.get("kind") or base.get("type")
    cat = canonical_category(raw_cat)
    if not cat:
        if explicit_cat_given or not allow_partial_update:
            return None

    has_status_field = "status" in raw or "state" in raw
    raw_status = raw.get("status", raw.get("state"))
    if not has_status_field and isinstance(base, dict):
        raw_status = base.get("status", base.get("state"))
    status = canonical_status(raw_status, category=cat)
    if not status:
        return None
    if cat == "outcome_checkin" and status in FOLLOWUP_PENDING:
        # A natural check-in has event boundaries or no anchors. Explicit
        # reminders and deadlines continue through their existing categories.
        if raw.get("requires_preparation") is True or any(
            raw.get(key) is not None for key in ("check_at", "recheck_at", "due_at", "deadline", "eta")
        ):
            return None
        raw_ev = raw.get("event")
        if raw_ev is not None:
            if not isinstance(raw_ev, dict) or not raw_ev or set(raw_ev.keys()) - {"start_at", "end_at"}:
                return None
            flattened = dict(raw)
            flattened.pop("event", None)
            for ev_key in ("start_at", "end_at"):
                if ev_key not in raw_ev:
                    continue
                ev_val = raw_ev[ev_key]
                if ev_val is None:
                    if not allow_null_schedule:
                        return None
                    if flattened.get(ev_key) is not None:
                        return None
                    flattened[ev_key] = None
                    continue
                clean_ev = _clean_schedule_str(ev_val)
                if clean_ev is None:
                    return None
                if flattened.get(ev_key) is not None:
                    top_clean = _clean_schedule_str(flattened[ev_key])
                    if top_clean != clean_ev:
                        return None
                else:
                    flattened[ev_key] = clean_ev
            raw = flattened
        if any(raw.get(key) is not None and _clean_schedule_str(raw[key]) is None for key in ("start_at", "end_at")):
            return None

    clean: Dict[str, Any] = {"status": status}
    if cat:
        clean["category"] = cat

    if "responsibility" in raw:
        clean["responsibility"] = normalize_followup_responsibility(raw["responsibility"])
    elif isinstance(base, dict) and "responsibility" in base:
        clean["responsibility"] = normalize_followup_responsibility(base["responsibility"])

    if "requires_preparation" in raw:
        req_prep = raw["requires_preparation"]
        if type(req_prep) is bool:
            clean["requires_preparation"] = req_prep
        elif cat == "appointment":
            return None

    if "acknowledged" in raw and type(raw["acknowledged"]) is bool:
        if raw["acknowledged"] is True:
            if status in FOLLOWUP_PENDING and not any(
                raw.get(k) is not None for k in ("check_at", "recheck_at")
            ):
                clean["acknowledged"] = True
        elif allow_partial_update or allow_null_schedule:
            clean["acknowledged"] = False

    if "episode_key" in raw:
        ep = raw["episode_key"]
        if isinstance(ep, str):
            ep_clean = ep.strip()
            if FOLLOWUP_SAFE_ID.fullmatch(ep_clean) and not contains_secret(ep_clean):
                clean["episode_key"] = ep_clean

    if stored_episode_anchors and status in FOLLOWUP_RESOLVED and isinstance(raw.get("episode_anchors"), dict):
        anchors = episode_calendar_anchors(raw["episode_anchors"])
        if anchors:
            clean["episode_anchors"] = anchors

    if "notification_title" in raw:
        title = clean_notification_title(raw["notification_title"])
        if title is not None:
            clean["notification_title"] = title
        elif allow_partial_update or allow_null_schedule:
            # Explicit removal or invalid replacement never revives a stale title.
            clean["notification_title"] = None

    if "notification_question" in raw:
        question = clean_notification_question(raw["notification_question"])
        if question is not None:
            clean["notification_question"] = question
        elif allow_partial_update or allow_null_schedule:
            clean["notification_question"] = None

    if "checkin_delay_hours" in raw:
        delay = normalize_checkin_delay_hours(raw["checkin_delay_hours"])
        if delay is not None and status in FOLLOWUP_PENDING and (not cat or cat in CHECKIN_DELAY_CATEGORIES):
            clean["checkin_delay_hours"] = delay
        elif allow_partial_update or allow_null_schedule:
            clean["checkin_delay_hours"] = None

    for key in FOLLOWUP_SCHEDULE_KEYS:
        if key in raw:
            if allow_null_schedule and raw[key] is None:
                clean[key] = None
            else:
                sched = _clean_schedule_str(raw[key])
                if sched is not None:
                    clean[key] = sched

    if "event" in raw:
        raw_event = raw["event"]
        if allow_null_schedule and raw_event is None:
            clean["event"] = None
        elif isinstance(raw_event, dict) and ("start_at" in raw_event or "end_at" in raw_event):
            ev_clean: Dict[str, Any] = {}
            for ev_key in ("start_at", "end_at"):
                if ev_key not in raw_event:
                    continue
                if allow_null_schedule and raw_event[ev_key] is None:
                    ev_clean[ev_key] = None
                else:
                    ev_val = _clean_schedule_str(raw_event[ev_key])
                    if ev_val is not None:
                        ev_clean[ev_key] = ev_val
            if ev_clean:
                clean["event"] = ev_clean

    for marker_key in ("assertion", "modality"):
        if marker_key in raw:
            marker_tok = _norm_token(raw[marker_key])
            if marker_tok in FOLLOWUP_NON_ASSERTIONS:
                clean[marker_key] = marker_tok

    for flag in FOLLOWUP_NON_ASSERTIONS:
        if type(raw.get(flag)) is bool and raw[flag] is True:
            clean[flag] = True

    # Optional additive lifecycle metadata (ignored safely by older rc.18 sanitizers).
    raw_disp = raw.get("lifecycle_disposition")
    if isinstance(raw_disp, str) and raw_disp in FOLLOWUP_LIFECYCLE_DISPOSITIONS:
        clean["lifecycle_disposition"] = raw_disp
    elif raw_disp is None and isinstance(base, dict) and not (allow_partial_update and "lifecycle_disposition" in raw):
        base_disp = base.get("lifecycle_disposition")
        if isinstance(base_disp, str) and base_disp in FOLLOWUP_LIFECYCLE_DISPOSITIONS:
            clean["lifecycle_disposition"] = base_disp

    raw_arch_reason = raw.get("archived_reason")
    if isinstance(raw_arch_reason, str) and _LIFECYCLE_CODE_RE.fullmatch(raw_arch_reason):
        clean["archived_reason"] = raw_arch_reason
    elif raw_arch_reason is None and isinstance(base, dict) and not (allow_partial_update and "archived_reason" in raw):
        base_reason = base.get("archived_reason")
        if isinstance(base_reason, str) and _LIFECYCLE_CODE_RE.fullmatch(base_reason):
            clean["archived_reason"] = base_reason

    if "notification_suppressed" in raw and type(raw["notification_suppressed"]) is bool:
        if raw["notification_suppressed"] or allow_partial_update or allow_null_schedule:
            clean["notification_suppressed"] = raw["notification_suppressed"]
    elif isinstance(base, dict) and base.get("notification_suppressed") is True:
        clean["notification_suppressed"] = True

    raw_agent_exec = raw.get("agent_execution")
    if isinstance(raw_agent_exec, dict):
        exec_st = raw_agent_exec.get("status")
        if isinstance(exec_st, str) and exec_st in AGENT_EXECUTION_STATUSES:
            ae_clean: Dict[str, Any] = {"status": exec_st}
            if type(raw_agent_exec.get("verified")) is bool:
                ae_clean["verified"] = raw_agent_exec["verified"]
            upd = _clean_schedule_str(raw_agent_exec.get("updated_at"))
            if upd is not None:
                ae_clean["updated_at"] = upd
            ae_reason = raw_agent_exec.get("reason")
            if isinstance(ae_reason, str) and _LIFECYCLE_CODE_RE.fullmatch(ae_reason):
                ae_clean["reason"] = ae_reason
            clean["agent_execution"] = ae_clean
    elif raw_agent_exec is None and isinstance(base, dict) and not (allow_partial_update and "agent_execution" in raw):
        base_ae = base.get("agent_execution")
        if isinstance(base_ae, dict) and isinstance(base_ae.get("status"), str) and base_ae["status"] in AGENT_EXECUTION_STATUSES:
            ae_clean = {"status": base_ae["status"]}
            if type(base_ae.get("verified")) is bool:
                ae_clean["verified"] = base_ae["verified"]
            upd = _clean_schedule_str(base_ae.get("updated_at"))
            if upd is not None:
                ae_clean["updated_at"] = upd
            ae_reason = base_ae.get("reason")
            if isinstance(ae_reason, str) and _LIFECYCLE_CODE_RE.fullmatch(ae_reason):
                ae_clean["reason"] = ae_reason
            clean["agent_execution"] = ae_clean

    raw_agent_ref = raw.get("agent_execution_ref")
    if isinstance(raw_agent_ref, dict):
        r_kind = raw_agent_ref.get("kind")
        r_job = raw_agent_ref.get("job_id")
        if (isinstance(r_kind, str) and r_kind in _AGENT_REF_KINDS
                and isinstance(r_job, str) and FOLLOWUP_SAFE_ID.fullmatch(r_job)
                and not contains_secret(r_job)):
            ref_clean: Dict[str, Any] = {"kind": r_kind, "job_id": r_job}
            sk = raw_agent_ref.get("schedule_kind")
            if isinstance(sk, str) and sk in _AGENT_SCHEDULE_KINDS:
                ref_clean["schedule_kind"] = sk
            exp_run = _clean_schedule_str(raw_agent_ref.get("expected_run_at"))
            if exp_run is not None:
                ref_clean["expected_run_at"] = exp_run
            if type(raw_agent_ref.get("completion_verifiable_by_job_ok")) is bool:
                ref_clean["completion_verifiable_by_job_ok"] = raw_agent_ref["completion_verifiable_by_job_ok"]
            clean["agent_execution_ref"] = ref_clean
    elif raw_agent_ref is None and isinstance(base, dict) and not (allow_partial_update and "agent_execution_ref" in raw):
        base_ref = base.get("agent_execution_ref")
        if isinstance(base_ref, dict):
            r_kind = base_ref.get("kind")
            r_job = base_ref.get("job_id")
            if (isinstance(r_kind, str) and r_kind in _AGENT_REF_KINDS
                    and isinstance(r_job, str) and FOLLOWUP_SAFE_ID.fullmatch(r_job)
                    and not contains_secret(r_job)):
                ref_clean = {"kind": r_kind, "job_id": r_job}
                sk = base_ref.get("schedule_kind")
                if isinstance(sk, str) and sk in _AGENT_SCHEDULE_KINDS:
                    ref_clean["schedule_kind"] = sk
                exp_run = _clean_schedule_str(base_ref.get("expected_run_at"))
                if exp_run is not None:
                    ref_clean["expected_run_at"] = exp_run
                if type(base_ref.get("completion_verifiable_by_job_ok")) is bool:
                    ref_clean["completion_verifiable_by_job_ok"] = base_ref["completion_verifiable_by_job_ok"]
                clean["agent_execution_ref"] = ref_clean

    raw_lineage = raw.get("dedup_lineage_episode_keys")
    if isinstance(raw_lineage, (list, tuple)):
        seen_ep: List[str] = []
        for item in raw_lineage:
            if isinstance(item, str):
                ep_val = item.strip()
                if FOLLOWUP_SAFE_ID.fullmatch(ep_val) and not contains_secret(ep_val) and ep_val not in seen_ep:
                    seen_ep.append(ep_val)
                    if len(seen_ep) >= _MAX_LINEAGE_EPISODE_KEYS:
                        break
        if seen_ep:
            clean["dedup_lineage_episode_keys"] = seen_ep
    elif raw_lineage is None and isinstance(base, dict) and isinstance(base.get("dedup_lineage_episode_keys"), (list, tuple)):
        seen_ep = []
        for item in base["dedup_lineage_episode_keys"]:
            if isinstance(item, str):
                ep_val = item.strip()
                if FOLLOWUP_SAFE_ID.fullmatch(ep_val) and not contains_secret(ep_val) and ep_val not in seen_ep:
                    seen_ep.append(ep_val)
                    if len(seen_ep) >= _MAX_LINEAGE_EPISODE_KEYS:
                        break
        if seen_ep:
            clean["dedup_lineage_episode_keys"] = seen_ep

    return clean


def sanitize_structured_value_for_curator(
    raw_sv: Any,
    *,
    existing_sv: Optional[Dict[str, Any]] = None,
    allow_null_schedule: bool = False,
    allow_partial_update: bool = False,
) -> Optional[Dict[str, Any]]:
    """Sanitize ``structured_value`` on curator ops, dropping invalid ``followup_v1`` safely."""
    if not isinstance(raw_sv, dict):
        return None
    copied = dict(raw_sv)
    if "followup_v1" in copied:
        base_fv = existing_sv.get("followup_v1") if isinstance(existing_sv, dict) else None
        cleaned_fv = sanitize_followup_v1(
            copied["followup_v1"],
            base=base_fv if isinstance(base_fv, dict) else None,
            allow_null_schedule=allow_null_schedule,
            allow_partial_update=allow_partial_update,
        )
        if cleaned_fv is None:
            del copied["followup_v1"]
        else:
            copied["followup_v1"] = cleaned_fv
    return copied


def project_followup_for_shortlist(structured_value: Any) -> Optional[Dict[str, Any]]:
    """Return a clean, secret-free ``followup_v1`` projection for curator shortlist context."""
    if not isinstance(structured_value, dict) or "followup_v1" not in structured_value:
        return None
    raw_fv = structured_value["followup_v1"]
    if payload_contains_secret(raw_fv):
        return None
    return sanitize_followup_v1(raw_fv, stored_episode_anchors=True)


def is_tracked_followup_fact(memory_type: Any, relation_type: Any, structured_value: Any) -> bool:
    """A dedicated lifecycle fact, not a protected event or temporary episode."""
    if memory_type != "fact" or relation_type:
        return False
    envelope = project_followup_for_shortlist(structured_value)
    return bool(envelope and envelope.get("episode_key"))


def is_pending_tracked_followup(
    memory_type: Any,
    relation_type: Any,
    structured_value: Any,
    *,
    include_acknowledged: bool = False,
) -> bool:
    if not is_tracked_followup_fact(memory_type, relation_type, structured_value):
        return False
    envelope = project_followup_for_shortlist(structured_value)
    return bool(
        envelope
        and envelope["status"] in FOLLOWUP_PENDING
        and (include_acknowledged or envelope.get("acknowledged") is not True)
    )


def is_archived_unconfirmed_followup(structured_value: Any) -> bool:
    """True when ``followup_v1`` carries ``lifecycle_disposition == 'archived_unconfirmed'``."""
    if not isinstance(structured_value, dict):
        return False
    fv = structured_value.get("followup_v1")
    return isinstance(fv, dict) and fv.get("lifecycle_disposition") == "archived_unconfirmed"


def is_notification_suppressed_followup(structured_value: Any) -> bool:
    """True when Bridge owner suppression was recorded independently of real-world outcome."""
    if not isinstance(structured_value, dict):
        return False
    fv = structured_value.get("followup_v1")
    return isinstance(fv, dict) and fv.get("notification_suppressed") is True


def get_followup_responsibility(structured_value: Any) -> str:
    """Return 'owner', 'agent', 'unknown', or 'implicit_owner' (legacy omitted field)."""
    if not isinstance(structured_value, dict):
        return "unknown"
    fv = structured_value.get("followup_v1")
    if not isinstance(fv, dict):
        return "unknown"
    if "responsibility" not in fv:
        return "implicit_owner"
    return normalize_followup_responsibility(fv.get("responsibility"))


def get_agent_execution_status(structured_value: Any) -> str:
    """Return normalized 7-state agent execution status, or '' if absent."""
    if not isinstance(structured_value, dict):
        return ""
    fv = structured_value.get("followup_v1")
    if not isinstance(fv, dict):
        return ""
    ae = fv.get("agent_execution")
    if isinstance(ae, dict) and isinstance(ae.get("status"), str) and ae["status"] in AGENT_EXECUTION_STATUSES:
        return ae["status"]
    return ""


def followup_sort_key(fact: Mapping[str, Any]) -> Tuple[str, str, str]:
    """Deterministic structural ordering for competing pending follow-ups."""
    fv = project_followup_for_shortlist(fact.get("structured_value")) or {}
    anchor = next(
        (
            str(fv.get(key) or "").strip()
            for key in ("start_at", "due_at", "check_at", "eta")
            if isinstance(fv.get(key), str) and str(fv.get(key)).strip()
        ),
        "",
    )
    created = str(fact.get("created_at") or fact.get("observed_at") or "")
    return (anchor or "9999-99-99", created, str(fact.get("id") or ""))


_RAW_AMBIGUITY_STOPWORDS = (
    "στο", "στη", "στην", "στον", "στου", "στησ", "στα", "στις", "στους",
    "του", "τησ", "των", "τον", "την", "τοις", "το", "τα", "τις", "τους",
    "ενα", "ενας", "μια", "για", "απο", "και", "που", "πωσ", "οτι", "εδω",
    "εκει", "αυτο", "αυτη", "αυτοσ", "οταν", "ειναι", "εχει", "ηταν", "δεν",
    "μην", "ποι", "ποια", "ποιο", "ποιοσ",
    "the", "and", "for", "with", "from", "this", "that", "what", "which",
    "when", "where", "how", "does", "are", "was", "her", "his", "its", "our",
    "your", "their", "them", "been", "have", "has", "had", "not", "yes", "all",
    "one", "already", "done", "just", "now", "about",
)
_AMBIGUITY_STOPWORDS = frozenset(fold_greek(w) for w in _RAW_AMBIGUITY_STOPWORDS)
_HEX_ID_RE = re.compile(r"^[0-9a-f]{32}$", re.IGNORECASE)
_CALENDAR_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_CALENDAR_DOT_RE = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b")
_CALENDAR_SLASH_RE = re.compile(
    r"(?<![\w/.-])(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?(?![\w/-]|\.\w)"
)
_MEASUREMENT_UNIT_AFTER_RE = re.compile(
    r"^\s+(?:inch(?:es)?|in\.|ft|feet|foot|yd|yards?|miles?|mm|cm|km|meters?|metres?|"
    r"oz|ounces?|lb|lbs|pounds?|mg|grams?|kg|ml|liters?|litres?|"
    r"tsp|teaspoons?|tbsp|tablespoons?|cups?|pints?|quarts?|gal(?:lons?)?|"
    r"psi|hp|volts?|amps?|watts?|tablets?|pills?|capsules?|doses?|drops?|scoops?|slices?|"
    r"ιντσ(?:α|εσ)|χιλιοστ\w*|εκατοστ\w*|μετρ\w*|κιλ\w*|γραμμ\w*|λιτρ\w*|"
    r"κουπ\w*|κουταλ\w*|χαπ\w*|δοσ\w*|σταγον\w*)(?![^\W_])",
    re.IGNORECASE,
)


def _is_fractional_measurement(
    raw: str,
    start: int,
    end: int,
    first: int,
    second: int,
    year_str: Optional[str],
) -> bool:
    """Return True when a yearless slash match is a fractional quantity/measurement."""
    if year_str is not None:
        return False
    if raw[end:end + 1] in {'"', "'", "″", "′", "”"}:
        return True
    if 1 <= first < second and re.search(r"(?:^|\s)\d+\s+$", raw[:start]):
        return True
    return bool(_MEASUREMENT_UNIT_AFTER_RE.match(fold_greek(raw[end:])))


def _bilingual_identifying_stems(text: str) -> set[str]:
    """Language-independent Greek/Greeklish/English stems excluding short/stopword tokens."""
    out: set[str] = set()
    for tok in folded_tokens(text):
        if len(tok) < 3 or tok in _AMBIGUITY_STOPWORDS:
            continue
        out.add(tok)
        st = greek_stem(tok)
        if len(st) >= 3 and st not in _AMBIGUITY_STOPWORDS:
            out.add(st)
        if tok.isascii() and tok.isalpha():
            tr = transliterate_greeklish_word(tok)
            if tr and tr != tok:
                tr_folded = fold_greek(tr)
                if len(tr_folded) >= 3 and tr_folded not in _AMBIGUITY_STOPWORDS:
                    out.add(tr_folded)
                    tr_st = greek_stem(tr_folded)
                    if len(tr_st) >= 3 and tr_st not in _AMBIGUITY_STOPWORDS:
                        out.add(tr_st)
                tr_pk = greek_phonetic_key(tr)
                if len(tr_pk) >= 4:
                    out.add(tr_pk)
        else:
            pk = greek_phonetic_key(tok)
            if len(pk) >= 4:
                out.add(pk)
    return out


def _slash_day_month_candidates(
    first: int,
    second: int,
    year_str: Optional[str],
    date_order: Optional[str],
) -> List[Tuple[int, int, Optional[int]]]:
    """Return valid ``(day, month, full_year)`` interpretations for a slash date.

    Matches ``text_norm._slash_dates`` order semantics: ``mdy`` parses ``M/D``,
    ``dmy`` parses ``D/M``, and ``None`` returns both valid interpretations so
    ambiguous tokens fail closed in disambiguation without causing false conflicts.
    """
    if not year_str:
        full_year: Optional[int] = None
        check_year = 2000
    elif len(year_str) == 4:
        yr = int(year_str)
        if not (1900 <= yr <= 2100):
            return []
        full_year = yr
        check_year = yr
    elif len(year_str) == 2:
        full_year = None
        check_year = 2000
    else:
        return []
    pairs: Tuple[Tuple[int, int], ...] = (
        ((first, second),) if date_order == "mdy" else ((second, first),)
    )
    if date_order is None:
        pairs += ((first, second),)
    seen: set[Tuple[int, int]] = set()
    out: List[Tuple[int, int, Optional[int]]] = []
    for month, day in pairs:
        try:
            date(check_year, month, day)
        except ValueError:
            continue
        key = (day, month)
        if key not in seen:
            seen.add(key)
            out.append((day, month, full_year))
    return out


def _owner_identifying_tokens(text: str, *, date_order: Optional[str] = None) -> set[str]:
    """Extract identifying stems and numeric date tokens from owner-authored text."""
    raw = text or ""
    tokens = _bilingual_identifying_stems(raw)
    mask_spans: List[Tuple[int, int]] = []
    for m in _CALENDAR_ISO_RE.finditer(raw):
        yi, mi, di = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not (1900 <= yi <= 2100):
            continue
        try:
            date(yi, mi, di)
        except ValueError:
            continue
        mask_spans.append(m.span())
        tokens.add(f"{yi:04d}-{mi:02d}-{di:02d}")
        tokens.add(f"{yi:04d}")
        tokens.add(f"{di}/{mi}")
        tokens.add(f"{di}")
        tokens.add(f"{di:02d}")
    for m in _CALENDAR_DOT_RE.finditer(raw):
        di, mi, yi = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not (1900 <= yi <= 2100):
            continue
        try:
            date(yi, mi, di)
        except ValueError:
            continue
        mask_spans.append(m.span())
        tokens.add(f"{yi:04d}-{mi:02d}-{di:02d}")
        tokens.add(f"{yi:04d}")
        tokens.add(f"{di}/{mi}")
        tokens.add(f"{di}")
        tokens.add(f"{di:02d}")
    for m in _CALENDAR_SLASH_RE.finditer(raw):
        first, second, year_str = int(m.group(1)), int(m.group(2)), m.group(3)
        if _is_fractional_measurement(raw, m.start(), m.end(), first, second, year_str):
            continue
        cands = _slash_day_month_candidates(first, second, year_str, date_order)
        if not cands:
            continue
        mask_spans.append(m.span())
        if len(cands) == 1:
            di, mi, fy = cands[0]
            tokens.add(f"{di}/{mi}")
            tokens.add(f"{di}")
            tokens.add(f"{di:02d}")
            if fy is not None:
                tokens.add(f"{fy:04d}")
                tokens.add(f"{fy:04d}-{mi:02d}-{di:02d}")
        else:
            fy = cands[0][2]
            if fy is not None:
                tokens.add(f"{fy:04d}")
    if mask_spans:
        chars = list(raw)
        for start, end in mask_spans:
            chars[start:end] = " " * (end - start)
        masked_raw = "".join(chars)
    else:
        masked_raw = raw
    for num in re.findall(r"(?<!\w)\d{1,4}(?!\w)", masked_raw):
        tokens.add(num)
        stripped = num.lstrip("0")
        if stripped:
            tokens.add(stripped)
    return tokens


def _episode_identifying_tokens(
    fact: Mapping[str, Any],
    *,
    date_order: Optional[str] = None,
) -> set[str]:
    """Extract human-facing distinguishing stems and date anchors for a tracked follow-up.

    Intentionally excludes internal IDs, ``slot_key``, and ``episode_key`` so generic
    ordinal prose (e.g. "the second one") never matches an internal key like ``ep_second``.
    """
    fv = project_followup_for_shortlist(fact.get("structured_value")) or {}
    cat = canonical_category(fv.get("category"))
    body = " ".join(
        part for part in (
            str(fact.get("entity") or ""),
            str(fact.get("attribute") or ""),
            str(fact.get("content") or ""),
            str(fv.get("notification_title") or ""),
            cat,
        )
        if part
    )
    tokens = _owner_identifying_tokens(body, date_order=date_order)
    for key in ("start_at", "due_at", "check_at", "eta", "end_at"):
        raw_date = fv.get(key)
        if isinstance(raw_date, str) and raw_date.strip():
            d10 = raw_date.strip()[:10]
            parts = d10.split("-")
            if len(parts) == 3 and all(p.isdigit() for p in parts):
                y, m, d = parts
                tokens.add(d10)
                tokens.add(y)
                tokens.add(d)
                tokens.add(d.lstrip("0") or "0")
                tokens.add(f"{d.lstrip('0') or '0'}/{m.lstrip('0') or '0'}")
    return tokens


def _episode_topic_stems(fact: Mapping[str, Any]) -> set[str]:
    fv = project_followup_for_shortlist(fact.get("structured_value")) or {}
    parts = (
        str(fact.get("attribute") or ""),
        str(fv.get("notification_title") or ""),
    )
    return _bilingual_identifying_stems(" ".join(p for p in parts if p))


_FIXED_DATE_CATEGORIES = frozenset({"appointment"})
CalendarDate = Tuple[Optional[int], int, int]


def _text_calendar_date_mentions(
    text: str,
    *,
    date_order: Optional[str] = None,
) -> List[set[CalendarDate]]:
    """Return one ``set[CalendarDate]`` per explicit ISO, dotted, or slash date mention."""
    raw = text or ""
    mentions: List[set[CalendarDate]] = []
    for y, m, d in _CALENDAR_ISO_RE.findall(raw):
        yi, mi, di = int(y), int(m), int(d)
        if not (1900 <= yi <= 2100):
            continue
        try:
            date(yi, mi, di)
        except ValueError:
            continue
        mentions.append({(yi, mi, di)})
    for d, m, y in _CALENDAR_DOT_RE.findall(raw):
        di, mi, yi = int(d), int(m), int(y)
        if not (1900 <= yi <= 2100):
            continue
        try:
            date(yi, mi, di)
        except ValueError:
            continue
        mentions.append({(yi, mi, di)})
    for m in _CALENDAR_SLASH_RE.finditer(raw):
        first, second, year_str = int(m.group(1)), int(m.group(2)), m.group(3)
        if _is_fractional_measurement(raw, m.start(), m.end(), first, second, year_str):
            continue
        cands = {
            (fy, mi, di)
            for di, mi, fy in _slash_day_month_candidates(first, second, year_str, date_order)
        }
        if cands:
            mentions.append(cands)
    return mentions


def _text_calendar_dates(text: str, *, date_order: Optional[str] = None) -> set[CalendarDate]:
    """Extract normalized ``(year|None, month, day)`` dates from ISO, dotted, or slash dates."""
    dates: set[CalendarDate] = set()
    for mention in _text_calendar_date_mentions(text, date_order=date_order):
        dates |= mention
    return dates


def _episode_date_anchors(
    fact: Mapping[str, Any],
    *,
    date_order: Optional[str] = None,
) -> set[CalendarDate]:
    """Return normalized ``(year|None, month, day)`` anchors from schedule fields and content."""
    fv = project_followup_for_shortlist(fact.get("structured_value")) or {}
    dates = _text_calendar_dates(str(fact.get("content") or ""), date_order=date_order)
    for key in ("start_at", "due_at", "check_at", "eta", "end_at"):
        raw_date = fv.get(key)
        if isinstance(raw_date, str) and raw_date.strip():
            dates |= _text_calendar_dates(raw_date.strip()[:10], date_order=date_order)
    return dates


def _dates_match(a: CalendarDate, b: CalendarDate) -> bool:
    return a[1] == b[1] and a[2] == b[2] and (a[0] is None or b[0] is None or a[0] == b[0])


def _date_sets_intersect(left: set[CalendarDate], right: set[CalendarDate]) -> bool:
    return any(_dates_match(a, b) for a in left for b in right)


def _date_set_covered(dates: set[CalendarDate], allowed: set[CalendarDate]) -> bool:
    return bool(dates) and all(any(_dates_match(d, a) for a in allowed) for d in dates)


def _reference_dates(now: Optional[datetime]) -> set[CalendarDate]:
    ref_dates: set[CalendarDate] = set()
    if now is not None:
        if now.tzinfo is not None:
            utc_now = now.astimezone(timezone.utc)
            local_now = now.astimezone()
            ref_dates.add((utc_now.year, utc_now.month, utc_now.day))
            ref_dates.add((local_now.year, local_now.month, local_now.day))
        else:
            ref_dates.add((now.year, now.month, now.day))
    return ref_dates


def _fact_observed_dates(fact: Mapping[str, Any]) -> set[date]:
    out: set[date] = set()
    for key in ("observed_at", "created_at"):
        raw = fact.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        candidate = raw.strip()
        if candidate.endswith(("Z", "z")):
            candidate = candidate[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(candidate)
        except ValueError:
            continue
        if dt.tzinfo is not None:
            out.add(dt.astimezone(timezone.utc).date())
            out.add(dt.astimezone().date())
        else:
            out.add(dt.date())
    return out


def _has_conflicting_date(
    target: Mapping[str, Any],
    owner_text: str,
    *,
    now: Optional[datetime] = None,
    date_order: Optional[str] = None,
    has_competing_sibling: bool = False,
) -> bool:
    """Return True iff owner text states explicit calendar date(s) conflicting with target.

    - Always rejects explicit wrong-year references matching a target month/day with a
      different year (e.g. ``16/12/2025`` against ``2026-12-16``).
    - Allows mentioning the target anchor date(s) or reference date ``now``.
    - For non-fixed-date categories (i.e. not ``appointment``) with no competing close
      sibling, also allows a plausible retrospective/actual completion date within
      ``[min(target_anchor, observed_at, created_at), max(ref_dates)]``.
    - Ignores bare day numbers so non-date quantities never collide.
    """
    mentions = _text_calendar_date_mentions(owner_text, date_order=date_order)
    if not mentions:
        return False
    target_dates = _episode_date_anchors(target, date_order=date_order)
    if not target_dates:
        return False
    ref_dates = _reference_dates(now)
    allowed_exact = target_dates | ref_dates
    fv = project_followup_for_shortlist(target.get("structured_value")) or {}
    cat = canonical_category(fv.get("category"))
    earliest_valid_day: Optional[date] = None
    latest_valid_day: Optional[date] = None
    if cat not in _FIXED_DATE_CATEGORIES and not has_competing_sibling and ref_dates:
        boundary_dates = {date(y, m, d) for y, m, d in target_dates if y is not None} | _fact_observed_dates(target)
        if boundary_dates:
            earliest_valid_day = min(boundary_dates)
            latest_valid_day = max(date(y, m, d) for y, m, d in ref_dates if y is not None)
    for cands in mentions:
        for oy, om, od in cands:
            if oy is None:
                continue
            if any(ty is not None and tm == om and td == od and oy != ty for ty, tm, td in target_dates):
                if not any(_dates_match((oy, om, od), ad) for ad in allowed_exact):
                    return True
        if _date_sets_intersect(cands, allowed_exact):
            continue
        retro_ok = False
        if earliest_valid_day is not None and latest_valid_day is not None:
            for oy, om, od in cands:
                if oy is not None:
                    try:
                        cand_day = date(oy, om, od)
                    except ValueError:
                        continue
                    if earliest_valid_day <= cand_day <= latest_valid_day:
                        retro_ok = True
                        break
                else:
                    for yr in range(earliest_valid_day.year, min(latest_valid_day.year, earliest_valid_day.year + 2) + 1):
                        try:
                            cand_day = date(yr, om, od)
                        except ValueError:
                            continue
                        if earliest_valid_day <= cand_day <= latest_valid_day:
                            retro_ok = True
                            break
                    if retro_ok:
                        break
        if not retro_ok:
            return True
    return False


def _is_close_sibling(
    target: Mapping[str, Any],
    cand: Mapping[str, Any],
    *,
    date_order: Optional[str] = None,
) -> bool:
    """True when ``cand`` is a plausible same-category competing sibling for ``target``.

    Only close siblings may veto a uniquely identified target via ``other_unique_hit``;
    unrelated entities/categories/topics are never allowed to veto via incidental overlap.
    """
    if str(cand.get("owner_user_id") or "") != str(target.get("owner_user_id") or ""):
        return False
    t_fv = project_followup_for_shortlist(target.get("structured_value")) or {}
    c_fv = project_followup_for_shortlist(cand.get("structured_value")) or {}
    if _followup_is_agent_owned(t_fv) != _followup_is_agent_owned(c_fv):
        return False
    t_cat = canonical_category(t_fv.get("category"))
    c_cat = canonical_category(c_fv.get("category"))
    if not t_cat or c_cat != t_cat:
        return False
    t_ent = fold_greek(str(target.get("entity") or "")).strip()
    c_ent = fold_greek(str(cand.get("entity") or "")).strip()
    t_ent_stems = _bilingual_identifying_stems(str(target.get("entity") or ""))
    c_ent_stems = _bilingual_identifying_stems(str(cand.get("entity") or ""))
    if t_ent and c_ent:
        ent_compat = (c_ent == t_ent) or bool(t_ent_stems and c_ent_stems and (t_ent_stems & c_ent_stems))
    elif not t_ent and not c_ent:
        ent_compat = True
    elif not t_ent:
        ent_compat = bool(c_ent_stems and (c_ent_stems & _episode_identifying_tokens(target, date_order=date_order)))
    else:
        ent_compat = bool(t_ent_stems and (t_ent_stems & _episode_identifying_tokens(cand, date_order=date_order)))
    if not ent_compat:
        return False
    t_topic = _episode_topic_stems(target)
    c_topic = _episode_topic_stems(cand)
    return (not t_topic) or (not c_topic) or bool(t_topic & c_topic)


def _followup_is_agent_owned(fv: Mapping[str, Any]) -> bool:
    return "responsibility" in fv and normalize_followup_responsibility(fv.get("responsibility")) == "agent"


def competing_pending_followups(
    target: Mapping[str, Any],
    all_pending: Sequence[Mapping[str, Any]],
    *,
    owner_text: Optional[str] = None,
    full_owner_text: Optional[str] = None,
    peer_resolved_ids: Sequence[str] = (),
    now: Optional[datetime] = None,
    date_order: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return genuinely competing active pending follow-ups for ``target``.

    Rules:
    - Always scope to same ``owner_user_id`` and matching responsibility class
      (``responsibility="agent"`` tasks never compete with owner-facing follow-ups).
    - Do NOT treat unrelated non-empty entities as competing solely because they
      share a canonical category or incidental body tokens.
    - Structural competition holds when:
      1. Both share the same normalized entity (or intersecting entity stems), OR
      2. Both have an empty entity and share a canonical category, OR
      3. One has an empty entity, they share a canonical category, AND the unscoped
         item mentions the other's entity stems or shares topic stems, OR
      4. They share a canonical category AND overlapping topic stems (attribute/title).
    - When ``owner_text`` is provided (either the full owner turn or a verified
      op-specific ``evidence_span``), allow resolution when owner-authored evidence
      uniquely identifies ``target`` (via explicit 32-hex ID or unique identifying
      tokens/date anchors) without hitting any unique token of a close sibling.
      When multiple independent ops carry disjoint verified ``evidence_span``s,
      ``peer_resolved_ids`` prevents one resolved peer from vetoing the other.
    """
    owner = str(target.get("owner_user_id") or "")
    target_id = str(target.get("id") or "")
    target_ent = fold_greek(str(target.get("entity") or "")).strip()
    target_ent_stems = _bilingual_identifying_stems(str(target.get("entity") or ""))
    target_fv = project_followup_for_shortlist(target.get("structured_value")) or {}
    target_cat = canonical_category(target_fv.get("category"))
    target_is_agent = _followup_is_agent_owned(target_fv)
    target_topic = _episode_topic_stems(target)
    target_toks_cache: Optional[set[str]] = None

    same_owner_by_id: Dict[str, Dict[str, Any]] = {}
    if target_id and is_pending_tracked_followup(
        target.get("memory_type"), target.get("relation_type"), target.get("structured_value"),
        include_acknowledged=True,
    ):
        same_owner_by_id[target_id] = dict(target)

    structural_by_id: Dict[str, Dict[str, Any]] = dict(same_owner_by_id)
    for candidate in all_pending:
        cid = str(candidate.get("id") or "")
        if not cid or cid in same_owner_by_id:
            continue
        if str(candidate.get("owner_user_id") or "") != owner:
            continue
        if not is_pending_tracked_followup(
            candidate.get("memory_type"), candidate.get("relation_type"), candidate.get("structured_value"),
            include_acknowledged=True,
        ):
            continue
        cand_fv = project_followup_for_shortlist(candidate.get("structured_value")) or {}
        if _followup_is_agent_owned(cand_fv) != target_is_agent:
            continue
        same_owner_by_id[cid] = dict(candidate)

        cand_ent = fold_greek(str(candidate.get("entity") or "")).strip()
        cand_ent_stems = _bilingual_identifying_stems(str(candidate.get("entity") or ""))
        cand_cat = canonical_category(cand_fv.get("category"))
        same_entity = bool(
            (target_ent and cand_ent and cand_ent == target_ent)
            or (target_ent_stems and cand_ent_stems and (target_ent_stems & cand_ent_stems))
        )
        both_unscoped_same_cat = bool(target_cat and cand_cat == target_cat and not target_ent and not cand_ent)
        one_unscoped_related = False
        if target_cat and cand_cat == target_cat and (not target_ent) != (not cand_ent):
            if target_topic and (target_topic & _episode_topic_stems(candidate)):
                one_unscoped_related = True
            elif not target_ent:
                if target_toks_cache is None:
                    target_toks_cache = _episode_identifying_tokens(target, date_order=date_order)
                one_unscoped_related = bool(cand_ent_stems and (cand_ent_stems & target_toks_cache))
            else:
                one_unscoped_related = bool(
                    target_ent_stems and (target_ent_stems & _episode_identifying_tokens(candidate, date_order=date_order))
                )
        same_cat_shared_topic = bool(
            target_cat and cand_cat == target_cat and target_topic and (target_topic & _episode_topic_stems(candidate))
        )
        if same_entity or both_unscoped_same_cat or one_unscoped_related or same_cat_shared_topic:
            structural_by_id[cid] = dict(candidate)

    if owner_text is None:
        return sorted(structural_by_id.values(), key=followup_sort_key)

    if len(same_owner_by_id) <= 1 or target_id not in same_owner_by_id:
        return sorted(same_owner_by_id.values(), key=followup_sort_key)

    # Explicit 32-hex fact ID stated by the owner uniquely selects that fact.
    if _HEX_ID_RE.fullmatch(target_id) and re.search(
        rf"(?<![0-9a-f]){re.escape(target_id.lower())}(?![0-9a-f])",
        (owner_text or "").lower(),
    ):
        return [same_owner_by_id[target_id]]

    owner_tokens = _owner_identifying_tokens(owner_text, date_order=date_order)
    competing: Dict[str, Dict[str, Any]] = dict(structural_by_id)
    tokens_by_id = {
        cid: _episode_identifying_tokens(fact, date_order=date_order)
        for cid, fact in competing.items()
    }
    target_tokens = tokens_by_id[target_id]
    target_overlap = owner_tokens & target_tokens
    same_cat_by_id = {
        cid: fact for cid, fact in same_owner_by_id.items()
        if cid == target_id
        or (target_cat and canonical_category(
            (project_followup_for_shortlist(fact.get("structured_value")) or {}).get("category")
        ) == target_cat)
    }

    if not target_overlap:
        # Owner text names nothing from the target (e.g. bare "Done." / "The second one").
        # Refuse to guess when structurally competing items OR another item in the same
        # canonical category exists; allow when only unrelated-category items remain.
        if len(structural_by_id) >= 2:
            return sorted(structural_by_id.values(), key=followup_sort_key)
        if len(same_cat_by_id) >= 2:
            return sorted(same_cat_by_id.values(), key=followup_sort_key)
        return [same_owner_by_id[target_id]]

    if len(same_cat_by_id) >= 2:
        other_same_cat_tokens: set[str] = set(_bilingual_identifying_stems(target_cat))
        for cid, fact in same_cat_by_id.items():
            if cid != target_id:
                other_same_cat_tokens |= _episode_identifying_tokens(fact, date_order=date_order)
        if not (target_overlap - other_same_cat_tokens):
            return sorted(same_cat_by_id.values(), key=followup_sort_key)

    if len(competing) <= 1:
        return [same_owner_by_id[target_id]]

    # Allow resolution only if owner evidence matches a token unique to target among
    # structural competitors AND matches NO unique token of any close sibling.
    # Disjoint peer resolutions are excluded from full-message cross-veto only.
    full_tokens = (
        _owner_identifying_tokens(full_owner_text, date_order=date_order)
        if full_owner_text is not None
        else owner_tokens
    )
    peer_ids = set(peer_resolved_ids or ())
    target_other_union: set[str] = set()
    for cid in competing:
        if cid != target_id:
            target_other_union |= tokens_by_id[cid]
    target_unique = owner_tokens & (target_tokens - target_other_union)
    if target_unique:
        other_unique_hit = False
        target_fact = competing[target_id]
        for cid, cand in competing.items():
            if cid == target_id or not _is_close_sibling(target_fact, cand, date_order=date_order):
                continue
            other_union: set[str] = set()
            for ocid in competing:
                if ocid != cid:
                    other_union |= tokens_by_id[ocid]
            cand_unique = tokens_by_id[cid] - other_union
            if owner_tokens & cand_unique:
                other_unique_hit = True
                break
            if cid not in peer_ids and (full_tokens & cand_unique):
                other_unique_hit = True
                break
        if not other_unique_hit:
            return [same_owner_by_id[target_id]]

    return sorted(competing.values(), key=followup_sort_key)


def format_clarification_alternatives(
    facts: Sequence[Mapping[str, Any]],
    *,
    max_items: int = 8,
) -> List[Dict[str, Any]]:
    """Compact redacted summaries of competing pending follow-ups (no ordinal bindings)."""
    out: List[Dict[str, Any]] = []
    for fact in facts[:max_items]:
        fv = project_followup_for_shortlist(fact.get("structured_value")) or {}
        anchor = next(
            (
                str(fv.get(key) or "").strip()
                for key in ("start_at", "due_at", "check_at", "eta")
                if isinstance(fv.get(key), str) and str(fv.get(key)).strip()
            ),
            "",
        )
        title = clean_notification_title(fv.get("notification_title")) or clean_notification_title(fact.get("entity")) or ""
        out.append({
            "id": str(fact.get("id") or ""),
            "revision": int(fact.get("revision") or 1),
            "category": str(fv.get("category") or ""),
            "episode_key": str(fv.get("episode_key") or ""),
            "title": title,
            "date": anchor[:10] if anchor else "",
            "content": redact_secrets(str(fact.get("content") or ""))[:160],
        })
    return out


def _strip_schedule_keys(mapping: Dict[str, Any]) -> None:
    for key in FOLLOWUP_ALL_SCHEDULE_KEYS:
        mapping.pop(key, None)
    mapping.pop("checkin_delay_hours", None)


def _legacy_section_matches_followup(
    section_key: str,
    section: Dict[str, Any],
    target_cat: str,
    target_episode: str,
    *,
    fallback_section: Optional[Dict[str, Any]] = None,
) -> bool:
    if not target_cat:
        return False
    sec_cat = "appointment" if section_key == "event" else canonical_category(section_key)
    if sec_cat != target_cat:
        return False
    sec_ep = section.get("episode_key")
    if sec_ep is None and isinstance(fallback_section, dict):
        sec_ep = fallback_section.get("episode_key")
    if target_episode and isinstance(sec_ep, str) and sec_ep.strip() and sec_ep.strip() != target_episode:
        return False
    return True


def _top_level_matches_followup(
    struct_obj: Dict[str, Any],
    target_cat: str,
    target_episode: str,
    *,
    fallback_struct: Optional[Dict[str, Any]] = None,
) -> bool:
    if not target_cat:
        return False
    raw_cat = struct_obj.get("category") or struct_obj.get("kind") or struct_obj.get("type")
    if raw_cat is None and isinstance(fallback_struct, dict):
        raw_cat = fallback_struct.get("category") or fallback_struct.get("kind") or fallback_struct.get("type")
    if raw_cat is None or canonical_category(raw_cat) != target_cat:
        return False

    raw_ep = struct_obj.get("episode_key")
    if raw_ep is None and isinstance(fallback_struct, dict):
        raw_ep = fallback_struct.get("episode_key")
    if target_episode and isinstance(raw_ep, str) and raw_ep.strip() and raw_ep.strip() != target_episode:
        return False
    return True


def _clear_legacy_pending_statuses(
    struct_obj: Dict[str, Any],
    resolved_status: str,
    *,
    target_cat: str,
    target_episode: str = "",
) -> None:
    if _top_level_matches_followup(struct_obj, target_cat, target_episode):
        for key in ("status", "state"):
            if key in struct_obj and _norm_token(struct_obj[key]) in FOLLOWUP_PENDING:
                struct_obj[key] = resolved_status
    for key, section in list(struct_obj.items()):
        if key == "followup_v1" or not isinstance(section, dict):
            continue
        if _legacy_section_matches_followup(key, section, target_cat, target_episode):
            sec_copy = dict(section)
            changed = False
            for s_key in ("status", "state"):
                if s_key in sec_copy and _norm_token(sec_copy[s_key]) in FOLLOWUP_PENDING:
                    sec_copy[s_key] = resolved_status
                    changed = True
            if changed:
                struct_obj[key] = sec_copy


def _extract_legacy_resolved_status(
    patch_struct: Dict[str, Any],
    old_struct: Dict[str, Any],
    *,
    target_cat: str,
    target_episode: str = "",
) -> str:
    if _top_level_matches_followup(patch_struct, target_cat, target_episode, fallback_struct=old_struct):
        for s_key in ("status", "state"):
            tok = _norm_token(patch_struct.get(s_key))
            if tok in FOLLOWUP_RESOLVED:
                return tok
    for key, section in patch_struct.items():
        if key == "followup_v1" or not isinstance(section, dict):
            continue
        fallback_section = old_struct.get(key) if isinstance(old_struct.get(key), dict) else None
        if _legacy_section_matches_followup(
            key, section, target_cat, target_episode, fallback_section=fallback_section
        ):
            for s_key in ("status", "state"):
                tok = _norm_token(section.get(s_key))
                if tok in FOLLOWUP_RESOLVED:
                    return tok
    return ""


def _apply_explicit_null_schedule_removals(new_fv: Dict[str, Any], merged_fv: Dict[str, Any]) -> None:
    for group in FOLLOWUP_SCHEDULE_GROUPS:
        nulled = any(
            (key in new_fv and new_fv[key] is None)
            or (key == "event" and isinstance(new_fv.get("event"), dict) and "start_at" in new_fv["event"] and new_fv["event"]["start_at"] is None)
            for key in group
        )
        if not nulled:
            continue
        active = {
            key for key in group
            if key in new_fv and new_fv[key] is not None
            and not (key == "event" and isinstance(new_fv[key], dict) and new_fv[key].get("start_at") is None)
        }
        for key in group:
            if key not in active:
                merged_fv.pop(key, None)


def reconcile_followup_patch(
    old_struct: Dict[str, Any],
    patch_struct: Dict[str, Any],
    merged_struct: Dict[str, Any],
) -> Dict[str, Any]:
    """Reconcile ``followup_v1`` lifecycle, episode continuity, and schedule fields on UPDATE."""
    out = dict(merged_struct)
    old_fv = old_struct.get("followup_v1")
    new_fv = patch_struct.get("followup_v1")

    if isinstance(new_fv, dict):
        incoming_status = _norm_token(new_fv.get("status", new_fv.get("state")))
        if isinstance(old_fv, dict):
            old_status = _norm_token(old_fv.get("status", old_fv.get("state")))
            old_cat = canonical_category(old_fv.get("category") or old_fv.get("kind") or old_fv.get("type"))
            old_ep = str(old_fv.get("episode_key") or "").strip()
            has_in_cat = any(k in new_fv and new_fv[k] is not None for k in ("category", "kind", "type"))
            in_cat = canonical_category(new_fv.get("category") or new_fv.get("kind") or new_fv.get("type"))
            in_ep = str(new_fv.get("episode_key") or "").strip()
            if old_status in FOLLOWUP_PENDING and incoming_status in FOLLOWUP_RESOLVED and (
                (has_in_cat and old_cat and in_cat != old_cat)
                or (in_ep and old_ep and in_ep != old_ep)
            ):
                out["followup_v1"] = dict(old_fv)
                return out

        cur_fv = out.get("followup_v1")
        merged_fv = dict(cur_fv) if isinstance(cur_fv, dict) else {}
        if isinstance(old_fv, dict):
            for preserved in ("category", "episode_key", "requires_preparation", "responsibility"):
                if preserved in old_fv and preserved not in new_fv and preserved not in merged_fv:
                    merged_fv[preserved] = old_fv[preserved]

        if "state" in new_fv and "status" not in new_fv:
            merged_fv["status"] = new_fv["state"]
            merged_fv.pop("state", None)
        elif "status" in new_fv:
            merged_fv.pop("state", None)

        if "category" not in new_fv and ("kind" in new_fv or "type" in new_fv):
            merged_fv["category"] = new_fv.get("kind") or new_fv.get("type")
            merged_fv.pop("kind", None)
            merged_fv.pop("type", None)
        elif "category" in new_fv:
            merged_fv.pop("kind", None)
            merged_fv.pop("type", None)

        _apply_explicit_null_schedule_removals(new_fv, merged_fv)
        target_cat = canonical_category(merged_fv.get("category") or merged_fv.get("kind") or merged_fv.get("type"))
        target_episode = str(merged_fv.get("episode_key") or "").strip()
        new_status = _norm_token(merged_fv.get("status", merged_fv.get("state")))

        if not target_cat:
            out.pop("followup_v1", None)
            return out

        if (
            isinstance(old_fv, dict) and target_episode and target_episode == old_ep and target_cat == old_cat
            and old_fv.get("notification_suppressed") is True
            and old_fv.get("dedup_lineage_episode_keys")
        ):
            merged_fv["notification_suppressed"] = True
            merged_fv["dedup_lineage_episode_keys"] = old_fv["dedup_lineage_episode_keys"]

        merged_fv.pop("episode_anchors", None)
        if new_status in FOLLOWUP_RESOLVED:
            merged_fv.pop("acknowledged", None)
            if isinstance(old_fv, dict) and target_episode and target_episode == old_ep and target_cat == old_cat:
                old_anchors = old_fv.get("episode_anchors")
                if old_status in FOLLOWUP_RESOLVED:
                    anchors = episode_calendar_anchors(old_anchors) if isinstance(old_anchors, dict) else {}
                else:
                    anchors = episode_calendar_anchors(old_fv) if old_status in FOLLOWUP_PENDING else {}
                if anchors:
                    merged_fv["episode_anchors"] = anchors
            _strip_schedule_keys(merged_fv)
            _clear_legacy_pending_statuses(
                out, new_status, target_cat=target_cat, target_episode=target_episode,
            )
        elif new_status in FOLLOWUP_PENDING:
            for group in FOLLOWUP_SCHEDULE_GROUPS:
                active = [
                    key for key in group
                    if key in new_fv and new_fv[key] is not None
                    and not (key == "event" and isinstance(new_fv[key], dict) and new_fv[key].get("start_at") is None)
                ]
                if active:
                    for key in group:
                        if key not in active:
                            merged_fv.pop(key, None)
            sets_recheck = any(new_fv.get(key) is not None for key in ("check_at", "recheck_at"))
            sets_other_schedule = any(
                (key in new_fv and new_fv[key] is not None
                 and not (key == "event" and isinstance(new_fv[key], dict) and new_fv[key].get("start_at") is None))
                for key in ("start_at", "due_at", "deadline", "eta", "event")
            )
            if (new_fv.get("acknowledged") is False
                    or sets_recheck
                    or (sets_other_schedule and new_fv.get("acknowledged") is not True)):
                merged_fv.pop("acknowledged", None)
            elif merged_fv.get("acknowledged") is True:
                merged_fv.pop("notification_question", None)

        if "responsibility" in merged_fv:
            merged_fv["responsibility"] = normalize_followup_responsibility(merged_fv["responsibility"])
        if "notification_title" in merged_fv:
            title = clean_notification_title(merged_fv["notification_title"])
            if title is None:
                merged_fv.pop("notification_title")
            else:
                merged_fv["notification_title"] = title
        # A changed subject must not retain an old question.
        if ("notification_title" in new_fv and "notification_question" not in new_fv
                and isinstance(old_fv, dict)
                and new_fv["notification_title"] != old_fv.get("notification_title")):
            merged_fv.pop("notification_question", None)
        if "notification_question" in merged_fv:
            question = clean_notification_question(merged_fv["notification_question"])
            if question is None or new_status in FOLLOWUP_RESOLVED:
                merged_fv.pop("notification_question", None)
            else:
                merged_fv["notification_question"] = question
        if "checkin_delay_hours" in merged_fv:
            delay = normalize_checkin_delay_hours(merged_fv["checkin_delay_hours"])
            if delay is None or new_status in FOLLOWUP_RESOLVED or target_cat not in CHECKIN_DELAY_CATEGORIES:
                merged_fv.pop("checkin_delay_hours", None)
            else:
                merged_fv["checkin_delay_hours"] = delay
        out["followup_v1"] = merged_fv
        return out

    if "followup_v1" in patch_struct:
        if new_fv is None:
            out.pop("followup_v1", None)
            return out
        if isinstance(old_fv, dict):
            out["followup_v1"] = dict(old_fv)
        else:
            out.pop("followup_v1", None)

    if isinstance(old_fv, dict):
        old_status = _norm_token(old_fv.get("status", old_fv.get("state")))
        target_cat = canonical_category(old_fv.get("category") or old_fv.get("kind") or old_fv.get("type"))
        target_episode = str(old_fv.get("episode_key") or "").strip()
        resolved_status = _extract_legacy_resolved_status(
            patch_struct, old_struct, target_cat=target_cat, target_episode=target_episode,
        )
        if old_status in FOLLOWUP_PENDING and resolved_status:
            cur_fv = out.get("followup_v1")
            merged_fv = dict(cur_fv) if isinstance(cur_fv, dict) else dict(old_fv)
            merged_fv["status"] = resolved_status
            merged_fv.pop("notification_question", None)
            _strip_schedule_keys(merged_fv)
            out["followup_v1"] = merged_fv

    return out
