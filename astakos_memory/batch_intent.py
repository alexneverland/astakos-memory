"""Language-independent structural validation of main-agent proposals.

A valid proposal is not evidence of owner authorization. Only the live
host-mediated human confirmation path may commit the proposed lifecycle
updates.
"""
from datetime import datetime, timedelta, timezone
import json
import re

from .text_norm import contains_secret

_EXACT_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T(?:[01][0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9])?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])")
_KEYS = {"member", "action", "check_at", "target_evidence", "action_evidence", "time_evidence"}
_MAX_HORIZON_DAYS = 730
_MARKER_RE = re.compile(r"(?<![\w/])#([1-9][0-9]?)(?!\w)")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


def exact_future_time(value, now):
    if not isinstance(value, str) or not _EXACT_TIME.fullmatch(value):
        return None
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None or now.tzinfo is None or dt <= now or dt > now + timedelta(days=_MAX_HORIZON_DAYS):
            return None
        return dt.astimezone(timezone.utc).isoformat()
    except (ValueError, OverflowError):
        return None


def _evidence_spans(evidence, user):
    if (not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 240
            or not any(c.isalnum() for c in evidence) or contains_secret(evidence)):
        return []
    # Evidence may include punctuation, but cannot split a word into pieces.
    prefix = r"(?<!\w)" if (evidence[0].isalnum() or evidence[0] == "_") else (r"(?<![\w/])" if evidence[0] == "#" else "")
    suffix = r"(?!\w)" if (evidence[-1].isalnum() or evidence[-1] == "_") else ""
    return [(m.start(), m.end()) for m in re.finditer(
        prefix + re.escape(evidence) + suffix, user)]


def _separate(left, right):
    return any(b <= c or d <= a for a, b in left for c, d in right)


def parse_batch_intent(raw, *, user, member_count, now, max_ops=8, clause_texts=None):
    """Strictly and language-independently validate a proposed decision set.

    Any invalid member rejects the whole batch. Return a normalized map of
    member -> (action, UTC check_at), or None. Passing structural validation
    validates only proposal well-formedness and evidence grounding (within
    each numbered clause when ``clause_texts`` is supplied), not owner intent.
    Evidence is verified in the reply/clause, then discarded. No
    model-generated content, metadata, or IDs may reach the store.
    """
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 16000:
        return None
    try:
        obj = json.loads(raw, object_pairs_hook=_unique_object)
    except (ValueError, TypeError, RecursionError):
        return None
    if (not isinstance(obj, dict) or set(obj) != {"decisions"}
            or not isinstance(obj["decisions"], list)
            or len(obj["decisions"]) > min(8, max_ops, member_count)):
        return None
    out = {}
    for item in obj["decisions"]:
        if not isinstance(item, dict) or set(item) != _KEYS:
            return None
        index = item["member"]
        action = item["action"]
        if (type(index) is not int or not 1 <= index <= member_count or index in out
                or not isinstance(action, str) or action not in {"complete", "cancel", "reschedule"}):
            return None
        if clause_texts is not None:
            if index not in clause_texts:
                return None
            evidence_scope = clause_texts[index]
        else:
            evidence_scope = user
        target_ev = item["target_evidence"]
        action_ev = item["action_evidence"]
        target_spans = _evidence_spans(target_ev, evidence_scope)
        action_spans = _evidence_spans(action_ev, evidence_scope)
        if (target_ev == action_ev
                or not target_spans or not action_spans or not _separate(target_spans, action_spans)):
            return None
        markers = [int(k) for k in _MARKER_RE.findall(target_ev)]
        if markers and set(markers) != {index}:
            return None
        check_at = item["check_at"]
        if action == "reschedule":
            check_at = exact_future_time(check_at, now)
            time_spans = _evidence_spans(item["time_evidence"], evidence_scope)
            if check_at is None or not time_spans or not _separate(target_spans, time_spans):
                return None
        elif check_at is not None or item["time_evidence"] is not None:
            return None
        out[index] = (action, check_at)
    return out
