"""Atomic SQLite WAL + FTS5 + VectorSearchBackend + structured entity/relationship store."""

from __future__ import annotations

from collections import Counter, OrderedDict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .batch_intent import exact_future_time

import numpy as np

from .authz import (
    APPLICABLE_CHANNELS,
    AccessContext,
    can_expand_relationship,
    can_mutate_target,
    can_read_fact,
    can_write_fact,
    canonical_profile_id,
    normalize_visibility,
    sql_read_filter,
    sql_retrieval_filter,
)
from .ambiguity_resolver import empty_ambiguity_telemetry, merge_ambiguity_telemetry
from .embedder import Embedder
from .followup import AGENT_EXECUTION_STATUSES, FOLLOWUP_CANCELLED, FOLLOWUP_COMPLETED, FOLLOWUP_PENDING, FOLLOWUP_RESOLVED, FOLLOWUP_STATUS_ALIASES, canonical_status, normalize_followup_responsibility, clean_notification_question, clean_notification_title, get_followup_responsibility, is_archived_unconfirmed_followup, is_notification_suppressed_followup, is_pending_tracked_followup, is_tracked_followup_fact, project_followup_for_shortlist, reconcile_followup_patch, sanitize_followup_v1
from .text_norm import (
    FEEDBACK_KINDS,
    build_phonetic_vocab_from_texts,
    contains_private_marker,
    contains_secret,
    extract_all_dates,
    extract_comparison_signals,
    extract_query_temporal_intent,
    extract_strong_ids,
    fold_greek,
    folded_tokens,
    greek_stem,
    is_greeklish_query,
    memory_validity,
    normalize_greeklish_query,
    parse_as_of_instant,
    payload_contains_private_marker,
    payload_contains_secret,
)
from .document import KEY as DOCUMENT_KEY, document_slot, document_slot_reserved, has_document, project_document, validate_code_query, validate_document
from .recall_trace import (
    DEFAULT_MAX_TRACES_PER_PROFILE,
    PreparedRecallTrace,
    RecallTraceCollector,
    _is_plausible_native_actor_id,
    build_recall_explanation,
    clamp_max_traces,
    cleanup_legacy_v1_trace_files,
    drop_recall_trace_schema,
    get_recall_trace_rollback_seq,
    get_recall_trace_state,
    has_recall_trace_table,
    insert_prepared_trace_on_conn,
    is_unsafe_trace_path,
    read_tracing_config_under_lock,
    scrub_recall_traces_on_conn,
    set_recall_trace_authorized_on_conn,
)
from .recovery import (
    DEFAULT_LEASE_SECONDS,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MAX_QUEUE_ITEMS,
    DEFAULT_SEEN_TURNS_MAX,
    DEFAULT_TTL_HOURS,
    compute_backoff_seconds,
    init_recovery_schema,
    is_delayed_followup_overdue,
    parse_iso_utc,
    payload_has_secret_or_private,
)
from .vector_backend import NumpyExactCosineBackend, SqliteVecBackend, VectorSearchBackend

SCHEMA_VERSION = 3
NATIVE_MEMORY_PROVENANCE_SOURCE = "hermes_native_memory"
_NON_CODE_FACT_SQL = (
    "json_type(CASE WHEN json_valid({column}) THEN {column} ELSE '{{}}' END, "
    "'$.document_v1.code_edge') IS NULL"
)
_SAFE_SCOPE_VERSION_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_NATIVE_MIRROR_COUNTER_KEYS = (
    "added",
    "replaced",
    "removed",
    "skipped_origin",
    "skipped_authz",
    "skipped_privacy",
    "skipped_dedup_or_revoked",
    "skipped_unmatched",
)


def native_memory_provenance_ref(target: str, content: str) -> str:
    """Stable opaque provenance key derived from target and folded text (zero raw prose)."""
    clean_t = str(target or "memory").strip().lower()
    if clean_t not in {"memory", "user"}:
        clean_t = "memory"
    clean_c = " ".join(str(content or "").split())
    digest = hashlib.sha256(fold_greek(clean_c).encode("utf-8")).hexdigest()[:16]
    return f"native:{clean_t}:{digest}"

MEMORY_TYPES = frozenset(
    {"fact", "preference", "decision", "event", "procedure", "relationship", "temporary_state"}
)
VERIFICATION_STATES = frozenset(
    {"user_confirmed", "verified", "assistant_inferred", "uncertain"}
)
_MULTI_VALUE_TYPES = frozenset({"event", "preference", "temporary_state", "relationship"})
_EPISODIC_MEMORY_TYPES = frozenset({"event", "temporary_state"})
_EPISODIC_RELATION_TYPES = frozenset({"follow_up", "state_update", "temporary_state"})
_LITERAL_DATE_RE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")
_CORRECTION_RE = re.compile(
    r"\b(?:πλεον|αλλαξε|αντι\s+για|δεν\s+ειναι\s+πια|μεταφερθηκε|σταματησε|"
    r"λαθοσ|δεν\s+ειναι\s+σωστ\w*|διορθωσ\w*|δεν\s+ισχυει|παλιωσ\w*|"
    r"lathos|den\s+einai\s+s(?:w|o)st\w*|den\s+isxyei|den\s+ischyei|diorthos\w*|"
    r"changed\s+to|now\s+uses|switched\s+to|instead\s+of|no\s+longer|replaced\s+with|"
    r"wrong|incorrect|inaccurate|not\s+true|outdated|no\s+longer\s+valid|actually)\b"
)


class _BatchRollback(Exception):
    """Internal control flow to roll back an entire atomic lifecycle batch."""

    def __init__(self, result: Dict[str, Any]) -> None:
        super().__init__(result.get("reason") or "batch_rollback")
        self.result = result


def lifecycle_schedule_allowed(fact: Mapping[str, Any], value: str, now: datetime) -> bool:
    """Check hard bounds known to Memory. Bridge owns delivery eligibility and policy."""
    requested = exact_future_time(value, now)
    if requested is None:
        return False
    structured = fact.get("structured_value") or {}
    envelope = structured.get("followup_v1") or {}
    event = envelope.get("event") or {}
    if not isinstance(event, dict):
        return False
    starts = []
    bounds = [fact.get("valid_until"), envelope.get("due_at"), envelope.get("deadline")]
    if (project_followup_for_shortlist(structured) or {}).get("category") == "appointment":
        starts = [v for v in (envelope.get("start_at"), event.get("start_at")) if v is not None]
        if not starts:
            return False  # A check-in cannot serve as its own event boundary.
        bounds.extend(starts)
    try:
        instant = datetime.fromisoformat(requested)
        event_bounds = []
        for index, value in enumerate(bounds):
            if value is None:
                continue
            boundary = datetime.fromisoformat(value)
            if boundary.tzinfo is None:
                if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
                    return False
                zone = ZoneInfo(envelope.get("timezone") or structured.get("timezone") or "")
                possibilities = [boundary.replace(tzinfo=zone, fold=fold).astimezone(timezone.utc)
                                 for fold in (0, 1)]
                if any(dt.astimezone(zone).replace(tzinfo=None) != boundary for dt in possibilities):
                    return False
                boundary = min(possibilities)
            if instant >= boundary:
                return False
            if index >= 3:
                event_bounds.append(boundary)
        return len(set(event_bounds)) <= 1
    except (ValueError, TypeError, OverflowError, ZoneInfoNotFoundError):
        return False


def _confirmation_wall_clock() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now(now: Optional[datetime] = None) -> str:
    dt = now or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _expiry_instant(value: str) -> datetime:
    instant = datetime.fromisoformat(value)
    return instant if instant.tzinfo is not None else instant.replace(tzinfo=timezone.utc)


def _expiry_is_current(expiry: Optional[str], now_iso: str) -> bool:
    try:
        return expiry is None or _expiry_instant(expiry) > _expiry_instant(now_iso)
    except (ValueError, TypeError, OverflowError):
        return False


def _earliest_expiry(*values: Optional[str]) -> Optional[str]:
    return min((value for value in values if value is not None), key=_expiry_instant, default=None)


def _interval_is_current(start: str, end: Optional[str], now_iso: str) -> bool:
    try:
        now = _expiry_instant(now_iso)
        return _expiry_instant(start) <= now and (end is None or now < _expiry_instant(end))
    except (ValueError, TypeError, OverflowError):
        return False


def canonical_entity_id(name: str) -> str:
    folded = re.sub(r"\s+", " ", fold_greek(name or "")).strip()
    if not folded:
        return ""
    return re.sub(r"[^a-z0-9α-ω]+", "_", folded).strip("_")


def looks_like_memory_correction(text: str) -> bool:
    return bool(_CORRECTION_RE.search(" ".join(folded_tokens(text))))


def _is_episode(memory_type: Optional[str], relation_type: str) -> bool:
    return memory_type in _EPISODIC_MEMORY_TYPES or relation_type.strip().lower() in _EPISODIC_RELATION_TYPES


def memory_looks_episodic(
    new_fact: str,
    old_content: str,
    *,
    new_memory_type: str = "",
    new_relation_type: str = "",
    new_state_markers: Sequence[str] = (),
) -> bool:
    if _is_episode(new_memory_type.strip().lower(), new_relation_type):
        return True
    if new_state_markers:
        return True
    m_new = _LITERAL_DATE_RE.search(new_fact or "")
    m_old = _LITERAL_DATE_RE.search(old_content or "")
    if m_new and m_old and m_new.group(0) != m_old.group(0):
        return True
    return False


def _signals_conflict(a_text: str, b_text: str, a_struct: Dict[str, Any], b_struct: Dict[str, Any]) -> bool:
    sa = extract_comparison_signals(a_text)
    sb = extract_comparison_signals(b_text)
    if sa["negated"] != sb["negated"]:
        return True
    if sa["numbers"] != sb["numbers"]:
        return True
    if sa["weekdays"] != sb["weekdays"]:
        return True
    if a_struct and b_struct and a_struct != b_struct:
        return True
    return False


def _validated_structured_object(value: Any) -> Dict[str, Any]:
    """Copy a JSON object without silently coercing keys, tuples or non-finite numbers."""
    def copy_item(item: Any, depth: int) -> Any:
        if depth > 64:
            raise ValueError("structured value too deep")
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise ValueError("JSON object keys must be strings")
            return {key: copy_item(child, depth + 1) for key, child in item.items()}
        if type(item) is list:
            return [copy_item(child, depth + 1) for child in item]
        if item is None or type(item) in (str, int, bool):
            return item
        if type(item) is float and float('-inf') < item < float('inf'):
            return item
        raise ValueError("not a JSON value")

    if type(value) is not dict:
        raise ValueError("structured value must be an object")
    return copy_item(value, 0)


def _patch_structured(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in patch.items():
        previous = result.get(key)
        result[key] = _patch_structured(previous, value) if isinstance(previous, dict) and isinstance(value, dict) else value
    return result


def _structured_equal(left: Any, right: Any) -> bool:
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_structured_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_structured_equal(a, b) for a, b in zip(left, right))
    return left == right


_GR_LOC_PREPS = frozenset({
    "σε", "στο", "στη", "στην", "στον", "στα",
    "se", "sto", "sti", "stin", "ston", "sta",
})
_PREDICATE_STEM_ALIASES = {
    "φιλοξενειται": "hosted_on", "filoxeneitai": "hosted_on",
    "τρεχει": "runs_on", "trexei": "runs_on", "trechei": "runs_on",
    "χρησιμοποιει": "uses", "xrisimopoiei": "uses", "chrisimopoiei": "uses",
    "εξαρταται": "depends_on", "exartatai": "depends_on",
}
_RELATION_FIELDS = ("subject_entity_id", "predicate", "object_entity_id")
_QUOTE_CHARS = frozenset("\"'`«»“”")
_NEGATION_TOKENS = frozenset({
    "not", "no", "never", "isnt", "arent", "wasnt", "werent", "doesnt", "dont", "didnt",
    "cant", "wont", "δεν", "μην", "οχι", "den", "min", "oxi",
})
_REL_AUX_ADVERBS = frozenset({
    "is", "are", "was", "were", "does", "do", "did", "has", "have", "still", "currently",
    "now", "also", "always", "actually", "longer", "anymore",
    "πια", "πλεον", "τωρα", "ακομα", "επισησ", "pia", "pleon", "twra", "tora", "akoma",
})
_OBJECT_LEADING_MODIFIERS = frozenset({
    "the", "a", "an", "ο", "η", "το", "τον", "την", "τη", "τα", "του", "τησ", "των", "τουσ", "τισ",
    "o", "i", "to", "ton", "tin", "thn", "ta",
    "project", "gateway", "server", "service", "node", "cluster", "host", "system",
    "υπηρεσια", "κομβο", "κομβοσ", "εργο", "συστημα",
})
_HYPOTHETICAL_OR_QUOTE_CUE_RE = re.compile(
    r"\b(?:if|whether|suppose|assuming|maybe|perhaps|might|could|would|hypothetically|"
    r"probably|possibly|unsure|"
    r"example|quote|quoted|sample|αν|εαν|μηπωσ|ισωσ|μαλλον|υποθετικα|παραδειγμα|"
    r"ean|mipws|mipos|isws|isos|mallon|paradeigma)\b"
)
# "an" is both an English determiner and the Greeklish conditional "an" (Greek).
# Recognize plausible English article heads, but retain explicit Greek/Greeklish
# conditional cues even in code-switched sentences. This is a conservative
# lexical heuristic, not a general language classifier.
_AN_RE = re.compile(r"\ban\b")
_AN_ENGLISH_INITIALISMS = frozenset({
    "ai", "api", "fbi", "fda", "fhir", "hmac", "http", "https", "html", "id",
    "ip", "mri", "mcp", "nfc", "nft", "rna", "sql", "ssh", "ssl", "tls",
    "xml", "xray", "x-ray", "llm", "lxc", "nginx", "nvme", "s3", "sqlite",
})
_AN_ENGLISH_START_RE = re.compile(r"(?:[aeiou][a-z0-9-]+|h(?:onest|our|eir|onor)[a-z-]*)")
_AN_GREEKLISH_HEAD_RE = re.compile(
    r"(?:ola|oloi|oles|autos|auto|afto|aftos|afti|emeis|eseis|egw|ego|esy|esi|"
    r"ertho|erthw|eltho|elthw|arxise|arxisei|anoikse|anikse|irthe|hrthe|"
    r"ekane|elave|epese|exeis|exete|eiste|[a-z]{2,}(?:ei|ai|oun|oune|oume))"
)
_AN_GREEKLISH_CONTEXT_RE = re.compile(
    r"\b(?:den|tha|prepei|kai|alla|petyxei|petuxei|doulepsei|"
    r"allaksei|allaxei|ginei|einai|exei|exoume|erthei|leitourgei|"
    r"arxise|anoikse|irthe|ekane|elave|epese|exeis|exete|eiste|"
    r"[a-z]{3,}(?:psei|tsei|fsei|thei|xei|tai|oun|oune|oume))\b"
)


def _has_hypothetical_or_quote_cue(text: str) -> bool:
    folded = fold_greek(text)
    if _HYPOTHETICAL_OR_QUOTE_CUE_RE.search(folded):
        return True
    for match in _AN_RE.finditer(folded):
        tail = re.split(r"[,;.!?\u037e]", folded[match.end():], maxsplit=1)[0].strip()
        head_match = re.match(r"`([a-z0-9-]+)`|([a-z0-9-]+)", tail)
        if not head_match:
            return True
        head = head_match.group(1) or head_match.group(2)
        if head not in _AN_ENGLISH_INITIALISMS and (
            not _AN_ENGLISH_START_RE.fullmatch(head)
            or _AN_GREEKLISH_HEAD_RE.fullmatch(head)
        ):
            return True
        context = tail[head_match.end():] if head in _AN_ENGLISH_INITIALISMS else tail
        if (re.search(r"[\u0370-\u03ff]", tail) or is_greeklish_query(context)
                or _AN_GREEKLISH_CONTEXT_RE.search(context)):
            return True
    return False


_CLAUSE_RESET_RE = re.compile(
    r"(?:;|,\s*(?:and|but|however|και|αλλα|ομωσ|kai|alla|omws)\b|\b(?:but|however|αλλα|ομωσ|alla|omws)\b)"
)
_TRAILING_RETRACTION_RE = re.compile(
    r"^\s*(?:"
    r"[,—–\-]*\s*(?:not really|not actually|not true|not accurate|not correct|no longer|not anymore|"
    r"just kidding|never mind|nevermind|δεν ισχυει|οχι αληθεια|oxi alitheia|"
    r"οχι πραγματικα|oxi pragmatika|πλακα κανω|plaka kanw)\b"
    r"|(?:is|was|are|were|that is|thats|which is|αυτο ειναι|auto einai)\s+"
    r"(?:not\s+(?:true|right|accurate|correct|real|actually)|false|untrue|wrong|"
    r"ψευδεσ|λαθοσ|lathos|psevdes|pseudes|ακυρο|akyro|akuro)\b"
    r"|(?:,|—|–|-)+\s*(?:(?:wait|actually|sorry)\s+)?(?:no|not|οχι|oxi)(?=\s*(?:[,—–\-.;!?\u037e]|$))"
    r")"
)
_NEGATIVE_REINFORCEMENT_RE = re.compile(
    r"^\s*[,\u2014\u2013-]*\s*(?:not anymore|no longer)[.!?;]?\s*$"
)
_PREFIX_DENIAL_RE = re.compile(r"\b(?:false|wrong|\u03c8\u03b5\u03c5\u03b4\u03b5\u03c3|\u03bb\u03b1\u03b8\u03bf\u03c3)\s+(?:that|\u03bf\u03c4\u03b9)\b")


def _prefix_denies_assertion(prefix: str) -> bool:
    return (_PREFIX_DENIAL_RE.search(prefix) is not None
            or any(tok in _NEGATION_TOKENS for tok in _clause_tokens(prefix)))


_META_NON_ASSERTION_RE = re.compile(
    r"\b(?:only an example|just an example|for example|hypothetically|not real|just testing|"
    r"μονο παραδειγμα|ενα παραδειγμα|υποθετικα|mono paradeigma|ena paradeigma|ypothetika)\b"
)
_CORE_PREDICATE_VERBS = {
    "hosted_on": (frozenset({"hosted"}), frozenset({"on", "in", "at"}),
                  frozenset({"φιλοξενειται", "filoxeneitai"}), _GR_LOC_PREPS),
    "runs_on": (frozenset({"runs", "run", "running"}), frozenset({"on"}),
                frozenset({"τρεχει", "trexei", "trechei"}), _GR_LOC_PREPS),
    "depends_on": (frozenset({"depends", "depend", "depending"}), frozenset({"on"}),
                   frozenset({"εξαρταται", "exartatai"}), frozenset({"απο", "apo"})),
}
_USES_VERBS = frozenset({"uses", "use", "using", "χρησιμοποιει", "xrisimopoiei", "chrisimopoiei"})


def _canonical_predicate(pred: str) -> str:
    if pred in _PREDICATE_STEM_ALIASES:
        return _PREDICATE_STEM_ALIASES[pred]
    head, sep, tail = pred.partition("_")
    if sep:
        if head in {"φιλοξενειται", "filoxeneitai"} and tail in _GR_LOC_PREPS:
            return "hosted_on"
        if head in {"τρεχει", "trexei", "trechei"} and tail in _GR_LOC_PREPS:
            return "runs_on"
        if head in {"εξαρταται", "exartatai"} and tail in {"απο", "apo"}:
            return "depends_on"
    return pred


def _relationship_key(edge):
    return tuple(edge[field] for field in _RELATION_FIELDS)


def relationship_mentions(content: str, edge: Mapping[str, Any]) -> bool:
    """Check that the two named endpoints occur in the supporting text."""
    words = " " + " ".join(folded_tokens(content)) + " "
    return all(
        " " + " ".join(tokens) + " " in words
        for tokens in (folded_tokens(edge["subject_name"]), folded_tokens(edge["object_name"]))
    )


def _is_question_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.endswith(("?", "\u037e")):
        return True
    return stripped.endswith(";") and any("\u0370" <= ch <= "\u03ff" for ch in stripped)


def _entity_token_matches(token: str, entity_token: str) -> bool:
    if token == entity_token:
        return True
    if len(token) >= 5 and len(entity_token) >= 5 and not token.isascii() and not entity_token.isascii():
        return greek_stem(token) == greek_stem(entity_token)
    return False


def _find_entity_spans(tokens: Sequence[str], entity_tokens: Sequence[str]) -> List[Tuple[int, int]]:
    width = len(entity_tokens)
    if not width or width > len(tokens):
        return []
    return [
        (idx, idx + width)
        for idx in range(len(tokens) - width + 1)
        if all(_entity_token_matches(tokens[idx + offset], entity_tokens[offset]) for offset in range(width))
    ]


def _english_verb_stem(word: str) -> str:
    if len(word) >= 5 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) >= 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) >= 4 and word.endswith(("es", "ed")):
        return word[:-2]
    if len(word) >= 4 and word.endswith(("s", "e")):
        return word[:-1]
    return word


def _predicate_token_matches(clause_tok: str, pred_tok: str, *, allow_ed: bool) -> bool:
    if clause_tok == pred_tok:
        return True
    if clause_tok.isascii() and pred_tok.isascii() and len(clause_tok) >= 3 and len(pred_tok) >= 3:
        if clause_tok.endswith("ed") and not allow_ed and not pred_tok.endswith("ed"):
            return False
        return _english_verb_stem(clause_tok) == _english_verb_stem(pred_tok)
    if (not clause_tok.isascii() and not pred_tok.isascii()
            and len(clause_tok) >= 5 and len(pred_tok) >= 5):
        return greek_stem(clause_tok) == greek_stem(pred_tok)
    return False


def _core_matches_predicate(core: Tuple[str, ...], predicate: str) -> bool:
    if not core:
        return False
    if predicate == "uses":
        return len(core) == 1 and core[0] in _USES_VERBS
    if predicate in _CORE_PREDICATE_VERBS:
        en_verbs, en_preps, gr_verbs, gr_preps = _CORE_PREDICATE_VERBS[predicate]
        return len(core) == 2 and (
            (core[0] in en_verbs and core[1] in en_preps)
            or (core[0] in gr_verbs and core[1] in gr_preps)
        )
    parts = tuple(p for p in predicate.split("_") if p)
    if not 1 <= len(parts) <= 3 or len(core) != len(parts) or not any(len(p) >= 3 for p in parts):
        return False
    allow_ed = predicate.endswith(("_by", "_on", "_in", "_at", "_to"))
    return all(_predicate_token_matches(c, p, allow_ed=allow_ed) for c, p in zip(core, parts))


def _clause_supports_relationship(
    clause: str, edge: Mapping[str, Any], *, quote_context: Optional[Tuple[str, int]] = None,
) -> bool:
    stripped = " ".join(clause.split())
    if not stripped or _is_question_text(stripped):
        return False
    if stripped[0] in (_QUOTE_CHARS - {"`"}) or stripped[-1] in (_QUOTE_CHARS - {"`"}):
        return False
    subj_tokens = folded_tokens(edge["subject_name"])
    obj_tokens = folded_tokens(edge["object_name"])
    if not subj_tokens or not obj_tokens or len(subj_tokens) > 6 or len(obj_tokens) > 6:
        return False
    cleaned = re.sub(r"(?<=\w)['’](?=\w)", "", fold_greek(stripped))
    spans = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[^\W_]+", cleaned)]
    tokens = [tok for tok, _, _ in spans]
    subj_spans = _find_entity_spans(tokens, subj_tokens)
    obj_spans = _find_entity_spans(tokens, obj_tokens)
    if not subj_spans or not obj_spans:
        return False
    pred = edge["predicate"]
    pol = edge["polarity"]
    for s_start, s_end in subj_spans:
        # Check the assertion's own prefix, not merely the last few words or
        # the boundary of the model-selected evidence (which may be the whole sentence).
        prefix = cleaned[:spans[s_start][1]]
        resets = list(_CLAUSE_RESET_RE.finditer(prefix))
        prefix_tail = prefix[resets[-1].end():] if resets else prefix
        if pol == "positive" and _prefix_denies_assertion(prefix_tail):
            continue
        for o_start, o_end in obj_spans:
            if s_end >= o_start:
                continue
            gap_raw = cleaned[spans[s_end - 1][2]:spans[o_start][1]]
            if any(ch in gap_raw for ch in ",;:()\"«»"):
                continue
            between = tokens[s_end:o_start]
            if not 1 <= len(between) <= 6:
                continue
            if "by" in between and not pred.endswith("_by"):
                continue
            if "απο" in between and pred != "depends_on" and not pred.endswith(("_απο", "_by")):
                continue
            has_neg = any(tok in _NEGATION_TOKENS for tok in between)
            if (pol == "positive" and has_neg) or (pol == "negated" and not has_neg):
                continue
            # Test the actual predicate span for quotation. Inline backticks
            # around individual entity names are not a quoted assertion.
            quoted_text, offset = quote_context or (cleaned, 0)
            if _span_inside_quotes(
                quoted_text, offset + spans[s_end][1], offset + spans[o_start - 1][2],
                adjacent=False,
            ):
                continue
            suffix = cleaned[spans[o_end - 1][2]:].lstrip("`").lstrip()
            if (_TRAILING_RETRACTION_RE.search(suffix)
                    and not (pol == "negated" and _NEGATIVE_REINFORCEMENT_RE.fullmatch(suffix))):
                continue
            after = tokens[o_end:o_end + 3]
            # "Orion, not Atlas" is an object contrast, not a retraction of
            # Orion. The retraction regex above still rejects "not really".
            if (pol == "positive" and after and after[0] in _NEGATION_TOKENS
                    and not suffix.startswith((",", ";"))):
                continue
            rem = [tok for tok in between if tok not in _NEGATION_TOKENS and tok not in _REL_AUX_ADVERBS]
            if not rem:
                continue
            # Try exact predicate core and up to two trailing object articles/classifiers.
            for strip_n in range(min(3, len(rem))):
                if strip_n > 0 and rem[-strip_n] not in _OBJECT_LEADING_MODIFIERS:
                    break
                core = tuple(rem[:len(rem) - strip_n] if strip_n else rem)
                if _core_matches_predicate(core, pred):
                    return True
    return False


def _clause_tokens(text: str) -> List[str]:
    return re.findall(r"[^\W_]+", re.sub(r"(?<=\w)['’](?=\w)", "", fold_greek(text)))


def _span_inside_quotes(stmt: str, pos: int, end: int, *, adjacent: bool = True) -> bool:
    before, after = stmt[:pos], stmt[end:]
    left_trimmed, right_trimmed = before.rstrip(), after.lstrip()
    if adjacent and ((left_trimmed and left_trimmed[-1] in _QUOTE_CHARS)
                     or (right_trimmed and right_trimmed[0] in _QUOTE_CHARS)):
        return True
    if before.count('"') % 2 == 1 or before.count("`") % 2 == 1:
        return True
    if before.count("«") > before.count("»") or before.count("\u201c") > before.count("\u201d"):
        return True
    if before.count("\u2018") > len(re.findall(r"(?<!\w)\u2019|\u2019(?!\w)", before)):
        return True
    sq_before = re.sub(r"(?<=\w)'(?=\w)", "", before)
    sq_after = re.sub(r"(?<=\w)'(?=\w)", "", after)
    return sq_before.count("'") % 2 == 1 and "'" in sq_after


def _supports_relationship(content: str, edge: Mapping[str, Any]) -> bool:
    """Verify a direct, directional, polarity-matched clause assertion in Greek, Greeklish or English."""
    text = " ".join((content or "").split())
    if not text:
        return False
    # Match each complete sentence while retaining quote state across sentence
    # boundaries. Splitting again at commas can discard denial/retraction context.
    folded = re.sub(r"(?<=\w)['\u2019](?=\w)", "", fold_greek(text))
    boundaries = list(re.finditer(r"(?<=[.!?\u037e\u2026])\s+|[\r\n]+", folded))
    start = 0
    for boundary in [*boundaries, None]:
        stop = boundary.start() if boundary is not None else len(folded)
        sent = folded[start:stop]
        if sent and not _has_hypothetical_or_quote_cue(sent):
            if _clause_supports_relationship(sent, edge, quote_context=(folded, start)):
                return True
        if boundary is not None:
            start = boundary.end()
    return False


def _owner_statement_supports_excerpt(
    owner_statements: Sequence[str],
    excerpt: str,
    *,
    polarity: str = "positive",
) -> bool:
    """Confirm excerpt appears literally in an owner message outside quotes, questions, or non-assertions."""
    clean_excerpt = " ".join(excerpt.split())
    if not clean_excerpt or len(excerpt) > 360:
        return False
    if (clean_excerpt[0] in (_QUOTE_CHARS - {"`"})
            or clean_excerpt[-1] in (_QUOTE_CHARS - {"`"}) or _is_question_text(clean_excerpt)):
        return False
    if _has_hypothetical_or_quote_cue(clean_excerpt):
        return False
    for raw_stmt in owner_statements:
        if not isinstance(raw_stmt, str) or not raw_stmt.strip():
            continue
        stmt = " ".join(raw_stmt.split())
        if _META_NON_ASSERTION_RE.search(fold_greek(stmt)):
            continue
        search_from = 0
        while True:
            pos = stmt.find(clean_excerpt, search_from)
            if pos == -1:
                break
            search_from = pos + 1
            end = pos + len(clean_excerpt)
            if (pos > 0 and stmt[pos - 1].isalnum()) or (end < len(stmt) and stmt[end].isalnum()):
                continue
            if _span_inside_quotes(stmt, pos, end):
                continue
            sent_start = 0
            for idx in range(pos - 1, -1, -1):
                if stmt[idx] in ".!?\u037e\n":
                    sent_start = idx + 1
                    break
            if clean_excerpt[-1] in ".!?\u037e\n" or (
                clean_excerpt[-1] == ";" and any("\u0370" <= c <= "\u03ff" for c in stmt[sent_start:end])
            ):
                sent_end = end
            else:
                sent_end = len(stmt)
                for idx in range(end, len(stmt)):
                    if stmt[idx] in ".!?\u037e\n" or (
                        stmt[idx] == ";" and any("\u0370" <= c <= "\u03ff" for c in stmt[sent_start:idx + 1])
                    ):
                        sent_end = idx + 1
                        break
            enclosing = stmt[sent_start:sent_end].strip()
            if _is_question_text(enclosing) or _has_hypothetical_or_quote_cue(enclosing):
                continue
            if polarity == "positive":
                prefix_folded = fold_greek(stmt[sent_start:pos])
                resets = list(_CLAUSE_RESET_RE.finditer(prefix_folded))
                prefix_tail = prefix_folded[resets[-1].end():] if resets else prefix_folded
                if _prefix_denies_assertion(prefix_tail):
                    continue
            suffix_folded = re.sub(r"(?<=\w)['’](?=\w)", "", fold_greek(stmt[end:sent_end]))
            if (_TRAILING_RETRACTION_RE.search(suffix_folded)
                    and not (polarity == "negated" and _NEGATIVE_REINFORCEMENT_RE.fullmatch(suffix_folded))):
                continue
            return True
    return False


def _split_child_supports_prior(parent_content: str, child_content: str, prior: Mapping[str, Any]) -> bool:
    if _supports_relationship(child_content, prior):
        return True
    if _supports_relationship(parent_content, prior):
        return False
    if not relationship_mentions(child_content, prior):
        return False
    if prior["polarity"] == "positive" and extract_comparison_signals(child_content)["negated"]:
        return False
    return fold_greek(child_content).rstrip(".!?;\u037e ") in fold_greek(parent_content)


def _normalize_relationships(
    raw_rels: Optional[Sequence[Dict[str, Any]]],
    *,
    fallback_subject: str = "",
    diagnostics: Optional[Counter] = None,
    supporting_text: Optional[str] = None,
    owner_statement: Optional[Any] = None,
    retained_edges: Optional[Set[Tuple[Tuple[str, str, str], str]]] = None,
) -> List[Dict[str, Any]]:
    counts = diagnostics if diagnostics is not None else Counter()
    if raw_rels is None:
        return []
    if not isinstance(raw_rels, (list, tuple)):
        counts.update({"proposed": 1, "rejected_shape": 1})
        return []
    counts["proposed"] += len(raw_rels)
    if len(raw_rels) > 16:
        counts["rejected_limit"] += len(raw_rels) - 16
    owner_statements: Optional[Tuple[str, ...]] = None
    if owner_statement is not None:
        if isinstance(owner_statement, str):
            owner_statements = (owner_statement,) if owner_statement.strip() else ()
        elif isinstance(owner_statement, (list, tuple)):
            owner_statements = tuple(s for s in owner_statement if isinstance(s, str) and s.strip())
        else:
            owner_statements = ()
    out = {}
    conflicted = set()
    evidenced_keys: Set[Tuple[str, str, str]] = set()
    for item in raw_rels[:16]:
        if not isinstance(item, dict):
            counts["rejected_shape"] += 1
            continue
        if payload_contains_secret(item) or payload_contains_private_marker(item):
            counts["rejected_secret"] += 1
            continue
        if set(item) - {
            "subject", "subject_name", "predicate", "object", "object_name", "polarity", "confidence",
            "evidence",
        }:
            counts["rejected_shape"] += 1
            continue
        subj = item.get("subject", item.get("subject_name", fallback_subject))
        obj = item.get("object", item.get("object_name"))
        raw_pred = item.get("predicate")
        pol = item.get("polarity", "positive")
        conf = item.get("confidence", 0.9)
        if (not all(isinstance(value, str) and 0 < len(value) <= 120 for value in (subj, obj, raw_pred))
                or pol not in ("positive", "negated")
                or type(conf) not in (int, float) or not 0 < conf <= 1):
            counts["rejected_value"] += 1
            continue
        subj, obj = " ".join(subj.split()), " ".join(obj.split())
        pred = re.sub(r"[ _-]+", "_", fold_greek(raw_pred).strip())
        sid, oid = canonical_entity_id(subj), canonical_entity_id(obj)
        if (not sid or not oid or sid == oid or not folded_tokens(subj) or not folded_tokens(obj)
                or not re.fullmatch(r"[a-zα-ω][a-zα-ω0-9]*(?:_[a-zα-ω0-9]+)*", pred)
                or len(pred) > 64):
            counts["rejected_identity"] += 1
            continue
        edge = {
            "subject_name": subj, "subject_entity_id": sid,
            "predicate": _canonical_predicate(pred),
            "object_name": obj, "object_entity_id": oid,
            "polarity": pol,
            "confidence": float(conf),
        }
        key = _relationship_key(edge)
        is_retained = retained_edges is not None and (key, pol) in retained_edges
        passed_owner_evidence = False
        if is_retained:
            if supporting_text is not None and (
                not relationship_mentions(supporting_text, edge)
                or (pol == "positive" and extract_comparison_signals(supporting_text)["negated"]
                    and not _supports_relationship(supporting_text, edge))
            ):
                counts["rejected_evidence"] += 1
                continue
        elif owner_statements is not None:
            excerpt = item.get("evidence")
            if (not isinstance(excerpt, str)
                    or not _owner_statement_supports_excerpt(owner_statements, excerpt, polarity=pol)
                    or not _supports_relationship(excerpt, edge)
                    or supporting_text is None or not _supports_relationship(supporting_text, edge)):
                counts["rejected_evidence"] += 1
                continue
            passed_owner_evidence = True
        elif supporting_text is not None and not relationship_mentions(supporting_text, edge):
            counts["rejected_evidence"] += 1
            continue
        if key in conflicted:
            counts["rejected_conflict"] += 1
        elif key not in out:
            out[key] = edge
            if passed_owner_evidence:
                evidenced_keys.add(key)
        elif out[key]["polarity"] != pol:
            del out[key]
            evidenced_keys.discard(key)
            conflicted.add(key)
            counts["rejected_conflict"] += 2
        else:
            counts["unchanged"] += 1
    counts["validated"] += len(out)
    if evidenced_keys:
        counts["evidence_validated"] += len(evidenced_keys)
    return list(out.values())


def _overlay_split_fields(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    """Keep nested metadata on the child explicitly assigned its top-level field."""
    result = dict(base)
    for key, value in patch.items():
        prior = base.get(key)
        result[key] = _overlay_split_fields(prior, value) if isinstance(prior, dict) and isinstance(value, dict) else value
    return result


def _merge_structured_fields(result: Dict[str, Any], fields: Dict[str, Any]) -> bool:
    """Accumulate complementary JSON objects; do not pick a winner for conflicting leaves."""
    for key, value in fields.items():
        if key not in result:
            result[key] = value
        elif isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = dict(result[key])
            if not _merge_structured_fields(result[key], value):
                return False
        elif type(result[key]) is not type(value) or result[key] != value:
            return False
    return True


def _source_channel_allowed(ctx: AccessContext, channel: Optional[str]) -> bool:
    return not channel or (channel in APPLICABLE_CHANNELS and ctx.verified_channel == channel)


def is_reserved_lesson_write(attribute: Any, slot_key: Any) -> bool:
    return (
        str(attribute or "").strip().lower() == "learned_lesson"
        or str(slot_key or "").strip().lower().startswith("lesson.")
    )


class StaleCuratorResponse(RuntimeError):
    """The curator's input changed while its response was in flight."""


class AstakosStore:
    """Single-file SQLite WAL durable store for curated facts, entities, relationships, FTS5, and audit."""

    def __init__(
        self,
        db_path: Path,
        embedder: Embedder,
        *,
        profile_id: Optional[str] = None,
        vector_backend: Optional[VectorSearchBackend] = None,
        use_sqlite_vec: bool = False,
        busy_timeout_ms: int = 5000,
        recall_tracing_enabled: Optional[bool] = False,
        recall_trace_max_per_profile: Optional[int] = DEFAULT_MAX_TRACES_PER_PROFILE,
        recall_tracing_config_path: Optional[Path] = None,
        recall_trace_db_path: Optional[Path] = None,
        date_order: Optional[str] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.profile_id = profile_id or canonical_profile_id(self.db_path.parent.parent)
        self.date_order = date_order if date_order in ("dmy", "mdy") else None
        self.busy_timeout_ms = max(500, int(busy_timeout_ms))
        del recall_trace_db_path  # deprecated; optional recall_traces table lives in astakos_memory.db
        self._recall_tracing_enabled = False
        self._recall_trace_max_per_profile = clamp_max_traces(
            DEFAULT_MAX_TRACES_PER_PROFILE if recall_trace_max_per_profile is None else recall_trace_max_per_profile
        )
        self._trace_fault_hook: Optional[Callable[[str], None]] = None
        self._trace_rollback_seq_at_init = 0
        self._trace_schema_ready = False
        self._lock = threading.RLock()
        self._closed = False
        self._curator_fence = threading.local()
        self._local_stat_commits = 0
        self._fault_hook: Optional[Callable[[str], None]] = None
        self._numpy_backend = NumpyExactCosineBackend()
        if vector_backend is not None:
            self.vector_backend: VectorSearchBackend = vector_backend
        elif use_sqlite_vec:
            self.vector_backend = SqliteVecBackend(fallback=self._numpy_backend)
        else:
            self.vector_backend = self._numpy_backend

        # Identity-aware vocab + entity cache keyed by (mseq, dver, profile_id, session_id, user_id)
        self._identity_cache: OrderedDict[
            Tuple[int, int, str, str, str],
            Tuple[Dict[str, str], Set[str], Dict[str, Set[str]]],
        ] = OrderedDict()
        self._max_identity_caches = 32

        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=max(5.0, self.busy_timeout_ms / 1000.0),
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.create_function("expiry_is_current", 2, _expiry_is_current, deterministic=True)
        self._conn.create_function("interval_is_current", 3, _interval_is_current, deterministic=True)
        self._secure_delete_enabled = False
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA secure_delete=ON")
            sd_row = self._conn.execute("PRAGMA secure_delete").fetchone()
            self._secure_delete_enabled = bool(sd_row and int(sd_row[0]) != 0)
            self._init_schema()
            self._init_recall_tracing_boundary(
                requested_enabled=recall_tracing_enabled,
                requested_max_traces=recall_trace_max_per_profile,
                config_path=(
                    Path(recall_tracing_config_path)
                    if recall_tracing_config_path is not None
                    else (self.db_path.parent / "config.json")
                ),
            )
            try:
                cleanup_legacy_v1_trace_files(self.db_path.parent)
            except ValueError:
                pass
            if isinstance(self.vector_backend, SqliteVecBackend):
                self._write_tx("init_vec", lambda c: self.vector_backend.ensure_schema(c, self.embedder.dim, self.embedder.model_name))
        try:
            self.recover_pending_cleanup()
        except Exception:
            pass

    def _ctx(self, session_id: str = "", *, user_id: str = "", origin_channel: str = "") -> AccessContext:
        return AccessContext(
            profile_id=self.profile_id,
            session_id=session_id,
            user_id=user_id,
            origin_channel=origin_channel,
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._numpy_backend.invalidate()
            try:
                self._conn.close()
            except Exception:
                pass

    @property
    def recall_tracing_enabled(self) -> bool:
        return bool(self._recall_tracing_enabled)

    def _init_recall_tracing_boundary(
        self,
        *,
        requested_enabled: Optional[bool],
        requested_max_traces: Optional[int],
        config_path: Optional[Path],
    ) -> None:
        """Resolve tracing authorization with SQLite schema_meta as the sole authoritative source.

        Stale config.json entries, unrelated Hermes settings saves, and stale startup kwargs can
        never restore tracing after rollback/revocation. Fails closed for telemetry while leaving
        normal memory functionality unaffected.
        """
        tx_open = False
        try:
            self._conn.execute("BEGIN")
            tx_open = True
            # Execute reads first so SQLite acquires the WAL read lock before inspecting config.json.
            seq_before, authz_before = get_recall_trace_state(self._conn)
            schema_ready = has_recall_trace_table(self._conn)
            unsafe_db = is_unsafe_trace_path(self.db_path)
            cfg_enabled, cfg_max, cfg_ok = read_tracing_config_under_lock(config_path)
            self._conn.execute("ROLLBACK")
            tx_open = False
            seq_after, authz_after = get_recall_trace_state(self._conn)
        except Exception:
            if tx_open:
                try:
                    self._conn.execute("ROLLBACK")
                except Exception:
                    pass
            self._recall_tracing_enabled = False
            self._trace_rollback_seq_at_init = 0
            self._trace_schema_ready = False
            return

        self._trace_rollback_seq_at_init = seq_before
        self._trace_schema_ready = schema_ready
        if requested_max_traces is not None:
            self._recall_trace_max_per_profile = clamp_max_traces(requested_max_traces)
        elif cfg_max is not None:
            self._recall_trace_max_per_profile = clamp_max_traces(cfg_max)
        else:
            self._recall_trace_max_per_profile = DEFAULT_MAX_TRACES_PER_PROFILE

        if unsafe_db or not cfg_ok or seq_after != seq_before or authz_after != authz_before:
            self._recall_tracing_enabled = False
            return

        # Authoritative SQLite authorization decision:
        if authz_before == "1":
            self._recall_tracing_enabled = requested_enabled is not False
            return
        if authz_before == "0" or seq_before > 0:
            # Rolled back or explicitly revoked: stale config.json / kwargs can NEVER re-enable.
            self._recall_tracing_enabled = False
            return
        # Fresh DB with no explicit SQLite authz row and no prior rollback:
        # stale config.json alone NEVER enables tracing; only explicit runtime kwarg (when config
        # does not veto with false) is permitted for isolated tests / fresh staging runs.
        self._recall_tracing_enabled = (requested_enabled is True and cfg_enabled is not False)

    def set_recall_tracing_authorized(self, enabled: bool) -> bool:
        """Explicitly set authoritative SQLite tracing state inside an atomic write transaction."""
        new_seq = int(self._write_tx(
            "set_recall_tracing_authorized",
            lambda c: set_recall_trace_authorized_on_conn(c, bool(enabled)),
        ))
        with self._lock:
            self._recall_tracing_enabled = bool(enabled)
            self._trace_rollback_seq_at_init = new_seq
        return bool(enabled)

    def drop_recall_traces(self) -> bool:
        """Rollback helper: drop optional recall_traces table and advance stale-provider fence."""
        existed = bool(self._write_tx("drop_recall_traces", drop_recall_trace_schema))
        with self._lock:
            self._recall_tracing_enabled = False
            self._trace_schema_ready = False
            try:
                self._trace_rollback_seq_at_init = get_recall_trace_rollback_seq(self._conn)
            except Exception:
                pass
        return existed

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("AstakosStore is closed")

    def _curator_revision(self) -> Tuple[int, int]:
        seq = int(self._conn.execute("SELECT value FROM schema_meta WHERE key = 'mutation_seq'").fetchone()[0])
        version = int(self._conn.execute("PRAGMA data_version").fetchone()[0])
        return seq - self._local_stat_commits, version

    def _check_curator_revision(self, expected: Tuple[int, int]) -> None:
        if self._closed or self._curator_revision() != expected:
            raise StaleCuratorResponse()

    @contextmanager
    def curator_write_fence(self, *, expected_recovery_lease: Optional[Tuple[int, str]] = None):
        """Fence the shortlist and its ordered writes against intervening mutations."""
        with self._lock:
            self._ensure_open()
            if expected_recovery_lease is not None:
                item_id, lease_token = expected_recovery_lease
                live_lease = self._conn.execute(
                    "SELECT 1 FROM curator_recovery_queue "
                    "WHERE id = ? AND lease_token = ? AND status = 'in_flight'",
                    (int(item_id), str(lease_token)),
                ).fetchone()
                if live_lease is None:
                    raise StaleCuratorResponse()
            self._curator_fence.revision = self._curator_revision()
        try:
            yield
        finally:
            self._curator_fence.revision = None

    @contextmanager
    def curator_network_window(self):
        expected = self._curator_fence.revision
        with self._lock:
            self._check_curator_revision(expected)
        # A reentrant tool call made during inference is an independent write.
        self._curator_fence.revision = None
        try:
            yield
        finally:
            self._curator_fence.revision = expected
        with self._lock:
            self._check_curator_revision(expected)

    def _write_tx(self, op_name: str, fn: Callable[[sqlite3.Connection], Any], *,
                  max_retries: int = 5, before_commit: Optional[Callable[[], None]] = None) -> Any:
        """Execute mutating work inside an atomic BEGIN IMMEDIATE transaction with busy retry/backoff."""
        self._ensure_open()
        stats_only = op_name in {"mark_recalled", "record_curator_metric"}
        for attempt in range(max_retries):
            with self._lock:
                self._ensure_open()
                try:
                    self._conn.execute("BEGIN IMMEDIATE")
                    expected = getattr(self._curator_fence, "revision", None)
                    if expected is not None:
                        self._check_curator_revision(expected)
                    res = fn(self._conn)
                    if self._fault_hook is not None:
                        self._fault_hook(op_name)
                    self._conn.execute(
                        "UPDATE schema_meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) WHERE key = 'mutation_seq'"
                    )
                    if before_commit is not None:
                        before_commit()
                    self._conn.execute("COMMIT")
                    if stats_only:
                        self._local_stat_commits += 1
                    elif expected is not None:
                        self._curator_fence.revision = (expected[0] + 1, expected[1])
                    self._identity_cache.clear()
                    return res
                except sqlite3.OperationalError as exc:
                    try:
                        self._conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    msg = str(exc).lower()
                    if ("locked" in msg or "busy" in msg) and attempt + 1 < max_retries:
                        delay = 0.015 * (2 ** attempt)
                    else:
                        raise
                except Exception:
                    try:
                        self._conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            time.sleep(delay)
        raise RuntimeError(f"Transaction {op_name} exhausted SQLITE_BUSY retries")

    def _init_schema(self) -> None:
        def _migrate(conn: sqlite3.Connection) -> None:
            had_facts = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='facts'"
            ).fetchone() is not None
            had_meta = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_meta'"
            ).fetchone() is not None
            prev_version = 1
            if had_meta:
                vr = conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
                if vr is not None:
                    try:
                        prev_version = int(vr["value"])
                    except Exception:
                        prev_version = 1
            elif not had_facts:
                prev_version = SCHEMA_VERSION

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key   TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute("INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('schema_version', ?)", (str(prev_version),))
            conn.execute("INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('mutation_seq', '0')")
            conn.execute("INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('lifecycle_schema_version', '1')")
            conn.execute("INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('embed_cache_cleanup_target_seq', '0')")
            conn.execute("INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('embed_cache_cleanup_done_seq', '0')")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id                    TEXT PRIMARY KEY,
                    profile_id            TEXT NOT NULL DEFAULT '',
                    owner_user_id         TEXT NOT NULL DEFAULT '',
                    visibility            TEXT NOT NULL DEFAULT 'global',
                    scope                 TEXT NOT NULL DEFAULT 'global',
                    session_id            TEXT NOT NULL DEFAULT '',
                    applicable_channel    TEXT,
                    origin_channel        TEXT NOT NULL DEFAULT '',
                    memory_type           TEXT NOT NULL DEFAULT 'fact',
                    slot_key              TEXT NOT NULL DEFAULT '',
                    entity                TEXT NOT NULL DEFAULT '',
                    entity_id             TEXT NOT NULL DEFAULT '',
                    attribute             TEXT NOT NULL DEFAULT '',
                    domain                TEXT NOT NULL DEFAULT '',
                    structured_value_json TEXT NOT NULL DEFAULT '{}',
                    content               TEXT NOT NULL,
                    content_folded        TEXT NOT NULL,
                    provenance_source     TEXT NOT NULL DEFAULT 'curator',
                    provenance_ref        TEXT NOT NULL DEFAULT '',
                    verification_state    TEXT NOT NULL DEFAULT 'user_confirmed',
                    confidence            REAL NOT NULL DEFAULT 0.9,
                    importance            REAL NOT NULL DEFAULT 0.7,
                    status                TEXT NOT NULL DEFAULT 'active',
                    superseded_by         TEXT,
                    superseded_by_ids_json TEXT NOT NULL DEFAULT '[]',
                    merged_from_json      TEXT NOT NULL DEFAULT '[]',
                    revision              INTEGER NOT NULL DEFAULT 1,
                    observed_at           TEXT NOT NULL DEFAULT '',
                    valid_from            TEXT NOT NULL,
                    valid_until           TEXT,
                    relation_type         TEXT NOT NULL DEFAULT '',
                    state_markers_json    TEXT NOT NULL DEFAULT '[]',
                    embedding             BLOB,
                    embed_model           TEXT NOT NULL DEFAULT '',
                    recall_count          INTEGER NOT NULL DEFAULT 0,
                    last_recalled_at      TEXT,
                    created_at            TEXT NOT NULL,
                    updated_at            TEXT NOT NULL
                )
                """
            )
            # Upgrade any v1 DB columns safely before creating v2 indexes
            cols = {r[1] for r in conn.execute("PRAGMA table_info(facts)").fetchall()}
            added_visibility = "visibility" not in cols
            added_observed_at = "observed_at" not in cols
            alter_defs = {
                "profile_id": "TEXT NOT NULL DEFAULT ''",
                "owner_user_id": "TEXT NOT NULL DEFAULT ''",
                "visibility": "TEXT NOT NULL DEFAULT 'session'",
                "memory_type": "TEXT NOT NULL DEFAULT 'fact'",
                "entity_id": "TEXT NOT NULL DEFAULT ''",
                "structured_value_json": "TEXT NOT NULL DEFAULT '{}'",
                "provenance_source": "TEXT NOT NULL DEFAULT 'legacy_v1'",
                "provenance_ref": "TEXT NOT NULL DEFAULT ''",
                "verification_state": "TEXT NOT NULL DEFAULT 'user_confirmed'",
                "confidence": "REAL NOT NULL DEFAULT 0.9",
                "superseded_by_ids_json": "TEXT NOT NULL DEFAULT '[]'",
                "merged_from_json": "TEXT NOT NULL DEFAULT '[]'",
                "revision": "INTEGER NOT NULL DEFAULT 1",
                "observed_at": "TEXT NOT NULL DEFAULT ''",
            }
            for col_name, col_def in alter_defs.items():
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE facts ADD COLUMN {col_name} {col_def}")

            # Legacy v1 -> v2 backfill only; v2 -> v3 upgrades must preserve stored
            # observed_at (including intentionally blank values) verbatim.
            if had_facts and (added_visibility or prev_version < 2):
                # Conservative backfill: legacy scope='session' MUST stay visibility='session'!
                conn.execute(
                    "UPDATE facts SET profile_id = ? WHERE profile_id = ''",
                    (self.profile_id,),
                )
                conn.execute(
                    "UPDATE facts SET visibility = CASE WHEN scope = 'session' THEN 'session' ELSE 'global' END "
                    "WHERE visibility NOT IN ('global', 'session', 'user_private') OR ? = 1",
                    (1 if added_visibility else 0,),
                )
                conn.execute(
                    "UPDATE facts SET entity_id = LOWER(REPLACE(TRIM(entity), ' ', '_')) WHERE entity_id = '' AND entity != ''"
                )
            if had_facts and (added_observed_at or prev_version < 2):
                conn.execute(
                    "UPDATE facts SET observed_at = created_at WHERE observed_at = '' AND created_at != ''"
                )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS curator_log (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts         TEXT NOT NULL,
                    profile_id TEXT NOT NULL DEFAULT '',
                    session_id TEXT NOT NULL DEFAULT '',
                    action     TEXT NOT NULL,
                    target_id  TEXT,
                    slot_key   TEXT,
                    reason     TEXT NOT NULL DEFAULT '',
                    source     TEXT NOT NULL DEFAULT 'curator'
                )
                """
            )

            # Detect & resolve duplicate active canonical slots before adding unique partial index.
            # Grouping includes owner_user_id for ALL visibilities so different owners hold independent
            # canonical slots while genuine profile-shared records (owner_user_id='') remain distinct.
            idx_row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='index' AND name='idx_facts_canonical_single_slot'"
            ).fetchone()
            needs_idx_rebuild = prev_version < SCHEMA_VERSION or (
                idx_row is not None and "CASE WHEN visibility = 'user_private' THEN owner_user_id" in str(idx_row["sql"] or "")
            )
            if needs_idx_rebuild:
                conn.execute("DROP INDEX IF EXISTS idx_facts_canonical_single_slot")

            dup_groups = conn.execute(
                """
                SELECT profile_id, visibility,
                       CASE WHEN visibility = 'session' THEN session_id ELSE '' END AS sid_k,
                       owner_user_id AS uid_k,
                       COALESCE(applicable_channel, '') AS ch_k,
                       slot_key
                FROM facts
                WHERE status = 'active'
                  AND slot_key != ''
                  AND memory_type NOT IN ('event', 'preference', 'temporary_state', 'relationship')
                  AND relation_type NOT IN ('follow_up', 'state_update', 'temporary_state')
                GROUP BY 1, 2, 3, 4, 5, 6
                HAVING COUNT(*) > 1
                """
            ).fetchall()
            if dup_groups:
                now_mig = _utc_now()
                for dg in dup_groups:
                    cands = conn.execute(
                        """
                        SELECT id FROM facts
                        WHERE status = 'active'
                          AND profile_id = ?
                          AND visibility = ?
                          AND (CASE WHEN visibility = 'session' THEN session_id ELSE '' END) = ?
                          AND owner_user_id = ?
                          AND COALESCE(applicable_channel, '') = ?
                          AND slot_key = ?
                          AND memory_type NOT IN ('event', 'preference', 'temporary_state', 'relationship')
                          AND relation_type NOT IN ('follow_up', 'state_update', 'temporary_state')
                        ORDER BY updated_at DESC, created_at DESC, rowid DESC
                        """,
                        (dg["profile_id"], dg["visibility"], dg["sid_k"], dg["uid_k"], dg["ch_k"], dg["slot_key"]),
                    ).fetchall()
                    if len(cands) <= 1:
                        continue
                    keep_id = cands[0]["id"]
                    for stale in cands[1:]:
                        conn.execute(
                            "UPDATE facts SET status = 'superseded', superseded_by = ?, valid_until = COALESCE(valid_until, ?), updated_at = ? WHERE id = ?",
                            (keep_id, now_mig, now_mig, stale["id"]),
                        )
                        self._log(
                            conn,
                            "MIGRATION_DEDUP_SLOT",
                            profile_id=dg["profile_id"],
                            target_id=stale["id"],
                            slot_key=dg["slot_key"],
                            reason=f"superseded_by={keep_id}",
                            source="schema_migration",
                            ts=now_mig,
                        )

            conn.execute("UPDATE schema_meta SET value = ? WHERE key = 'schema_version'", (str(SCHEMA_VERSION),))

            conn.execute("CREATE INDEX IF NOT EXISTS idx_facts_prof_status ON facts(profile_id, status, visibility, session_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_facts_slot ON facts(profile_id, slot_key, status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_facts_entity ON facts(profile_id, entity_id, status)")
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_facts_canonical_single_slot
                ON facts(
                    profile_id,
                    visibility,
                    CASE WHEN visibility = 'session' THEN session_id ELSE '' END,
                    owner_user_id,
                    COALESCE(applicable_channel, ''),
                    slot_key
                )
                WHERE status = 'active'
                  AND slot_key != ''
                  AND memory_type NOT IN ('event', 'preference', 'temporary_state', 'relationship')
                  AND relation_type NOT IN ('follow_up', 'state_update', 'temporary_state')
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
                    content_folded, entity, attribute, slot_key,
                    content='facts', content_rowid='rowid'
                )
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
                    INSERT INTO facts_fts(rowid, content_folded, entity, attribute, slot_key)
                    VALUES (new.rowid, new.content_folded, new.entity, new.attribute, new.slot_key);
                END
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
                    INSERT INTO facts_fts(facts_fts, rowid, content_folded, entity, attribute, slot_key)
                    VALUES ('delete', old.rowid, old.content_folded, old.entity, old.attribute, old.slot_key);
                END
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
                    INSERT INTO facts_fts(facts_fts, rowid, content_folded, entity, attribute, slot_key)
                    VALUES ('delete', old.rowid, old.content_folded, old.entity, old.attribute, old.slot_key);
                    INSERT INTO facts_fts(rowid, content_folded, entity, attribute, slot_key)
                    VALUES (new.rowid, new.content_folded, new.entity, new.attribute, new.slot_key);
                END
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entities (
                    entity_id      TEXT NOT NULL,
                    profile_id     TEXT NOT NULL,
                    canonical_name TEXT NOT NULL,
                    folded_name    TEXT NOT NULL,
                    stem_name      TEXT NOT NULL,
                    entity_type    TEXT NOT NULL DEFAULT '',
                    aliases_json   TEXT NOT NULL DEFAULT '[]',
                    updated_at     TEXT NOT NULL,
                    PRIMARY KEY (profile_id, entity_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fact_entity_aliases (
                    fact_id       TEXT NOT NULL,
                    profile_id    TEXT NOT NULL,
                    entity_id     TEXT NOT NULL,
                    entity_folded TEXT NOT NULL,
                    alias_raw     TEXT NOT NULL,
                    alias_folded  TEXT NOT NULL,
                    created_at    TEXT NOT NULL,
                    PRIMARY KEY (fact_id, entity_id, alias_folded)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_fact_aliases_lookup ON fact_entity_aliases(profile_id, fact_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entity_relationships (
                    id                 TEXT PRIMARY KEY,
                    profile_id         TEXT NOT NULL,
                    subject_entity_id  TEXT NOT NULL,
                    subject_name       TEXT NOT NULL,
                    predicate          TEXT NOT NULL,
                    object_entity_id   TEXT NOT NULL,
                    object_name        TEXT NOT NULL,
                    source_fact_id     TEXT NOT NULL,
                    confidence         REAL NOT NULL DEFAULT 0.9,
                    polarity           TEXT NOT NULL DEFAULT 'positive',
                    status             TEXT NOT NULL DEFAULT 'active',
                    valid_from         TEXT NOT NULL,
                    valid_until        TEXT,
                    visibility         TEXT NOT NULL DEFAULT 'global',
                    session_id         TEXT NOT NULL DEFAULT '',
                    owner_user_id      TEXT NOT NULL DEFAULT '',
                    applicable_channel TEXT,
                    created_at         TEXT NOT NULL,
                    updated_at         TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rel_subj ON entity_relationships(profile_id, subject_entity_id, status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rel_src ON entity_relationships(source_fact_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS curator_metrics (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts          TEXT NOT NULL,
                    profile_id  TEXT NOT NULL DEFAULT '',
                    outcome     TEXT NOT NULL,
                    provider    TEXT NOT NULL DEFAULT '',
                    model       TEXT NOT NULL DEFAULT '',
                    latency_ms  REAL NOT NULL DEFAULT 0,
                    ops_applied INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fact_revocations (
                    fact_id              TEXT PRIMARY KEY,
                    revocation_id        TEXT NOT NULL,
                    profile_id           TEXT NOT NULL,
                    previous_status      TEXT NOT NULL,
                    previous_valid_until TEXT,
                    revoked_at           TEXT NOT NULL,
                    revoked_by           TEXT NOT NULL DEFAULT '',
                    reason               TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_fact_revocations_profile ON fact_revocations(profile_id, revoked_at)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS revoked_relationships (
                    revocation_id        TEXT NOT NULL,
                    fact_id              TEXT NOT NULL,
                    relationship_id      TEXT NOT NULL,
                    previous_valid_until TEXT,
                    PRIMARY KEY (revocation_id, relationship_id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_revoked_rels_fact ON revoked_relationships(fact_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fact_feedback (
                    fact_id            TEXT PRIMARY KEY,
                    profile_id         TEXT NOT NULL,
                    helpful_count      INTEGER NOT NULL DEFAULT 0,
                    irrelevant_count   INTEGER NOT NULL DEFAULT 0,
                    last_feedback_kind TEXT NOT NULL DEFAULT '',
                    last_feedback_at   TEXT NOT NULL DEFAULT '',
                    last_feedback_by   TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_fact_feedback_profile ON fact_feedback(profile_id, last_feedback_at)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS followup_lifecycle_reviews (
                    fact_id                      TEXT PRIMARY KEY,
                    profile_id                   TEXT NOT NULL,
                    owner_user_id                TEXT NOT NULL DEFAULT '',
                    fact_revision                INTEGER NOT NULL,
                    review_fingerprint           TEXT NOT NULL,
                    disposition                  TEXT NOT NULL,
                    reason_code                  TEXT NOT NULL DEFAULT '',
                    bridge_state                 TEXT NOT NULL DEFAULT 'unknown',
                    bridge_followup_id           TEXT NOT NULL DEFAULT '',
                    notification_suppressed      INTEGER NOT NULL DEFAULT 0,
                    agent_execution_status       TEXT NOT NULL DEFAULT '',
                    duplicate_peer_id            TEXT NOT NULL DEFAULT '',
                    duplicate_peer_revision      INTEGER NOT NULL DEFAULT 0,
                    duplicate_classification     TEXT NOT NULL DEFAULT '',
                    duplicate_recommended_winner TEXT NOT NULL DEFAULT '',
                    reviewed_at                  TEXT NOT NULL,
                    updated_at                   TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_flr_profile_disp ON followup_lifecycle_reviews(profile_id, disposition)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_flr_peer ON followup_lifecycle_reviews(duplicate_peer_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS followup_dedup_decisions (
                    pair_key              TEXT PRIMARY KEY,
                    profile_id            TEXT NOT NULL,
                    fact_a_id             TEXT NOT NULL,
                    fact_a_rev            INTEGER NOT NULL,
                    fact_b_id             TEXT NOT NULL,
                    fact_b_rev            INTEGER NOT NULL,
                    classification        TEXT NOT NULL,
                    recommended_winner_id TEXT NOT NULL DEFAULT '',
                    reason_code           TEXT NOT NULL DEFAULT '',
                    source                TEXT NOT NULL DEFAULT 'deterministic',
                    created_at            TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_fdd_facts ON followup_dedup_decisions(fact_a_id, fact_b_id)"
            )
            init_recovery_schema(conn)

        self._write_tx("init_schema", _migrate)

    def _log(
        self,
        conn: sqlite3.Connection,
        action: str,
        *,
        profile_id: str = "",
        session_id: str = "",
        target_id: Optional[str] = None,
        slot_key: Optional[str] = None,
        reason: str = "",
        source: str = "curator",
        ts: Optional[str] = None,
    ) -> None:
        safe_reason = str(reason or "")[:200]
        if contains_secret(safe_reason) or contains_private_marker(safe_reason):
            safe_reason = "redacted_reason"
        conn.execute(
            "INSERT INTO curator_log (ts, profile_id, session_id, action, target_id, slot_key, reason, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (ts or _utc_now(), profile_id or self.profile_id, session_id, action, target_id, slot_key, safe_reason, source),
        )

    def record_curator_metric(
        self,
        outcome: str,
        *,
        profile_id: Optional[str] = None,
        provider: str = "",
        model: str = "",
        latency_ms: float = 0.0,
        ops_applied: int = 0,
    ) -> None:
        ts = _utc_now()
        self._write_tx(
            "record_curator_metric",
            lambda conn: conn.execute(
                "INSERT INTO curator_metrics (ts, profile_id, outcome, provider, model, latency_ms, ops_applied) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (ts, profile_id or self.profile_id, outcome, provider, model, float(latency_ms), int(ops_applied)),
            ),
        )

    def record_ambiguity_resolver_metric(
        self,
        *,
        outcome: str,
        detail: str,
        provider: str = "",
        model: str = "",
        latency_ms: float = 0.0,
        usage: Optional[Mapping[str, Any]] = None,
        additional_llm_calls: int = 1,
    ) -> None:
        """Atomically persist zero-PII aggregate ambiguity resolver telemetry in schema_meta."""
        def _tx(conn: sqlite3.Connection) -> None:
            row = conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'ambiguity_resolver_telemetry_json'"
            ).fetchone()
            existing: Optional[Dict[str, Any]] = None
            if row and row[0]:
                try:
                    parsed = json.loads(str(row[0]))
                    if isinstance(parsed, dict):
                        existing = parsed
                except (ValueError, TypeError):
                    existing = None
            merged = merge_ambiguity_telemetry(
                existing,
                outcome=outcome,
                detail=detail,
                provider=provider,
                model=model,
                latency_ms=latency_ms,
                usage=usage,
                additional_llm_calls=additional_llm_calls,
            )
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
                ("ambiguity_resolver_telemetry_json", json.dumps(merged, ensure_ascii=False, separators=(",", ":"))),
            )

        self._write_tx("record_curator_metric", _tx)

    def get_ambiguity_resolver_telemetry(self) -> Dict[str, Any]:
        """Return zero-PII aggregate ambiguity resolver telemetry (never raises on corrupt meta)."""
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'ambiguity_resolver_telemetry_json'"
            ).fetchone()
        if not row or not row[0]:
            return empty_ambiguity_telemetry()
        try:
            parsed = json.loads(str(row[0]))
            if isinstance(parsed, dict):
                return {**empty_ambiguity_telemetry(), **parsed}
        except (ValueError, TypeError):
            pass
        return empty_ambiguity_telemetry()

    @staticmethod
    def _record_relationship_counts(conn, profile_id, now_iso, counts):
        conn.executemany(
            "INSERT INTO curator_metrics (ts, profile_id, outcome, ops_applied) VALUES (?, ?, ?, ?)",
            [(now_iso, profile_id, "relationship:" + key, count) for key, count in counts.items() if count],
        )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        blob = d.pop("embedding", None)
        d["_vec"] = np.frombuffer(blob, dtype=np.float32).copy() if blob else None
        for jcol, key in (
            ("state_markers_json", "state_markers"),
            ("merged_from_json", "merged_from"),
            ("superseded_by_ids_json", "superseded_by_ids"),
        ):
            try:
                d[key] = json.loads(d.get(jcol) or "[]")
            except Exception:
                d[key] = []
        try:
            d["structured_value"] = json.loads(d.get("structured_value_json") or "{}")
        except Exception:
            d["structured_value"] = {}
        return d

    def _embed_text(self, content: str) -> Tuple[bytes, str]:
        vec = self.embedder.embed_documents([content])[0]
        arr = np.asarray(vec, dtype=np.float32)
        if arr.shape != (self.embedder.dim,) or not np.isfinite(arr).all():
            raise ValueError("Invalid embedding produced for store write")
        return arr.tobytes(), self.embedder.model_name

    def _upsert_entity_and_rels(
        self,
        conn: sqlite3.Connection,
        *,
        profile_id: str,
        entity: str,
        aliases: Sequence[str],
        fact_id: str,
        relationships: Sequence[Dict[str, Any]],
        visibility: str,
        session_id: str,
        owner_user_id: str,
        applicable_channel: Optional[str],
        valid_from: str,
        valid_until: Optional[str],
        now_iso: str,
    ) -> str:
        eid = canonical_entity_id(entity)
        if eid:
            e_folded = fold_greek(entity)
            conn.execute(
                """
                INSERT INTO entities (entity_id, profile_id, canonical_name, folded_name, stem_name, aliases_json, updated_at)
                VALUES (?, ?, ?, ?, ?, '[]', ?)
                ON CONFLICT(profile_id, entity_id) DO UPDATE SET
                    canonical_name = excluded.canonical_name,
                    folded_name = excluded.folded_name,
                    stem_name = excluded.stem_name,
                    updated_at = excluded.updated_at
                """,
                (
                    eid,
                    profile_id,
                    entity.strip(),
                    e_folded,
                    " ".join(greek_stem(t) for t in folded_tokens(entity)),
                    now_iso,
                ),
            )
            written_aliases = 0
            for a in aliases:
                clean_a = " ".join(str(a or "").split())
                fa = fold_greek(clean_a).strip()
                if not clean_a or len(fa) < 3 or fa in APPLICABLE_CHANNELS or contains_secret(clean_a):
                    continue
                conn.execute(
                    """
                    INSERT OR IGNORE INTO fact_entity_aliases (
                        fact_id, profile_id, entity_id, entity_folded, alias_raw, alias_folded, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (fact_id, profile_id, eid, e_folded, clean_a, fa, now_iso),
                )
                written_aliases += 1
                if written_aliases >= 16:
                    break
        for rel in relationships:
            # Ensure target object entity exists in entities directory
            obj_id = rel["object_entity_id"]
            if obj_id:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO entities (entity_id, profile_id, canonical_name, folded_name, stem_name, aliases_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, '[]', ?)
                    """,
                    (
                        obj_id,
                        profile_id,
                        rel["object_name"],
                        fold_greek(rel["object_name"]),
                        " ".join(greek_stem(t) for t in folded_tokens(rel["object_name"])),
                        now_iso,
                    ),
                )
            conn.execute(
                """
                INSERT INTO entity_relationships (
                    id, profile_id, subject_entity_id, subject_name, predicate,
                    object_entity_id, object_name, source_fact_id, confidence,
                    polarity, status, valid_from, valid_until, visibility,
                    session_id, owner_user_id, applicable_channel, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid4().hex,
                    profile_id,
                    rel["subject_entity_id"],
                    rel["subject_name"],
                    rel["predicate"],
                    rel["object_entity_id"],
                    rel["object_name"],
                    fact_id,
                    rel["confidence"],
                    rel["polarity"],
                    valid_from,
                    _earliest_expiry(valid_until, rel.get("valid_until")),
                    visibility,
                    session_id,
                    owner_user_id,
                    applicable_channel,
                    now_iso,
                    now_iso,
                ),
            )
        if relationships:
            self._record_relationship_counts(conn, profile_id, now_iso, {"persisted": len(relationships)})
        return eid

    @staticmethod
    def _retire_relationships_for_sources(
        conn: sqlite3.Connection,
        fact_ids: Sequence[str],
        *,
        new_status: str,
        now_iso: str,
    ) -> None:
        if not fact_ids:
            return
        ph = ",".join("?" for _ in fact_ids)
        affected = conn.execute(
            f"UPDATE entity_relationships SET status = ?, valid_until = "
            f"CASE WHEN expiry_is_current(valid_until, ?) THEN ? ELSE valid_until END, updated_at = ? "
            f"WHERE source_fact_id IN ({ph}) AND status = 'active' RETURNING profile_id",
            (new_status, now_iso, now_iso, now_iso, *fact_ids),
        ).fetchall()
        for profile_id, count in Counter(row[0] for row in affected).items():
            AstakosStore._record_relationship_counts(conn, profile_id, now_iso, {new_status: count})

    @staticmethod
    def _set_fact_chronology(
        conn: sqlite3.Connection,
        fact_ids: Sequence[str],
        replay_obs_iso: Optional[str],
    ) -> None:
        clean_ids = [str(fid) for fid in fact_ids if fid]
        if not clean_ids:
            return
        if replay_obs_iso is not None:
            for fid in clean_ids:
                row = conn.execute(
                    "SELECT evidence_at FROM fact_replay_chronology WHERE fact_id = ?",
                    (fid,),
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO fact_replay_chronology(fact_id, evidence_at) VALUES (?, ?)",
                        (fid, replay_obs_iso),
                    )
                else:
                    prev_dt = parse_iso_utc(row[0])
                    new_dt = parse_iso_utc(replay_obs_iso)
                    if prev_dt is None or (new_dt is not None and new_dt > prev_dt):
                        conn.execute(
                            "UPDATE fact_replay_chronology SET evidence_at = ? WHERE fact_id = ?",
                            (replay_obs_iso, fid),
                        )
        else:
            ph = ",".join("?" for _ in clean_ids)
            conn.execute(f"DELETE FROM fact_replay_chronology WHERE fact_id IN ({ph})", tuple(clean_ids))

    @staticmethod
    def _fact_latest_ts(row: Any, conn: Optional[sqlite3.Connection] = None) -> Optional[datetime]:
        if conn is not None:
            try:
                fid = row["id"]
            except (KeyError, IndexError, TypeError):
                fid = None
            if fid:
                chron = conn.execute(
                    "SELECT evidence_at FROM fact_replay_chronology WHERE fact_id = ?",
                    (str(fid),),
                ).fetchone()
                if chron is not None:
                    cdt = parse_iso_utc(chron[0])
                    if cdt is not None:
                        return cdt
        latest: Optional[datetime] = None
        for col in ("observed_at", "updated_at", "valid_from", "created_at"):
            try:
                raw = row[col]
            except (KeyError, IndexError, TypeError):
                raw = None
            dt = parse_iso_utc(raw)
            if dt is not None and (latest is None or dt > latest):
                latest = dt
        return latest

    @staticmethod
    def _to_utc_dt(value: Optional[datetime]) -> Optional[datetime]:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def _has_newer_slot_activity(
        self,
        conn: sqlite3.Connection,
        *,
        profile_id: str,
        owner_user_id: str,
        slot_key: str,
        visibility: str,
        session_id: str,
        applicable_channel: Optional[str],
        replay_obs_dt: datetime,
    ) -> bool:
        if not slot_key:
            return False
        norm_vis = normalize_visibility(visibility)
        eff_sid = session_id if norm_vis == "session" else ""
        eff_ch = (applicable_channel or "").strip().lower()
        rows = conn.execute(
            "SELECT id, observed_at, updated_at, valid_from, created_at FROM facts "
            "WHERE profile_id = ? AND owner_user_id = ? AND slot_key = ? "
            "AND visibility = ? "
            "AND (CASE WHEN visibility = 'session' THEN session_id ELSE '' END) = ? "
            "AND COALESCE(applicable_channel, '') = ?",
            (profile_id, owner_user_id, slot_key, norm_vis, eff_sid, eff_ch),
        ).fetchall()
        for r in rows:
            ts = self._fact_latest_ts(r, conn)
            if ts is not None and ts > replay_obs_dt:
                return True
        return False

    def _has_newer_or_closed_followup_episode(
        self,
        conn: sqlite3.Connection,
        *,
        profile_id: str,
        owner_user_id: str,
        category: str,
        episode_key: str,
        visibility: str,
        session_id: str,
        applicable_channel: Optional[str],
        replay_obs_dt: datetime,
    ) -> bool:
        norm_vis = normalize_visibility(visibility)
        eff_sid = session_id if norm_vis == "session" else ""
        eff_ch = (applicable_channel or "").strip().lower()
        rows = conn.execute(
            "SELECT id, status, memory_type, relation_type, structured_value_json, "
            "observed_at, updated_at, valid_from, created_at "
            "FROM facts WHERE profile_id = ? AND owner_user_id = ? "
            "AND visibility = ? "
            "AND (CASE WHEN visibility = 'session' THEN session_id ELSE '' END) = ? "
            "AND COALESCE(applicable_channel, '') = ? "
            "AND structured_value_json LIKE '%\"followup_v1\"%'",
            (profile_id, owner_user_id, norm_vis, eff_sid, eff_ch),
        ).fetchall()
        for r in rows:
            try:
                sv = json.loads(r["structured_value_json"] or "{}")
            except Exception:
                continue
            proj = project_followup_for_shortlist(sv)
            if not proj:
                continue
            if (proj.get("category"), proj.get("episode_key")) != (category, episode_key):
                continue
            if r["status"] != "active":
                return True
            if canonical_status(proj.get("status")) in FOLLOWUP_RESOLVED:
                return True
            ts = self._fact_latest_ts(r, conn)
            if ts is not None and ts > replay_obs_dt:
                return True
        return False

    def add_fact(
        self,
        content: str,
        *,
        ctx: Optional[AccessContext] = None,
        slot_key: str = "",
        entity: str = "",
        aliases: Sequence[str] = (),
        attribute: str = "",
        domain: str = "",
        structured_value: Optional[Dict[str, Any]] = None,
        memory_type: str = "fact",
        scope: str = "global",
        visibility: Optional[str] = None,
        session_id: str = "",
        owner_user_id: Optional[str] = None,
        applicable_channel: Optional[str] = None,
        origin_channel: str = "",
        importance: float = 0.7,
        confidence: float = 0.9,
        verification_state: str = "user_confirmed",
        provenance_source: str = "curator",
        provenance_ref: str = "",
        valid_until: Optional[str] = None,
        relation_type: str = "",
        state_markers: Sequence[str] = (),
        relationships: Sequence[Dict[str, Any]] = (),
        relationship_evidence: Optional[str] = None,
        source: str = "curator",
        now: Optional[datetime] = None,
        host_local_time: bool = False,
        replay_observed_at: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Insert a durable fact with secret scrubbing, authz enforcement, conflict-safe dedup, and relationships."""
        eff_ctx = ctx or self._ctx(session_id=session_id, user_id=owner_user_id or "", origin_channel=origin_channel)
        clean = " ".join((content or "").split())
        if not clean:
            return {"status": "rejected", "reason": "empty_content"}

        try:
            struct_val = {} if structured_value is None else _validated_structured_object(structured_value)
        except ValueError:
            return {"status": "rejected", "reason": "invalid_structured_value"}
        document = None
        if has_document(struct_val) or document_slot_reserved(slot_key):
            document = validate_document(struct_val.get(DOCUMENT_KEY))
            if (document is None or set(struct_val) != {DOCUMENT_KEY} or source != "tool"
                    or not eff_ctx.user_id or not eff_ctx.is_primary_context
                    or (owner_user_id is not None and owner_user_id != eff_ctx.user_id)
                    or normalize_visibility(visibility, scope) not in {"user_private", "session"}
                    or (applicable_channel is not None and (
                        not isinstance(applicable_channel, str)
                        or applicable_channel not in APPLICABLE_CHANNELS
                        or applicable_channel != eff_ctx.verified_channel))
                    or slot_key.strip() != document_slot(document)
                    or memory_type != "fact" or valid_until is not None or relation_type
                    or relationships or state_markers or len(clean) > 1000):
                return {"status": "rejected", "reason": "invalid_document_memory"}
            if contains_secret(domain):
                return {"status": "rejected", "reason": "secret_detected"}
            struct_val = {DOCUMENT_KEY: document}
            provenance_source, provenance_ref = "document", slot_key.strip()
            verification_state = "uncertain"
        elif source == "tool" and is_reserved_lesson_write(attribute, slot_key):
            return {"status": "rejected", "reason": "reserved_learned_lesson"}
        if "migration_batch_id" in struct_val and source != "migration":
            return {"status": "rejected", "reason": "reserved_migration_provenance"}
        if contains_private_marker(clean) or contains_private_marker(domain) or payload_contains_private_marker({
            "entity": entity, "attribute": attribute, "slot_key": slot_key, "struct": struct_val,
            "aliases": list(aliases), "relationships": relationships,
        }):
            return {"status": "rejected", "reason": "private_content_excluded"}
        if contains_secret(clean) or payload_contains_secret({"entity": entity, "attribute": attribute, "slot_key": slot_key, "struct": struct_val, "aliases": list(aliases)}):
            self._write_tx(
                "log_secret_add",
                lambda c: self._log(c, "REJECT_SECRET", profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id, slot_key=slot_key, reason="secret_detected", source=source),
            )
            return {"status": "rejected", "reason": "secret_detected"}

        envelope = struct_val.get("followup_v1")
        if isinstance(envelope, dict) and "responsibility" in envelope:
            envelope["responsibility"] = normalize_followup_responsibility(envelope["responsibility"])
        if isinstance(envelope, dict) and "notification_title" in envelope:
            title = clean_notification_title(envelope["notification_title"])
            if title is None:
                envelope.pop("notification_title")
            else:
                envelope["notification_title"] = title

        if isinstance(envelope, dict) and "notification_question" in envelope:
            question = clean_notification_question(envelope["notification_question"])
            if question is None:
                envelope.pop("notification_question")
            else:
                envelope["notification_question"] = question

        vis = normalize_visibility(visibility, scope)
        eff_sid = eff_ctx.session_id or session_id
        eff_owner = eff_ctx.user_id if owner_user_id is None else str(owner_user_id).strip()
        ok_w, w_reason = can_write_fact(eff_ctx, visibility=vis, session_id=eff_sid, owner_user_id=eff_owner)
        if not ok_w:
            return {"status": "rejected", "reason": w_reason}

        app_ch = applicable_channel.strip().lower() if isinstance(applicable_channel, str) and applicable_channel.strip() else None
        if app_ch and app_ch not in APPLICABLE_CHANNELS:
            app_ch = None
        mtype = str(memory_type or "fact").strip().lower()
        if mtype not in MEMORY_TYPES:
            mtype = "fact"
        try:
            if document is None:
                mtype, valid_until = memory_validity(
                    clean, mtype, valid_until,
                    date_order=self.date_order,
                    now=(replay_observed_at if replay_observed_at is not None else now),
                    relation_type=relation_type,
                    host_local_time=(False if replay_observed_at is not None else host_local_time),
                    preserve_fact_type=verification_state == "user_confirmed" and is_tracked_followup_fact(mtype, relation_type, struct_val),
                    preserve_pending_lifecycle=verification_state == "user_confirmed" and is_pending_tracked_followup(
                        mtype, relation_type, struct_val, include_acknowledged=True,
                    ),
                )
        except (ValueError, TypeError, OverflowError):
            return {"status": "rejected", "reason": "invalid_valid_until"}
        vstate = str(verification_state or "user_confirmed").strip().lower()
        if vstate not in VERIFICATION_STATES:
            vstate = "user_confirmed"
        imp = max(0.0, min(1.0, float(importance)))
        conf = max(0.0, min(1.0, float(confidence)))
        folded = fold_greek(clean)
        now_iso = _utc_now(now)
        replay_obs_dt = self._to_utc_dt(replay_observed_at)
        obs_iso = replay_obs_dt.isoformat() if replay_obs_dt is not None else now_iso
        if replay_obs_dt is not None and valid_until is not None and not _expiry_is_current(valid_until, now_iso):
            return {"status": "rejected", "reason": "delayed_replay_expired_fact"}
        rel_counts = Counter()
        rel_list = _normalize_relationships(
            relationships, fallback_subject=entity, diagnostics=rel_counts,
            supporting_text=clean if relationship_evidence is not None else None,
            owner_statement=relationship_evidence,
        )
        vec_bytes, emb_model = self._embed_text(clean)
        vec = np.frombuffer(vec_bytes, dtype=np.float32)
        slot_key = slot_key.strip()
        canonical_slot = bool(slot_key and mtype not in _MULTI_VALUE_TYPES
                              and relation_type.strip() not in _EPISODIC_RELATION_TYPES)
        incoming_followup = (
            project_followup_for_shortlist(struct_val)
            if eff_owner and vstate == "user_confirmed" and is_tracked_followup_fact(mtype, relation_type, struct_val)
            else None
        )

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            clause, params = sql_read_filter(eff_ctx, alias="")
            if replay_obs_dt is not None:
                if incoming_followup is not None:
                    overdue, ov_reason = is_delayed_followup_overdue(
                        struct_val,
                        valid_until,
                        replay_observed_at=replay_obs_dt,
                        replay_now=_expiry_instant(now_iso),
                        memory_type=mtype,
                        relation_type=relation_type,
                    )
                    if overdue:
                        return {"status": "rejected", "reason": ov_reason}
                    if self._has_newer_or_closed_followup_episode(
                        conn,
                        profile_id=eff_ctx.profile_id,
                        owner_user_id=eff_owner,
                        category=str(incoming_followup.get("category") or ""),
                        episode_key=str(incoming_followup.get("episode_key") or ""),
                        visibility=vis,
                        session_id=eff_sid,
                        applicable_channel=app_ch,
                        replay_obs_dt=replay_obs_dt,
                    ):
                        return {"status": "rejected", "reason": "stale_delayed_replay_followup_episode"}
                if slot_key and self._has_newer_slot_activity(
                    conn,
                    profile_id=eff_ctx.profile_id,
                    owner_user_id=eff_owner,
                    slot_key=slot_key,
                    visibility=vis,
                    session_id=eff_sid,
                    applicable_channel=app_ch,
                    replay_obs_dt=replay_obs_dt,
                ):
                    return {"status": "rejected", "reason": "stale_delayed_replay_slot"}
                # Delta check for unslotted revocations, forgets, or newer conflicting active facts.
                eid_in = canonical_entity_id(entity)
                attr_in = attribute.strip().lower()
                delta_rows = conn.execute(
                    f"SELECT * FROM facts WHERE {clause} AND ("
                    "updated_at > ? OR observed_at > ? OR created_at > ?"
                    ")",
                    (*params, obs_iso, obs_iso, obs_iso),
                ).fetchall()
                incoming_is_multi = (
                    mtype in _MULTI_VALUE_TYPES
                    or _is_episode(mtype, relation_type)
                    or incoming_followup is not None
                )
                for dr in delta_rows:
                    d_dict = self._row_to_dict(dr)
                    d_ts = self._fact_latest_ts(dr, conn)
                    if d_ts is None or d_ts <= replay_obs_dt:
                        continue
                    same_emb = str(d_dict.get("embed_model") or "") == emb_model
                    d_sim = (
                        float(vec @ d_dict["_vec"])
                        if same_emb and d_dict["_vec"] is not None and d_dict["_vec"].shape == vec.shape
                        else 0.0
                    )
                    if d_dict.get("status") in {"revoked", "forgotten"}:
                        if d_dict.get("content_folded") == folded or d_sim >= 0.85:
                            return {"status": "rejected", "reason": "stale_delayed_replay_resurrection_denied"}
                    elif d_dict.get("status") == "active":
                        d_eid = str(d_dict.get("entity_id") or "")
                        d_attr = str(d_dict.get("attribute") or "").strip().lower()
                        d_mtype = str(d_dict.get("memory_type") or "fact").strip().lower()
                        d_rel = str(d_dict.get("relation_type") or "").strip().lower()
                        d_is_multi = (
                            d_mtype in _MULTI_VALUE_TYPES
                            or _is_episode(d_mtype, d_rel)
                            or project_followup_for_shortlist(d_dict.get("structured_value")) is not None
                        )
                        distinct_slots = bool(slot_key and d_dict.get("slot_key") and slot_key != d_dict.get("slot_key"))
                        if (
                            not incoming_is_multi
                            and not d_is_multi
                            and not distinct_slots
                            and eid_in and attr_in and d_eid == eid_in and d_attr == attr_in
                        ):
                            return {"status": "rejected", "reason": "stale_delayed_replay_newer_fact_exists"}
                        if d_dict.get("content_folded") == folded and not distinct_slots and not (incoming_is_multi and d_is_multi):
                            return {"status": "rejected", "reason": "stale_delayed_replay_newer_fact_exists"}
                        if (
                            not incoming_is_multi
                            and not d_is_multi
                            and not distinct_slots
                            and d_sim >= 0.85
                            and not memory_looks_episodic(
                                clean, d_dict.get("content") or "",
                                new_memory_type=mtype, new_relation_type=relation_type, new_state_markers=state_markers,
                            )
                            and _signals_conflict(
                                clean, d_dict.get("content") or "", struct_val, d_dict.get("structured_value") or {}
                            )
                        ):
                            return {"status": "rejected", "reason": "stale_delayed_replay_newer_fact_exists"}
            rows = conn.execute(
                f"SELECT * FROM facts WHERE status = 'active' AND {clause}",
                params,
            ).fetchall()
            expired_slot_ids = []
            for row in rows:
                old = self._row_to_dict(row)
                if normalize_visibility(old.get("visibility"), old.get("scope")) != vis:
                    continue
                if (old.get("applicable_channel") or None) != app_ch:
                    continue
                if str(old.get("owner_user_id") or "") != eff_owner:
                    continue
                if vis == "session" and str(old.get("session_id") or "") != eff_sid:
                    continue
                same_slot = bool(slot_key and old["slot_key"] == slot_key)
                # Different explicit keys identify separate instances even when their text is identical.
                if slot_key and old["slot_key"] and not same_slot and (
                    _is_episode(mtype, relation_type) or _is_episode(old["memory_type"], old["relation_type"])
                ):
                    continue
                old_is_canonical = (
                    old["memory_type"] not in _MULTI_VALUE_TYPES
                    and old["relation_type"] not in _EPISODIC_RELATION_TYPES
                )
                same_struct = _structured_equal(old.get("structured_value") or {}, struct_val)
                is_exact = old["content_folded"] == folded and same_struct
                if not _expiry_is_current(old["valid_until"], now_iso):
                    same_write = provenance_ref and provenance_ref == old["provenance_ref"]
                    same_deadline = valid_until is not None and not _expiry_is_current(valid_until, old["valid_until"])
                    if is_exact and (same_write or same_deadline):
                        return {"status": "noop_duplicate", "id": old["id"]}
                    if canonical_slot and same_slot and old_is_canonical:
                        if not can_mutate_target(eff_ctx, old)[0]:
                            return {"status": "rejected", "reason": "expired_slot_mutation_denied"}
                        expired_slot_ids.append(old["id"])
                    continue
                if incoming_followup and old.get("verification_state") == "user_confirmed" and is_tracked_followup_fact(
                    old.get("memory_type"), old.get("relation_type"), old.get("structured_value")
                ):
                    old_followup = project_followup_for_shortlist(old["structured_value"])
                    if (old_followup["category"], old_followup["episode_key"]) == (
                            incoming_followup["category"], incoming_followup["episode_key"]):
                        if not (is_exact and (not slot_key or not old["slot_key"] or same_slot)):
                            # Identity is exact and already scope-filtered. Never guess a
                            # new episode or silently convert a rejected ADD to UPDATE.
                            return {"status": "conflict_active_followup_episode",
                                    "existing_id": old["id"], "existing_revision": old["revision"],
                                    "reason": "followup_episode_requires_update"}
                same_model = str(old.get("embed_model") or "") == emb_model
                sim = (
                    float(vec @ old["_vec"])
                    if same_model and old["_vec"] is not None and old["_vec"].shape == vec.shape
                    else 0.0
                )
                if is_exact:
                    same_target = not slot_key or not old["slot_key"] or same_slot
                    if same_target and valid_until is not None and _expiry_is_current(old["valid_until"], valid_until):
                        ok, reason = can_mutate_target(eff_ctx, old)
                        if not ok:
                            return {"status": "rejected", "reason": reason}
                        if vstate == "assistant_inferred" and old["verification_state"] == "user_confirmed":
                            return {"status": "rejected", "reason": "inferred_cannot_overwrite_user_confirmed"}
                        conn.execute(
                            "UPDATE facts SET memory_type = ?, valid_until = ?, updated_at = ?, revision = revision + 1 WHERE id = ?",
                            (mtype if mtype in {"temporary_state", "event"} else old["memory_type"], valid_until, now_iso, old["id"]),
                        )
                        self._set_fact_chronology(conn, [old["id"]], obs_iso if replay_obs_dt is not None else None)
                        conn.execute(
                            "UPDATE entity_relationships SET valid_until = ?, updated_at = ? WHERE source_fact_id = ? AND status = 'active' AND expiry_is_current(valid_until, ?)",
                            (valid_until, now_iso, old["id"], valid_until),
                        )
                        self._log(conn, "UPDATE", profile_id=eff_ctx.profile_id, session_id=eff_sid,
                                  target_id=old["id"], reason="tightened_expiry", source=source, ts=now_iso)
                        self._record_relationship_counts(conn, eff_ctx.profile_id, now_iso, rel_counts)
                        if rel_list:
                            self._record_relationship_counts(
                                conn, eff_ctx.profile_id, now_iso, {"duplicate_add": len(rel_list)},
                            )
                        return {"status": "updated", "id": old["id"]}
                    self._log(conn, "NOOP_DEDUP", profile_id=eff_ctx.profile_id, session_id=eff_sid, target_id=old["id"], slot_key=slot_key or old["slot_key"], reason="exact_match", source=source, ts=now_iso)
                    self._record_relationship_counts(conn, eff_ctx.profile_id, now_iso, rel_counts)
                    if rel_list:
                        self._record_relationship_counts(
                            conn, eff_ctx.profile_id, now_iso, {"duplicate_add": len(rel_list)},
                        )
                    return {"status": "noop_duplicate", "id": old["id"],
                            **({"relationship_status": "requires_revision_fenced_update"} if rel_list else {})}

                # Guard against collapsing numbers/ports/times/dates/polarity changes!
                conflict = _signals_conflict(clean, old["content"], struct_val, old.get("structured_value") or {})
                if canonical_slot and same_slot and old_is_canonical:
                    return {"status": "conflict_active_slot", "existing_id": old["id"], "existing_revision": old["revision"], "reason": "canonical_single_slot_already_active"}
                if same_struct and not conflict and sim >= 0.96 and not memory_looks_episodic(
                    clean, old["content"], new_memory_type=mtype, new_relation_type=relation_type, new_state_markers=state_markers
                ):
                    self._log(conn, "NOOP_DEDUP", profile_id=eff_ctx.profile_id, session_id=eff_sid, target_id=old["id"], slot_key=slot_key or old["slot_key"], reason=f"semantic_dup(sim={sim:.3f})", source=source, ts=now_iso)
                    self._record_relationship_counts(conn, eff_ctx.profile_id, now_iso, rel_counts)
                    if rel_list:
                        self._record_relationship_counts(
                            conn, eff_ctx.profile_id, now_iso, {"duplicate_add": len(rel_list)},
                        )
                    return {"status": "noop_duplicate", "id": old["id"]}

            self._record_relationship_counts(conn, eff_ctx.profile_id, now_iso, rel_counts)
            for expired_id in expired_slot_ids:
                conn.execute(
                    "UPDATE facts SET status = 'archived', updated_at = ? WHERE id = ?",
                    (now_iso, expired_id),
                )
                self._log(conn, "ARCHIVE_EXPIRED_SLOT", profile_id=eff_ctx.profile_id, session_id=eff_sid,
                          target_id=expired_id, slot_key=slot_key, reason="expired", source=source, ts=now_iso)
            self._retire_relationships_for_sources(conn, expired_slot_ids, new_status="archived", now_iso=now_iso)
            fid = uuid4().hex
            eid = canonical_entity_id(entity)
            leg_scope = "global" if vis == "global" else "session"
            conn.execute(
                """
                INSERT INTO facts (
                    id, profile_id, owner_user_id, visibility, scope, session_id,
                    applicable_channel, origin_channel, memory_type, slot_key, entity, entity_id,
                    attribute, domain, structured_value_json, content, content_folded,
                    provenance_source, provenance_ref, verification_state, confidence, importance,
                    status, superseded_by, superseded_by_ids_json, merged_from_json, revision,
                    observed_at, valid_from, valid_until, relation_type, state_markers_json,
                    embedding, embed_model, recall_count, last_recalled_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, '[]', '[]', 1, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?)
                """,
                (
                    fid, eff_ctx.profile_id, eff_owner, vis, leg_scope, eff_sid,
                    app_ch, (origin_channel or eff_ctx.origin_channel or "").strip().lower(), mtype,
                    slot_key.strip(), entity.strip(), eid, attribute.strip(), domain.strip(),
                    json.dumps(struct_val, ensure_ascii=False), clean, folded,
                    provenance_source, provenance_ref, vstate, conf, imp,
                    obs_iso, now_iso, valid_until, relation_type.strip(),
                    json.dumps(list(state_markers), ensure_ascii=False),
                    vec_bytes, emb_model, now_iso, now_iso,
                ),
            )
            self._upsert_entity_and_rels(
                conn,
                profile_id=eff_ctx.profile_id,
                entity=entity,
                aliases=aliases,
                fact_id=fid,
                relationships=rel_list,
                visibility=vis,
                session_id=eff_sid,
                owner_user_id=eff_owner,
                applicable_channel=app_ch,
                valid_from=now_iso,
                valid_until=valid_until,
                now_iso=now_iso,
            )
            if isinstance(self.vector_backend, SqliteVecBackend):
                self.vector_backend.sync_upsert(conn, fid, vec_bytes, self.embedder.dim, emb_model)
            if replay_obs_dt is not None:
                self._set_fact_chronology(conn, [fid], obs_iso)
            self._log(conn, "ADD", profile_id=eff_ctx.profile_id, session_id=eff_sid, target_id=fid, slot_key=slot_key, reason=mtype, source=source, ts=now_iso)
            return {"status": "added", "id": fid, "revision": 1}

        return self._write_tx("add_fact", _tx)

    def _active_slot_versions(
        self, ctx: AccessContext, *, now: Optional[datetime] = None, slot_key: Optional[str] = None
    ) -> Dict[str, int]:
        clause, params = sql_read_filter(ctx, alias="")
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                f"SELECT id, revision FROM facts WHERE status = 'active' AND slot_key != '' "
                f"AND expiry_is_current(valid_until, ?) AND (? IS NULL OR slot_key = ?) AND {clause}",
                (_utc_now(now), slot_key, slot_key, *params),
            ).fetchall()
        return {row["id"]: int(row["revision"] or 1) for row in rows}

    def _active_fact_by_id(self, fact_id: str, ctx: AccessContext, *, now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
        clause, params = sql_retrieval_filter(ctx, alias="")
        now_iso = _utc_now(now)
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                f"SELECT * FROM facts WHERE id = ? AND status = 'active' AND expiry_is_current(valid_until, ?) AND {clause}",
                (fact_id, now_iso, *params),
            ).fetchone()
        try:
            if row is None or _expiry_instant(row["valid_from"]) > _expiry_instant(now_iso):
                return None
        except (ValueError, TypeError, OverflowError):
            return None
        return self._row_to_dict(row)

    def _list_active_pending_followups_tx(
        self,
        conn: sqlite3.Connection,
        ctx: AccessContext,
        *,
        now_iso: str,
        now_dt: datetime,
        limit: Optional[int] = None,
        include_acknowledged: bool = False,
    ) -> List[Dict[str, Any]]:
        """Query authorized active owner-confirmed pending ``followup_v1`` facts on ``conn``."""
        if not ctx.user_id or (limit is not None and limit <= 0):
            return []
        clause, params = sql_retrieval_filter(ctx, alias="")
        resolved_tokens = sorted(FOLLOWUP_RESOLVED)
        resolved_placeholders = ",".join("?" for _ in resolved_tokens)
        ack_clause = (
            ""
            if include_acknowledged
            else (
                "AND NOT ("
                "  COALESCE(json_type(structured_value_json, '$.followup_v1.acknowledged'), '') = 'true' "
                "  AND COALESCE(json_type(structured_value_json, '$.followup_v1.check_at'), 'null') = 'null' "
                "  AND COALESCE(json_type(structured_value_json, '$.followup_v1.recheck_at'), 'null') = 'null' "
                ") "
            )
        )
        rows = conn.execute(
            f"SELECT * FROM facts WHERE status = 'active' AND owner_user_id = ? "
            f"AND verification_state = 'user_confirmed' AND memory_type = 'fact' "
            f"AND (relation_type IS NULL OR relation_type = '') "
            f"AND structured_value_json LIKE '%\"followup_v1\"%' "
            f"AND json_valid(structured_value_json) = 1 "
            f"AND LOWER(COALESCE("
            f"  json_extract(structured_value_json, '$.followup_v1.status'), "
            f"  json_extract(structured_value_json, '$.followup_v1.state'), "
            f"  ''"
            f")) NOT IN ({resolved_placeholders}) "
            f"{ack_clause}"
            f"AND expiry_is_current(valid_until, ?) AND {clause} "
            f"ORDER BY updated_at DESC",
            (ctx.user_id, *resolved_tokens, now_iso, *params),
        ).fetchall()
        out: List[Dict[str, Any]] = []
        for row in rows:
            try:
                if _expiry_instant(row["valid_from"]) > now_dt:
                    continue
            except (ValueError, TypeError, OverflowError):
                continue
            fact = self._row_to_dict(row)
            if not can_read_fact(ctx, fact)[0]:
                continue
            if is_pending_tracked_followup(
                fact.get("memory_type"), fact.get("relation_type"), fact.get("structured_value"),
                include_acknowledged=include_acknowledged,
            ):
                out.append(fact)
                if limit is not None and len(out) >= limit:
                    break
        return out

    def list_active_pending_followups(
        self,
        ctx: AccessContext,
        *,
        now: Optional[datetime] = None,
        limit: Optional[int] = None,
        include_acknowledged: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return authorized active owner-confirmed pending ``followup_v1`` facts.

        Filters out resolved statuses in SQL (via JSON1) and validates pending
        status/authorization in Python BEFORE applying any caller ``limit`` so
        older active pending episodes are never crowded out by completed ones.
        """
        if not ctx.user_id or (limit is not None and limit <= 0):
            return []
        now_iso = _utc_now(now)
        try:
            now_dt = _expiry_instant(now_iso)
        except (ValueError, TypeError, OverflowError):
            return []
        with self._lock:
            self._ensure_open()
            return self._list_active_pending_followups_tx(
                self._conn, ctx, now_iso=now_iso, now_dt=now_dt, limit=limit,
                include_acknowledged=include_acknowledged,
            )

    def enrich_relationships(
        self, fact_id: str, expected_revision: int, relationships: Any, *,
        ctx: AccessContext, evidence: Any, now: Optional[datetime] = None,
        replay_observed_at: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Append corroborated edges to an exact current owner fact without replacing it."""
        if not ctx.is_primary_context or not ctx.user_id or type(expected_revision) is not int or expected_revision < 1:
            return {"status": "rejected", "reason": "relationship_enrichment_requires_owner_and_revision"}
        if isinstance(evidence, str):
            has_evidence = bool(evidence.strip())
        elif isinstance(evidence, (list, tuple)):
            has_evidence = any(isinstance(item, str) and item.strip() for item in evidence)
        else:
            has_evidence = False
        if not has_evidence:
            return {"status": "rejected", "reason": "relationship_enrichment_requires_evidence"}
        if payload_contains_private_marker(relationships) or payload_contains_private_marker(evidence):
            return {"status": "rejected", "reason": "private_content_excluded"}
        now_iso = _utc_now(now)
        replay_obs_dt = self._to_utc_dt(replay_observed_at)

        def write(conn):
            clause, params = sql_retrieval_filter(ctx, alias="")
            row = conn.execute(
                f"SELECT * FROM facts WHERE id = ? AND status = 'active' "
                f"AND interval_is_current(valid_from, valid_until, ?) AND {clause}",
                (fact_id, now_iso, *params),
            ).fetchone()
            if row is None:
                return {"status": "rejected", "reason": "target_not_found_or_unauthorized"}
            fact = self._row_to_dict(row)
            if (fact["owner_user_id"] != ctx.user_id or not can_mutate_target(ctx, fact)[0]
                    or fact["verification_state"] != "user_confirmed"
                    or is_reserved_lesson_write(fact["attribute"], fact["slot_key"])
                    or has_document(fact["structured_value"]) or document_slot_reserved(fact["slot_key"])):
                return {"status": "rejected", "reason": "relationship_enrichment_target_denied"}
            if fact["revision"] != expected_revision:
                return {"status": "rejected", "reason": "stale_revision"}
            if replay_obs_dt is not None:
                t_ts = self._fact_latest_ts(row, conn)
                if t_ts is not None and t_ts > replay_obs_dt:
                    return {"status": "rejected", "reason": "stale_delayed_replay"}
            counts = Counter()
            proposed = _normalize_relationships(
                relationships, fallback_subject=fact["entity"], diagnostics=counts,
                supporting_text=fact["content"], owner_statement=evidence,
            )
            existing = {}
            for edge in conn.execute(
                "SELECT * FROM entity_relationships WHERE source_fact_id = ? AND status = 'active' "
                "AND interval_is_current(valid_from, valid_until, ?)",
                (fact_id, now_iso),
            ):
                existing.setdefault(_relationship_key(edge), set()).add(edge["polarity"])
            new_edges = []
            for edge in proposed:
                key = _relationship_key(edge)
                if key in existing:
                    same = existing[key] == {edge["polarity"]}
                    counts["unchanged" if same else "rejected_conflict"] += 1
                elif len(existing) + len(new_edges) >= 16:
                    counts["rejected_limit"] += 1
                else:
                    new_edges.append(edge)
            self._record_relationship_counts(conn, ctx.profile_id, now_iso, counts)
            if not new_edges:
                return {"status": "unchanged", "id": fact_id, "revision": expected_revision}
            # The fact revision identifies its content and lifecycle for
            # Bridge receipts. An additive edge has its own validity interval.
            self._upsert_entity_and_rels(
                conn, profile_id=ctx.profile_id, entity=fact["entity"], aliases=(), fact_id=fact_id,
                relationships=new_edges, visibility=fact["visibility"], session_id=fact["session_id"],
                owner_user_id=fact["owner_user_id"], applicable_channel=fact["applicable_channel"],
                valid_from=now_iso, valid_until=fact["valid_until"], now_iso=now_iso,
            )
            self._log(conn, "RELATIONSHIP_ENRICHMENT", profile_id=ctx.profile_id,
                      session_id=ctx.session_id, target_id=fact_id, ts=now_iso)
            return {"status": "updated", "id": fact_id, "revision": expected_revision,
                    "relationships_added": len(new_edges)}

        return self._write_tx("enrich_relationships", write)

    def update_fact(
        self,
        content: str,
        *,
        ctx: Optional[AccessContext] = None,
        replaces_id: Optional[str] = None,
        expected_revision: Optional[int] = None,
        allow_visibility_expansion: bool = False,
        allow_channel_change: bool = False,
        replace_structured_value: bool = False,
        reschedule: bool = False,
        slot_key: str = "",
        entity: str = "",
        aliases: Sequence[str] = (),
        attribute: str = "",
        domain: str = "",
        structured_value: Optional[Dict[str, Any]] = None,
        memory_type: Optional[str] = None,
        scope: Optional[str] = None,
        visibility: Optional[str] = None,
        session_id: str = "",
        applicable_channel: Optional[str] = None,
        origin_channel: str = "",
        expected_slot_versions: Optional[Dict[str, int]] = None,
        importance: Optional[float] = None,
        confidence: Optional[float] = None,
        verification_state: str = "user_confirmed",
        provenance_source: str = "curator",
        provenance_ref: str = "",
        valid_until: Optional[str] = None,
        relation_type: str = "",
        state_markers: Optional[Sequence[str]] = None,
        relationships: Optional[Sequence[Dict[str, Any]]] = None,
        relationship_evidence: Optional[str] = None,
        pending_completion_validator: Optional[
            Callable[[Dict[str, Any], List[Dict[str, Any]]], Any]
        ] = None,
        source: str = "curator",
        now: Optional[datetime] = None,
        host_local_time: bool = False,
        replay_observed_at: Optional[datetime] = None,
        require_followup_envelope_if_tracked: bool = False,
    ) -> Dict[str, Any]:
        """Supersede an active target. Only a trusted, explicit reschedule may replace an episode's deadline."""
        eff_ctx = ctx or self._ctx(session_id=session_id, origin_channel=origin_channel)
        if reschedule and not replaces_id:
            return {"status": "rejected", "reason": "reschedule_requires_replaces_id"}
        clean = " ".join((content or "").split())
        if not clean:
            return {"status": "rejected", "reason": "empty_content"}
        if replaces_id is not None and (not isinstance(replaces_id, str) or not replaces_id
                                        or len(replaces_id) > 256 or any(c.isspace() or not c.isprintable() for c in replaces_id)):
            return {"status": "rejected", "reason": "invalid_replaces_id"}
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 1):
            return {"status": "rejected", "reason": "invalid_expected_revision"}
        try:
            if type(replace_structured_value) is not bool or (replace_structured_value and structured_value is None):
                raise ValueError("replacement requires an explicit object")
            struct_val = {} if structured_value is None else _validated_structured_object(structured_value)
        except ValueError:
            return {"status": "rejected", "reason": "invalid_structured_value"}
        document = None
        if has_document(struct_val) or document_slot_reserved(slot_key):
            document = validate_document(struct_val.get(DOCUMENT_KEY))
            if (document is None or set(struct_val) != {DOCUMENT_KEY} or source != "tool"
                    or not eff_ctx.user_id or not eff_ctx.is_primary_context
                    or not replaces_id or expected_revision is None
                    or not replace_structured_value
                    or slot_key.strip() != document_slot(document)
                    or memory_type != "fact" or valid_until is not None or relation_type
                    or relationships or state_markers or reschedule or len(clean) > 1000
                    or allow_visibility_expansion or allow_channel_change):
                return {"status": "rejected", "reason": "invalid_document_update"}
            if contains_secret(domain):
                return {"status": "rejected", "reason": "secret_detected"}
            struct_val = {DOCUMENT_KEY: document}
            provenance_source, provenance_ref = "document", slot_key.strip()
            verification_state = "uncertain"
        elif source == "tool" and is_reserved_lesson_write(attribute, slot_key):
            return {"status": "rejected", "reason": "reserved_learned_lesson"}
        if contains_private_marker(clean) or contains_private_marker(domain) or payload_contains_private_marker({
            "entity": entity, "attribute": attribute, "slot_key": slot_key, "struct": struct_val,
            "aliases": list(aliases), "relationships": relationships,
        }):
            return {"status": "rejected", "reason": "private_content_excluded"}
        if contains_secret(clean) or payload_contains_secret({"entity": entity, "attribute": attribute, "slot_key": slot_key, "struct": struct_val, "aliases": list(aliases)}):
            self._write_tx(
                "log_secret_upd",
                lambda c: self._log(c, "REJECT_SECRET", profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id, target_id=replaces_id, slot_key=slot_key, reason="secret_detected", source=source),
            )
            return {"status": "rejected", "reason": "secret_detected"}

        envelope = struct_val.get("followup_v1")
        if isinstance(envelope, dict) and "responsibility" in envelope:
            envelope["responsibility"] = normalize_followup_responsibility(envelope["responsibility"])
        if isinstance(envelope, dict) and "notification_title" in envelope:
            title = clean_notification_title(envelope["notification_title"])
            if title is None and replace_structured_value:
                envelope.pop("notification_title")
            else:
                envelope["notification_title"] = title

        if isinstance(envelope, dict) and "notification_question" in envelope:
            question = clean_notification_question(envelope["notification_question"])
            if question is None and replace_structured_value:
                envelope.pop("notification_question")
            else:
                envelope["notification_question"] = question

        folded = fold_greek(clean)
        now_iso = _utc_now(now)
        replay_obs_dt = self._to_utc_dt(replay_observed_at)
        obs_iso = replay_obs_dt.isoformat() if replay_obs_dt is not None else now_iso
        vstate = str(verification_state or "user_confirmed").strip().lower()
        if vstate not in VERIFICATION_STATES:
            vstate = "user_confirmed"
        slot_versions = expected_slot_versions
        if not replaces_id and slot_key and slot_versions is None:
            slot_versions = self._active_slot_versions(eff_ctx, now=now, slot_key=slot_key)
        vec_bytes, emb_model = self._embed_text(clean)

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            targets: List[Dict[str, Any]] = []
            if replaces_id:
                clause, params = sql_retrieval_filter(eff_ctx, alias="")
                row = conn.execute(f"SELECT * FROM facts WHERE id = ? AND {clause}", (replaces_id, *params)).fetchone()
                if not row:
                    return {"status": "rejected", "reason": "target_not_found_or_unauthorized"}
                if row["status"] != "active":
                    return {"status": "rejected", "reason": f"target_not_active:{row['status']}"}
                targets.append(self._row_to_dict(row))
            elif slot_key:
                req_mtype = (memory_type or "").strip().lower()
                req_rel = (relation_type or "").strip().lower()
                if req_mtype in _MULTI_VALUE_TYPES or req_rel in _EPISODIC_RELATION_TYPES:
                    return {"status": "rejected", "reason": "non_canonical_slot_requires_replaces_id"}

                # Channel filtering must not turn a cross-channel ambiguous slot
                # into a seemingly unique mutation target.
                clause, params = sql_read_filter(eff_ctx, alias="")
                rows = conn.execute(
                    f"SELECT * FROM facts WHERE status = 'active' AND expiry_is_current(valid_until, ?) AND slot_key = ? AND {clause}",
                    (now_iso, slot_key, *params),
                ).fetchall()
                cand_dicts = [self._row_to_dict(r) for r in rows]
                if not cand_dicts:
                    return {"status": "rejected", "reason": "target_not_found_or_unauthorized"}

                canonical_cands = [
                    c for c in cand_dicts
                    if str(c.get("memory_type") or "fact").strip().lower() not in _MULTI_VALUE_TYPES
                    and str(c.get("relation_type") or "").strip().lower() not in _EPISODIC_RELATION_TYPES
                ]
                if not canonical_cands:
                    return {"status": "rejected", "reason": "non_canonical_slot_requires_replaces_id"}

                compatible = canonical_cands
                if applicable_channel is not None and not allow_channel_change:
                    req_ch = applicable_channel.strip().lower() or None
                    compatible = [c for c in compatible if (c.get("applicable_channel") or None) == req_ch]
                if (visibility is not None or scope is not None) and not allow_visibility_expansion:
                    req_vis_filter = normalize_visibility(visibility, scope)
                    compatible = [
                        c for c in compatible
                        if normalize_visibility(c.get("visibility"), c.get("scope")) == req_vis_filter
                        and (req_vis_filter != "session" or str(c.get("session_id") or "") == eff_ctx.session_id)
                    ]

                req_vis = normalize_visibility(visibility, scope) if (visibility is not None or scope is not None) else None
                if not compatible:
                    if len(canonical_cands) == 1:
                        only_c = canonical_cands[0]
                        ok_m, m_reason = can_mutate_target(
                            eff_ctx, only_c, new_visibility=req_vis, allow_visibility_expansion=allow_visibility_expansion
                        )
                        if not ok_m:
                            return {"status": "rejected", "reason": m_reason}
                        if applicable_channel is not None and not allow_channel_change:
                            if (only_c.get("applicable_channel") or None) != (applicable_channel.strip().lower() or None):
                                return {"status": "rejected", "reason": "applicable_channel_change_denied"}
                    return {"status": "rejected", "reason": "target_not_found_or_unauthorized"}

                mutable: List[Dict[str, Any]] = []
                last_deny_reason = ""
                for c in compatible:
                    ok_m, m_reason = can_mutate_target(
                        eff_ctx, c, new_visibility=req_vis, allow_visibility_expansion=allow_visibility_expansion
                    )
                    if not ok_m:
                        last_deny_reason = m_reason
                        continue
                    if vstate == "assistant_inferred" and c.get("verification_state") == "user_confirmed":
                        last_deny_reason = "inferred_cannot_overwrite_user_confirmed"
                        continue
                    mutable.append(c)

                if len(mutable) > 1:
                    return {
                        "status": "rejected",
                        "reason": "ambiguous_slot_target",
                        "candidate_count": len(mutable),
                    }
                if not mutable:
                    return {"status": "rejected", "reason": last_deny_reason or "target_not_found_or_unauthorized"}
                target = mutable[0]
                if target.get("applicable_channel") and target["applicable_channel"] != eff_ctx.verified_channel:
                    return {"status": "rejected", "reason": "target_not_found_or_unauthorized"}
                if slot_versions is not None and slot_versions.get(target["id"]) != int(target["revision"] or 1):
                    return {"status": "rejected", "reason": "stale_slot_target"}
                if replay_obs_dt is not None and self._has_newer_slot_activity(
                    conn,
                    profile_id=eff_ctx.profile_id,
                    owner_user_id=str(target.get("owner_user_id") or eff_ctx.user_id),
                    slot_key=slot_key,
                    visibility=normalize_visibility(target.get("visibility"), target.get("scope")),
                    session_id=str(target.get("session_id") or ""),
                    applicable_channel=target.get("applicable_channel"),
                    replay_obs_dt=replay_obs_dt,
                ):
                    return {"status": "rejected", "reason": "stale_delayed_replay_slot"}
                targets.append(target)

            if not targets:
                # NEVER silently turn a failed UPDATE into ADD
                return {"status": "rejected", "reason": "target_not_found_or_unauthorized"}

            # Deterministic authz + revision + trust-level checks across every target
            for t in targets:
                req_vis = normalize_visibility(visibility, scope) if (visibility is not None or scope is not None) else None
                ok_m, m_reason = can_mutate_target(
                    eff_ctx, t, new_visibility=req_vis, allow_visibility_expansion=allow_visibility_expansion
                )
                if not ok_m:
                    return {"status": "rejected", "reason": m_reason}
                if expected_revision is not None and int(t.get("revision") or 1) != int(expected_revision):
                    return {"status": "rejected", "reason": "stale_revision", "expected": expected_revision, "actual": t.get("revision")}
                if replay_obs_dt is not None:
                    t_ts = self._fact_latest_ts(t, conn)
                    if t_ts is not None and t_ts > replay_obs_dt:
                        return {"status": "rejected", "reason": "stale_delayed_replay"}
                    fb_ts_row = conn.execute(
                        "SELECT last_feedback_at FROM fact_feedback WHERE fact_id = ?",
                        (t["id"],),
                    ).fetchone()
                    if fb_ts_row and str(fb_ts_row[0] or "").strip():
                        try:
                            if _expiry_instant(str(fb_ts_row[0])) > replay_obs_dt:
                                return {"status": "rejected", "reason": "stale_delayed_replay"}
                        except (ValueError, TypeError, OverflowError):
                            pass
                if vstate in {"assistant_inferred", "uncertain"} and t.get("verification_state") in {"user_confirmed", "verified"}:
                    return {"status": "rejected", "reason": "inferred_cannot_overwrite_user_confirmed"}

            primary = targets[0]
            if source == "tool" and is_reserved_lesson_write(primary.get("attribute"), primary.get("slot_key")):
                return {"status": "rejected", "reason": "reserved_learned_lesson"}
            old_struct = primary.get("structured_value") or {}
            if has_document(old_struct) or document_slot_reserved(primary.get("slot_key")) or document is not None:
                old_document = validate_document(old_struct.get(DOCUMENT_KEY)) if isinstance(old_struct, dict) else None
                if (document is None or old_document is None
                        or primary.get("owner_user_id") != eff_ctx.user_id
                        or primary.get("slot_key") != document_slot(document)
                        or document_slot(old_document) != document_slot(document)
                        or (visibility is not None and visibility != primary.get("visibility"))
                        or (scope is not None and normalize_visibility(visibility, scope) != primary.get("visibility"))
                        or (applicable_channel is not None and applicable_channel != primary.get("applicable_channel"))
                        or primary.get("visibility") not in {"user_private", "session"}
                        or not _expiry_is_current(primary.get("valid_until"), now_iso)):
                    return {"status": "rejected", "reason": "document_requires_exact_source_update"}
            tracked = project_followup_for_shortlist(old_struct)
            if (source == "tool" and primary.get("verification_state") == "user_confirmed"
                    and is_tracked_followup_fact(primary.get("memory_type"), primary.get("relation_type"), old_struct)):
                # The tool must explicitly address the current tracked item; a
                # generic content/slot write must not leave stale lifecycle data.
                patch = sanitize_followup_v1(struct_val.get("followup_v1"), allow_null_schedule=True)
                if (not replaces_id or expected_revision is None or replace_structured_value
                        or not patch or patch.get("category") != tracked["category"]
                        or patch.get("episode_key") != tracked["episode_key"]
                        or (memory_type and memory_type != "fact") or relation_type):
                    return {"status": "rejected", "reason": "tracked_followup_requires_revision_and_envelope"}
            if (
                (require_followup_envelope_if_tracked or not replaces_id)
                and primary.get("verification_state") == "user_confirmed"
                and is_pending_tracked_followup(
                    primary.get("memory_type"), primary.get("relation_type"), old_struct,
                    include_acknowledged=True,
                )
                and not sanitize_followup_v1(
                    struct_val.get("followup_v1"),
                    base=old_struct.get("followup_v1") if isinstance(old_struct, dict) else None,
                    allow_null_schedule=True,
                    allow_partial_update=True,
                )
            ):
                return {"status": "rejected", "reason": "tracked_followup_requires_revision_and_envelope"}
            if not isinstance(old_struct, dict) and not replace_structured_value:
                return {"status": "rejected", "reason": "invalid_existing_structured_value"}
            eff_struct = struct_val if replace_structured_value else _patch_structured(old_struct, struct_val)
            if not replace_structured_value and isinstance(old_struct, dict) and (
                "followup_v1" in old_struct or "followup_v1" in struct_val
            ):
                eff_struct = reconcile_followup_patch(old_struct, struct_val, eff_struct)
            # Full replacements must not silently erase the explicit responsibility
            # of the same tracked episode, turning a delegated task into a user reminder.
            old_env = old_struct.get("followup_v1") if isinstance(old_struct, dict) else None
            new_env = eff_struct.get("followup_v1")
            if (isinstance(old_env, dict) and isinstance(new_env, dict)
                    and "responsibility" in old_env and "responsibility" not in new_env
                    and old_env.get("episode_key") == new_env.get("episode_key")):
                new_env["responsibility"] = normalize_followup_responsibility(old_env["responsibility"])
            if (source == "curator" and not isinstance(old_env, dict)
                    and isinstance(new_env, dict)):
                new_env.setdefault("responsibility", "unknown")
            old_batch = old_struct.get("migration_batch_id") if isinstance(old_struct, dict) else None
            if "migration_batch_id" in struct_val and (old_batch is None or struct_val["migration_batch_id"] != old_batch):
                return {"status": "rejected", "reason": "reserved_migration_provenance"}
            if isinstance(old_struct, dict) and "migration_batch_id" in old_struct:
                eff_struct["migration_batch_id"] = old_struct["migration_batch_id"]
            if replay_obs_dt is not None and isinstance(old_env, dict):
                old_fu_status = canonical_status(old_env.get("status") or old_env.get("state"))
                if old_fu_status in FOLLOWUP_RESOLVED and isinstance(new_env, dict):
                    new_fu_status = canonical_status(new_env.get("status") or new_env.get("state"))
                    if new_fu_status not in FOLLOWUP_RESOLVED:
                        return {"status": "rejected", "reason": "stale_delayed_replay_followup_resolved"}
            if (
                pending_completion_validator is not None
                and is_pending_tracked_followup(
                    primary.get("memory_type"), primary.get("relation_type"), old_struct,
                    include_acknowledged=True,
                )
                and isinstance(eff_struct.get("followup_v1"), dict)
                and canonical_status(eff_struct["followup_v1"].get("status")) in FOLLOWUP_RESOLVED
            ):
                if now is None or host_local_time:
                    tx_now_dt = datetime.now(timezone.utc)
                    tx_now_iso = tx_now_dt.isoformat()
                else:
                    try:
                        tx_now_dt = _expiry_instant(now_iso)
                    except (ValueError, TypeError, OverflowError):
                        return {"status": "rejected", "reason": "invalid_now"}
                    tx_now_iso = now_iso
                live_pending = self._list_active_pending_followups_tx(
                    conn, eff_ctx, now_iso=tx_now_iso, now_dt=tx_now_dt, limit=None,
                    include_acknowledged=True,
                )
                comp_err = pending_completion_validator(primary, live_pending)
                if isinstance(comp_err, dict):
                    return {"status": "rejected", **comp_err}
                if comp_err:
                    return {"status": "rejected", "reason": comp_err}
            old_type = primary["memory_type"]
            old_relation = primary["relation_type"]
            old_episode = _is_episode(old_type, old_relation)
            eff_relation = relation_type.strip() or old_relation
            eff_mtype = (memory_type or primary.get("memory_type") or "fact").strip().lower()
            if eff_mtype not in MEMORY_TYPES:
                eff_mtype = "fact"
            try:
                if document is not None:
                    eff_mtype, eff_until = "fact", None
                else:
                    eff_mtype, eff_until = memory_validity(
                        clean, eff_mtype, valid_until,
                        date_order=self.date_order,
                        now=(replay_observed_at if replay_observed_at is not None else now),
                        relation_type=eff_relation,
                        host_local_time=(False if replay_observed_at is not None else host_local_time),
                        preserve_fact_type=not old_episode and vstate == "user_confirmed"
                        and is_tracked_followup_fact(eff_mtype, eff_relation, eff_struct),
                        preserve_pending_lifecycle=not old_episode and vstate == "user_confirmed"
                        and (
                            is_pending_tracked_followup(eff_mtype, eff_relation, eff_struct, include_acknowledged=True)
                            or (
                                is_tracked_followup_fact(old_type, old_relation, old_struct)
                                and is_tracked_followup_fact(eff_mtype, eff_relation, eff_struct)
                                and canonical_status((eff_struct.get("followup_v1") or {}).get("status")) in FOLLOWUP_COMPLETED
                            )
                        ),
                    )
                episode = old_episode or _is_episode(eff_mtype, eff_relation)
                if episode:
                    if not replaces_id:
                        return {"status": "rejected", "reason": "non_canonical_slot_requires_replaces_id"}
                    if primary["applicable_channel"] and primary["applicable_channel"] != eff_ctx.verified_channel:
                        return {"status": "rejected", "reason": "episode_channel_denied"}
                    if (
                        not _expiry_is_current(primary["valid_until"], now_iso)
                        or _expiry_instant(primary["valid_from"]) > _expiry_instant(now_iso)
                    ):
                        return {"status": "rejected", "reason": "episode_not_current"}
                    if old_type in _EPISODIC_MEMORY_TYPES and eff_mtype != old_type:
                        return {"status": "rejected", "reason": "episode_type_change_denied"}
                if reschedule:
                    if (
                        old_type not in _EPISODIC_MEMORY_TYPES
                        or not eff_ctx.user_id
                        or primary["owner_user_id"] != eff_ctx.user_id
                        or verification_state != "user_confirmed"
                    ):
                        return {"status": "rejected", "reason": "reschedule_requires_confirmed_episode_owner"}
                    if valid_until is None and old_type == "temporary_state":
                        # Use date inference without temporary_state's implicit midnight fallback.
                        _, eff_until = memory_validity(
                            clean, "event", None, now=now, host_local_time=host_local_time, date_order=self.date_order,
                        )
                    if eff_until is None or not _expiry_is_current(eff_until, now_iso):
                        return {"status": "rejected", "reason": "reschedule_requires_future_deadline"}
                else:
                    eff_until = _earliest_expiry(eff_until, primary["valid_until"])
            except (ValueError, TypeError, OverflowError):
                return {"status": "rejected", "reason": "invalid_valid_until"}
            if replay_obs_dt is not None and eff_until is not None and not _expiry_is_current(eff_until, now_iso):
                return {"status": "rejected", "reason": "delayed_replay_expired_fact"}
            if replay_obs_dt is not None and is_pending_tracked_followup(eff_mtype, eff_relation, eff_struct):
                overdue, ov_reason = is_delayed_followup_overdue(
                    eff_struct,
                    eff_until,
                    replay_observed_at=replay_obs_dt,
                    replay_now=_expiry_instant(now_iso),
                    memory_type=eff_mtype,
                    relation_type=eff_relation,
                )
                if overdue:
                    return {"status": "rejected", "reason": ov_reason}
            eff_vis = normalize_visibility(visibility, scope) if (visibility is not None or scope is not None) else normalize_visibility(primary.get("visibility"), primary.get("scope"))
            # Inherit applicable_channel unless explicitly allowed to change
            if applicable_channel is None:
                eff_ch = primary.get("applicable_channel")
            elif allow_channel_change:
                ch_clean = applicable_channel.strip().lower()
                eff_ch = ch_clean if ch_clean in APPLICABLE_CHANNELS else None
            else:
                if (primary.get("applicable_channel") or None) != (applicable_channel.strip().lower() or None):
                    return {"status": "rejected", "reason": "applicable_channel_change_denied"}
                eff_ch = primary.get("applicable_channel")

            eff_entity = entity.strip() or primary.get("entity") or ""
            eff_attr = attribute.strip() or primary.get("attribute") or ""
            eff_domain = domain.strip() or primary.get("domain") or ""
            eff_slot = slot_key.strip() or primary.get("slot_key") or ""
            eff_imp = max(0.0, min(1.0, float(primary["importance"] if importance is None else importance)))
            eff_conf = max(0.0, min(1.0, float(primary.get("confidence", 0.9) if confidence is None else confidence)))
            eff_markers = list(primary["state_markers"] if state_markers is None else state_markers)
            eff_owner = primary["owner_user_id"]
            if not eff_owner and eff_vis != primary["visibility"]:
                return {"status": "rejected", "reason": "ownerless_fact_scope_change_denied"}
            eff_sid = str(primary.get("session_id") or eff_ctx.session_id or "")
            rel_counts = Counter()
            eff_rels = _normalize_relationships(
                relationships, fallback_subject=eff_entity, diagnostics=rel_counts,
                supporting_text=clean, owner_statement=relationship_evidence,
            )
            inherited: List[Dict[str, Any]] = []
            added_rels = eff_rels
            if (clean == primary["content"] and canonical_entity_id(eff_entity) == primary["entity_id"]
                    and eff_vis == primary["visibility"] and eff_ch == primary["applicable_channel"]):
                clause, params = sql_retrieval_filter(eff_ctx, alias="")
                inherited = [dict(row) for row in conn.execute(
                    f"SELECT * FROM entity_relationships WHERE source_fact_id = ? AND status = 'active' "
                    f"AND interval_is_current(valid_from, valid_until, ?) AND {clause}",
                    (primary["id"], now_iso, *params),
                ) if row["visibility"] == primary["visibility"] and row["owner_user_id"] == eff_owner
                    and row["applicable_channel"] == primary["applicable_channel"]
                    and (row["visibility"] != "session" or row["session_id"] == eff_sid)]
                existing_pols: Dict[Tuple[str, str, str], Set[str]] = {}
                for edge in inherited:
                    existing_pols.setdefault(_relationship_key(edge), set()).add(edge["polarity"])
                added_rels = []
                for edge in eff_rels:
                    key = _relationship_key(edge)
                    if key in existing_pols:
                        same_pol = existing_pols[key] == {edge["polarity"]}
                        rel_counts["unchanged" if same_pol else "rejected_conflict"] += 1
                    else:
                        added_rels.append(edge)
            if (primary["content_folded"] == folded and primary["valid_until"] == eff_until
                and primary["memory_type"] == eff_mtype and _structured_equal(old_struct, eff_struct)
                and eff_vis == primary["visibility"] and eff_ch == primary["applicable_channel"]
                and (eff_entity, eff_attr, eff_domain, eff_slot) == tuple(primary[k] for k in ("entity", "attribute", "domain", "slot_key"))
                and eff_imp == primary["importance"] and eff_conf == primary["confidence"]
                and vstate == primary["verification_state"] and eff_relation == primary["relation_type"]
                and eff_markers == primary["state_markers"] and not aliases and not added_rels):
                self._record_relationship_counts(conn, eff_ctx.profile_id, now_iso, rel_counts)
                self._log(conn, "NOOP_UNCHANGED", profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id, target_id=primary["id"], slot_key=eff_slot, reason="identical_value", source=source, ts=now_iso)
                return {"status": "unchanged", "id": primary["id"], "revision": primary["revision"]}
            self._record_relationship_counts(conn, eff_ctx.profile_id, now_iso, rel_counts)
            # A correction is logged with its actual writer, but must not erase
            # the explicit tool-scoped origin used by shared owner capture.
            eff_provenance_source = provenance_source
            if (source == "curator" and eff_ch and eff_ch == primary.get("applicable_channel")
                    and primary.get("provenance_source") in {"tool", "document"}):
                eff_provenance_source = primary["provenance_source"]
            next_rev = max(int(t.get("revision") or 1) for t in targets) + 1
            new_id = uuid4().hex
            superseded_ids = [t["id"] for t in targets]
            eff_rels = inherited + added_rels

            # Supersede old target(s) FIRST so unique single-slot partial index stays satisfied
            for old_id in superseded_ids:
                conn.execute(
                    "UPDATE facts SET status = 'superseded', superseded_by = ?, superseded_by_ids_json = ?, valid_until = MIN(COALESCE(valid_until, ?), ?), updated_at = ? WHERE id = ?",
                    (new_id, json.dumps([new_id]), now_iso, now_iso, now_iso, old_id),
                )
            self._retire_relationships_for_sources(conn, superseded_ids, new_status="superseded", now_iso=now_iso)

            leg_scope = "global" if eff_vis == "global" else "session"
            conn.execute(
                """
                INSERT INTO facts (
                    id, profile_id, owner_user_id, visibility, scope, session_id,
                    applicable_channel, origin_channel, memory_type, slot_key, entity, entity_id,
                    attribute, domain, structured_value_json, content, content_folded,
                    provenance_source, provenance_ref, verification_state, confidence, importance,
                    status, superseded_by, superseded_by_ids_json, merged_from_json, revision,
                    observed_at, valid_from, valid_until, relation_type, state_markers_json,
                    embedding, embed_model, recall_count, last_recalled_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, '[]', ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?)
                """,
                (
                    new_id, eff_ctx.profile_id, eff_owner, eff_vis, leg_scope, eff_sid,
                    eff_ch, (origin_channel or primary.get("origin_channel") or eff_ctx.origin_channel or "").strip().lower(),
                    eff_mtype, eff_slot, eff_entity, canonical_entity_id(eff_entity), eff_attr, eff_domain,
                    json.dumps(eff_struct, ensure_ascii=False),
                    clean, folded, eff_provenance_source, provenance_ref, vstate, eff_conf, eff_imp,
                    json.dumps(superseded_ids), next_rev,
                    obs_iso, now_iso, eff_until, eff_relation,
                    json.dumps(eff_markers, ensure_ascii=False),
                    vec_bytes, emb_model, now_iso, now_iso,
                ),
            )
            inherited_aliases: List[str] = list(aliases)
            eff_eid = canonical_entity_id(eff_entity)
            if not inherited_aliases and eff_eid and eff_eid == str(primary.get("entity_id") or ""):
                alias_rows = conn.execute(
                    "SELECT alias_raw FROM fact_entity_aliases WHERE profile_id = ? AND fact_id = ? AND entity_id = ?",
                    (eff_ctx.profile_id, primary["id"], eff_eid),
                ).fetchall()
                inherited_aliases = [str(r["alias_raw"]) for r in alias_rows if r["alias_raw"]]
            self._upsert_entity_and_rels(
                conn,
                profile_id=eff_ctx.profile_id,
                entity=eff_entity,
                aliases=inherited_aliases,
                fact_id=new_id,
                relationships=eff_rels,
                visibility=eff_vis,
                session_id=eff_sid,
                owner_user_id=eff_owner,
                applicable_channel=eff_ch,
                valid_from=now_iso,
                valid_until=eff_until,
                now_iso=now_iso,
            )
            if isinstance(self.vector_backend, SqliteVecBackend):
                self.vector_backend.sync_delete(conn, superseded_ids)
                self.vector_backend.sync_upsert(conn, new_id, vec_bytes, self.embedder.dim, emb_model)
            self._set_fact_chronology(
                conn, [*superseded_ids, new_id], obs_iso if replay_obs_dt is not None else None
            )
            self._log(conn, "UPDATE", profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id, target_id=new_id, slot_key=eff_slot, reason=f"superseded={','.join(superseded_ids)}", source=source, ts=now_iso)
            return {"status": "updated", "id": new_id, "revision": next_rev, "superseded_ids": superseded_ids}

        return self._write_tx("update_fact", _tx)

    def update_followup_lifecycles(
        self,
        updates: Sequence[Mapping[str, Any]],
        *,
        ctx: Optional[AccessContext] = None,
        now: Optional[datetime] = None,
        expected_bindings: Optional[Sequence[Tuple[str, int]]] = None,
        confirmation_deadline: Optional[float] = None,
        interrupted: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Atomically apply lifecycle-only followup_v1 updates across >=1 tracked facts.

        Preserves each source fact's validated prose, validity interval, scope,
        channel, and non-lifecycle metadata, rolling back all rows on any failed CAS.
        """
        eff_ctx = ctx or self._ctx()
        if isinstance(updates, (str, bytes)) or not isinstance(updates, Sequence) or not 1 <= len(updates) <= 20:
            return {"status": "rejected", "reason": "invalid_batch_updates"}
        if not eff_ctx.user_id:
            return {"status": "rejected", "reason": "missing_owner_context"}

        validated: List[Tuple[str, int, Dict[str, Any]]] = []
        seen_ids: Set[str] = set()
        for spec in updates:
            if not isinstance(spec, Mapping):
                return {"status": "rejected", "reason": "invalid_batch_updates"}
            rid = spec.get("replaces_id")
            exp_rev = spec.get("expected_revision")
            raw_patch = spec.get("followup_patch")
            if (not isinstance(rid, str) or not rid or len(rid) > 256
                    or any(c.isspace() or not c.isprintable() for c in rid) or rid in seen_ids):
                return {"status": "rejected", "reason": "invalid_replaces_id"}
            if type(exp_rev) is not int or exp_rev < 1:
                return {"status": "rejected", "reason": "invalid_expected_revision"}
            if (not isinstance(raw_patch, dict) or payload_contains_secret(raw_patch)
                    or not set(raw_patch) <= {"category", "episode_key", "status", "responsibility", "check_at"}
                    or raw_patch.get("status") not in {"completed", "cancelled", "scheduled"}
                    or ("responsibility" in raw_patch and raw_patch["responsibility"] != "owner")
                    or (raw_patch["status"] == "scheduled") != bool(raw_patch.get("check_at"))
                    or (raw_patch["status"] != "scheduled" and "check_at" in raw_patch)):
                return {"status": "rejected", "reason": "invalid_followup_patch"}
            patch = sanitize_followup_v1(raw_patch, allow_null_schedule=True)
            if patch is None or not patch.get("category") or not patch.get("episode_key"):
                return {"status": "rejected", "reason": "invalid_followup_patch"}
            seen_ids.add(rid)
            validated.append((rid, exp_rev, patch))

        bindings = {}
        if expected_bindings is not None:
            if not isinstance(expected_bindings, (tuple, list)) or not 1 <= len(expected_bindings) <= 20:
                return {"status": "rejected", "reason": "invalid_batch_bindings"}
            for binding in expected_bindings:
                if (not isinstance(binding, (tuple, list)) or len(binding) != 2
                        or not isinstance(binding[0], str) or not binding[0]
                        or type(binding[1]) is not int or binding[1] < 1 or binding[0] in bindings):
                    return {"status": "rejected", "reason": "invalid_batch_bindings"}
                bindings[binding[0]] = binding[1]
            if any(bindings.get(rid) != rev for rid, rev, _ in validated):
                return {"status": "rejected", "reason": "invalid_batch_bindings"}
        checked_members = []
        checked_schedules = []

        def confirmation_now():
            if confirmation_deadline is None:
                return now or datetime.now(timezone.utc)
            if interrupted is None or interrupted():
                raise _BatchRollback({"status": "rejected", "reason": "batch_interrupted"})
            if time.monotonic() >= confirmation_deadline:
                raise _BatchRollback({"status": "rejected", "reason": "batch_confirmation_expired"})
            return _confirmation_wall_clock()

        def validate_current(fact, now_iso):
            if (not _expiry_is_current(fact["valid_until"], now_iso)
                    or _expiry_instant(fact["valid_from"]) > _expiry_instant(now_iso)):
                raise _BatchRollback({"status": "rejected", "reason": "target_not_current"})

        def validate_commit():
            current = confirmation_now()
            for fact in checked_members:
                validate_current(fact, _utc_now(current))
            for fact, check_at in checked_schedules:
                if not lifecycle_schedule_allowed(fact, check_at, current):
                    raise _BatchRollback({"status": "rejected", "reason": "batch_schedule_infeasible"})
            confirmation_now()

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            current = confirmation_now()
            now_iso = _utc_now(current)
            checked_members.clear()
            checked_schedules.clear()
            clause, params = sql_retrieval_filter(eff_ctx, alias="")
            # Fence every receipt member, including members not selected in the card.
            for rid, revision in bindings.items():
                row = conn.execute(f"SELECT * FROM facts WHERE id=? AND {clause}",
                                   (rid, *params)).fetchone()
                if row is None:
                    raise _BatchRollback({"status": "rejected", "reason": "batch_binding_changed"})
                fact = self._row_to_dict(row)
                checked_members.append(fact)
                if (fact["status"] != "active" or fact["revision"] != revision
                        or fact["owner_user_id"] != eff_ctx.user_id
                        or fact["visibility"] not in {"global", "user_private"}
                        or fact["verification_state"] != "user_confirmed"
                        or not _expiry_is_current(fact["valid_until"], now_iso)
                        or not is_pending_tracked_followup(fact["memory_type"], fact["relation_type"], fact["structured_value"])):
                    raise _BatchRollback({"status": "rejected", "reason": "batch_binding_changed"})
            for fact in checked_members:
                validate_current(fact, now_iso)
            results: List[Dict[str, Any]] = []
            wrote = 0
            for rid, exp_rev, patch in validated:
                row = conn.execute(f"SELECT * FROM facts WHERE id = ? AND {clause}", (rid, *params)).fetchone()
                if row is None:
                    raise _BatchRollback({"status": "rejected", "reason": "target_not_found_or_unauthorized", "failed_id": rid})
                if row["status"] != "active":
                    raise _BatchRollback({"status": "rejected", "reason": f"target_not_active:{row['status']}", "failed_id": rid})
                primary = self._row_to_dict(row)
                if int(primary.get("revision") or 1) != exp_rev:
                    raise _BatchRollback({
                        "status": "rejected",
                        "reason": "stale_revision",
                        "failed_id": rid,
                        "expected": exp_rev,
                        "actual": primary.get("revision"),
                    })
                if (primary.get("owner_user_id") != eff_ctx.user_id
                        or primary.get("visibility") not in {"global", "user_private"}
                        or primary.get("verification_state") != "user_confirmed"):
                    raise _BatchRollback({"status": "rejected", "reason": "unauthorized_batch_target", "failed_id": rid})
                ok_m, m_reason = can_mutate_target(eff_ctx, primary)
                if not ok_m:
                    raise _BatchRollback({"status": "rejected", "reason": m_reason, "failed_id": rid})
                try:
                    if (_expiry_instant(primary["valid_from"]) > _expiry_instant(now_iso)
                            or not _expiry_is_current(primary["valid_until"], now_iso)):
                        raise _BatchRollback({"status": "rejected", "reason": "target_not_current", "failed_id": rid})
                except (ValueError, TypeError, OverflowError):
                    raise _BatchRollback({"status": "rejected", "reason": "target_not_current", "failed_id": rid})
                if not is_pending_tracked_followup(primary.get("memory_type"), primary.get("relation_type"), primary.get("structured_value")):
                    raise _BatchRollback({"status": "rejected", "reason": "not_pending_tracked_followup", "failed_id": rid})
                old_struct = primary.get("structured_value")
                if not isinstance(old_struct, dict):
                    raise _BatchRollback({"status": "rejected", "reason": "invalid_existing_structured_value", "failed_id": rid})
                prior = project_followup_for_shortlist(old_struct)
                if prior is None or prior.get("responsibility", "owner") != "owner":
                    raise _BatchRollback({"status": "rejected", "reason": "batch_responsibility_conflict", "failed_id": rid})
                if patch.get("category") != prior["category"] or patch.get("episode_key") != prior["episode_key"]:
                    raise _BatchRollback({"status": "rejected", "reason": "tracked_followup_requires_matching_envelope", "failed_id": rid})

                checked_members.append(primary)
                if patch["status"] == "scheduled":
                    check_at = patch.get("check_at")
                    if not lifecycle_schedule_allowed(primary, check_at, current):
                        raise _BatchRollback({"status": "rejected", "reason": "batch_schedule_infeasible"})
                    checked_schedules.append((primary, check_at))
                struct_val = {"followup_v1": dict(patch)}
                eff_struct = _patch_structured(old_struct, struct_val)
                eff_struct = reconcile_followup_patch(old_struct, struct_val, eff_struct)
                old_env = old_struct.get("followup_v1")
                new_env = eff_struct.get("followup_v1")
                if (isinstance(old_env, dict) and isinstance(new_env, dict)
                        and "responsibility" in old_env and "responsibility" not in new_env
                        and old_env.get("episode_key") == new_env.get("episode_key")):
                    new_env["responsibility"] = normalize_followup_responsibility(old_env["responsibility"])
                if "migration_batch_id" in old_struct:
                    eff_struct["migration_batch_id"] = old_struct["migration_batch_id"]
                if payload_contains_secret(eff_struct):
                    raise _BatchRollback({"status": "rejected", "reason": "secret_detected", "failed_id": rid})

                if _structured_equal(old_struct, eff_struct):
                    self._log(
                        conn, "NOOP_UNCHANGED",
                        profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id,
                        target_id=primary["id"], slot_key=primary.get("slot_key") or "",
                        reason="identical_value", source="curator", ts=now_iso,
                    )
                    results.append({"action": "UPDATE", "status": "unchanged", "id": primary["id"], "revision": primary["revision"]})
                    continue

                clean = primary["content"]
                folded = primary["content_folded"]
                eff_until = primary["valid_until"]
                eff_mtype = "fact"
                eff_relation = ""
                eff_vis = normalize_visibility(primary.get("visibility"), primary.get("scope"))
                leg_scope = "global" if eff_vis == "global" else "session"
                eff_owner = primary["owner_user_id"]
                eff_sid = str(primary.get("session_id") or eff_ctx.session_id or "")
                eff_ch = primary.get("applicable_channel")
                eff_origin_ch = (eff_ctx.origin_channel or primary.get("origin_channel") or "").strip().lower()
                eff_slot = str(primary.get("slot_key") or "").strip()
                eff_entity = str(primary.get("entity") or "").strip()
                eff_attr = str(primary.get("attribute") or "").strip()
                eff_domain = str(primary.get("domain") or "").strip()
                eff_imp = max(0.0, min(1.0, float(primary["importance"])))
                eff_conf = max(0.0, min(1.0, float(primary.get("confidence", 0.9))))
                eff_markers = list(primary.get("state_markers") or ())
                vec_bytes = row["embedding"]
                emb_model = row["embed_model"]
                if vec_bytes is None or not emb_model:
                    # No embedding/provider call while holding the write transaction.
                    raise _BatchRollback({"status": "rejected", "reason": "missing_source_embedding", "failed_id": rid})

                next_rev = int(primary["revision"]) + 1
                new_id = uuid4().hex
                superseded_ids = [primary["id"]]

                eff_rels = [dict(r) for r in conn.execute(
                    f"SELECT * FROM entity_relationships WHERE source_fact_id = ? AND status = 'active' "
                    f"AND interval_is_current(valid_from, valid_until, ?) AND {clause}",
                    (primary["id"], now_iso, *params),
                ) if r["visibility"] == primary["visibility"] and r["owner_user_id"] == eff_owner
                    and r["applicable_channel"] == primary["applicable_channel"]
                    and (r["visibility"] != "session" or r["session_id"] == eff_sid)]

                conn.execute(
                    "UPDATE facts SET status = 'superseded', superseded_by = ?, superseded_by_ids_json = ?, valid_until = MIN(COALESCE(valid_until, ?), ?), updated_at = ? WHERE id = ?",
                    (new_id, json.dumps([new_id]), now_iso, now_iso, now_iso, primary["id"]),
                )
                self._retire_relationships_for_sources(conn, superseded_ids, new_status="superseded", now_iso=now_iso)
                self._set_fact_chronology(conn, [*superseded_ids, new_id], None)

                conn.execute(
                    """
                    INSERT INTO facts (
                        id, profile_id, owner_user_id, visibility, scope, session_id,
                        applicable_channel, origin_channel, memory_type, slot_key, entity, entity_id,
                        attribute, domain, structured_value_json, content, content_folded,
                        provenance_source, provenance_ref, verification_state, confidence, importance,
                        status, superseded_by, superseded_by_ids_json, merged_from_json, revision,
                        observed_at, valid_from, valid_until, relation_type, state_markers_json,
                        embedding, embed_model, recall_count, last_recalled_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, '[]', ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?)
                    """,
                    (
                        new_id, eff_ctx.profile_id, eff_owner, eff_vis, leg_scope, eff_sid,
                        eff_ch, eff_origin_ch,
                        eff_mtype, eff_slot, eff_entity, canonical_entity_id(eff_entity), eff_attr, eff_domain,
                        json.dumps(eff_struct, ensure_ascii=False),
                        clean, folded, str(primary.get("provenance_source") or "curator"),
                        str(primary.get("provenance_ref") or ""), "user_confirmed", eff_conf, eff_imp,
                        json.dumps(superseded_ids), next_rev,
                        now_iso, now_iso, eff_until, eff_relation,
                        json.dumps(eff_markers, ensure_ascii=False),
                        vec_bytes, emb_model, now_iso, now_iso,
                    ),
                )
                inherited_aliases: List[str] = []
                eff_eid = canonical_entity_id(eff_entity)
                if eff_eid and eff_eid == str(primary.get("entity_id") or ""):
                    alias_rows = conn.execute(
                        "SELECT alias_raw FROM fact_entity_aliases WHERE profile_id = ? AND fact_id = ? AND entity_id = ?",
                        (eff_ctx.profile_id, primary["id"], eff_eid),
                    ).fetchall()
                    inherited_aliases = [str(r["alias_raw"]) for r in alias_rows if r["alias_raw"]]
                self._upsert_entity_and_rels(
                    conn,
                    profile_id=eff_ctx.profile_id,
                    entity=eff_entity,
                    aliases=inherited_aliases,
                    fact_id=new_id,
                    relationships=eff_rels,
                    visibility=eff_vis,
                    session_id=eff_sid,
                    owner_user_id=eff_owner,
                    applicable_channel=eff_ch,
                    valid_from=now_iso,
                    valid_until=eff_until,
                    now_iso=now_iso,
                )
                if isinstance(self.vector_backend, SqliteVecBackend):
                    self.vector_backend.sync_delete(conn, superseded_ids)
                    self.vector_backend.sync_upsert(conn, new_id, vec_bytes, self.embedder.dim, emb_model)
                self._log(
                    conn, "UPDATE",
                    profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id,
                    target_id=new_id, slot_key=eff_slot,
                    reason=f"superseded={primary['id']}", source="curator", ts=now_iso,
                )
                wrote += 1
                results.append({"action": "UPDATE", "status": "updated", "id": new_id, "revision": next_rev, "superseded_ids": superseded_ids})

            return {"status": "updated" if wrote else "unchanged", "ops_applied": wrote, "results": results}

        try:
            return self._write_tx("update_followup_lifecycles", _tx,
                                  before_commit=validate_commit if confirmation_deadline is not None else None)
        except _BatchRollback as exc:
            return exc.result

    def split_update_fact(
        self,
        replaces_id: str,
        replacement_facts: Sequence[Dict[str, Any]],
        *,
        ctx: Optional[AccessContext] = None,
        expected_revision: Optional[int] = None,
        relationship_evidence: Optional[str] = None,
        allow_visibility_expansion: bool = False,
        session_id: str = "",
        origin_channel: str = "",
        source: str = "curator",
        now: Optional[datetime] = None,
        host_local_time: bool = False,
        replay_observed_at: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Atomically supersede a compound fact into atomic facts inheriting parent visibility/channel."""
        eff_ctx = ctx or self._ctx(session_id=session_id, origin_channel=origin_channel)
        if not replaces_id or not replacement_facts:
            return {"status": "rejected", "reason": "missing_parent_or_replacements"}

        now_iso = _utc_now(now)
        replay_obs_dt = self._to_utc_dt(replay_observed_at)
        obs_iso = replay_obs_dt.isoformat() if replay_obs_dt is not None else now_iso
        prepared: List[Tuple[Dict[str, Any], str, str, bytes, str]] = []
        for item in replacement_facts:
            if not isinstance(item, dict):
                return {"status": "rejected", "reason": "invalid_replacement_item"}
            if has_document(item.get("structured_value")) or document_slot_reserved(item.get("slot_key")):
                return {"status": "rejected", "reason": "document_split_denied"}
            clean = " ".join(str(item.get("content") or "").split())
            if not clean:
                return {"status": "rejected", "reason": "empty_replacement_content"}
            if contains_private_marker(clean) or payload_contains_private_marker(item):
                return {"status": "rejected", "reason": "private_content_excluded"}
            if contains_secret(clean) or payload_contains_secret({k: v for k, v in item.items() if k != "relationships"}):
                self._write_tx(
                    "log_secret_split",
                    lambda c: self._log(c, "REJECT_SECRET", profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id, target_id=replaces_id, reason="secret_in_split", source=source, ts=now_iso),
                )
                return {"status": "rejected", "reason": "secret_detected"}
            vec_bytes, emb_model = self._embed_text(clean)
            prepared.append((dict(item), clean, fold_greek(clean), vec_bytes, emb_model))

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            prow = conn.execute("SELECT * FROM facts WHERE id = ?", (replaces_id,)).fetchone()
            if not prow:
                return {"status": "rejected", "reason": "parent_not_active"}
            parent = self._row_to_dict(prow)
            ok, reason = can_read_fact(eff_ctx, parent)
            if not ok:
                return {"status": "rejected", "reason": reason}
            if not _source_channel_allowed(eff_ctx, parent["applicable_channel"]):
                return {"status": "rejected", "reason": "source_channel_denied"}
            if parent["status"] != "active" or not _expiry_is_current(parent["valid_until"], now_iso):
                return {"status": "rejected", "reason": "parent_not_active"}
            if has_document(parent.get("structured_value")) or document_slot_reserved(parent.get("slot_key")):
                return {"status": "rejected", "reason": "document_split_denied"}
            p_vis = normalize_visibility(parent.get("visibility"), parent.get("scope"))
            if expected_revision is not None and int(parent.get("revision") or 1) != int(expected_revision):
                return {"status": "rejected", "reason": "stale_revision"}
            if replay_obs_dt is not None:
                p_ts = self._fact_latest_ts(prow, conn)
                if p_ts is not None and p_ts > replay_obs_dt:
                    return {"status": "rejected", "reason": "stale_delayed_replay"}

            # Pre-validate EVERY replacement BEFORE any mutation
            term_limits = []
            for item, clean, _, _, _ in prepared:
                raw_vis = item.get("visibility") or item.get("scope")
                child_vis = normalize_visibility(raw_vis) if raw_vis is not None else p_vis
                ok_m, m_reason = can_mutate_target(
                    eff_ctx, parent, new_visibility=child_vis, allow_visibility_expansion=allow_visibility_expansion
                )
                if not ok_m:
                    return {"status": "rejected", "reason": m_reason}
                requested_type = str(item.get("memory_type") or parent["memory_type"]).strip().lower()
                if child_vis == "user_private" and not parent["owner_user_id"]:
                    return {"status": "rejected", "reason": "user_private_requires_preserved_owner"}
                if child_vis == "session" and not eff_ctx.session_id:
                    return {"status": "rejected", "reason": "session_visibility_requires_session_id"}
                requested_channel = item.get("applicable_channel")
                child_channel = parent["applicable_channel"]
                if requested_channel is not None:
                    if not isinstance(requested_channel, str):
                        return {"status": "rejected", "reason": "invalid_applicable_channel"}
                    requested_channel = requested_channel.strip().lower() or None
                    if child_channel and requested_channel != child_channel:
                        return {"status": "rejected", "reason": "applicable_channel_change_denied"}
                    if not _source_channel_allowed(eff_ctx, requested_channel):
                        return {"status": "rejected", "reason": "target_channel_denied"}
                    child_channel = requested_channel
                if requested_type not in MEMORY_TYPES:
                    requested_type = "fact"
                try:
                    child_type, child_until = memory_validity(
                        clean, requested_type, item.get("valid_until"),
                        date_order=self.date_order,
                        now=(replay_observed_at if replay_observed_at is not None else now),
                        relation_type=str(item.get("relation_type", parent["relation_type"]) or ""),
                        host_local_time=(False if replay_observed_at is not None else host_local_time),
                    )
                    term_limits.append((child_type, _earliest_expiry(child_until, parent["valid_until"]), child_vis, child_channel))
                except (ValueError, TypeError, OverflowError):
                    return {"status": "rejected", "reason": "invalid_valid_until"}

            parent_fields = parent["structured_value"]
            patches = [item.get("structured_value", {}) for item, *_ in prepared]
            if not isinstance(parent_fields, dict) or any(not isinstance(patch, dict) for patch in patches):
                return {"status": "rejected", "reason": "invalid_structured_value"}
            if any("migration_batch_id" in patch for patch in patches):
                return {"status": "rejected", "reason": "reserved_migration_provenance"}
            batch_id = parent_fields.get("migration_batch_id")
            parent_fields = {key: value for key, value in parent_fields.items() if key != "migration_batch_id"}
            if len(patches) == 1:
                child_fields = [_overlay_split_fields(parent_fields, patches[0])]
            else:
                if any(sum(key in patch for patch in patches) != 1 for key in parent_fields):
                    return {"status": "rejected", "reason": "split_requires_structured_partition"}
                child_fields = [
                    _overlay_split_fields({key: parent_fields[key] for key in patch if key in parent_fields}, patch)
                    for patch in patches
                ]
            if payload_contains_secret(child_fields):
                return {"status": "rejected", "reason": "secret_detected"}
            if batch_id is not None:
                for fields in child_fields:
                    fields["migration_batch_id"] = batch_id

            live_edges = conn.execute(
                "SELECT * FROM entity_relationships WHERE source_fact_id = ? AND profile_id = ? "
                "AND status = 'active' AND interval_is_current(valid_from, valid_until, ?)",
                (replaces_id, eff_ctx.profile_id, now_iso),
            ).fetchall()
            counts = Counter()
            child_edges = []
            for item, clean, *_ in prepared:
                child_vstate = str(
                    item.get("verification_state") or parent.get("verification_state") or "user_confirmed"
                ).strip().lower()
                child_evidence = (
                    None if relationship_evidence is None
                    else (relationship_evidence if child_vstate in {"user_confirmed", "verified"} else "")
                )
                child_retained = {
                    (_relationship_key(row), row["polarity"])
                    for row in live_edges
                    if _split_child_supports_prior(parent["content"], clean, row)
                }
                child_edges.append(_normalize_relationships(
                    item.get("relationships"),
                    fallback_subject=str(item.get("entity") or parent["entity"]),
                    diagnostics=counts, supporting_text=clean,
                    owner_statement=child_evidence,
                    retained_edges=child_retained or None,
                ))
            if live_edges:
                for prior in live_edges:
                    assigned = [edge for edges in child_edges for edge in edges
                                if _relationship_key(edge) == _relationship_key(prior)]
                    if (len(assigned) > 1 or (not assigned and any(
                            _split_child_supports_prior(parent["content"], clean, prior) for _, clean, *_ in prepared))):
                        return {"status": "rejected", "reason": "split_requires_relationship_assignment"}
                    if assigned and assigned[0]["polarity"] == prior["polarity"]:
                        assigned[0]["valid_until"] = prior["valid_until"]
            self._record_relationship_counts(conn, eff_ctx.profile_id, now_iso, counts)

            next_rev = int(parent.get("revision") or 1) + 1
            new_ids = [uuid4().hex for _ in prepared]
            parent_origin = (origin_channel or parent.get("origin_channel") or eff_ctx.origin_channel or "").strip().lower()
            merged_json = json.dumps([replaces_id])

            # Supersede parent FIRST inside TX so single-slot unique index allows replacements cleanly
            conn.execute(
                "UPDATE facts SET status = 'superseded', superseded_by = ?, superseded_by_ids_json = ?, valid_until = MIN(COALESCE(valid_until, ?), ?), updated_at = ? WHERE id = ?",
                (new_ids[0], json.dumps(new_ids), now_iso, now_iso, now_iso, replaces_id),
            )
            self._retire_relationships_for_sources(conn, [replaces_id], new_status="superseded", now_iso=now_iso)

            for new_id, (item, clean, folded, vec_bytes, emb_model), (eff_mtype, eff_vu, child_vis, app_ch), fields, eff_rels in zip(new_ids, prepared, term_limits, child_fields, child_edges):
                eff_entity = str(item.get("entity") or parent.get("entity") or "").strip()
                eff_domain = str(item.get("domain") or parent.get("domain") or "").strip()
                eff_imp = max(0.0, min(1.0, float(item.get("importance", parent["importance"]))))
                eff_owner = parent["owner_user_id"]
                eff_sid = eff_ctx.session_id if child_vis == "session" else parent["session_id"]
                markers = item.get("state_markers", parent["state_markers"])
                leg_scope = "global" if child_vis == "global" else "session"

                conn.execute(
                    """
                    INSERT INTO facts (
                        id, profile_id, owner_user_id, visibility, scope, session_id,
                        applicable_channel, origin_channel, memory_type, slot_key, entity, entity_id,
                        attribute, domain, structured_value_json, content, content_folded,
                        provenance_source, provenance_ref, verification_state, confidence, importance,
                        status, superseded_by, superseded_by_ids_json, merged_from_json, revision,
                        observed_at, valid_from, valid_until, relation_type, state_markers_json,
                        embedding, embed_model, recall_count, last_recalled_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, '[]', ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?)
                    """,
                    (
                        new_id, eff_ctx.profile_id, eff_owner, child_vis, leg_scope, eff_sid,
                        app_ch, parent_origin, eff_mtype, str(item.get("slot_key", parent["slot_key"] if len(prepared) == 1 else "")).strip(),
                        eff_entity, canonical_entity_id(eff_entity), str(item.get("attribute", parent["attribute"] if len(prepared) == 1 else "")).strip(),
                        eff_domain, json.dumps(fields, ensure_ascii=False),
                        clean, folded, parent["provenance_source"], parent["provenance_ref"],
                        str(item.get("verification_state") or parent.get("verification_state") or "user_confirmed"),
                        float(item.get("confidence", parent.get("confidence", 0.9))), eff_imp,
                        merged_json, next_rev, obs_iso, now_iso, eff_vu,
                        str(item.get("relation_type", parent["relation_type"]) or "").strip(),
                        json.dumps([str(m) for m in markers], ensure_ascii=False),
                        vec_bytes, emb_model, now_iso, now_iso,
                    ),
                )
                alias_rows = conn.execute(
                    "SELECT alias_raw FROM fact_entity_aliases WHERE profile_id = ? AND fact_id = ? AND entity_id = ? ORDER BY alias_folded",
                    (eff_ctx.profile_id, replaces_id, canonical_entity_id(eff_entity)),
                ).fetchall()
                self._upsert_entity_and_rels(
                    conn,
                    profile_id=eff_ctx.profile_id,
                    entity=eff_entity,
                    aliases=[*(row["alias_raw"] for row in alias_rows), *(item.get("aliases") or ())],
                    fact_id=new_id,
                    relationships=eff_rels,
                    visibility=child_vis,
                    session_id=eff_sid,
                    owner_user_id=eff_owner,
                    applicable_channel=app_ch,
                    valid_from=now_iso,
                    valid_until=eff_vu,
                    now_iso=now_iso,
                )
                if isinstance(self.vector_backend, SqliteVecBackend):
                    self.vector_backend.sync_upsert(conn, new_id, vec_bytes, self.embedder.dim, emb_model)

            if isinstance(self.vector_backend, SqliteVecBackend):
                self.vector_backend.sync_delete(conn, [replaces_id])
            self._set_fact_chronology(
                conn, [replaces_id, *new_ids], obs_iso if replay_obs_dt is not None else None
            )
            self._log(conn, "SPLIT_UPDATE", profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id, target_id=replaces_id, slot_key=parent.get("slot_key"), reason=f"replaced_by={','.join(new_ids)}", source=source, ts=now_iso)
            return {"status": "split_updated", "replaces_id": replaces_id, "new_ids": new_ids, "revision": next_rev}

        return self._write_tx("split_update_fact", _tx)

    def merge_facts(
        self,
        source_ids: Sequence[str],
        content: str,
        *,
        ctx: Optional[AccessContext] = None,
        slot_key: str = "",
        entity: str = "",
        aliases: Sequence[str] = (),
        attribute: str = "",
        domain: str = "",
        scope: Optional[str] = None,
        visibility: Optional[str] = None,
        session_id: str = "",
        applicable_channel: Optional[str] = None,
        origin_channel: str = "",
        importance: Optional[float] = None,
        structured_value: Optional[Dict[str, Any]] = None,
        relationships: Sequence[Dict[str, Any]] = (),
        relationship_evidence: Optional[str] = None,
        source: str = "curator",
        now: Optional[datetime] = None,
        host_local_time: bool = False,
        replay_observed_at: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Safely merge >=2 compatible active facts (rejects partial sources, mixed visibility, conflicting channels/dates)."""
        eff_ctx = ctx or self._ctx(session_id=session_id, origin_channel=origin_channel)
        clean = " ".join((content or "").split())
        if not clean:
            return {"status": "rejected", "reason": "empty_content"}
        if contains_private_marker(clean) or payload_contains_private_marker({
            "entity": entity, "attribute": attribute, "slot_key": slot_key, "domain": domain,
            "aliases": aliases, "structured_value": structured_value, "relationships": relationships,
        }):
            return {"status": "rejected", "reason": "private_content_excluded"}
        if contains_secret(clean) or payload_contains_secret({
            "entity": entity, "attribute": attribute, "slot_key": slot_key, "domain": domain,
            "aliases": aliases, "structured_value": structured_value,
        }):
            self._write_tx(
                "log_secret_merge",
                lambda c: self._log(c, "REJECT_SECRET", profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id, reason="secret_in_merge", source=source),
            )
            return {"status": "rejected", "reason": "secret_detected"}
        if structured_value is not None and not isinstance(structured_value, dict):
            return {"status": "rejected", "reason": "invalid_structured_value"}

        if has_document(structured_value) or document_slot_reserved(slot_key):
            return {"status": "rejected", "reason": "document_merge_denied"}
        distinct_ids = list(dict.fromkeys(str(fid).strip() for fid in source_ids if str(fid).strip()))
        if len(distinct_ids) < 2:
            return {"status": "rejected", "reason": "need_at_least_two_sources"}

        _, expiry = memory_validity(clean, "fact", None, now=now, host_local_time=host_local_time,
                                    date_order=self.date_order)
        if expiry is not None:
            return {"status": "rejected", "reason": "cannot_merge_into_time_limited_fact"}

        now_iso = _utc_now(now)
        replay_obs_dt = self._to_utc_dt(replay_observed_at)
        obs_iso = replay_obs_dt.isoformat() if replay_obs_dt is not None else now_iso
        folded = fold_greek(clean)
        vec_bytes, emb_model = self._embed_text(clean)
        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            ph = ",".join("?" for _ in distinct_ids)
            rows = conn.execute(f"SELECT * FROM facts WHERE id IN ({ph})", tuple(distinct_ids)).fetchall()
            # Reject partial source selection: EVERY requested ID must exist, be active, and be readable
            if len(rows) != len(distinct_ids):
                return {"status": "rejected", "reason": "partial_or_missing_source_ids"}

            rows_by_id = {r["id"]: r for r in rows}
            sources = [self._row_to_dict(rows_by_id[fid]) for fid in distinct_ids]
            for s in sources:
                ok_r, r_reason = can_read_fact(eff_ctx, s)
                if not ok_r:
                    return {"status": "rejected", "reason": r_reason}
                if not _source_channel_allowed(eff_ctx, s["applicable_channel"]):
                    return {"status": "rejected", "reason": "source_channel_denied"}
                if s["status"] != "active":
                    return {"status": "rejected", "reason": f"inactive_source_in_merge:{s['status']}"}
                if replay_obs_dt is not None:
                    s_ts = self._fact_latest_ts(s, conn)
                    if s_ts is not None and s_ts > replay_obs_dt:
                        return {"status": "rejected", "reason": "stale_delayed_replay"}

            if any(has_document(f.get("structured_value")) or document_slot_reserved(f.get("slot_key")) for f in sources):
                return {"status": "rejected", "reason": "document_merge_denied"}
            # Reject distinct dated events or conflicting negation polarity
            dates = {_LITERAL_DATE_RE.search(s["content"]).group(0) for s in sources if _LITERAL_DATE_RE.search(s["content"])}
            if len(dates) > 1 or any(s.get("memory_type") == "event" for s in sources):
                return {"status": "rejected", "reason": "cannot_merge_distinct_events"}
            if any(row["valid_until"] or row["memory_type"] == "temporary_state" for row in sources):
                return {"status": "rejected", "reason": "cannot_merge_time_limited_facts"}
            if len({s["memory_type"] for s in sources}) > 1:
                return {"status": "rejected", "reason": "mixed_memory_types_in_merge"}
            relation_types = {s["relation_type"] for s in sources if s["relation_type"]}
            if len(relation_types) > 1 or relation_types & _EPISODIC_RELATION_TYPES:
                return {"status": "rejected", "reason": "incompatible_relation_types_in_merge"}

            signals = [extract_comparison_signals(s["content"]) for s in sources]
            neg_flags = {signal["negated"] for signal in signals}
            if len(neg_flags) > 1:
                return {"status": "rejected", "reason": "conflicting_polarity_in_merge"}

            # Compatibility of applicable_channel, entity, visibility, owner_user_id
            channels = {s["applicable_channel"] or None for s in sources}
            if len(channels) > 1:
                return {"status": "rejected", "reason": "conflicting_applicable_channels"}
            inferred_ch = next(iter(channels))
            if applicable_channel is not None:
                req_ch = applicable_channel.strip().lower() or None
                if req_ch != inferred_ch:
                    return {"status": "rejected", "reason": "channel_override_mismatch"}
                app_ch = req_ch
            else:
                app_ch = inferred_ch

            vis_set = {normalize_visibility(s.get("visibility"), s.get("scope")) for s in sources}
            if len(vis_set) > 1:
                return {"status": "rejected", "reason": "mixed_visibility_in_merge"}
            src_vis = next(iter(vis_set))
            req_vis = normalize_visibility(visibility, scope) if (visibility is not None or scope is not None) else src_vis
            if req_vis != src_vis:
                return {"status": "rejected", "reason": "visibility_change_denied_in_merge"}

            # Prevent private-session request from retiring global facts into non-global state
            if src_vis == "global" and eff_ctx.session_id and scope == "session":
                return {"status": "rejected", "reason": "session_cannot_retire_global_facts"}

            owners = {str(s.get("owner_user_id") or "") for s in sources}
            if len(owners) > 1:
                return {"status": "rejected", "reason": "mixed_owners_in_merge"}
            eff_owner = next(iter(owners))

            entity_ids = [canonical_entity_id(s["entity"]) for s in sources]
            entities_in_src = set(filter(None, entity_ids))
            if len(entities_in_src) > 1:
                return {"status": "rejected", "reason": "mixed_entities_in_merge"}
            slots = {s["slot_key"] for s in sources}
            same_entity = len(entities_in_src) == 1 and all(entity_ids)
            same_slot = len(slots) == 1 and "" not in slots
            same_id = bool(set.intersection(*(set(extract_strong_ids(s["content"])) for s in sources)))
            if not (same_entity or same_slot or same_id):
                return {"status": "rejected", "reason": "unrelated_sources_in_merge"}
            if entity and entities_in_src and canonical_entity_id(entity) not in entities_in_src:
                return {"status": "rejected", "reason": "entity_override_mismatch"}
            for i, a in enumerate(sources):
                for j, b in enumerate(sources[:i]):
                    same_facet = (a["slot_key"] and a["slot_key"] == b["slot_key"]) or (
                        a["attribute"] and fold_greek(a["attribute"]) == fold_greek(b["attribute"])
                    )
                    if same_facet and any(
                        signals[i][field] and signals[j][field] and signals[i][field] != signals[j][field]
                        for field in ("numbers", "weekdays")
                    ):
                        return {"status": "rejected", "reason": "conflicting_comparison_signals_in_merge"}

            first = sources[0]
            eff_entity = (entity or first.get("entity") or "").strip()
            eff_slot = (slot_key or first.get("slot_key") or "").strip()
            eff_attr = (attribute or first.get("attribute") or "").strip()
            eff_domain = (domain or first.get("domain") or "").strip()
            eff_sid = str(first.get("session_id") or eff_ctx.session_id or "")
            new_id = uuid4().hex
            valid_ids = distinct_ids
            next_rev = max(int(s.get("revision") or 1) for s in sources) + 1
            fields: Dict[str, Any] = {}
            if any(not isinstance(s["structured_value"], dict) for s in sources):
                return {"status": "rejected", "reason": "conflicting_structured_values_in_merge"}
            batch_id = sources[0]["structured_value"].get("migration_batch_id")
            if any(s["structured_value"].get("migration_batch_id") != batch_id for s in sources):
                return {"status": "rejected", "reason": "mixed_migration_batches_in_merge"}
            if structured_value is not None and "migration_batch_id" in structured_value and (
                batch_id is None or structured_value["migration_batch_id"] != batch_id
            ):
                return {"status": "rejected", "reason": "reserved_migration_provenance"}
            for s in sources:
                if not _merge_structured_fields(fields, s["structured_value"]):
                    return {"status": "rejected", "reason": "conflicting_structured_values_in_merge"}
            if structured_value is not None and not _merge_structured_fields(fields, structured_value):
                return {"status": "rejected", "reason": "conflicting_structured_values_in_merge"}
            markers = list(dict.fromkeys(marker for s in sources for marker in s["state_markers"]))
            trust = ("uncertain", "assistant_inferred", "user_confirmed", "verified")
            vstate = min((s["verification_state"] if s["verification_state"] in trust else "uncertain" for s in sources), key=trust.index)
            confidence = min(s["confidence"] for s in sources)
            eff_importance = max(s["importance"] for s in sources) if importance is None else max(0.0, min(1.0, float(importance)))
            rel_clause, rel_params = sql_retrieval_filter(eff_ctx, alias="")
            inherited_rels = conn.execute(
                f"SELECT * FROM entity_relationships WHERE source_fact_id IN ({ph}) AND status = 'active' "
                f"AND interval_is_current(valid_from, valid_until, ?) AND {rel_clause} ORDER BY id",
                (*valid_ids, now_iso, *rel_params),
            ).fetchall()
            # Only carry evidence whose original assertion appears unchanged
            # in the merged text (ignoring trailing sentence punctuation).
            def _split_norm_sentences(text: str) -> List[str]:
                return [
                    " ".join(s.split()).rstrip(".!?;\u037e")
                    for s in re.split(r"(?<=[.!?;…\u037e])\s+|[\r\n]+", text)
                    if s.strip()
                ]

            merged_sents = set(_split_norm_sentences(clean))
            source_sents = {f["id"]: _split_norm_sentences(f["content"]) for f in sources}

            def _edge_preserved_in_merge(row: Mapping[str, Any]) -> bool:
                sents = source_sents.get(row["source_fact_id"], [])
                if not sents:
                    return False
                if all(s in merged_sents for s in sents):
                    return True
                return any(s in merged_sents and _supports_relationship(s, row) for s in sents)

            rel_counts = Counter()
            merge_evidence = (
                None if relationship_evidence is None
                else (relationship_evidence if vstate in {"user_confirmed", "verified"} else "")
            )
            explicit = _normalize_relationships(
                relationships, fallback_subject=eff_entity, diagnostics=rel_counts,
                supporting_text=clean, owner_statement=merge_evidence,
            )
            rels: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
            for rel in [*(dict(row) for row in inherited_rels if _edge_preserved_in_merge(row)), *explicit]:
                if "visibility" in rel and (
                    rel["visibility"] != src_vis or rel["owner_user_id"] != eff_owner
                    or (src_vis == "session" and rel["session_id"] != eff_sid)
                    or (rel["applicable_channel"] and rel["applicable_channel"] != app_ch)
                    or rel["valid_until"] is not None
                ):
                    return {"status": "rejected", "reason": "incompatible_relationship_scope_in_merge"}
                key = (rel["subject_entity_id"], rel["predicate"], rel["object_entity_id"])
                prior = rels.get(key)
                if prior and prior["polarity"] != rel["polarity"]:
                    return {"status": "rejected", "reason": "conflicting_relationships_in_merge"}
                if prior is None or rel["confidence"] < prior["confidence"]:
                    rels[key] = rel
            self._record_relationship_counts(conn, eff_ctx.profile_id, now_iso, rel_counts)

            for old_id in valid_ids:
                conn.execute(
                    "UPDATE facts SET status = 'superseded', superseded_by = ?, superseded_by_ids_json = ?, valid_until = ?, updated_at = ? WHERE id = ?",
                    (new_id, json.dumps([new_id]), now_iso, now_iso, old_id),
                )
            self._retire_relationships_for_sources(conn, valid_ids, new_status="superseded", now_iso=now_iso)

            leg_scope = "global" if src_vis == "global" else "session"
            conn.execute(
                """
                INSERT INTO facts (
                    id, profile_id, owner_user_id, visibility, scope, session_id,
                    applicable_channel, origin_channel, memory_type, slot_key, entity, entity_id,
                    attribute, domain, structured_value_json, content, content_folded,
                    provenance_source, provenance_ref, verification_state, confidence, importance,
                    status, superseded_by, superseded_by_ids_json, merged_from_json, revision,
                    observed_at, valid_from, valid_until, relation_type, state_markers_json,
                    embedding, embed_model, recall_count, last_recalled_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'curator_merge', ?, ?, ?, ?, 'active', NULL, '[]', ?, ?, ?, ?, NULL, ?, ?, ?, ?, 0, NULL, ?, ?)
                """,
                (
                    new_id, eff_ctx.profile_id, eff_owner, src_vis, leg_scope, eff_sid,
                    app_ch, (origin_channel or first.get("origin_channel") or eff_ctx.origin_channel or "").strip().lower(),
                    first.get("memory_type") or "fact", eff_slot, eff_entity, canonical_entity_id(eff_entity),
                    eff_attr, eff_domain, json.dumps(fields, ensure_ascii=False), clean, folded, ",".join(valid_ids),
                    vstate, confidence, eff_importance, json.dumps(valid_ids), next_rev,
                    obs_iso, now_iso, next(iter(relation_types), ""), json.dumps(markers, ensure_ascii=False),
                    vec_bytes, emb_model, now_iso, now_iso,
                ),
            )
            inherited_merge_aliases: List[str] = []
            eff_merge_eid = canonical_entity_id(eff_entity)
            if eff_merge_eid:
                m_alias_rows = conn.execute(
                    f"SELECT DISTINCT alias_raw FROM fact_entity_aliases WHERE profile_id = ? AND entity_id = ? AND fact_id IN ({ph}) ORDER BY alias_raw",
                    (eff_ctx.profile_id, eff_merge_eid, *valid_ids),
                ).fetchall()
                inherited_merge_aliases = [str(r["alias_raw"]) for r in m_alias_rows if r["alias_raw"]]
            self._upsert_entity_and_rels(
                conn,
                profile_id=eff_ctx.profile_id,
                entity=eff_entity,
                aliases=[*inherited_merge_aliases, *aliases],
                fact_id=new_id,
                relationships=list(rels.values()),
                visibility=src_vis,
                session_id=eff_sid,
                owner_user_id=eff_owner,
                applicable_channel=app_ch,
                valid_from=now_iso,
                valid_until=None,
                now_iso=now_iso,
            )
            if isinstance(self.vector_backend, SqliteVecBackend):
                self.vector_backend.sync_delete(conn, valid_ids)
                self.vector_backend.sync_upsert(conn, new_id, vec_bytes, self.embedder.dim, emb_model)
            self._set_fact_chronology(
                conn, [*valid_ids, new_id], obs_iso if replay_obs_dt is not None else None
            )
            self._log(conn, "MERGE", profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id, target_id=new_id, slot_key=eff_slot, reason=f"merged={','.join(valid_ids)}", source=source, ts=now_iso)
            return {"status": "merged", "id": new_id, "merged_ids": valid_ids, "revision": next_rev}

        return self._write_tx("merge_facts", _tx)

    @staticmethod
    def _sanitize_lifecycle_reason(reason: Any, *, default: str) -> str:
        safe = str(reason or default)[:200]
        if contains_secret(safe) or contains_private_marker(safe):
            return "redacted_reason"
        return safe

    @staticmethod
    def _cleanup_seqs_on_conn(conn: sqlite3.Connection) -> Tuple[int, int]:
        rows = dict(
            conn.execute(
                "SELECT key, value FROM schema_meta WHERE key IN "
                "('embed_cache_cleanup_target_seq', 'embed_cache_cleanup_done_seq')"
            ).fetchall()
        )
        try:
            target = int(rows.get("embed_cache_cleanup_target_seq") or 0)
        except (TypeError, ValueError):
            target = 0
        try:
            done = int(rows.get("embed_cache_cleanup_done_seq") or 0)
        except (TypeError, ValueError):
            done = 0
        return target, done

    def _checkpoint_wal(self, mode: str = "TRUNCATE") -> Dict[str, int]:
        if mode not in {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}:
            raise ValueError(f"Unsupported WAL checkpoint mode: {mode!r}")
        with self._lock:
            self._ensure_open()
            try:
                row = self._conn.execute(f"PRAGMA wal_checkpoint({mode})").fetchone()
                if row is None:
                    return {"busy": 0, "log": 0, "checkpointed": 0}
                return {"busy": int(row[0]), "log": int(row[1]), "checkpointed": int(row[2])}
            except sqlite3.OperationalError:
                return {"busy": 1, "log": 0, "checkpointed": 0}

    def _deactivate_fact_on_conn(
        self,
        conn: sqlite3.Connection,
        fact: Dict[str, Any],
        *,
        eff_ctx: AccessContext,
        target_status: str,
        record_revocation: bool,
        log_action: str,
        reason: str,
        source: str,
        now_iso: str,
    ) -> Dict[str, Any]:
        fact_id = str(fact["id"])
        safe_reason = self._sanitize_lifecycle_reason(reason, default=f"explicit_{target_status}")
        all_rel_rows = conn.execute(
            "SELECT id, status, valid_until FROM entity_relationships WHERE source_fact_id = ?",
            (fact_id,),
        ).fetchall()
        all_rel_ids = [str(r["id"]) for r in all_rel_rows if r["id"]]
        active_rel_rows = [r for r in all_rel_rows if r["status"] == "active"]
        rev_id: Optional[str] = None
        next_rev = int(fact.get("revision") or 1)
        if record_revocation:
            rev_id = uuid4().hex
            previous_until = fact.get("valid_until")
            next_rev += 1
            eff_until = _earliest_expiry(previous_until, now_iso)
            conn.execute(
                """
                INSERT INTO fact_revocations (
                    fact_id, revocation_id, profile_id, previous_status,
                    previous_valid_until, revoked_at, revoked_by, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fact_id, rev_id, eff_ctx.profile_id, str(fact.get("status") or "active"),
                    previous_until, now_iso, eff_ctx.user_id, safe_reason,
                ),
            )
            for rr in active_rel_rows:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO revoked_relationships (
                        revocation_id, fact_id, relationship_id, previous_valid_until
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (rev_id, fact_id, str(rr["id"]), rr["valid_until"]),
                )
            conn.execute(
                "UPDATE facts SET status = ?, valid_until = ?, revision = ?, updated_at = ? WHERE id = ?",
                (target_status, eff_until, next_rev, now_iso, fact_id),
            )
        else:
            # Terminal forget: clear any prior reversible revocation metadata and
            # promote revoked relationships to forgotten so restoration stays forbidden.
            conn.execute("DELETE FROM revoked_relationships WHERE fact_id = ?", (fact_id,))
            conn.execute("DELETE FROM fact_revocations WHERE fact_id = ?", (fact_id,))
            conn.execute("DELETE FROM fact_feedback WHERE fact_id = ?", (fact_id,))
            conn.execute(
                "UPDATE facts SET status = 'forgotten', valid_until = COALESCE(valid_until, ?), updated_at = ? WHERE id = ?",
                (now_iso, now_iso, fact_id),
            )
            conn.execute(
                "UPDATE entity_relationships SET status = 'forgotten', valid_until = "
                "CASE WHEN expiry_is_current(valid_until, ?) THEN ? ELSE valid_until END, updated_at = ? "
                "WHERE source_fact_id = ? AND status = 'revoked'",
                (now_iso, now_iso, now_iso, fact_id),
            )
        self._retire_relationships_for_sources(conn, [fact_id], new_status=target_status, now_iso=now_iso)
        scrub_recall_traces_on_conn(conn, eff_ctx.profile_id, [fact_id], all_rel_ids)
        self._set_fact_chronology(conn, [fact_id], None)
        if isinstance(self.vector_backend, SqliteVecBackend):
            self.vector_backend.sync_delete(conn, [fact_id])
        self._log(
            conn, log_action,
            profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id,
            target_id=fact_id, slot_key=fact.get("slot_key"),
            reason=safe_reason, source=source, ts=now_iso,
        )
        return {
            "revocation_id": rev_id,
            "revision": next_rev,
            "retired_relationships": len(active_rel_rows),
        }

    def record_feedback(
        self,
        fact_id: str,
        kind: str,
        *,
        ctx: Optional[AccessContext] = None,
        session_id: str = "",
        replacement_content: Optional[str] = None,
        expected_revision: Optional[int] = None,
        reason: str = "",
        source: str = "tool",
        now: Optional[datetime] = None,
        host_local_time: bool = False,
        replay_observed_at: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Apply explicit, authorized owner feedback distinguishing helpful/incorrect/outdated/irrelevant."""
        clean_id = str(fact_id or "").strip() if isinstance(fact_id, str) else ""
        clean_kind = str(kind or "").strip().lower()
        if not clean_id:
            return {"status": "rejected", "reason": "invalid_fact_id"}
        if clean_kind not in FEEDBACK_KINDS:
            return {"status": "rejected", "reason": "invalid_feedback_kind"}
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 1):
            return {"status": "rejected", "reason": "invalid_expected_revision"}
        eff_ctx = ctx or self._ctx(session_id=session_id)
        if not eff_ctx.is_primary_context or not eff_ctx.user_id or eff_ctx.user_id.startswith("bot:"):
            return {"status": "rejected", "reason": "owner_feedback_required"}
        repl = replacement_content.strip() if isinstance(replacement_content, str) and replacement_content.strip() else None
        if clean_kind in {"incorrect", "outdated"} and repl is not None:
            return self.update_fact(
                repl,
                ctx=eff_ctx,
                replaces_id=clean_id,
                expected_revision=expected_revision,
                verification_state="user_confirmed",
                source=source,
                now=now,
                host_local_time=host_local_time,
                replay_observed_at=replay_observed_at,
                require_followup_envelope_if_tracked=True,
            )
        replay_obs_dt = self._to_utc_dt(replay_observed_at)
        now_iso = _utc_now(now)
        safe_reason = str(reason or f"feedback_{clean_kind}")[:200]

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            clause, params = sql_retrieval_filter(eff_ctx, alias="")
            row = conn.execute(f"SELECT * FROM facts WHERE id = ? AND {clause}", (clean_id, *params)).fetchone()
            if not row:
                return {"status": "rejected", "reason": "target_not_found_or_unauthorized"}
            fact = self._row_to_dict(row)
            ok_m, m_reason = can_mutate_target(eff_ctx, fact)
            if not ok_m or not _source_channel_allowed(eff_ctx, fact.get("applicable_channel")):
                return {"status": "rejected", "reason": m_reason or "channel_denied"}
            if fact.get("status") != "active":
                return {"status": "rejected", "reason": f"target_not_active:{fact.get('status')}"}
            if expected_revision is not None and int(fact.get("revision") or 1) != int(expected_revision):
                return {"status": "rejected", "reason": "stale_revision", "expected": expected_revision, "actual": fact.get("revision")}
            if replay_obs_dt is not None:
                f_ts = self._fact_latest_ts(fact, conn)
                if f_ts is not None and f_ts > replay_obs_dt:
                    return {"status": "rejected", "reason": "stale_delayed_replay"}
                fb_ts_row = conn.execute(
                    "SELECT last_feedback_at FROM fact_feedback WHERE fact_id = ?",
                    (clean_id,),
                ).fetchone()
                if fb_ts_row and str(fb_ts_row[0] or "").strip():
                    try:
                        if _expiry_instant(str(fb_ts_row[0])) > replay_obs_dt:
                            return {"status": "rejected", "reason": "stale_delayed_replay"}
                    except (ValueError, TypeError, OverflowError):
                        pass

            if clean_kind == "incorrect":
                meta = self._deactivate_fact_on_conn(
                    conn, fact,
                    eff_ctx=eff_ctx,
                    target_status="revoked",
                    record_revocation=True,
                    log_action="REVOKE",
                    reason=safe_reason,
                    source=source,
                    now_iso=now_iso,
                )
                return {
                    "status": "revoked",
                    "id": clean_id,
                    "revocation_id": meta["revocation_id"],
                    "revision": meta["revision"],
                    "retired_relationships": meta["retired_relationships"],
                }

            eff_fb_ts = replay_obs_dt.isoformat() if replay_obs_dt is not None else now_iso
            if clean_kind == "helpful":
                cur_vstate = str(fact.get("verification_state") or "user_confirmed").strip().lower()
                next_vstate = cur_vstate
                next_rev = int(fact.get("revision") or 1)
                if cur_vstate in {"assistant_inferred", "uncertain"} and not has_document(fact.get("structured_value") or {}):
                    next_vstate = "user_confirmed"
                    next_rev += 1
                    conn.execute(
                        "UPDATE facts SET verification_state = ?, revision = ?, updated_at = ? WHERE id = ?",
                        (next_vstate, next_rev, now_iso, clean_id),
                    )
                    if replay_obs_dt is not None:
                        self._set_fact_chronology(conn, [clean_id], eff_fb_ts)
                conn.execute(
                    """
                    INSERT INTO fact_feedback (
                        fact_id, profile_id, helpful_count, irrelevant_count,
                        last_feedback_kind, last_feedback_at, last_feedback_by
                    ) VALUES (?, ?, 1, 0, 'helpful', ?, ?)
                    ON CONFLICT(fact_id) DO UPDATE SET
                        helpful_count = MIN(5, fact_feedback.helpful_count + 1),
                        irrelevant_count = 0,
                        last_feedback_kind = 'helpful',
                        last_feedback_at = excluded.last_feedback_at,
                        last_feedback_by = excluded.last_feedback_by
                    """,
                    (clean_id, eff_ctx.profile_id, eff_fb_ts, eff_ctx.user_id),
                )
                self._log(conn, "FEEDBACK_HELPFUL", profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id, target_id=clean_id, slot_key=fact.get("slot_key"), reason=safe_reason, source=source, ts=now_iso)
                return {"status": "updated", "id": clean_id, "revision": next_rev, "verification_state": next_vstate, "feedback_kind": "helpful"}

            if clean_kind == "outdated":
                if is_pending_tracked_followup(
                    fact.get("memory_type"), fact.get("relation_type"), fact.get("structured_value"),
                    include_acknowledged=True,
                ):
                    return {"status": "rejected", "reason": "tracked_followup_requires_explicit_resolution"}
                next_rev = int(fact.get("revision") or 1) + 1
                eff_until = _earliest_expiry(fact.get("valid_until"), now_iso)
                conn.execute(
                    "UPDATE facts SET status = 'archived', valid_until = ?, revision = ?, updated_at = ? WHERE id = ?",
                    (eff_until, next_rev, now_iso, clean_id),
                )
                self._retire_relationships_for_sources(conn, [clean_id], new_status="archived", now_iso=now_iso)
                self._set_fact_chronology(conn, [clean_id], eff_fb_ts if replay_obs_dt is not None else None)
                if isinstance(self.vector_backend, SqliteVecBackend):
                    self.vector_backend.sync_delete(conn, [clean_id])
                conn.execute(
                    """
                    INSERT INTO fact_feedback (
                        fact_id, profile_id, helpful_count, irrelevant_count,
                        last_feedback_kind, last_feedback_at, last_feedback_by
                    ) VALUES (?, ?, 0, 0, 'outdated', ?, ?)
                    ON CONFLICT(fact_id) DO UPDATE SET
                        last_feedback_kind = 'outdated',
                        last_feedback_at = excluded.last_feedback_at,
                        last_feedback_by = excluded.last_feedback_by
                    """,
                    (clean_id, eff_ctx.profile_id, eff_fb_ts, eff_ctx.user_id),
                )
                self._log(conn, "FEEDBACK_OUTDATED", profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id, target_id=clean_id, slot_key=fact.get("slot_key"), reason=safe_reason, source=source, ts=now_iso)
                return {"status": "archived", "id": clean_id, "revision": next_rev, "valid_until": eff_until, "feedback_kind": "outdated"}

            # clean_kind == "irrelevant": never mutates content, status, or relationships
            conn.execute(
                """
                INSERT INTO fact_feedback (
                    fact_id, profile_id, helpful_count, irrelevant_count,
                    last_feedback_kind, last_feedback_at, last_feedback_by
                ) VALUES (?, ?, 0, 1, 'irrelevant', ?, ?)
                ON CONFLICT(fact_id) DO UPDATE SET
                    irrelevant_count = MIN(5, fact_feedback.irrelevant_count + 1),
                    helpful_count = MAX(0, fact_feedback.helpful_count - 1),
                    last_feedback_kind = 'irrelevant',
                    last_feedback_at = excluded.last_feedback_at,
                    last_feedback_by = excluded.last_feedback_by
                """,
                (clean_id, eff_ctx.profile_id, eff_fb_ts, eff_ctx.user_id),
            )
            fb_row = conn.execute(
                "SELECT helpful_count, irrelevant_count FROM fact_feedback WHERE fact_id = ?",
                (clean_id,),
            ).fetchone()
            self._log(conn, "FEEDBACK_IRRELEVANT", profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id, target_id=clean_id, slot_key=fact.get("slot_key"), reason=safe_reason, source=source, ts=now_iso)
            return {
                "status": "recorded",
                "id": clean_id,
                "feedback_kind": "irrelevant",
                "helpful_count": int(fb_row["helpful_count"]) if fb_row else 0,
                "irrelevant_count": int(fb_row["irrelevant_count"]) if fb_row else 1,
            }

        res = self._write_tx("record_feedback", _tx)
        if res.get("status") in {"archived", "revoked"}:
            self._numpy_backend.invalidate()
        return res

    def forget_fact(
        self,
        fact_id: str,
        *,
        ctx: Optional[AccessContext] = None,
        session_id: str = "",
        reason: str = "explicit_forget",
        source: str = "curator",
        now: Optional[datetime] = None,
        replay_observed_at: Optional[datetime] = None,
    ) -> bool:
        eff_ctx = ctx or self._ctx(session_id=session_id)
        now_iso = _utc_now(now)
        replay_obs_dt = self._to_utc_dt(replay_observed_at)

        def _tx(conn: sqlite3.Connection) -> bool:
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
            if not row or row["status"] == "forgotten":
                return False
            if replay_obs_dt is not None:
                r_ts = self._fact_latest_ts(row, conn)
                if r_ts is not None and r_ts > replay_obs_dt:
                    return False
            fact = self._row_to_dict(row)
            ok, _ = can_read_fact(eff_ctx, fact)
            if not ok or not _source_channel_allowed(eff_ctx, fact["applicable_channel"]):
                return False
            self._deactivate_fact_on_conn(
                conn, fact,
                eff_ctx=eff_ctx,
                target_status="forgotten",
                record_revocation=False,
                log_action="FORGET",
                reason=reason,
                source=source,
                now_iso=now_iso,
            )
            if replay_obs_dt is not None:
                self._set_fact_chronology(conn, [fact_id], replay_obs_dt.isoformat())
            return True

        ok = bool(self._write_tx("forget_fact", _tx))
        if ok:
            self._numpy_backend.invalidate()
        return ok

    def revoke_fact(
        self,
        fact_id: str,
        *,
        ctx: Optional[AccessContext] = None,
        session_id: str = "",
        expected_revision: Optional[int] = None,
        reason: str = "explicit_revoke",
        source: str = "tool",
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Reversibly revoke an active authorized fact while blocking recall and Bridge delivery."""
        clean_id = str(fact_id or "").strip() if isinstance(fact_id, str) else ""
        if not clean_id:
            return {"status": "rejected", "reason": "invalid_fact_id"}
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 1):
            return {"status": "rejected", "reason": "invalid_expected_revision"}
        eff_ctx = ctx or self._ctx(session_id=session_id)
        now_iso = _utc_now(now)

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (clean_id,)).fetchone()
            if not row:
                return {"status": "rejected", "reason": "not_found"}
            fact = self._row_to_dict(row)
            ok_m, m_reason = can_mutate_target(eff_ctx, fact)
            if not ok_m:
                return {"status": "rejected", "reason": m_reason}
            if not _source_channel_allowed(eff_ctx, fact["applicable_channel"]):
                return {"status": "rejected", "reason": "source_channel_denied"}
            if fact["status"] != "active":
                return {"status": "rejected", "reason": f"fact_not_revocable:{fact['status']}"}
            if expected_revision is not None and int(fact.get("revision") or 1) != expected_revision:
                return {"status": "rejected", "reason": "stale_revision"}
            meta = self._deactivate_fact_on_conn(
                conn, fact,
                eff_ctx=eff_ctx,
                target_status="revoked",
                record_revocation=True,
                log_action="REVOKE",
                reason=reason,
                source=source,
                now_iso=now_iso,
            )
            return {
                "status": "revoked",
                "id": clean_id,
                "revocation_id": meta["revocation_id"],
                "revision": meta["revision"],
                "retired_relationships": meta["retired_relationships"],
            }

        res = self._write_tx("revoke_fact", _tx)
        if res.get("status") == "revoked":
            self._numpy_backend.invalidate()
        return res

    def restore_fact(
        self,
        fact_id: str,
        *,
        ctx: Optional[AccessContext] = None,
        session_id: str = "",
        expected_revision: Optional[int] = None,
        reason: str = "explicit_restore",
        source: str = "tool",
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Restore a reversibly revoked fact with authz, monotonic revision, and slot-conflict safety."""
        clean_id = str(fact_id or "").strip() if isinstance(fact_id, str) else ""
        if not clean_id:
            return {"status": "rejected", "reason": "invalid_fact_id"}
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 1):
            return {"status": "rejected", "reason": "invalid_expected_revision"}
        eff_ctx = ctx or self._ctx(session_id=session_id)
        now_iso = _utc_now(now)
        safe_reason = self._sanitize_lifecycle_reason(reason, default="explicit_restore")

        # Authorize BEFORE reading content or calling _embed_text() outside the write lock.
        fresh_vec_bytes: Optional[bytes] = None
        fresh_emb_model: Optional[str] = None
        need_reembed_text: Optional[str] = None
        with self._lock:
            self._ensure_open()
            pre_row = self._conn.execute(
                "SELECT * FROM facts WHERE id = ?",
                (clean_id,),
            ).fetchone()
            if pre_row is None:
                return {"status": "rejected", "reason": "not_found_or_erased"}
            pre_fact = self._row_to_dict(pre_row)
            ok_m, m_reason = can_mutate_target(eff_ctx, pre_fact)
            if not ok_m:
                return {"status": "rejected", "reason": m_reason}
            if not _source_channel_allowed(eff_ctx, pre_fact["applicable_channel"]):
                return {"status": "rejected", "reason": "source_channel_denied"}
            if pre_fact["status"] == "forgotten":
                return {"status": "rejected", "reason": "forgotten_fact_not_restorable"}
            if pre_fact["status"] != "revoked":
                return {"status": "rejected", "reason": f"fact_not_revoked:{pre_fact['status']}"}
            if expected_revision is not None and int(pre_fact.get("revision") or 1) != expected_revision:
                return {"status": "rejected", "reason": "stale_revision"}
            blob = pre_row["embedding"]
            if (
                blob is None
                or len(blob) != self.embedder.dim * 4
                or str(pre_row["embed_model"] or "") != self.embedder.model_name
            ):
                need_reembed_text = str(pre_row["content"] or "")
        if need_reembed_text:
            fresh_vec_bytes, fresh_emb_model = self._embed_text(need_reembed_text)

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (clean_id,)).fetchone()
            if not row:
                rej: Dict[str, Any] = {"status": "rejected", "reason": "not_found_or_erased"}
                if fresh_vec_bytes is not None and fresh_emb_model is not None and need_reembed_text:
                    still_used = conn.execute(
                        "SELECT 1 FROM facts WHERE content = ? LIMIT 1",
                        (need_reembed_text,),
                    ).fetchone()
                    if still_used is None:
                        conn.execute(
                            "UPDATE schema_meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) "
                            "WHERE key = 'embed_cache_cleanup_target_seq'"
                        )
                        cleanup_seq, _ = self._cleanup_seqs_on_conn(conn)
                        rej["_cleanup_seq"] = cleanup_seq
                        rej["_cleanup_items"] = [(fresh_emb_model, self.embedder.dim, need_reembed_text)]
                return rej
            fact = self._row_to_dict(row)
            ok_m, m_reason = can_mutate_target(eff_ctx, fact)
            if not ok_m:
                return {"status": "rejected", "reason": m_reason}
            if not _source_channel_allowed(eff_ctx, fact["applicable_channel"]):
                return {"status": "rejected", "reason": "source_channel_denied"}
            if fact["status"] == "forgotten":
                return {"status": "rejected", "reason": "forgotten_fact_not_restorable"}
            if fact["status"] != "revoked":
                return {"status": "rejected", "reason": f"fact_not_revoked:{fact['status']}"}
            if expected_revision is not None and int(fact.get("revision") or 1) != expected_revision:
                return {"status": "rejected", "reason": "stale_revision"}
            rev_row = conn.execute(
                "SELECT * FROM fact_revocations WHERE fact_id = ? AND profile_id = ?",
                (clean_id, eff_ctx.profile_id),
            ).fetchone()
            if rev_row is None or str(rev_row["previous_status"] or "") != "active":
                return {"status": "rejected", "reason": "revocation_record_missing"}

            slot_key = str(fact.get("slot_key") or "").strip()
            mtype = str(fact.get("memory_type") or "fact").strip().lower()
            rtype = str(fact.get("relation_type") or "").strip().lower()
            if slot_key and mtype not in _MULTI_VALUE_TYPES and rtype not in _EPISODIC_RELATION_TYPES:
                vis = normalize_visibility(fact.get("visibility"), fact.get("scope"))
                sid_k = str(fact.get("session_id") or "") if vis == "session" else ""
                ch_k = str(fact.get("applicable_channel") or "")
                conflict = conn.execute(
                    """
                    SELECT id FROM facts
                    WHERE status = 'active'
                      AND id != ?
                      AND profile_id = ?
                      AND visibility = ?
                      AND (CASE WHEN visibility = 'session' THEN session_id ELSE '' END) = ?
                      AND owner_user_id = ?
                      AND COALESCE(applicable_channel, '') = ?
                      AND slot_key = ?
                      AND memory_type NOT IN ('event', 'preference', 'temporary_state', 'relationship')
                      AND relation_type NOT IN ('follow_up', 'state_update', 'temporary_state')
                    LIMIT 1
                    """,
                    (clean_id, eff_ctx.profile_id, vis, sid_k, str(fact.get("owner_user_id") or ""), ch_k, slot_key),
                ).fetchone()
                if conflict is not None:
                    return {
                        "status": "rejected",
                        "reason": "canonical_slot_conflict",
                        "conflicting_fact_id": str(conflict["id"]),
                    }

            existing_blob = row["embedding"]
            existing_model = str(row["embed_model"] or "")
            if (
                existing_blob is not None
                and len(existing_blob) == self.embedder.dim * 4
                and existing_model == self.embedder.model_name
            ):
                vec_bytes: Optional[bytes] = bytes(existing_blob)
                emb_model: str = existing_model
            elif fresh_vec_bytes is not None and fresh_emb_model is not None:
                vec_bytes = fresh_vec_bytes
                emb_model = fresh_emb_model
            else:
                return {"status": "rejected", "reason": "embedding_refresh_required"}

            next_rev = int(fact.get("revision") or 1) + 1
            prev_until = rev_row["previous_valid_until"]
            rev_id = str(rev_row["revocation_id"])
            try:
                conn.execute(
                    "UPDATE facts SET status = 'active', valid_until = ?, revision = ?, updated_at = ?, "
                    "embedding = ?, embed_model = ? WHERE id = ?",
                    (prev_until, next_rev, now_iso, vec_bytes, emb_model, clean_id),
                )
            except sqlite3.IntegrityError:
                return {"status": "rejected", "reason": "canonical_slot_conflict"}

            rel_rows = conn.execute(
                "SELECT relationship_id, previous_valid_until FROM revoked_relationships "
                "WHERE revocation_id = ? AND fact_id = ?",
                (rev_id, clean_id),
            ).fetchall()
            restored_rels = 0
            for rr in rel_rows:
                cur = conn.execute(
                    "UPDATE entity_relationships SET status = 'active', valid_until = ?, updated_at = ? "
                    "WHERE id = ? AND source_fact_id = ? AND profile_id = ? AND status = 'revoked'",
                    (rr["previous_valid_until"], now_iso, rr["relationship_id"], clean_id, eff_ctx.profile_id),
                )
                restored_rels += max(0, int(cur.rowcount or 0))
            if restored_rels:
                self._record_relationship_counts(conn, eff_ctx.profile_id, now_iso, {"restored": restored_rels})
            conn.execute("DELETE FROM revoked_relationships WHERE fact_id = ?", (clean_id,))
            conn.execute("DELETE FROM fact_revocations WHERE fact_id = ?", (clean_id,))
            self._set_fact_chronology(conn, [clean_id], None)
            if isinstance(self.vector_backend, SqliteVecBackend) and vec_bytes is not None and len(vec_bytes) == self.embedder.dim * 4:
                self.vector_backend.sync_upsert(conn, clean_id, vec_bytes, self.embedder.dim, emb_model)
            self._log(
                conn, "RESTORE",
                profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id,
                target_id=clean_id, slot_key=slot_key,
                reason=safe_reason, source=source, ts=now_iso,
            )
            return {
                "status": "restored",
                "id": clean_id,
                "revision": next_rev,
                "restored_relationships": restored_rels,
                "valid_until": prev_until,
            }

        res = self._write_tx("restore_fact", _tx)
        if "_cleanup_seq" in res:
            c_seq = int(res.pop("_cleanup_seq"))
            c_items = res.pop("_cleanup_items")
            self._run_post_erase_cleanup(c_seq, c_items)
        if res.get("status") == "restored":
            self._numpy_backend.invalidate()
        return res

    def list_revoked(
        self,
        *,
        ctx: Optional[AccessContext] = None,
        session_id: str = "",
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """List authorized reversibly revoked facts eligible for owner review/restoration."""
        eff_ctx = ctx or self._ctx(session_id=session_id)
        safe_limit = max(1, min(200, int(limit)))
        clause, params = sql_retrieval_filter(eff_ctx, alias="f")
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                f"""
                SELECT f.*, r.revocation_id, r.revoked_at, r.previous_valid_until, r.reason AS revocation_reason
                FROM facts f
                JOIN fact_revocations r ON r.fact_id = f.id AND r.profile_id = f.profile_id
                WHERE f.status = 'revoked'
                  AND {clause}
                ORDER BY r.revoked_at DESC
                LIMIT ?
                """,
                (*params, safe_limit),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def record_agent_execution_outcome(
        self,
        fact_id: str,
        expected_revision: int,
        *,
        ctx: AccessContext,
        execution_status: str,
        reason_code: str,
        verified_complete: bool = False,
        source: str = "cron_receipt",
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Record a verified 7-state agent execution receipt on a ``responsibility='agent'`` followup.

        Only transitions ``followup_v1.status`` to ``'completed'`` when BOTH
        ``execution_status == 'completed'`` AND ``verified_complete is True``.
        Never equates failure, deletion, disablement, or timeout with owner cancellation.
        """
        if execution_status not in AGENT_EXECUTION_STATUSES:
            return {"status": "rejected", "reason": "invalid_agent_execution_status"}
        if not ctx.user_id or type(expected_revision) is not int or expected_revision < 1:
            return {"status": "rejected", "reason": "invalid_agent_outcome_request"}
        clean_reason = str(reason_code or "receipt_recorded").strip().lower()[:64]
        if not re.fullmatch(r"[a-z0-9_]{1,64}", clean_reason):
            clean_reason = "receipt_recorded"
        now_iso = _utc_now(now)

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
            if row is None:
                return {"status": "rejected", "reason": "target_not_found"}
            fact = self._row_to_dict(row)
            ok, auth_reason = can_mutate_target(ctx, fact)
            if not ok:
                return {"status": "rejected", "reason": auth_reason}
            if str(fact.get("status")) != "active":
                return {"status": "rejected", "reason": f"target_not_active:{fact.get('status')}"}
            if int(fact.get("revision") or 1) != expected_revision:
                return {"status": "rejected", "reason": "stale_revision"}
            sv = dict(fact.get("structured_value") or {})
            if get_followup_responsibility(sv) != "agent":
                return {"status": "rejected", "reason": "not_agent_responsibility"}
            fv = dict(sv.get("followup_v1") or {})
            old_ae = fv.get("agent_execution") if isinstance(fv.get("agent_execution"), dict) else {}
            mark_completed = (execution_status == "completed" and verified_complete is True)
            if (
                old_ae.get("status") == execution_status
                and bool(old_ae.get("verified")) == bool(mark_completed)
                and old_ae.get("reason") == clean_reason
                and (not mark_completed or fv.get("status") == "completed")
            ):
                return {"status": "unchanged", "id": fact_id, "revision": expected_revision}
            fv["agent_execution"] = {
                "status": execution_status,
                "verified": bool(mark_completed),
                "updated_at": now_iso,
                "reason": clean_reason,
            }
            if mark_completed:
                fv["status"] = "completed"
            sv["followup_v1"] = fv
            new_rev = expected_revision + 1
            eff_prov = source if mark_completed else str(fact.get("provenance_source") or "curator")
            conn.execute(
                "UPDATE facts SET structured_value_json = ?, revision = ?, provenance_source = ?, updated_at = ? WHERE id = ?",
                (json.dumps(sv, ensure_ascii=False), new_rev, eff_prov, now_iso, fact_id),
            )
            self._log(
                conn, "AGENT_EXECUTION_UPDATE",
                profile_id=ctx.profile_id, session_id=ctx.session_id,
                target_id=fact_id, slot_key=fact.get("slot_key") or None,
                reason=f"{execution_status}:{clean_reason}",
                source=source, ts=now_iso,
            )
            return {
                "status": "updated",
                "id": fact_id,
                "revision": new_rev,
                "execution_status": execution_status,
                "completed": mark_completed,
            }

        return self._write_tx("record_agent_execution_outcome", _tx)

    def archive_unconfirmed_followup(
        self,
        fact_id: str,
        expected_revision: int,
        *,
        ctx: AccessContext,
        reason_code: str,
        bridge_state: str = "",
        source: str = "lifecycle_review",
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Archive a past-horizon unconfirmed pending followup without fabricating an outcome.

        Sets ``facts.status = 'archived'`` and records ``lifecycle_disposition = 'archived_unconfirmed'``
        inside ``followup_v1`` while preserving the original pending ``followup_v1.status``.
        """
        if not ctx.user_id or type(expected_revision) is not int or expected_revision < 1:
            return {"status": "rejected", "reason": "invalid_archive_request"}
        clean_reason = str(reason_code or "past_event_horizon_unconfirmed").strip().lower()[:64]
        if not re.fullmatch(r"[a-z0-9_]{1,64}", clean_reason):
            clean_reason = "past_event_horizon_unconfirmed"
        now_iso = _utc_now(now)

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
            if row is None:
                return {"status": "rejected", "reason": "target_not_found"}
            fact = self._row_to_dict(row)
            ok, auth_reason = can_mutate_target(ctx, fact)
            if not ok:
                return {"status": "rejected", "reason": auth_reason}
            if str(fact.get("status")) != "active":
                return {"status": "rejected", "reason": f"target_not_active:{fact.get('status')}"}
            if int(fact.get("revision") or 1) != expected_revision:
                return {"status": "rejected", "reason": "stale_revision"}
            if not is_pending_tracked_followup(
                fact.get("memory_type"), fact.get("relation_type"), fact.get("structured_value"),
                include_acknowledged=True,
            ):
                return {"status": "rejected", "reason": "not_pending_followup"}
            sv = dict(fact.get("structured_value") or {})
            fv = dict(sv.get("followup_v1") or {})
            fv["lifecycle_disposition"] = "archived_unconfirmed"
            fv["archived_reason"] = clean_reason
            sv["followup_v1"] = fv
            new_rev = expected_revision + 1
            conn.execute(
                "UPDATE facts SET status = 'archived', structured_value_json = ?, revision = ?, updated_at = ? WHERE id = ?",
                (json.dumps(sv, ensure_ascii=False), new_rev, now_iso, fact_id),
            )
            self._retire_relationships_for_sources(conn, [fact_id], new_status="archived", now_iso=now_iso)
            self._set_fact_chronology(conn, [fact_id], None)
            if isinstance(self.vector_backend, SqliteVecBackend):
                self.vector_backend.sync_delete(conn, [fact_id])
            self._log(
                conn, "ARCHIVE_UNCONFIRMED",
                profile_id=ctx.profile_id, session_id=ctx.session_id,
                target_id=fact_id, slot_key=fact.get("slot_key") or None,
                reason=f"{clean_reason}|bridge={bridge_state[:24]}",
                source=source, ts=now_iso,
            )
            return {"status": "archived", "id": fact_id, "revision": new_rev, "reason_code": clean_reason}

        return self._write_tx("archive_unconfirmed_followup", _tx)

    def list_archived_unconfirmed_followups(
        self,
        ctx: AccessContext,
        *,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Return authorized ``archived_unconfirmed`` followup facts for historical access / late resolution."""
        if not ctx.user_id or limit <= 0:
            return []
        clause, params = sql_retrieval_filter(ctx, alias="")
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                f"SELECT * FROM facts WHERE status = 'archived' AND owner_user_id = ? "
                f"AND verification_state = 'user_confirmed' AND memory_type = 'fact' "
                f"AND structured_value_json LIKE '%\"archived_unconfirmed\"%' "
                f"AND json_valid(structured_value_json) = 1 AND {clause} "
                f"ORDER BY updated_at DESC LIMIT ?",
                (ctx.user_id, *params, max(1, min(100, int(limit)))),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for row in rows:
            fact = self._row_to_dict(row)
            if can_read_fact(ctx, fact)[0] and is_archived_unconfirmed_followup(fact.get("structured_value")):
                out.append(fact)
        return out

    def resolve_archived_followup(
        self,
        fact_id: str,
        expected_revision: int,
        *,
        ctx: AccessContext,
        new_status: str,
        content: str,
        structured_value: Optional[Dict[str, Any]] = None,
        pending_completion_validator: Optional[Callable[[Dict[str, Any], List[Dict[str, Any]]], Optional[Dict[str, Any]]]] = None,
        source: str = "curator",
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Allow explicit authorized owner resolution of an ``archived_unconfirmed`` commitment.

        Never resurrects forgotten, revoked, or unrelated archived facts. Preserves full
        lineage by superseding the archived record into a new active terminal revision.
        Applies ``pending_completion_validator`` transactionally when provided so date
        conflict and disambiguation guards are never bypassed on late resolutions.
        """
        canon_st = canonical_status(new_status)
        if canon_st not in FOLLOWUP_RESOLVED:
            return {"status": "rejected", "reason": "late_resolution_requires_terminal_status"}
        clean = " ".join((content or "").split())
        if not clean:
            return {"status": "rejected", "reason": "empty_content"}
        if contains_private_marker(clean) or payload_contains_private_marker(structured_value):
            return {"status": "rejected", "reason": "private_content_excluded"}
        if contains_secret(clean) or payload_contains_secret(structured_value):
            return {"status": "rejected", "reason": "secret_detected"}
        if not ctx.user_id or type(expected_revision) is not int or expected_revision < 1:
            return {"status": "rejected", "reason": "invalid_resolution_request"}
        now_iso = _utc_now(now)
        try:
            now_dt = _expiry_instant(now_iso)
        except (ValueError, TypeError, OverflowError):
            return {"status": "rejected", "reason": "invalid_timestamp"}
        folded = fold_greek(clean)
        vec_bytes, emb_model = self._embed_text(clean)

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
            if row is None:
                return {"status": "rejected", "reason": "target_not_found"}
            old = self._row_to_dict(row)
            ok, auth_reason = can_mutate_target(ctx, old)
            if not ok:
                return {"status": "rejected", "reason": auth_reason}
            if str(old.get("status")) != "archived" or not is_archived_unconfirmed_followup(old.get("structured_value")):
                return {"status": "rejected", "reason": "target_not_archived_unconfirmed"}
            if int(old.get("revision") or 1) != expected_revision:
                return {"status": "rejected", "reason": "stale_revision"}
            if pending_completion_validator is not None:
                live_pending = self._list_active_pending_followups_tx(
                    conn, ctx, now_iso=now_iso, now_dt=now_dt, include_acknowledged=True,
                )
                err = pending_completion_validator(old, live_pending)
                if err is not None:
                    return {"status": "rejected", **err}

            old_sv = dict(old.get("structured_value") or {})
            base_fv = dict(old_sv.get("followup_v1") or {})
            base_fv.pop("lifecycle_disposition", None)
            base_fv.pop("archived_reason", None)
            if isinstance(structured_value, dict) and isinstance(structured_value.get("followup_v1"), dict):
                merged_fv = sanitize_followup_v1(structured_value["followup_v1"], base=base_fv, allow_partial_update=True)
                if merged_fv is not None:
                    merged_fv.pop("lifecycle_disposition", None)
                    merged_fv.pop("archived_reason", None)
                    base_fv = merged_fv
            base_fv["status"] = canon_st
            new_sv = dict(old_sv)
            new_sv["followup_v1"] = base_fv
            new_sv = reconcile_followup_patch(old_sv, {"followup_v1": base_fv}, new_sv)
            new_sv["followup_v1"].pop("lifecycle_disposition", None)
            new_sv["followup_v1"].pop("archived_reason", None)
            new_id = uuid4().hex
            next_rev = expected_revision + 1

            conn.execute(
                "UPDATE facts SET status = 'superseded', superseded_by = ?, superseded_by_ids_json = ?, updated_at = ? WHERE id = ?",
                (new_id, json.dumps([new_id]), now_iso, fact_id),
            )
            eff_vis = normalize_visibility(old.get("visibility"), old.get("scope"))
            leg_scope = "global" if eff_vis == "global" else "session"
            conn.execute(
                """
                INSERT INTO facts (
                    id, profile_id, owner_user_id, visibility, scope, session_id,
                    applicable_channel, origin_channel, memory_type, slot_key, entity, entity_id,
                    attribute, domain, structured_value_json, content, content_folded,
                    provenance_source, provenance_ref, verification_state, confidence, importance,
                    status, superseded_by, superseded_by_ids_json, merged_from_json, revision,
                    observed_at, valid_from, valid_until, relation_type, state_markers_json,
                    embedding, embed_model, recall_count, last_recalled_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, '[]', ?, ?, ?, ?, NULL, ?, ?, ?, ?, 0, NULL, ?, ?)
                """,
                (
                    new_id, old["profile_id"], old["owner_user_id"], eff_vis, leg_scope, old.get("session_id") or "",
                    old.get("applicable_channel"), ctx.origin_channel or old.get("origin_channel") or "",
                    old.get("memory_type") or "fact", old.get("slot_key") or "",
                    old.get("entity") or "", old.get("entity_id") or "",
                    old.get("attribute") or "", old.get("domain") or "",
                    json.dumps(new_sv, ensure_ascii=False), clean, folded,
                    source, old.get("provenance_ref") or "", "user_confirmed",
                    float(old.get("confidence") or 0.9), float(old.get("importance") or 0.75),
                    json.dumps([fact_id]), next_rev,
                    now_iso, now_iso, old.get("relation_type") or "",
                    json.dumps(old.get("state_markers") or [], ensure_ascii=False),
                    vec_bytes, emb_model, now_iso, now_iso,
                ),
            )
            conn.execute("DELETE FROM followup_lifecycle_reviews WHERE fact_id = ?", (fact_id,))
            if isinstance(self.vector_backend, SqliteVecBackend):
                self.vector_backend.sync_upsert(conn, new_id, vec_bytes, self.embedder.dim, emb_model)
            self._log(
                conn, "UPDATE",
                profile_id=ctx.profile_id, session_id=ctx.session_id,
                target_id=new_id, slot_key=old.get("slot_key") or None,
                reason=f"late_resolution_of_archived:{fact_id}",
                source=source, ts=now_iso,
            )
            return {"status": "updated", "id": new_id, "revision": next_rev, "superseded_ids": [fact_id], "resolved_status": canon_st}

        return self._write_tx("resolve_archived_followup", _tx)

    def supersede_duplicate_followup(
        self,
        winner_id: str,
        winner_expected_revision: int,
        loser_id: str,
        loser_expected_revision: int,
        *,
        ctx: AccessContext,
        explicit_owner_confirmed: bool = False,
        independent_identity_proof: Optional[Mapping[str, Any]] = None,
        bridge_state: Optional[Mapping[str, Any]] = None,
        reason: str = "duplicate_episode_supersede",
        source: str = "lifecycle_review",
        now: Optional[datetime] = None,
        verified_review_claim: str = "",
        authorize: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Purpose-built safe supersession primitive for duplicate ``followup_v1`` episodes.

        Does NOT weaken generic ``merge_facts()``. Rejects bare unconfirmed LLM-only calls,
        conflicting terminal outcomes or agent execution results, cross-scope pairs, and
        stale revisions. Preserves provenance, relationships, non-conflicting metadata,
        owner suppression, and BOTH episode keys inside ``dedup_lineage_episode_keys``.
        """
        if not ctx.user_id:
            return {"status": "rejected", "reason": "owner_required"}
        if not winner_id or not loser_id or winner_id == loser_id:
            return {"status": "rejected", "reason": "invalid_duplicate_pair"}
        if (
            type(winner_expected_revision) is not int or winner_expected_revision < 1
            or type(loser_expected_revision) is not int or loser_expected_revision < 1
        ):
            return {"status": "rejected", "reason": "invalid_expected_revision"}
        has_valid_proof = False
        if isinstance(independent_identity_proof, Mapping):
            proof_kind = str(independent_identity_proof.get("kind") or "")
            if proof_kind == "same_category_episode_key" and independent_identity_proof.get("verified") is True:
                has_valid_proof = True
            elif proof_kind == "same_session_title_date" and independent_identity_proof.get("verified") is True:
                has_valid_proof = True
        if not (explicit_owner_confirmed is True or has_valid_proof or verified_review_claim):
            return {"status": "rejected", "reason": "requires_owner_confirmation_or_identity_proof"}

        clean_reason = str(reason or "duplicate_episode_supersede").strip().lower()[:64]
        if not re.fullmatch(r"[a-z0-9_]{1,64}", clean_reason):
            clean_reason = "duplicate_episode_supersede"
        now_iso = _utc_now(now)

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            w_row = conn.execute("SELECT * FROM facts WHERE id = ?", (winner_id,)).fetchone()
            l_row = conn.execute("SELECT * FROM facts WHERE id = ?", (loser_id,)).fetchone()
            if w_row is None or l_row is None:
                return {"status": "rejected", "reason": "missing_source_fact"}
            winner = self._row_to_dict(w_row)
            loser = self._row_to_dict(l_row)

            for label, fact, exp_rev in (
                ("winner", winner, winner_expected_revision),
                ("loser", loser, loser_expected_revision),
            ):
                ok, auth_reason = can_mutate_target(ctx, fact)
                if not ok:
                    return {"status": "rejected", "reason": f"{label}_{auth_reason}"}
                if str(fact.get("status")) != "active":
                    return {"status": "rejected", "reason": f"{label}_not_active:{fact.get('status')}"}
                if int(fact.get("revision") or 1) != exp_rev:
                    return {"status": "rejected", "reason": "stale_revision"}
                if not is_tracked_followup_fact(
                    fact.get("memory_type"), fact.get("relation_type"), fact.get("structured_value")
                ):
                    return {"status": "rejected", "reason": f"{label}_not_tracked_followup"}

            # Exact scope match required.
            w_vis = normalize_visibility(winner.get("visibility"), winner.get("scope"))
            l_vis = normalize_visibility(loser.get("visibility"), loser.get("scope"))
            if (
                winner["profile_id"] != loser["profile_id"]
                or str(winner.get("owner_user_id") or "") != str(loser.get("owner_user_id") or "")
                or w_vis != l_vis
                or (winner.get("applicable_channel") or None) != (loser.get("applicable_channel") or None)
            ):
                return {"status": "rejected", "reason": "scope_mismatch"}

            w_sv = dict(winner.get("structured_value") or {})
            l_sv = dict(loser.get("structured_value") or {})
            w_fv = dict(w_sv.get("followup_v1") or {})
            l_fv = dict(l_sv.get("followup_v1") or {})

            if verified_review_claim:
                from .lifecycle_review import verified_terminal_duplicate

                lease = conn.execute(
                    "SELECT value FROM schema_meta WHERE key = 'lifecycle_review_claim'"
                ).fetchone()
                expiry = parse_iso_utc(verified_review_claim.split("|", 1)[0])
                valid_claim = (
                    lease is not None and lease[0] == verified_review_claim
                    and expiry is not None and expiry > datetime.now(timezone.utc)
                )
                if (
                    not valid_claim or (authorize is not None and not authorize())
                    or not verified_terminal_duplicate(
                        self, conn, ctx, winner_id, winner_expected_revision,
                        loser_id, loser_expected_revision, now_iso,
                    )
                ):
                    return {"status": "rejected", "reason": "verified_evidence_changed"}
                # Keep the canonical assertion and its revision lineage, and do not move
                # assertions or entities with independent provenance to the canonical row.
                # If retiring the duplicate would hide unique graph evidence, flag it.
                missing_rel = conn.execute(
                    """SELECT 1 FROM entity_relationships l WHERE l.source_fact_id = ? AND l.status = 'active'
                       AND NOT EXISTS (
                           SELECT 1 FROM entity_relationships w WHERE w.source_fact_id = ?
                           AND w.status = 'active' AND w.subject_entity_id = l.subject_entity_id
                           AND w.predicate = l.predicate AND w.object_entity_id = l.object_entity_id
                           AND w.polarity = l.polarity AND w.valid_until IS l.valid_until
                       ) LIMIT 1""", (loser_id, winner_id),
                ).fetchone()
                missing_alias = conn.execute(
                    """SELECT 1 FROM fact_entity_aliases l WHERE l.fact_id = ? AND NOT EXISTS (
                           SELECT 1 FROM fact_entity_aliases w WHERE w.fact_id = ?
                           AND w.entity_id = l.entity_id AND w.alias_raw = l.alias_raw
                       ) LIMIT 1""", (loser_id, winner_id),
                ).fetchone()
                if missing_rel or missing_alias:
                    return {"status": "rejected", "reason": "independent_graph_evidence"}
                if w_fv.get("dedup_lineage_episode_keys") or l_fv.get("dedup_lineage_episode_keys"):
                    return {"status": "rejected", "reason": "preexisting_duplicate_lineage"}

            # Validate independent identity proof against actual DB records (never trust caller flag blindly).
            if not explicit_owner_confirmed and not verified_review_claim:
                pk = str((independent_identity_proof or {}).get("kind") or "")
                if pk == "same_category_episode_key":
                    if not (
                        w_fv.get("category") and w_fv.get("category") == l_fv.get("category")
                        and w_fv.get("episode_key") and w_fv.get("episode_key") == l_fv.get("episode_key")
                    ):
                        return {"status": "rejected", "reason": "identity_proof_mismatch"}
                elif pk == "same_session_title_date":
                    same_sess = bool(winner.get("session_id") and winner.get("session_id") == loser.get("session_id"))
                    w_title = fold_greek(str(w_fv.get("notification_title") or ""))
                    l_title = fold_greek(str(l_fv.get("notification_title") or ""))
                    w_date = str(w_fv.get("start_at") or w_fv.get("due_at") or w_fv.get("check_at") or "")[:10]
                    l_date = str(l_fv.get("start_at") or l_fv.get("due_at") or l_fv.get("check_at") or "")[:10]
                    if not (same_sess and w_title and w_title == l_title and w_date and w_date == l_date):
                        return {"status": "rejected", "reason": "identity_proof_mismatch"}

            # Responsibility compatibility.
            w_resp = get_followup_responsibility(w_sv)
            l_resp = get_followup_responsibility(l_sv)
            if (w_resp == "agent") != (l_resp == "agent"):
                return {"status": "rejected", "reason": "responsibility_mismatch"}

            # Reject conflicting terminal outcomes!
            w_st = canonical_status(w_fv.get("status", w_fv.get("state")))
            l_st = canonical_status(l_fv.get("status", l_fv.get("state")))
            w_term = "completed" if w_st in FOLLOWUP_COMPLETED else ("cancelled" if w_st in FOLLOWUP_CANCELLED else "")
            l_term = "completed" if l_st in FOLLOWUP_COMPLETED else ("cancelled" if l_st in FOLLOWUP_CANCELLED else "")
            if w_term and l_term and w_term != l_term:
                return {"status": "rejected", "reason": "conflicting_terminal_outcomes"}
            if l_term and not w_term:
                return {"status": "rejected", "reason": "cannot_supersede_resolved_with_unresolved"}

            # Reject conflicting agent execution results!
            w_ae = w_fv.get("agent_execution") if isinstance(w_fv.get("agent_execution"), dict) else {}
            l_ae = l_fv.get("agent_execution") if isinstance(l_fv.get("agent_execution"), dict) else {}
            if (
                w_ae.get("status")
                and l_ae.get("status")
                and w_ae["status"] != l_ae["status"]
                and {w_ae["status"], l_ae["status"]} & {"completed", "failed", "cancelled"}
            ):
                return {"status": "rejected", "reason": "conflicting_agent_execution_outcomes"}

            # Preserve BOTH episode keys and any prior lineage keys.
            lineage_eps: List[str] = []
            for src_fv in (w_fv, l_fv):
                for raw_ep in list(src_fv.get("dedup_lineage_episode_keys") or []) + [src_fv.get("episode_key")]:
                    ep_val = str(raw_ep or "").strip()
                    if ep_val and ep_val not in lineage_eps and len(lineage_eps) < 8:
                        lineage_eps.append(ep_val)

            # Preserve notification suppression if EITHER fact or Bridge state was suppressed.
            b_sup = bool(
                isinstance(bridge_state, Mapping)
                and (bridge_state.get("winner_suppressed") or bridge_state.get("loser_suppressed"))
            )
            eff_suppressed = (
                bool(verified_review_claim)
                or is_notification_suppressed_followup(w_sv)
                or is_notification_suppressed_followup(l_sv)
                or b_sup
            )

            # Preserve non-conflicting richer metadata from loser onto winner!
            enriched_fv = dict(w_fv)
            changed_winner = False
            if lineage_eps and enriched_fv.get("dedup_lineage_episode_keys") != lineage_eps:
                enriched_fv["dedup_lineage_episode_keys"] = lineage_eps
                changed_winner = True
            if eff_suppressed:
                if enriched_fv.get("notification_suppressed") is not True:
                    enriched_fv["notification_suppressed"] = True
                    changed_winner = True
                # An owner's acknowledgment is independent of notification suppression.
                for anchor_k in (() if verified_review_claim else ("check_at", "recheck_at")):
                    if anchor_k in enriched_fv:
                        enriched_fv.pop(anchor_k)
                        changed_winner = True
            optional_keys = ("responsibility", "notification_title", "notification_question", "start_at", "end_at", "due_at", "deadline", "check_at", "recheck_at", "eta")
            for opt_key in (() if verified_review_claim else optional_keys):
                if eff_suppressed and opt_key in ("check_at", "recheck_at"):
                    continue
                if opt_key not in enriched_fv and l_fv.get(opt_key) is not None:
                    enriched_fv[opt_key] = l_fv[opt_key]
                    changed_winner = True
            eff_entity = str(winner.get("entity") or "").strip()
            if not verified_review_claim:
                eff_entity = eff_entity or str(loser.get("entity") or "").strip()
            if eff_entity != str(winner.get("entity") or "").strip():
                changed_winner = True
            eff_merged_from = list(dict.fromkeys([
                *(str(x) for x in (winner.get("merged_from") or []) if x),
                *(str(x) for x in (loser.get("merged_from") or []) if x and not verified_review_claim),
                *([] if verified_review_claim else [loser_id]),
            ]))

            # Inherit active relationships from loser without dropping winner's relationships.
            loser_rels = conn.execute(
                "SELECT * FROM entity_relationships WHERE source_fact_id = ? AND status = 'active'",
                (loser_id,),
            ).fetchall()
            if loser_rels and not verified_review_claim:
                changed_winner = True

            # Record canonical winner update cleanly (keeping winner_id when possible to preserve Bridge bindings!).
            new_sv = dict(w_sv)
            new_sv["followup_v1"] = enriched_fv
            new_winner_rev = int(winner.get("revision") or 1)
            if changed_winner or eff_merged_from != list(winner.get("merged_from") or []):
                new_winner_rev += 1
                conn.execute(
                    "UPDATE facts SET entity = ?, entity_id = ?, structured_value_json = ?, "
                    "merged_from_json = ?, revision = ?, updated_at = ? WHERE id = ?",
                    (
                        eff_entity, canonical_entity_id(eff_entity),
                        json.dumps(new_sv, ensure_ascii=False),
                        json.dumps(eff_merged_from), new_winner_rev, now_iso, winner_id,
                    ),
                )
            if verified_review_claim:
                self._retire_relationships_for_sources(conn, [loser_id], new_status="superseded", now_iso=now_iso)
                if isinstance(self.vector_backend, SqliteVecBackend):
                    self.vector_backend.sync_delete(conn, [loser_id])
            for rr in (() if verified_review_claim else loser_rels):
                # Re-point non-conflicting active relationship edges to canonical winner_id.
                dup_edge = conn.execute(
                    "SELECT 1 FROM entity_relationships WHERE source_fact_id = ? AND subject_entity_id = ? "
                    "AND predicate = ? AND object_entity_id = ? AND status = 'active' LIMIT 1",
                    (winner_id, rr["subject_entity_id"], rr["predicate"], rr["object_entity_id"]),
                ).fetchone()
                if dup_edge is None:
                    conn.execute(
                        "UPDATE entity_relationships SET source_fact_id = ?, updated_at = ? WHERE id = ?",
                        (winner_id, now_iso, rr["id"]),
                    )
                else:
                    conn.execute(
                        "UPDATE entity_relationships SET status = 'superseded', valid_until = COALESCE(valid_until, ?), updated_at = ? WHERE id = ?",
                        (now_iso, now_iso, rr["id"]),
                    )

            conn.execute(
                "UPDATE facts SET status = 'superseded', superseded_by = ?, superseded_by_ids_json = ?, updated_at = ? WHERE id = ?",
                (winner_id, json.dumps([winner_id]), now_iso, loser_id),
            )
            conn.execute("DELETE FROM followup_lifecycle_reviews WHERE fact_id = ?", (loser_id,))
            self._log(
                conn, "DEDUP_SUPERSEDE",
                profile_id=ctx.profile_id, session_id=ctx.session_id,
                target_id=loser_id, slot_key=loser.get("slot_key") or None,
                reason=f"{clean_reason}|winner={winner_id}",
                source=source, ts=now_iso,
            )
            # Emit a companion UPDATE changelog entry for the winning fact so downstream
            # consumers (e.g., Bridge) re-evaluate winner_id with its new lineage and
            # suppression metadata even when both episodes were already enrolled.
            self._log(
                conn, "UPDATE",
                profile_id=ctx.profile_id, session_id=ctx.session_id,
                target_id=winner_id, slot_key=winner.get("slot_key") or None,
                reason=f"{clean_reason}|loser={loser_id}",
                source=source, ts=now_iso,
            )
            return {
                "status": "superseded",
                "winner_id": winner_id,
                "winner_revision": new_winner_rev,
                "loser_id": loser_id,
                "notification_suppressed": eff_suppressed,
                "lineage_episode_keys": lineage_eps,
            }

        return self._write_tx("supersede_duplicate_followup", _tx)

    def archive_stale_facts(
        self,
        *,
        ctx: Optional[AccessContext] = None,
        older_than_days: int = 30,
        max_importance: float = 0.5,
        vip_floor: float = 0.8,
        dry_run: bool = False,
        allow_profile_wide: bool = False,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        eff_ctx = ctx or self._ctx()
        ref_dt = now or datetime.now(timezone.utc)
        if ref_dt.tzinfo is None:
            ref_dt = ref_dt.replace(tzinfo=timezone.utc)
        cutoff = (ref_dt - timedelta(days=int(older_than_days))).isoformat()
        now_iso = ref_dt.isoformat()
        ceil_imp = min(float(max_importance), float(vip_floor))
        profile_wide = bool(allow_profile_wide and eff_ctx.is_profile_admin)

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            if profile_wide:
                rows = conn.execute(
                    """
                    SELECT id, slot_key, importance, recall_count, updated_at
                    FROM facts
                    WHERE profile_id = ?
                      AND status = 'active'
                      AND importance < ?
                      AND recall_count = 0
                      AND updated_at < ?
                    """,
                    (eff_ctx.profile_id, ceil_imp, cutoff),
                ).fetchall()
            else:
                clause, params = sql_retrieval_filter(eff_ctx, alias="")
                rows = conn.execute(
                    f"""
                    SELECT id, slot_key, importance, recall_count, updated_at
                    FROM facts
                    WHERE {clause}
                      AND status = 'active'
                      AND importance < ?
                      AND recall_count = 0
                      AND updated_at < ?
                    """,
                    (*params, ceil_imp, cutoff),
                ).fetchall()
            ids = [r["id"] for r in rows]
            if not dry_run and ids:
                for r in rows:
                    conn.execute(
                        "UPDATE facts SET status = 'archived', valid_until = MIN(COALESCE(valid_until, ?), ?), updated_at = ? WHERE id = ?",
                        (now_iso, now_iso, now_iso, r["id"]),
                    )
                    self._log(conn, "ARCHIVE", profile_id=eff_ctx.profile_id, session_id=eff_ctx.session_id, target_id=r["id"], slot_key=r["slot_key"], reason=f"stale>{older_than_days}d,imp={r['importance']:.2f},recalls=0", source="maintenance", ts=now_iso)
                self._retire_relationships_for_sources(conn, ids, new_status="archived", now_iso=now_iso)
                self._set_fact_chronology(conn, ids, None)
                if isinstance(self.vector_backend, SqliteVecBackend):
                    self.vector_backend.sync_delete(conn, ids)
            return {"archived_count": len(ids), "archived_ids": ids, "dry_run": dry_run, "profile_wide": profile_wide}

        return self._write_tx("archive_stale_facts", _tx)

    def _hard_delete_facts_on_conn(
        self,
        conn: sqlite3.Connection,
        rows: Sequence[sqlite3.Row],
        *,
        eff_ctx: AccessContext,
        now_iso: str,
        log_action: str,
        source: str,
        log_target_id: Optional[str],
        log_reason: str,
    ) -> Tuple[int, List[str], List[Tuple[str, int, str]]]:
        """Unified permanent hard-delete engine with content-free audit tombstone and cleanup seq."""
        ids = [str(r["id"]) for r in rows]
        ph = ",".join("?" for _ in ids)
        rel_rows = conn.execute(
            f"SELECT id, subject_entity_id, object_entity_id FROM entity_relationships WHERE source_fact_id IN ({ph})",
            tuple(ids),
        ).fetchall()
        rel_ids = [str(r["id"]) for r in rel_rows if r["id"]]

        candidate_eids: Set[str] = set()
        embed_candidates: List[Tuple[str, int, str]] = []
        seen_embed: Set[Tuple[str, int, str]] = set()
        for r in rows:
            eid = str(r["entity_id"] or "")
            if eid:
                candidate_eids.add(eid)
            model = str(r["embed_model"] or "") or self.embedder.model_name
            blob = r["embedding"]
            dim = (len(blob) // 4) if (blob and len(blob) % 4 == 0) else self.embedder.dim
            content = str(r["content"] or "")
            if content:
                key = (model, int(dim), content)
                if key not in seen_embed:
                    seen_embed.add(key)
                    embed_candidates.append(key)
        alias_eids = conn.execute(
            f"SELECT DISTINCT entity_id FROM fact_entity_aliases WHERE fact_id IN ({ph})",
            tuple(ids),
        ).fetchall()
        for ar in alias_eids:
            if ar["entity_id"]:
                candidate_eids.add(str(ar["entity_id"]))
        for rr in rel_rows:
            if rr["subject_entity_id"]:
                candidate_eids.add(str(rr["subject_entity_id"]))
            if rr["object_entity_id"]:
                candidate_eids.add(str(rr["object_entity_id"]))

        conn.execute(f"DELETE FROM revoked_relationships WHERE fact_id IN ({ph})", tuple(ids))
        conn.execute(f"DELETE FROM fact_revocations WHERE fact_id IN ({ph})", tuple(ids))
        conn.execute(f"DELETE FROM fact_feedback WHERE fact_id IN ({ph})", tuple(ids))
        conn.execute(f"DELETE FROM fact_replay_chronology WHERE fact_id IN ({ph})", tuple(ids))
        conn.execute(
            f"DELETE FROM followup_lifecycle_reviews WHERE fact_id IN ({ph}) OR duplicate_peer_id IN ({ph})",
            tuple(ids) + tuple(ids),
        )
        conn.execute(
            f"DELETE FROM followup_dedup_decisions WHERE fact_a_id IN ({ph}) OR fact_b_id IN ({ph})",
            tuple(ids) + tuple(ids),
        )
        conn.execute(f"DELETE FROM entity_relationships WHERE source_fact_id IN ({ph})", tuple(ids))
        conn.execute(f"DELETE FROM fact_entity_aliases WHERE fact_id IN ({ph})", tuple(ids))
        def _direct_successors(row_obj: sqlite3.Row) -> List[str]:
            succ: List[str] = []
            raw_ids = row_obj["superseded_by_ids_json"]
            if isinstance(raw_ids, str) and raw_ids.strip():
                try:
                    parsed = json.loads(raw_ids)
                except (ValueError, TypeError):
                    parsed = []
                if isinstance(parsed, list):
                    for val in parsed:
                        sv = str(val or "").strip()
                        if sv and sv != str(row_obj["id"]) and sv not in succ:
                            succ.append(sv)
            primary = str(row_obj["superseded_by"] or "").strip()
            if primary and primary != str(row_obj["id"]) and primary not in succ:
                succ.insert(0, primary)
            return succ

        for old in rows:
            copied = conn.execute(
                "SELECT 1 FROM curator_log WHERE profile_id = ? AND target_id = ? "
                "AND action = 'DEDUP_SUPERSEDE' AND source = 'verified_automatic_dedup' LIMIT 1",
                (old["profile_id"], old["id"]),
            ).fetchone()
            if copied is None:
                continue
            old_sv = self._row_to_dict(old).get("structured_value") or {}
            alias = (old_sv.get("followup_v1") or {}).get("episode_key")
            if not alias:
                continue
            seeds = _direct_successors(old)
            if not seeds:
                continue
            seed_sql = " UNION ".join("SELECT ?" for _ in seeds)
            recipients = conn.execute(
                f"""SELECT DISTINCT f.id, f.structured_value_json FROM facts f,
                          json_each(CASE WHEN json_valid(f.structured_value_json) THEN f.structured_value_json ELSE '{{}}' END,
                                    '$.followup_v1.dedup_lineage_episode_keys') AS lineage
                   WHERE f.profile_id = ? AND f.owner_user_id = ? AND f.visibility = ?
                     AND f.applicable_channel IS ? AND lineage.value = ? AND json_valid(f.structured_value_json)
                     AND f.id NOT IN ({ph})
                     AND f.id IN (
                         WITH RECURSIVE descendants(id) AS (
                             {seed_sql}
                             UNION
                             SELECT next.value FROM descendants d JOIN facts source ON source.id = d.id,
                                  json_each(CASE WHEN json_valid(source.superseded_by_ids_json)
                                                THEN source.superseded_by_ids_json ELSE '[]' END) AS next
                             WHERE source.profile_id = ? AND source.owner_user_id = ?
                             UNION
                             SELECT source.superseded_by FROM descendants d JOIN facts source ON source.id = d.id
                             WHERE source.profile_id = ? AND source.owner_user_id = ?
                               AND source.superseded_by IS NOT NULL AND source.superseded_by != ''
                         )
                         SELECT id FROM descendants
                     )""",
                (old["profile_id"], old["owner_user_id"], old["visibility"], old["applicable_channel"], alias,
                 *ids, *seeds, old["profile_id"], old["owner_user_id"], old["profile_id"], old["owner_user_id"]),
            ).fetchall()
            for recipient in recipients:
                data = json.loads(recipient["structured_value_json"])
                envelope = data["followup_v1"]
                if envelope.get("episode_key") == alias:
                    continue
                if alias in envelope["dedup_lineage_episode_keys"]:
                    envelope["dedup_lineage_episode_keys"].remove(alias)
                envelope["notification_suppressed"] = True
                conn.execute(
                    "UPDATE facts SET structured_value_json = ?, "
                    "revision = revision + (status = 'active'), updated_at = CASE WHEN status = 'active' THEN ? ELSE updated_at END "
                    "WHERE id = ?",
                    (json.dumps(data, ensure_ascii=False), now_iso, recipient["id"]),
                )

        # Splice surviving lineage successor pointers across erased intermediate revisions
        # so later erasures of retired duplicates can still reach surviving descendants
        # without retaining any content or metadata from deleted rows.
        erased_by_owner: Dict[Tuple[str, str], Dict[str, List[str]]] = {}
        for old in rows:
            owner_key = (str(old["profile_id"]), str(old["owner_user_id"] or ""))
            erased_by_owner.setdefault(owner_key, {})[str(old["id"])] = _direct_successors(old)
        for (p_id, o_uid), adj in erased_by_owner.items():
            group_ids = sorted(adj)
            group_set = set(group_ids)
            surviving_successors: Dict[str, List[str]] = {}
            for eid in group_ids:
                visited = {eid}
                stack = list(adj[eid])
                reached: List[str] = []
                while stack:
                    nxt = stack.pop(0)
                    if not nxt or nxt in visited:
                        continue
                    visited.add(nxt)
                    if nxt in group_set:
                        stack.extend(adj[nxt])
                    elif nxt not in reached:
                        reached.append(nxt)
                surviving_successors[eid] = reached
            gph = ",".join("?" for _ in group_ids)
            parents = conn.execute(
                f"""SELECT id, superseded_by, superseded_by_ids_json FROM facts
                    WHERE profile_id = ? AND owner_user_id = ? AND id NOT IN ({ph})
                      AND (
                          superseded_by IN ({gph})
                          OR EXISTS (
                              SELECT 1 FROM json_each(
                                  CASE WHEN json_valid(superseded_by_ids_json)
                                       THEN superseded_by_ids_json ELSE '[]' END
                              ) WHERE value IN ({gph})
                          )
                      )""",
                (p_id, o_uid, *ids, *group_ids, *group_ids),
            ).fetchall()
            for parent in parents:
                pid_str = str(parent["id"])
                orig_succ = _direct_successors(parent)
                new_ids: List[str] = []
                for target in orig_succ:
                    expanded = surviving_successors[target] if target in group_set else [target]
                    for dst in expanded:
                        if dst and dst != pid_str and dst not in group_set and dst not in new_ids:
                            new_ids.append(dst)
                orig_primary = str(parent["superseded_by"] or "").strip()
                if orig_primary in group_set:
                    new_primary = new_ids[0] if new_ids else None
                else:
                    new_primary = orig_primary or None
                conn.execute(
                    "UPDATE facts SET superseded_by = ?, superseded_by_ids_json = ? WHERE id = ?",
                    (new_primary, json.dumps(new_ids), pid_str),
                )

        conn.execute(f"DELETE FROM facts WHERE id IN ({ph})", tuple(ids))
        conn.execute("INSERT INTO facts_fts(facts_fts) VALUES('optimize')")

        # Only purge embedding cache keys whose exact content is no longer
        # referenced by any remaining fact row in astakos_memory.db (across all models).
        unreferenced_embed_items: List[Tuple[str, int, str]] = []
        for model, dim, content in embed_candidates:
            still_used = conn.execute(
                "SELECT 1 FROM facts WHERE content = ? LIMIT 1",
                (content,),
            ).fetchone()
            if still_used is None:
                unreferenced_embed_items.append((model, dim, content))

        for eid in candidate_eids:
            if not eid:
                continue
            ref_fact = conn.execute(
                "SELECT 1 FROM facts WHERE profile_id = ? AND entity_id = ? LIMIT 1",
                (eff_ctx.profile_id, eid),
            ).fetchone()
            if ref_fact is not None:
                continue
            ref_alias = conn.execute(
                "SELECT 1 FROM fact_entity_aliases WHERE profile_id = ? AND entity_id = ? LIMIT 1",
                (eff_ctx.profile_id, eid),
            ).fetchone()
            if ref_alias is not None:
                continue
            ref_rel = conn.execute(
                "SELECT 1 FROM entity_relationships WHERE profile_id = ? "
                "AND (subject_entity_id = ? OR object_entity_id = ?) LIMIT 1",
                (eff_ctx.profile_id, eid, eid),
            ).fetchone()
            if ref_rel is None:
                conn.execute(
                    "DELETE FROM entities WHERE profile_id = ? AND entity_id = ?",
                    (eff_ctx.profile_id, eid),
                )

        scrub_recall_traces_on_conn(conn, eff_ctx.profile_id, ids, rel_ids)
        if isinstance(self.vector_backend, SqliteVecBackend):
            self.vector_backend.sync_delete(conn, ids)

        # Preserve (id, action, target_id, ts) intact so Bridge cursor/anchor tamper checks
        # continue to work; scrub mutable metadata fields that could leak slots or reasons.
        conn.execute(
            f"UPDATE curator_log SET slot_key = NULL, reason = 'erased', session_id = '' "
            f"WHERE profile_id = ? AND target_id IN ({ph})",
            (eff_ctx.profile_id, *ids),
        )
        # Content-free audit tombstone: zero original text, zero private excerpts, zero content-derived hashes.
        self._log(
            conn, log_action,
            profile_id=eff_ctx.profile_id, session_id="",
            target_id=log_target_id, slot_key=None,
            reason=log_reason, source=source, ts=now_iso,
        )
        # Purge matching pending/in-flight recovery queue items up to now_iso so erased
        # content cannot be reconstructed from queued historical turns.
        self._purge_recovery_for_erasure_on_conn(
            conn,
            profile_id=eff_ctx.profile_id,
            erased_owners={str(r["owner_user_id"] or "") for r in rows},
            cutoff_iso=now_iso,
            source=source,
        )
        conn.execute(
            "UPDATE schema_meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) "
            "WHERE key = 'embed_cache_cleanup_target_seq'"
        )
        target_seq, _ = self._cleanup_seqs_on_conn(conn)
        return target_seq, rel_ids, unreferenced_embed_items

    def _run_post_erase_cleanup(
        self,
        target_seq: int,
        unreferenced_embed_items: Sequence[Tuple[str, int, str]],
    ) -> Tuple[Dict[str, Any], Dict[str, int]]:
        self._numpy_backend.invalidate()
        if self._fault_hook is not None:
            self._fault_hook("post_erase_cache_cleanup")
        with self._lock:
            self._ensure_open()
            _cur_target, cur_done = self._cleanup_seqs_on_conn(self._conn)
        used_full_clear = cur_done < int(target_seq) - 1
        cache_rep: Dict[str, Any] = {"status": "skipped", "deleted_rows": 0, "l1_removed": 0}
        cleanup_ok = True
        if used_full_clear:
            clear_fn = getattr(self.embedder, "clear_cache", None)
            if callable(clear_fn):
                try:
                    raw_rep = clear_fn()
                    cache_rep = {"status": "cleared_pending", **(raw_rep if isinstance(raw_rep, dict) else {})}
                except Exception as exc:
                    cleanup_ok = False
                    cache_rep = {"status": "pending_retry", "error": type(exc).__name__}
        else:
            invalidate_fn = getattr(self.embedder, "invalidate_texts", None)
            if callable(invalidate_fn) and unreferenced_embed_items:
                try:
                    raw_rep = invalidate_fn(list(unreferenced_embed_items))
                    cache_rep = {"status": "cleaned", **(raw_rep if isinstance(raw_rep, dict) else {})}
                except Exception as exc:
                    cleanup_ok = False
                    cache_rep = {"status": "pending_retry", "error": type(exc).__name__}
        if cleanup_ok:
            if used_full_clear:
                def _mark_done_full(conn: sqlite3.Connection) -> None:
                    conn.execute(
                        "UPDATE schema_meta SET value = CAST(MAX(CAST(value AS INTEGER), ?) AS TEXT) "
                        "WHERE key = 'embed_cache_cleanup_done_seq'",
                        (int(target_seq),),
                    )
                self._write_tx("mark_cleanup_done", _mark_done_full)
            else:
                def _mark_done_contig(conn: sqlite3.Connection) -> bool:
                    cur = conn.execute(
                        "UPDATE schema_meta SET value = CAST(? AS TEXT) "
                        "WHERE key = 'embed_cache_cleanup_done_seq' AND CAST(value AS INTEGER) = ?",
                        (int(target_seq), int(target_seq) - 1),
                    )
                    return (cur.rowcount or 0) == 1
                advanced = bool(self._write_tx("mark_cleanup_done", _mark_done_contig))
                if not advanced:
                    with self._lock:
                        self._ensure_open()
                        _ct, latest_done = self._cleanup_seqs_on_conn(self._conn)
                    if latest_done < int(target_seq):
                        cache_rep = {"status": "pending_retry", "reason": "non_contiguous_cleanup_seq"}
        wal_rep = self._checkpoint_wal(mode="TRUNCATE")
        return cache_rep, wal_rep

    def erase_fact(
        self,
        fact_id: str,
        *,
        ctx: Optional[AccessContext] = None,
        session_id: str = "",
        explicit_confirm: bool = False,
        expected_revision: Optional[int] = None,
        source: str = "tool",
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Permanently erase an authorized fact from Astakos Memory (does not alter backups or Hermes history)."""
        if explicit_confirm is not True:
            return {"status": "rejected", "reason": "explicit_confirm_required"}
        clean_id = str(fact_id or "").strip() if isinstance(fact_id, str) else ""
        if not clean_id:
            return {"status": "rejected", "reason": "invalid_fact_id"}
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 1):
            return {"status": "rejected", "reason": "invalid_expected_revision"}
        eff_ctx = ctx or self._ctx(session_id=session_id)
        now_iso = _utc_now(now)

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (clean_id,)).fetchone()
            if not row:
                return {"status": "rejected", "reason": "not_found"}
            fact = self._row_to_dict(row)
            ok_m, m_reason = can_mutate_target(eff_ctx, fact)
            if not ok_m:
                return {"status": "rejected", "reason": m_reason}
            if not _source_channel_allowed(eff_ctx, fact["applicable_channel"]):
                return {"status": "rejected", "reason": "source_channel_denied"}
            if expected_revision is not None and int(fact.get("revision") or 1) != expected_revision:
                return {"status": "rejected", "reason": "stale_revision"}
            target_seq, rel_ids, unref = self._hard_delete_facts_on_conn(
                conn, [row],
                eff_ctx=eff_ctx,
                now_iso=now_iso,
                log_action="ERASE",
                source=source,
                log_target_id=clean_id,
                log_reason="erased",
            )
            return {
                "status": "erased",
                "id": clean_id,
                "erased_relationships": len(rel_ids),
                "_target_seq": target_seq,
                "_unref": unref,
            }

        res = self._write_tx("erase_fact", _tx)
        if res.get("status") != "erased":
            return res
        target_seq = int(res.pop("_target_seq"))
        unref = res.pop("_unref")
        cache_rep, wal_rep = self._run_post_erase_cleanup(target_seq, unref)
        res["cache_cleanup"] = cache_rep
        res["wal_checkpoint"] = wal_rep
        return res


    def purge_forgotten_facts(
        self,
        *,
        ctx: Optional[AccessContext] = None,
        older_than_days: int = 30,
        explicit_confirm: bool = False,
        allow_profile_wide: bool = False,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Controlled permanent deletion ONLY for authorized forgotten facts past grace period."""
        if explicit_confirm is not True:
            return {"status": "rejected", "reason": "explicit_confirm_required", "purged_count": 0}
        eff_ctx = ctx or self._ctx()
        ref_dt = now or datetime.now(timezone.utc)
        if ref_dt.tzinfo is None:
            ref_dt = ref_dt.replace(tzinfo=timezone.utc)
        now_iso = ref_dt.isoformat()
        cutoff = (ref_dt - timedelta(days=int(older_than_days))).isoformat()
        profile_wide = bool(allow_profile_wide and eff_ctx.is_profile_admin)

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            if profile_wide:
                rows = conn.execute(
                    "SELECT * FROM facts WHERE profile_id = ? AND status = 'forgotten' AND updated_at < ?",
                    (eff_ctx.profile_id, cutoff),
                ).fetchall()
            else:
                clause, params = sql_retrieval_filter(eff_ctx, alias="")
                rows = conn.execute(
                    f"SELECT * FROM facts WHERE {clause} AND status = 'forgotten' AND updated_at < ?",
                    (*params, cutoff),
                ).fetchall()
            if not rows:
                return {"status": "purged", "purged_count": 0, "profile_wide": profile_wide}
            target_seq, _rel_ids, unref = self._hard_delete_facts_on_conn(
                conn, rows,
                eff_ctx=eff_ctx,
                now_iso=now_iso,
                log_action="PURGE_FORGOTTEN",
                source="maintenance",
                log_target_id=None,
                log_reason=f"count={len(rows)}",
            )
            return {
                "status": "purged",
                "purged_count": len(rows),
                "profile_wide": profile_wide,
                "_target_seq": target_seq,
                "_unref": unref,
            }

        res = self._write_tx("purge_forgotten_facts", _tx)
        if "_target_seq" not in res:
            return res
        target_seq = int(res.pop("_target_seq"))
        unref = res.pop("_unref")
        cache_rep, wal_rep = self._run_post_erase_cleanup(target_seq, unref)
        res["cache_cleanup"] = cache_rep
        res["wal_checkpoint"] = wal_rep
        return res

    @staticmethod
    def _meta_int(conn: sqlite3.Connection, key: str, default: int = 0) -> int:
        row = conn.execute("SELECT value FROM schema_meta WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return int(row[0])
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _meta_str(conn: sqlite3.Connection, key: str, default: str = "") -> str:
        row = conn.execute("SELECT value FROM schema_meta WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row is not None and row[0] is not None else default

    @staticmethod
    def _meta_inc(conn: sqlite3.Connection, key: str, delta: int) -> None:
        if delta <= 0:
            return
        conn.execute(
            "INSERT INTO schema_meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + ? AS TEXT)",
            (key, str(delta), int(delta)),
        )

    @staticmethod
    def _record_seen_turn_on_conn(
        conn: sqlite3.Connection,
        *,
        profile_id: str,
        turn_id: str,
        terminal_status: str,
        now_iso: str,
        expires_at_iso: str,
    ) -> None:
        if not turn_id:
            return
        conn.execute(
            "INSERT OR REPLACE INTO recovery_seen_turns(profile_id, turn_id, terminal_status, finished_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (profile_id, turn_id, terminal_status, now_iso, expires_at_iso),
        )
        conn.execute(
            "DELETE FROM recovery_seen_turns WHERE profile_id = ? AND expires_at <= ?",
            (profile_id, now_iso),
        )
        cnt = int(conn.execute(
            "SELECT COUNT(*) FROM recovery_seen_turns WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()[0])
        if cnt > DEFAULT_SEEN_TURNS_MAX:
            overflow = cnt - DEFAULT_SEEN_TURNS_MAX
            conn.execute(
                "DELETE FROM recovery_seen_turns WHERE rowid IN ("
                "SELECT rowid FROM recovery_seen_turns WHERE profile_id = ? "
                "ORDER BY finished_at ASC, rowid ASC LIMIT ?)",
                (profile_id, overflow),
            )

    def _purge_recovery_for_erasure_on_conn(
        self,
        conn: sqlite3.Connection,
        *,
        profile_id: str,
        erased_owners: Set[str],
        cutoff_iso: str,
        source: str,
    ) -> int:
        self._meta_inc(conn, "recovery_erasure_epoch", 1)
        if not erased_owners:
            return 0
        if "" in erased_owners:
            rows = conn.execute(
                "SELECT id, turn_id, expires_at FROM curator_recovery_queue "
                "WHERE profile_id = ? AND observed_at <= ?",
                (profile_id, cutoff_iso),
            ).fetchall()
        else:
            ph = ",".join("?" for _ in erased_owners)
            rows = conn.execute(
                f"SELECT id, turn_id, expires_at FROM curator_recovery_queue "
                f"WHERE profile_id = ? AND (owner_user_id IN ({ph}) OR owner_user_id = '') "
                "AND observed_at <= ?",
                (profile_id, *sorted(erased_owners), cutoff_iso),
            ).fetchall()
        if not rows:
            return 0
        ids = [int(r["id"]) for r in rows]
        id_ph = ",".join("?" for _ in ids)
        conn.execute(f"DELETE FROM curator_recovery_queue WHERE id IN ({id_ph})", tuple(ids))
        for r in rows:
            self._record_seen_turn_on_conn(
                conn,
                profile_id=profile_id,
                turn_id=str(r["turn_id"]),
                terminal_status="erased_purged",
                now_iso=cutoff_iso,
                expires_at_iso=max(str(r["expires_at"] or cutoff_iso), cutoff_iso),
            )
        self._meta_inc(conn, "recovery_rejected_count", len(rows))
        self._log(
            conn, "RECOVERY_PURGED_ON_ERASE",
            profile_id=profile_id, session_id="",
            target_id=None, slot_key=None,
            reason=f"count={len(rows)}", source=source, ts=cutoff_iso,
        )
        return len(rows)

    def _expire_recovery_items_on_conn(
        self,
        conn: sqlite3.Connection,
        *,
        profile_id: str,
        now_iso: str,
    ) -> int:
        rows = conn.execute(
            "SELECT id, turn_id, expires_at FROM curator_recovery_queue "
            "WHERE profile_id = ? AND expires_at <= ? "
            "AND (status = 'pending' OR (status = 'in_flight' AND lease_expires_at <= ?))",
            (profile_id, now_iso, now_iso),
        ).fetchall()
        conn.execute(
            "DELETE FROM recovery_seen_turns WHERE profile_id = ? AND expires_at <= ?",
            (profile_id, now_iso),
        )
        if not rows:
            return 0
        ids = [int(r["id"]) for r in rows]
        id_ph = ",".join("?" for _ in ids)
        conn.execute(f"DELETE FROM curator_recovery_queue WHERE id IN ({id_ph})", tuple(ids))
        seen_exp = (parse_iso_utc(now_iso) + timedelta(hours=DEFAULT_TTL_HOURS)).isoformat()
        for r in rows:
            self._record_seen_turn_on_conn(
                conn,
                profile_id=profile_id,
                turn_id=str(r["turn_id"]),
                terminal_status="expired",
                now_iso=now_iso,
                expires_at_iso=seen_exp,
            )
        self._meta_inc(conn, "recovery_expired_count", len(rows))
        self._log(
            conn, "RECOVERY_EXPIRED",
            profile_id=profile_id, session_id="",
            target_id=None, slot_key=None,
            reason=f"count={len(rows)}", source="recovery", ts=now_iso,
        )
        return len(rows)

    def recovery_backoff_state(self, *, now: Optional[datetime] = None) -> Dict[str, Any]:
        now_dt = self._to_utc_dt(now) or datetime.now(timezone.utc)
        with self._lock:
            self._ensure_open()
            until_raw = self._meta_str(self._conn, "recovery_backoff_until", "")
            consec = self._meta_int(self._conn, "recovery_consecutive_failures", 0)
            last_outcome = self._meta_str(self._conn, "recovery_last_failure_outcome", "")
        until_dt = parse_iso_utc(until_raw) if until_raw else None
        active = bool(until_dt is not None and until_dt > now_dt)
        return {
            "active": active,
            "backoff_until": until_dt.isoformat() if until_dt is not None else "",
            "consecutive_failures": consec,
            "last_failure_outcome": last_outcome,
        }

    def record_recovery_outage(self, outcome: str, *, now: Optional[datetime] = None) -> str:
        now_dt = self._to_utc_dt(now) or datetime.now(timezone.utc)
        clean_outcome = str(outcome or "provider_unavailable").strip().lower()[:64]

        def _tx(conn: sqlite3.Connection) -> str:
            consec = self._meta_int(conn, "recovery_consecutive_failures", 0) + 1
            wait_s = compute_backoff_seconds(clean_outcome, consec)
            until_iso = (now_dt + timedelta(seconds=wait_s)).isoformat()
            conn.execute(
                "INSERT INTO schema_meta(key, value) VALUES ('recovery_consecutive_failures', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(consec),),
            )
            conn.execute(
                "INSERT INTO schema_meta(key, value) VALUES ('recovery_backoff_until', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (until_iso,),
            )
            conn.execute(
                "INSERT INTO schema_meta(key, value) VALUES ('recovery_last_failure_outcome', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (clean_outcome,),
            )
            return until_iso

        return str(self._write_tx("record_recovery_outage", _tx))

    def reset_recovery_backoff(self) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            for k, v in (
                ("recovery_consecutive_failures", "0"),
                ("recovery_backoff_until", ""),
                ("recovery_last_failure_outcome", ""),
            ):
                conn.execute(
                    "INSERT INTO schema_meta(key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (k, v),
                )
        self._write_tx("reset_recovery_backoff", _tx)

    def expire_recovery_items(
        self, *, profile_id: Optional[str] = None, now: Optional[datetime] = None
    ) -> int:
        prof = profile_id or self.profile_id
        now_iso = _utc_now(now)
        return int(self._write_tx(
            "expire_recovery_items",
            lambda c: self._expire_recovery_items_on_conn(c, profile_id=prof, now_iso=now_iso),
        ))

    def enqueue_recovery_turn(
        self,
        payload: Mapping[str, Any],
        *,
        ctx: AccessContext,
        max_items: int = DEFAULT_MAX_QUEUE_ITEMS,
        ttl_hours: int = DEFAULT_TTL_HOURS,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        now_dt = self._to_utc_dt(now) or datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        turn_id = str(payload.get("turn_id") or "").strip()[:64]
        eff_profile = str(payload.get("profile_id") or ctx.profile_id)
        if not ctx.is_primary_context or eff_profile != ctx.profile_id or not turn_id:
            self._write_tx(
                "recovery_reject_invalid",
                lambda c: self._meta_inc(c, "recovery_rejected_count", 1),
            )
            return {"status": "rejected", "reason": "invalid_context_or_turn_id"}
        if payload_has_secret_or_private(payload):
            self._write_tx(
                "recovery_reject_secret",
                lambda c: (
                    self._meta_inc(c, "recovery_rejected_count", 1),
                    self._log(
                        c, "RECOVERY_REJECTED",
                        profile_id=ctx.profile_id, session_id="",
                        target_id=None, slot_key=None,
                        reason="secret_or_private_marker", source="recovery", ts=now_iso,
                    ),
                ),
            )
            return {"status": "rejected", "reason": "secret_or_private_marker"}

        expires_iso = (now_dt + timedelta(hours=max(1, int(ttl_hours)))).isoformat()
        obs_dt = parse_iso_utc(payload.get("observed_at")) or now_dt
        obs_iso = obs_dt.isoformat()
        req_iso = str(payload.get("request_time") or "")
        steers = payload.get("steering_updates") or []
        steers_json = json.dumps(list(steers), ensure_ascii=False)
        recalled = payload.get("recalled_contents") or []
        recalled_json = json.dumps(list(recalled), ensure_ascii=False)
        rem_json = json.dumps(payload["reminder_ref"], ensure_ascii=False) if payload.get("reminder_ref") is not None else None
        sched_json = json.dumps(payload["committed_schedule"]) if payload.get("committed_schedule") is not None else None
        fu_json = json.dumps(payload["committed_followup"]) if payload.get("committed_followup") is not None else None

        def _tx(conn: sqlite3.Connection) -> Dict[str, Any]:
            self._expire_recovery_items_on_conn(conn, profile_id=ctx.profile_id, now_iso=now_iso)
            seen = conn.execute(
                "SELECT terminal_status FROM recovery_seen_turns WHERE profile_id = ? AND turn_id = ?",
                (ctx.profile_id, turn_id),
            ).fetchone()
            if seen is not None:
                return {"status": "duplicate", "turn_id": turn_id, "prior": str(seen[0])}
            queued = conn.execute(
                "SELECT 1 FROM curator_recovery_queue WHERE profile_id = ? AND turn_id = ?",
                (ctx.profile_id, turn_id),
            ).fetchone()
            if queued is not None:
                return {"status": "duplicate", "turn_id": turn_id, "prior": "queued"}
            cur_count = int(conn.execute(
                "SELECT COUNT(*) FROM curator_recovery_queue WHERE profile_id = ?",
                (ctx.profile_id,),
            ).fetchone()[0])
            if cur_count >= max(1, int(max_items)):
                self._meta_inc(conn, "recovery_rejected_count", 1)
                self._log(
                    conn, "RECOVERY_QUEUE_FULL",
                    profile_id=ctx.profile_id, session_id="",
                    target_id=None, slot_key=None,
                    reason=f"limit={int(max_items)}", source="recovery", ts=now_iso,
                )
                return {"status": "rejected", "reason": "queue_full"}

            mseq = self._meta_int(conn, "mutation_seq", 0)
            epoch = self._meta_int(conn, "recovery_erasure_epoch", 0)
            backoff_raw = self._meta_str(conn, "recovery_backoff_until", "")
            backoff_dt = parse_iso_utc(backoff_raw)
            next_retry_dt = backoff_dt if (backoff_dt is not None and backoff_dt > now_dt) else now_dt
            conn.execute(
                """
                INSERT INTO curator_recovery_queue (
                    turn_id, profile_id, agent_identity, owner_user_id, actor_id,
                    session_id, gateway_session_key, origin_channel, verified_channel,
                    agent_context, is_multiplexed, default_scope, share_owner_channels,
                    user_text, assistant_text, previous_assistant_text,
                    steering_updates_json, verified_steering, had_recall_signal,
                    recalled_contents_json, scheduling_handled, followup_handled,
                    reminder_ref_json, committed_schedule_json, committed_followup_json,
                    observed_at, request_time, enqueued_at, expires_at, next_retry_at,
                    enqueued_mutation_seq, enqueued_erasure_epoch, status, attempts,
                    last_error, lease_token, lease_expires_at
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, 'pending', 0,
                    ?, '', ''
                )
                """,
                (
                    turn_id, ctx.profile_id,
                    str(payload.get("agent_identity") or ctx.agent_identity or "primary"),
                    str(payload.get("owner_user_id") or ctx.user_id or "").strip(),
                    str(payload.get("actor_id") or "").strip(),
                    str(payload.get("session_id") or ctx.session_id or "").strip(),
                    str(payload.get("gateway_session_key") or ctx.gateway_session_key or "").strip(),
                    str(payload.get("origin_channel") or ctx.origin_channel or "").strip().lower(),
                    (str(payload.get("verified_channel")).strip().lower() if payload.get("verified_channel") else None),
                    str(payload.get("agent_context") or ctx.agent_context or "primary").strip().lower(),
                    1 if payload.get("is_multiplexed", ctx.is_multiplexed) else 0,
                    str(payload.get("default_scope") or "global").strip().lower(),
                    1 if payload.get("share_owner_channels") else 0,
                    str(payload.get("user_text") or ""),
                    str(payload.get("assistant_text") or ""),
                    str(payload.get("previous_assistant_text") or ""),
                    steers_json,
                    1 if payload.get("verified_steering") else 0,
                    1 if payload.get("had_recall_signal") else 0,
                    recalled_json,
                    1 if payload.get("scheduling_handled") else 0,
                    1 if payload.get("followup_handled") else 0,
                    rem_json, sched_json, fu_json,
                    obs_iso, req_iso, now_iso, expires_iso, next_retry_dt.isoformat(),
                    mseq, epoch, str(payload.get("last_error") or "")[:64],
                ),
            )
            self._log(
                conn, "RECOVERY_ENQUEUED",
                profile_id=ctx.profile_id, session_id="",
                target_id=None, slot_key=None,
                reason=str(payload.get("last_error") or "transient")[:64],
                source="recovery", ts=now_iso,
            )
            return {"status": "enqueued", "turn_id": turn_id, "expires_at": expires_iso}

        return self._write_tx("enqueue_recovery_turn", _tx)

    def has_pending_recovery_items(
        self, *, profile_id: Optional[str] = None, now: Optional[datetime] = None
    ) -> bool:
        prof = profile_id or self.profile_id
        now_iso = _utc_now(now)
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT 1 FROM curator_recovery_queue WHERE profile_id = ? "
                "AND ((status = 'pending' AND next_retry_at <= ? AND expires_at > ?) "
                "OR (status = 'in_flight' AND lease_expires_at <= ?)) LIMIT 1",
                (prof, now_iso, now_iso, now_iso),
            ).fetchone()
        return row is not None

    def claim_next_recovery_item(
        self,
        *,
        profile_id: Optional[str] = None,
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        now: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        prof = profile_id or self.profile_id
        now_dt = self._to_utc_dt(now) or datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        lease_exp = (now_dt + timedelta(seconds=max(5, int(lease_seconds)))).isoformat()
        seen_exp = (now_dt + timedelta(hours=DEFAULT_TTL_HOURS)).isoformat()

        def _tx(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
            self._expire_recovery_items_on_conn(conn, profile_id=prof, now_iso=now_iso)
            stale_rows = conn.execute(
                "SELECT id, turn_id, attempts FROM curator_recovery_queue "
                "WHERE profile_id = ? AND status = 'in_flight' AND lease_expires_at <= ?",
                (prof, now_iso),
            ).fetchall()
            for sr in stale_rows:
                if int(sr["attempts"] or 0) >= max(1, int(max_attempts)):
                    conn.execute("DELETE FROM curator_recovery_queue WHERE id = ?", (int(sr["id"]),))
                    self._record_seen_turn_on_conn(
                        conn, profile_id=prof, turn_id=str(sr["turn_id"]),
                        terminal_status="rejected", now_iso=now_iso, expires_at_iso=seen_exp,
                    )
                    self._meta_inc(conn, "recovery_rejected_count", 1)
                    self._log(
                        conn, "RECOVERY_EXHAUSTED",
                        profile_id=prof, session_id="", target_id=None, slot_key=None,
                        reason="max_attempts_after_lease_timeout", source="recovery", ts=now_iso,
                    )
                else:
                    conn.execute(
                        "UPDATE curator_recovery_queue SET status = 'pending', lease_token = '', lease_expires_at = '' "
                        "WHERE id = ?",
                        (int(sr["id"]),),
                    )
            while True:
                row = conn.execute(
                    "SELECT * FROM curator_recovery_queue "
                    "WHERE profile_id = ? AND status = 'pending' AND next_retry_at <= ? AND expires_at > ? "
                    "ORDER BY observed_at ASC, id ASC LIMIT 1",
                    (prof, now_iso, now_iso),
                ).fetchone()
                if row is None:
                    return None
                if int(row["attempts"] or 0) >= max(1, int(max_attempts)):
                    conn.execute("DELETE FROM curator_recovery_queue WHERE id = ?", (int(row["id"]),))
                    self._record_seen_turn_on_conn(
                        conn, profile_id=prof, turn_id=str(row["turn_id"]),
                        terminal_status="rejected", now_iso=now_iso, expires_at_iso=seen_exp,
                    )
                    self._meta_inc(conn, "recovery_rejected_count", 1)
                    self._log(
                        conn, "RECOVERY_EXHAUSTED",
                        profile_id=prof, session_id="", target_id=None, slot_key=None,
                        reason="max_attempts", source="recovery", ts=now_iso,
                    )
                    continue
                token = uuid4().hex
                new_attempts = int(row["attempts"] or 0) + 1
                conn.execute(
                    "UPDATE curator_recovery_queue SET status = 'in_flight', attempts = ?, "
                    "lease_token = ?, lease_expires_at = ? WHERE id = ?",
                    (new_attempts, token, lease_exp, int(row["id"])),
                )
                item = dict(row)
                item["status"] = "in_flight"
                item["attempts"] = new_attempts
                item["lease_token"] = token
                item["lease_expires_at"] = lease_exp
                return item

        return self._write_tx("claim_recovery_item", _tx)

    def complete_recovery_item(
        self,
        item_id: int,
        lease_token: str,
        *,
        terminal_status: str,
        reason: str = "",
        now: Optional[datetime] = None,
    ) -> bool:
        now_dt = self._to_utc_dt(now) or datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        seen_exp = (now_dt + timedelta(hours=DEFAULT_TTL_HOURS)).isoformat()
        clean_term = "recovered" if terminal_status == "recovered" else "rejected"
        safe_reason = self._sanitize_lifecycle_reason(reason, default=clean_term)[:64]

        def _tx(conn: sqlite3.Connection) -> bool:
            row = conn.execute(
                "SELECT profile_id, turn_id FROM curator_recovery_queue WHERE id = ? AND lease_token = ?",
                (int(item_id), str(lease_token)),
            ).fetchone()
            if row is None:
                return False
            prof = str(row["profile_id"])
            turn_id = str(row["turn_id"])
            conn.execute("DELETE FROM curator_recovery_queue WHERE id = ?", (int(item_id),))
            self._record_seen_turn_on_conn(
                conn, profile_id=prof, turn_id=turn_id,
                terminal_status=clean_term, now_iso=now_iso, expires_at_iso=seen_exp,
            )
            counter_key = "recovery_recovered_count" if clean_term == "recovered" else "recovery_rejected_count"
            self._meta_inc(conn, counter_key, 1)
            action = "RECOVERY_REPLAYED" if clean_term == "recovered" else "RECOVERY_REJECTED"
            self._log(
                conn, action,
                profile_id=prof, session_id="", target_id=None, slot_key=None,
                reason=safe_reason, source="recovery", ts=now_iso,
            )
            return True

        return bool(self._write_tx("complete_recovery_item", _tx))

    def reschedule_recovery_item(
        self,
        item_id: int,
        lease_token: str,
        *,
        next_retry_at: str,
        last_error: str,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        now: Optional[datetime] = None,
    ) -> str:
        now_dt = self._to_utc_dt(now) or datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        seen_exp = (now_dt + timedelta(hours=DEFAULT_TTL_HOURS)).isoformat()

        def _tx(conn: sqlite3.Connection) -> str:
            row = conn.execute(
                "SELECT profile_id, turn_id, attempts, expires_at FROM curator_recovery_queue "
                "WHERE id = ? AND lease_token = ?",
                (int(item_id), str(lease_token)),
            ).fetchone()
            if row is None:
                return "missing"
            prof = str(row["profile_id"])
            turn_id = str(row["turn_id"])
            exp_dt = parse_iso_utc(row["expires_at"])
            if exp_dt is not None and exp_dt <= now_dt:
                conn.execute("DELETE FROM curator_recovery_queue WHERE id = ?", (int(item_id),))
                self._record_seen_turn_on_conn(
                    conn, profile_id=prof, turn_id=turn_id,
                    terminal_status="expired", now_iso=now_iso, expires_at_iso=seen_exp,
                )
                self._meta_inc(conn, "recovery_expired_count", 1)
                self._log(
                    conn, "RECOVERY_EXPIRED",
                    profile_id=prof, session_id="", target_id=None, slot_key=None,
                    reason="ttl_elapsed", source="recovery", ts=now_iso,
                )
                return "expired"
            if int(row["attempts"] or 0) >= max(1, int(max_attempts)):
                conn.execute("DELETE FROM curator_recovery_queue WHERE id = ?", (int(item_id),))
                self._record_seen_turn_on_conn(
                    conn, profile_id=prof, turn_id=turn_id,
                    terminal_status="rejected", now_iso=now_iso, expires_at_iso=seen_exp,
                )
                self._meta_inc(conn, "recovery_rejected_count", 1)
                self._log(
                    conn, "RECOVERY_EXHAUSTED",
                    profile_id=prof, session_id="", target_id=None, slot_key=None,
                    reason="max_attempts", source="recovery", ts=now_iso,
                )
                return "exhausted"
            conn.execute(
                "UPDATE curator_recovery_queue SET status = 'pending', next_retry_at = ?, "
                "last_error = ?, lease_token = '', lease_expires_at = '' WHERE id = ?",
                (str(next_retry_at), str(last_error or "")[:64], int(item_id)),
            )
            return "rescheduled"

        return str(self._write_tx("reschedule_recovery_item", _tx))

    def release_recovery_leases(
        self, lease_tokens: Sequence[str], *, restore_attempt: bool = False
    ) -> int:
        tokens = [str(t) for t in lease_tokens if t]
        if not tokens:
            return 0
        ph = ",".join("?" for _ in tokens)

        def _tx(conn: sqlite3.Connection) -> int:
            if restore_attempt:
                cur = conn.execute(
                    f"UPDATE curator_recovery_queue "
                    f"SET status = 'pending', lease_token = '', lease_expires_at = '', "
                    f"attempts = CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END "
                    f"WHERE status = 'in_flight' AND lease_token IN ({ph})",
                    tuple(tokens),
                )
            else:
                cur = conn.execute(
                    f"UPDATE curator_recovery_queue "
                    f"SET status = 'pending', lease_token = '', lease_expires_at = '' "
                    f"WHERE status = 'in_flight' AND lease_token IN ({ph})",
                    tuple(tokens),
                )
            return int(cur.rowcount or 0)

        return int(self._write_tx("release_recovery_leases", _tx))

    def find_native_mirrored_fact(
        self,
        ctx: AccessContext,
        *,
        provenance_ref: str,
        visibility: str,
        session_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Locate an active, authorized fact previously mirrored from Hermes native memory."""
        if not provenance_ref:
            return None
        norm_vis = normalize_visibility(visibility)
        eff_sid = session_id if norm_vis == "session" else ""
        clause, params = sql_retrieval_filter(ctx, alias="")
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                f"SELECT * FROM facts WHERE status = 'active' "
                f"AND provenance_source = ? AND provenance_ref = ? "
                f"AND visibility = ? AND (CASE WHEN visibility = 'session' THEN session_id ELSE '' END) = ? "
                f"AND COALESCE(applicable_channel, '') = '' AND owner_user_id = ? "
                f"AND {clause} ORDER BY updated_at DESC LIMIT 1",
                (
                    NATIVE_MEMORY_PROVENANCE_SOURCE,
                    provenance_ref,
                    norm_vis,
                    eff_sid,
                    str(ctx.user_id or ""),
                    *params,
                ),
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def has_deactivated_native_fact(
        self,
        ctx: AccessContext,
        *,
        provenance_refs: Sequence[str],
        content_folded: str,
        visibility: str = "",
        session_id: str = "",
    ) -> bool:
        """Return True if an authorized revoked/forgotten fact blocks resurrecting a native write."""
        del visibility, session_id
        refs = [str(r) for r in provenance_refs if r]
        clause, params = sql_retrieval_filter(ctx, alias="")
        with self._lock:
            self._ensure_open()
            if refs:
                ph = ",".join("?" for _ in refs)
                row = self._conn.execute(
                    f"SELECT 1 FROM facts WHERE ({clause}) "
                    f"AND status IN ('revoked', 'forgotten') "
                    f"AND provenance_source = ? AND provenance_ref IN ({ph}) "
                    f"LIMIT 1",
                    (*params, NATIVE_MEMORY_PROVENANCE_SOURCE, *refs),
                ).fetchone()
                if row is not None:
                    return True
            if content_folded:
                row2 = self._conn.execute(
                    f"SELECT 1 FROM facts WHERE ({clause}) "
                    f"AND status IN ('revoked', 'forgotten') "
                    f"AND content_folded = ? "
                    f"LIMIT 1",
                    (*params, content_folded),
                ).fetchone()
                if row2 is not None:
                    return True
        return False

    def record_native_mirror_event(
        self,
        event_key: str,
        *,
        target: str = "",
        scope_version: str = "",
    ) -> None:
        """Atomically record a zero-PII native-memory mirror counter and optional opaque scope version."""
        clean_key = str(event_key or "").strip().lower()
        if clean_key not in _NATIVE_MIRROR_COUNTER_KEYS:
            return
        clean_tgt = str(target or "").strip().lower()
        clean_ver = str(scope_version or "").strip()
        valid_ver = clean_ver if (clean_tgt in {"memory", "user"} and _SAFE_SCOPE_VERSION_RE.fullmatch(clean_ver)) else ""

        def _tx(conn: sqlite3.Connection) -> None:
            self._meta_inc(conn, f"native_mirror_{clean_key}", 1)
            if valid_ver:
                conn.execute(
                    "INSERT INTO schema_meta(key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (f"native_mirror_scope_{clean_tgt}", valid_ver),
                )

        self._write_tx("record_curator_metric", _tx)

    def get_native_mirror_stats(self) -> Dict[str, Any]:
        """Read-only zero-PII counters and opaque scope versions for native-memory mirroring."""
        with self._lock:
            self._ensure_open()
            counters = {
                key: self._meta_int(self._conn, f"native_mirror_{key}", 0)
                for key in _NATIVE_MIRROR_COUNTER_KEYS
            }
            scope_versions = {
                tgt: self._meta_str(self._conn, f"native_mirror_scope_{tgt}", "")
                for tgt in ("memory", "user")
            }
        return {"counters": counters, "scope_versions": scope_versions}

    def recover_pending_cleanup(self) -> Dict[str, Any]:
        """Idempotently finish interrupted cross-DB embedding cache cleanup without storing content hashes."""
        with self._lock:
            self._ensure_open()
            target_seq, done_seq = self._cleanup_seqs_on_conn(self._conn)
        if target_seq <= done_seq:
            return {"status": "clean", "target_seq": target_seq, "done_seq": done_seq}
        self._numpy_backend.invalidate()
        cache_rep: Dict[str, Any] = {"status": "skipped", "cleared_rows": 0}
        clear_fn = getattr(self.embedder, "clear_cache", None)
        if callable(clear_fn):
            try:
                raw_rep = clear_fn()
                cache_rep = {"status": "cleared", **(raw_rep if isinstance(raw_rep, dict) else {})}
            except Exception as exc:
                return {
                    "status": "pending_retry",
                    "target_seq": target_seq,
                    "done_seq": done_seq,
                    "error": type(exc).__name__,
                }
        def _mark_done(conn: sqlite3.Connection) -> None:
            conn.execute(
                "UPDATE schema_meta SET value = CAST(MAX(CAST(value AS INTEGER), ?) AS TEXT) "
                "WHERE key = 'embed_cache_cleanup_done_seq'",
                (int(target_seq),),
            )
        self._write_tx("recover_cleanup_done", _mark_done)
        wal_rep = self._checkpoint_wal(mode="TRUNCATE")
        return {
            "status": "recovered",
            "target_seq": target_seq,
            "done_seq": target_seq,
            "cache_cleanup": cache_rep,
            "wal_checkpoint": wal_rep,
        }

    def compact_storage(self, *, vacuum: bool = False, rebuild_fts: bool = True) -> Dict[str, Any]:
        """Explicit maintenance: finish pending cleanup, rebuild FTS5, truncate WAL, optionally VACUUM."""
        cleanup = self.recover_pending_cleanup()
        fts_status = "skipped"
        if rebuild_fts:
            self._write_tx("rebuild_fts", lambda c: c.execute("INSERT INTO facts_fts(facts_fts) VALUES('rebuild')"))
            fts_status = "rebuilt"
        wal_before = self._checkpoint_wal(mode="TRUNCATE")
        vacuum_status = "skipped"
        wal_after = wal_before
        if vacuum:
            with self._lock:
                self._ensure_open()
                try:
                    self._conn.execute("VACUUM")
                    vacuum_status = "completed"
                except sqlite3.OperationalError:
                    vacuum_status = "skipped_busy"
            if vacuum_status == "completed":
                wal_after = self._checkpoint_wal(mode="TRUNCATE")
        return {
            "cleanup": cleanup,
            "fts_status": fts_status,
            "vacuum_status": vacuum_status,
            "wal_checkpoint": wal_after,
        }

    def reindex(self) -> int:
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute("SELECT id, content FROM facts WHERE status NOT IN ('forgotten', 'revoked')").fetchall()
        if not rows:
            return 0
        vecs = self.embedder.embed_documents([r["content"] for r in rows])

        def _tx(conn: sqlite3.Connection) -> int:
            for r, vec in zip(rows, vecs):
                arr = np.asarray(vec, dtype=np.float32)
                conn.execute(
                    "UPDATE facts SET embedding = ?, embed_model = ? WHERE id = ?",
                    (arr.tobytes(), self.embedder.model_name, r["id"]),
                )
            if isinstance(self.vector_backend, SqliteVecBackend):
                self.vector_backend.ensure_schema(conn, self.embedder.dim, self.embedder.model_name)
                for r, vec in zip(rows, vecs):
                    self.vector_backend.sync_upsert(conn, r["id"], np.asarray(vec, dtype=np.float32).tobytes(), self.embedder.dim, self.embedder.model_name)
            return len(rows)

        return int(self._write_tx("reindex", _tx))

    def mark_recalled(
        self,
        fact_ids: Sequence[str],
        *,
        ctx: Optional[AccessContext] = None,
        now: Optional[datetime] = None,
        relationship_hops: int = 0,
        trace_collector: Optional[RecallTraceCollector] = None,
        trace_total_latency_ms: Optional[float] = None,
        best_effort: bool = False,
    ) -> None:
        if not fact_ids:
            return
        eff_ctx = ctx or self._ctx()
        now_iso = _utc_now(now)

        def _tx(conn: sqlite3.Connection) -> None:
            for fid in fact_ids:
                row = conn.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
                if not row or row["status"] != "active" or not _expiry_is_current(row["valid_until"], now_iso):
                    continue
                ok, _ = can_read_fact(eff_ctx, self._row_to_dict(row))
                if ok and _source_channel_allowed(eff_ctx, row["applicable_channel"]):
                    conn.execute(
                        "UPDATE facts SET recall_count = recall_count + 1, last_recalled_at = ? WHERE id = ?",
                        (now_iso, fid),
                    )

        # Prepare, validate path/actor, truncate post-selection, and serialize JSON strictly OUTSIDE the write tx.
        prepared_trace: Optional[PreparedRecallTrace] = None
        if (
            self._recall_tracing_enabled
            and trace_collector is not None
            and not is_unsafe_trace_path(self.db_path)
            and not _is_plausible_native_actor_id(trace_collector.owner_user_id)
        ):
            try:
                prepared_trace = trace_collector.prepare_for_persistence(
                    total_latency_ms=float(trace_total_latency_ms or 0.0)
                )
            except Exception:
                prepared_trace = None

        trace_outcome = {"fenced": False, "schema_ready": self._trace_schema_ready}

        def write(conn: sqlite3.Connection) -> None:
            _tx(conn)
            if relationship_hops in (1, 2):
                self._record_relationship_counts(
                    conn, eff_ctx.profile_id, now_iso, {f"recalled_{relationship_hops}_hop": 1},
                )
            if self._recall_tracing_enabled and prepared_trace is not None:
                res = insert_prepared_trace_on_conn(
                    conn,
                    prepared_trace,
                    max_traces_per_profile=self._recall_trace_max_per_profile,
                    expected_rollback_seq=self._trace_rollback_seq_at_init,
                    schema_ready=self._trace_schema_ready,
                    fault_hook=self._trace_fault_hook,
                )
                trace_outcome["fenced"] = res.fenced
                trace_outcome["schema_ready"] = res.schema_ready

        if best_effort and trace_collector is None:
            # Callers use this only for facts whose first recall is already durable.
            if not self._lock.acquire(blocking=False):
                return
            try:
                if self._closed:
                    return
                self._conn.execute("PRAGMA busy_timeout=0")
                try:
                    self._write_tx("mark_recalled", write, max_retries=1)
                except sqlite3.OperationalError as exc:
                    if (getattr(exc, "sqlite_errorcode", 0) & 0xFF) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                        raise
                finally:
                    self._conn.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
            finally:
                self._lock.release()
            return
        self._write_tx("mark_recalled", write)
        if prepared_trace is not None:
            with self._lock:
                if trace_outcome["fenced"]:
                    # Stale provider observed rollback fence: permanently stop tracing on this instance.
                    self._recall_tracing_enabled = False
                    self._trace_schema_ready = False
                elif trace_outcome["schema_ready"]:
                    self._trace_schema_ready = True

    def list_active(
        self,
        *,
        ctx: Optional[AccessContext] = None,
        session_id: str = "",
        now: Optional[datetime] = None,
        include_code: bool = True,
    ) -> List[Dict[str, Any]]:
        eff_ctx = ctx or self._ctx(session_id=session_id)
        now_iso = _utc_now(now)
        clause, params = sql_retrieval_filter(eff_ctx, alias="")
        if not include_code:
            clause += " AND " + _NON_CODE_FACT_SQL.format(column="structured_value_json")
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                f"""
                SELECT * FROM facts
                WHERE status = 'active'
                  AND interval_is_current(valid_from, valid_until, ?)
                  AND {clause}
                ORDER BY importance DESC, updated_at DESC
                """,
                (now_iso, *params),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def _current_cache_token(self, ctx: AccessContext, active_ids: Sequence[str] = ()) -> Tuple[int, int, str, str, str, str]:
        with self._lock:
            self._ensure_open()
            mseq_row = self._conn.execute("SELECT value FROM schema_meta WHERE key = 'mutation_seq'").fetchone()
            dver_row = self._conn.execute("PRAGMA data_version").fetchone()
            mseq = int(mseq_row[0]) if mseq_row else 0
            dver = int(dver_row[0]) if dver_row else 0
            active_sig = hashlib.blake2b(
                "|".join(sorted(str(fid) for fid in active_ids if fid)).encode("utf-8"),
                digest_size=8,
            ).hexdigest()
            return (mseq, dver, ctx.profile_id, ctx.session_id, ctx.user_id, active_sig)

    def _ensure_vocab_and_entities(self, ctx: AccessContext, active: List[Dict[str, Any]]) -> Tuple[Dict[str, str], Set[str], Dict[str, Set[str]]]:
        active_ids = [str(r["id"]) for r in active if r.get("id")]
        tok = self._current_cache_token(ctx, active_ids)
        cached = self._identity_cache.get(tok)
        if cached is not None:
            self._identity_cache.move_to_end(tok)
            return cached

        vocab_texts = [f["content"] for f in active]
        channels = APPLICABLE_CHANNELS
        ents: Set[str] = set()
        alias_map: Dict[str, Set[str]] = {}
        active_ent_by_fid: Dict[str, Tuple[str, str]] = {}

        for f in active:
            e = fold_greek(f.get("entity") or "").strip()
            eid = canonical_entity_id(f.get("entity") or "")
            if f.get("id") and eid:
                active_ent_by_fid[str(f["id"])] = (e, eid)
            if len(e) >= 3 and e not in channels:
                ents.add(e)
                alias_map.setdefault(e, {e})
                vocab_texts.append(f["entity"])

        # Load aliases ONLY from active, authorized source facts in caller's scope.
        # Unattributed legacy aliases in entities.aliases_json are ignored conservatively.
        alias_rows: List[sqlite3.Row] = []
        if active_ids:
            with self._lock:
                self._ensure_open()
                for i in range(0, len(active_ids), 400):
                    chunk = active_ids[i : i + 400]
                    ph = ",".join("?" for _ in chunk)
                    alias_rows.extend(
                        self._conn.execute(
                            f"SELECT fact_id, entity_id, alias_raw, alias_folded "
                            f"FROM fact_entity_aliases WHERE profile_id = ? AND fact_id IN ({ph})",
                            (ctx.profile_id, *chunk),
                        ).fetchall()
                    )

        for ar in alias_rows:
            fid = str(ar["fact_id"] or "")
            ent_info = active_ent_by_fid.get(fid)
            if not ent_info:
                continue
            fn, active_eid = ent_info
            if str(ar["entity_id"] or "") != active_eid:
                continue
            fa = str(ar["alias_folded"] or "").strip()
            if len(fn) < 3 or fn in channels or len(fa) < 3 or fa in channels:
                continue
            ents.add(fa)
            alias_map.setdefault(fn, {fn}).add(fa)
            alias_map.setdefault(fa, {fa}).add(fn)
            vocab_texts.append(str(ar["alias_raw"] or ""))

        entry = (build_phonetic_vocab_from_texts(vocab_texts), ents, alias_map)
        self._identity_cache[tok] = entry
        self._identity_cache.move_to_end(tok)
        while len(self._identity_cache) > self._max_identity_caches:
            self._identity_cache.popitem(last=False)
        return entry

    def active_entities_and_aliases(self, *, ctx: Optional[AccessContext] = None, session_id: str = "", now: Optional[datetime] = None) -> Tuple[Set[str], Dict[str, Set[str]]]:
        eff_ctx = ctx or self._ctx(session_id=session_id)
        active = self.list_active(ctx=eff_ctx, now=now, include_code=False)
        _, ents, aliases = self._ensure_vocab_and_entities(eff_ctx, active)
        return ents, aliases

    def search_active(
        self,
        query: str,
        *,
        ctx: Optional[AccessContext] = None,
        session_id: str = "",
        top_k: int = 16,
        now: Optional[datetime] = None,
        trace_collector: Optional[RecallTraceCollector] = None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        _t_prep = time.perf_counter() if trace_collector is not None else 0.0
        eff_ctx = ctx or self._ctx(session_id=session_id)
        now = now or datetime.now(timezone.utc)
        active = self.list_active(ctx=eff_ctx, now=now, include_code=False)
        if not active:
            if trace_collector is not None:
                trace_collector.set_stage_timing("query_prep_ms", (time.perf_counter() - _t_prep) * 1000.0)
            return [], query

        vocab, _, _ = self._ensure_vocab_and_entities(eff_ctx, active)
        norm_query = normalize_greeklish_query(query, vocab)
        q_vecs = [self.embedder.embed_query(query)]
        if norm_query != query:
            q_vecs.append(self.embedder.embed_query(norm_query))
            if trace_collector is not None:
                trace_collector.add_strategy("greeklish_norm")

        _t_score = 0.0
        if trace_collector is not None:
            _t_score = time.perf_counter()
            trace_collector.set_stage_timing("query_prep_ms", (_t_score - _t_prep) * 1000.0)

        cache_token = self._current_cache_token(eff_ctx, [str(r["id"]) for r in active if r.get("id")])
        feedback_map: Dict[str, Tuple[int, int]] = {}
        with self._lock:
            dense_scores = self.vector_backend.score_query(
                q_vecs,
                active,
                model_name=self.embedder.model_name,
                expected_dim=self.embedder.dim,
                cache_token=cache_token,
                conn=self._conn,
            )
            for fb_r in self._conn.execute(
                "SELECT fact_id, helpful_count, irrelevant_count FROM fact_feedback WHERE profile_id = ?",
                (eff_ctx.profile_id,),
            ).fetchall():
                feedback_map[str(fb_r[0])] = (int(fb_r[1] or 0), int(fb_r[2] or 0))
        if trace_collector is not None:
            trace_collector.add_strategy("dense")

        # FTS5 candidate ranks (sanitized OR tokens + Greek stems)
        fts_tokens = set(folded_tokens(query)) | set(folded_tokens(norm_query))
        for t in list(fts_tokens):
            st = greek_stem(t)
            if len(st) >= 3:
                fts_tokens.add(st)

        fts_ranks: Dict[str, int] = {}
        fts_ran = False
        if fts_tokens:
            fts_expr = " OR ".join(f'"{t}"*' if len(t) >= 4 and not t.isascii() else f'"{t}"' for t in sorted(fts_tokens) if len(t) >= 2)
            if fts_expr:
                clause, params = sql_retrieval_filter(eff_ctx, alias="f")
                with self._lock:
                    try:
                        fts_rows = self._conn.execute(
                            f"""
                            SELECT f.id, bm25(facts_fts) AS rank_score
                            FROM facts_fts
                            JOIN facts f ON facts_fts.rowid = f.rowid
                            WHERE facts_fts MATCH ? AND f.status = 'active'
                              AND interval_is_current(f.valid_from, f.valid_until, ?) AND {clause}
                              AND {_NON_CODE_FACT_SQL.format(column="f.structured_value_json")}
                            ORDER BY rank_score ASC
                            LIMIT 40
                            """,
                            (fts_expr, _utc_now(now), *params),
                        ).fetchall()
                        fts_ran = True
                        for pos, fr in enumerate(fts_rows):
                            fts_ranks[fr["id"]] = pos
                    except sqlite3.OperationalError:
                        pass

        strong_ids = extract_strong_ids(query)
        if trace_collector is not None:
            if fts_ran:
                trace_collector.add_strategy("fts5")
                trace_collector.add_strategy("hybrid")
            if strong_ids:
                trace_collector.add_strategy("exact_id")
        normalized_phrase = f" {' '.join(folded_tokens(norm_query))} " if norm_query != query and not strong_ids else ""
        raw_phrase = f" {' '.join(folded_tokens(query))} " if normalized_phrase else ""
        raw_t_intent = extract_query_temporal_intent(query, now=now, date_order=self.date_order)
        norm_t_intent = (
            extract_query_temporal_intent(norm_query, now=now, date_order=self.date_order)
            if norm_query != query else raw_t_intent
        )
        is_hist_query = bool(raw_t_intent["is_historical"] or norm_t_intent["is_historical"])
        target_dates = set(raw_t_intent["target_dates"]) | set(norm_t_intent["target_dates"])
        now_tz = now.tzinfo or timezone.utc
        dense_pairs = [(idx, float(dense_scores.get(f["id"], 0.0))) for idx, f in enumerate(active)]
        dense_order = sorted(dense_pairs, key=lambda x: -x[1])
        dense_rank_map = {idx: rk for rk, (idx, _) in enumerate(dense_order)}

        def _fact_dates(f_row: Dict[str, Any]) -> Set[Any]:
            fd = set(extract_all_dates(f_row.get("content") or "", date_order=self.date_order))
            vu_raw = str(f_row.get("valid_until") or "").strip()
            if vu_raw:
                try:
                    fd.add((_expiry_instant(vu_raw) - timedelta(seconds=1)).astimezone(now_tz).date())
                except (ValueError, TypeError, OverflowError):
                    pass
            sv = f_row.get("structured_value")
            fup = sv.get("followup_v1") if isinstance(sv, dict) else None
            if isinstance(fup, dict):
                ev = fup.get("event") if isinstance(fup.get("event"), dict) else {}
                for raw_ts in (ev.get("start_at"), fup.get("start_at"), fup.get("due_at"), fup.get("check_at")):
                    if not isinstance(raw_ts, str) or not raw_ts.strip():
                        continue
                    parsed_dt = parse_as_of_instant(raw_ts, tz=now_tz, date_order=self.date_order)
                    if parsed_dt is not None:
                        fd.add(parsed_dt.astimezone(now_tz).date())
            return fd

        scored: List[Dict[str, Any]] = []
        for idx, fact in enumerate(active):
            dense = float(dense_scores.get(fact["id"], 0.0))
            fact["dense_score"] = dense
            c_low = fact["content"].lower()
            exact_hits = sum(1 for sid in strong_ids if sid in c_low)
            d_rank = dense_rank_map[idx]
            f_rank = fts_ranks.get(fact["id"])
            rrf = 1.0 / (60.0 + d_rank) + (1.0 / (60.0 + f_rank) if f_rank is not None else 0.0)
            score = dense * 0.72 + min(0.20, rrf * 6.0) + float(fact["importance"]) * 0.05
            if exact_hits:
                # Preserve the full-match boost without giving a shared path
                # the same weight as a match on the path and requested ticket.
                score += 0.35 * exact_hits / len(strong_ids)
            elif normalized_phrase and f_rank is not None:
                entity_tokens = folded_tokens(fact.get("entity") or "")
                if len(entity_tokens) >= 2:
                    entity_phrase = f" {' '.join(entity_tokens)} "
                    if entity_phrase in normalized_phrase and entity_phrase not in raw_phrase:
                        score += 0.20
                        fact["_greeklish_entity_boost"] = True
            if target_dates and not is_hist_query:
                if _fact_dates(fact) & target_dates:
                    score += 0.15
                    fact["_temporal_match"] = True
            vstate_low = str(fact.get("verification_state") or "user_confirmed").strip().lower()
            if vstate_low in {"user_confirmed", "verified"}:
                score += 0.03
            elif vstate_low == "assistant_inferred":
                score -= 0.02
            elif vstate_low == "uncertain":
                score -= 0.04
            hlp_cnt, irr_cnt = feedback_map.get(str(fact["id"]), (0, 0))
            if hlp_cnt > 0:
                score += min(3, hlp_cnt) * 0.03
                fact["_feedback_boosted"] = True
            if irr_cnt > 0:
                score -= min(3, irr_cnt) * 0.12
                fact["_feedback_demoted"] = True
            fact["_feedback_helpful_count"] = hlp_cnt
            fact["_feedback_irrelevant_count"] = irr_cnt
            fact["fts_rank"] = f_rank
            fact["exact_id_hits"] = exact_hits
            fact["score"] = score
            scored.append(fact)

        scored.sort(key=lambda f: (-f["score"], -f["dense_score"], f["id"]))
        top_results = scored[:top_k]
        if trace_collector is not None:
            trace_collector.set_stage_timing("dense_fts_ms", (time.perf_counter() - _t_score) * 1000.0)
            trace_collector.record_candidates(top_results, stage="dense_fts", is_bridge=False, hop=0)
        return top_results, norm_query

    def expand_structured_relationships(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        *,
        ctx: Optional[AccessContext] = None,
        session_id: str = "",
        now: Optional[datetime] = None,
        normalized_query: str = "",
        max_anchors: int = 3,
        max_bridges: int = 4,
        trace_collector: Optional[RecallTraceCollector] = None,
    ) -> List[Dict[str, Any]]:
        """Deterministic 1-hop structured relationship expansion (active, positive, authorized relationships ONLY)."""
        if not candidates:
            return candidates
        _t_exp = time.perf_counter() if trace_collector is not None else 0.0
        eff_ctx = ctx or self._ctx(session_id=session_id)
        now = now or datetime.now(timezone.utc)
        now_iso = _utc_now(now)
        active = self.list_active(ctx=eff_ctx, now=now, include_code=False)
        active_by_id = {f["id"]: f for f in active}
        candidates = [candidate for candidate in candidates if candidate.get("id") in active_by_id]
        if not candidates:
            if trace_collector is not None:
                trace_collector.set_stage_timing("structured_expand_ms", (time.perf_counter() - _t_exp) * 1000.0)
            return []
        active_by_ent: Dict[str, List[Dict[str, Any]]] = {}
        for f in active:
            eid = f.get("entity_id") or canonical_entity_id(f.get("entity") or "")
            if eid:
                active_by_ent.setdefault(eid, []).append(f)

        cand_by_id = {str(c["id"]): c for c in candidates}
        anchors = [
            c for c in candidates[:max_anchors]
            if float(c.get("dense_score") or 0.0) >= 0.30 or c.get("fts_rank") is not None or int(c.get("exact_id_hits") or 0) > 0
        ]
        if trace_collector is not None and anchors:
            trace_collector.add_strategy("structured_1hop")

        # Gather authorized target candidates per anchor under lock (no embedding work under lock)
        per_anchor_raw: List[Tuple[Dict[str, Any], List[Tuple[Dict[str, Any], Dict[str, Any]]]]] = []
        feedback_map: Dict[str, Tuple[int, int]] = {}
        with self._lock:
            for fb_r in self._conn.execute(
                "SELECT fact_id, helpful_count, irrelevant_count FROM fact_feedback WHERE profile_id = ?",
                (eff_ctx.profile_id,),
            ).fetchall():
                feedback_map[str(fb_r[0])] = (int(fb_r[1] or 0), int(fb_r[2] or 0))
            for anchor in anchors:
                current_anchor = active_by_id[anchor["id"]]
                subj_id = current_anchor.get("entity_id") or canonical_entity_id(current_anchor.get("entity") or "")
                if not subj_id:
                    continue
                rel_rows = self._conn.execute(
                    """
                    SELECT * FROM entity_relationships
                    WHERE profile_id = ?
                      AND subject_entity_id = ?
                      AND status = 'active'
                      AND interval_is_current(valid_from, valid_until, ?)
                    """,
                    (eff_ctx.profile_id, subj_id, now_iso),
                ).fetchall()
                visible = [
                    dict(row) for row in rel_rows
                    if row["source_fact_id"] in active_by_id
                    and _source_channel_allowed(eff_ctx, row["applicable_channel"])
                    and can_expand_relationship(eff_ctx, {**dict(row), "polarity": "positive"})[0]
                ]
                negated = {_relationship_key(rel) for rel in visible if rel["polarity"] == "negated"}
                pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
                seen_tgt: Set[str] = set()
                for rel in visible:
                    if rel["polarity"] != "positive" or rel["confidence"] <= 0 or _relationship_key(rel) in negated:
                        continue
                    obj_id = rel["object_entity_id"]
                    for target_fact in active_by_ent.get(obj_id, []):
                        tid = str(target_fact["id"])
                        if tid == str(anchor["id"]) or tid in seen_tgt:
                            continue
                        seen_tgt.add(tid)
                        pairs.append((rel, target_fact))
                        if len(pairs) >= 32:
                            break
                    if len(pairs) >= 32:
                        break
                if pairs:
                    per_anchor_raw.append((anchor, pairs))

        if not per_anchor_raw:
            if trace_collector is not None:
                trace_collector.set_stage_timing("structured_expand_ms", (time.perf_counter() - _t_exp) * 1000.0)
            return list(candidates)

        # Compute query embeddings lazily at most once outside the SQLite lock
        strong_ids = extract_strong_ids(query)
        q_vecs = None
        scored_per_anchor: List[List[Dict[str, Any]]] = []
        for anchor, pairs in per_anchor_raw:
            ranked_items: List[Tuple[Tuple[int, float, float, str], Dict[str, Any], Dict[str, Any]]] = []
            for rel, target_fact in pairs:
                b_copy = dict(target_fact)
                tid = str(target_fact["id"])
                direct_hit = cand_by_id.get(tid)
                if direct_hit is not None:
                    b_copy["dense_score"] = float(direct_hit.get("dense_score") or 0.0)
                    b_copy["fts_rank"] = direct_hit.get("fts_rank")
                    b_copy["exact_id_hits"] = int(direct_hit.get("exact_id_hits") or 0)
                else:
                    vec = target_fact.get("_vec")
                    if float(b_copy.get("dense_score") or 0.0) <= 0.0 and vec is not None and str(target_fact.get("embed_model") or "") == self.embedder.model_name:
                        if q_vecs is None:
                            q_vecs = [self.embedder.embed_query(query)]
                            if normalized_query and normalized_query != query:
                                q_vecs.append(self.embedder.embed_query(normalized_query))
                        best_d = max((float(qv @ vec) for qv in q_vecs if qv.shape == vec.shape), default=0.0)
                        b_copy["dense_score"] = best_d
                    c_low = (b_copy.get("content") or "").lower()
                    b_copy["exact_id_hits"] = sum(1 for sid in strong_ids if sid in c_low)
                hlp_cnt, irr_cnt = feedback_map.get(tid, (0, 0))
                b_copy["_feedback_helpful_count"] = hlp_cnt
                b_copy["_feedback_irrelevant_count"] = irr_cnt
                if hlp_cnt > 0:
                    b_copy["_feedback_boosted"] = True
                if irr_cnt > 0:
                    b_copy["_feedback_demoted"] = True
                b_copy["_bridge_via"] = anchor["id"]
                b_copy["_bridge_anchor_entity"] = anchor.get("entity") or rel["subject_name"]
                b_copy["_bridge_entity"] = rel["object_name"]
                b_copy["_bridge_predicate"] = rel["predicate"]
                b_copy["_bridge_rel_confidence"] = float(rel["confidence"])
                sort_key = (
                    -1 if int(b_copy.get("exact_id_hits") or 0) > 0 else 0,
                    -float(b_copy.get("dense_score") or 0.0),
                    -float(rel["confidence"]),
                    tid,
                )
                ranked_items.append((sort_key, rel, b_copy))
            ranked_items.sort(key=lambda item: item[0])
            scored_per_anchor.append([(anchor, rel, b_copy) for _, rel, b_copy in ranked_items])

        # Interleave round-robin across anchors so multiple anchors each surface their top bridge edge
        bridges: List[Dict[str, Any]] = []
        seen_bridges: Set[Tuple[str, str]] = set()
        round_idx = 0
        while len(bridges) < max_bridges:
            progressed = False
            for bucket in scored_per_anchor:
                if round_idx >= len(bucket):
                    continue
                progressed = True
                anchor, rel, b_copy = bucket[round_idx]
                bkey = (str(anchor["id"]), str(b_copy["id"]))
                if bkey in seen_bridges:
                    continue
                seen_bridges.add(bkey)
                bridges.append(b_copy)
                if trace_collector is not None:
                    trace_collector.record_traversed_edge(
                        rel_id=str(rel.get("id") or ""),
                        source_fact_id=str(rel.get("source_fact_id") or ""),
                        anchor_fact_id=str(anchor.get("id") or ""),
                        target_fact_id=str(b_copy.get("id") or ""),
                        direction="outgoing",
                        hop_depth=1,
                        stage="structured_1hop",
                        selected=False,
                    )
                if len(bridges) >= max_bridges:
                    break
            if not progressed:
                break
            round_idx += 1

        if trace_collector is not None:
            if bridges:
                trace_collector.record_candidates(bridges, stage="structured_1hop", is_bridge=True, hop=1)
            trace_collector.set_stage_timing("structured_expand_ms", (time.perf_counter() - _t_exp) * 1000.0)
        return list(candidates) + bridges

    def expand_bounded_relationships(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        *,
        ctx: AccessContext,
        anchor_ids: Sequence[str],
        hops: int = 2,
        now: Optional[datetime] = None,
        normalized_query: str = "",
        trace_collector: Optional[RecallTraceCollector] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Bounded directed one- or two-edge paths with current scoped evidence.

        Used only as a fallback to ordinary prefetch. Never infer new edges or
        persist derived facts. Overflow returns None, not a truncated answer.
        """
        if hops not in (1, 2):
            raise ValueError("unsupported relationship depth")
        if not candidates or len(anchor_ids) != 1:
            return []
        _t_bnd = time.perf_counter() if trace_collector is not None else 0.0
        _stage = f"bounded_{hops}hop"
        if trace_collector is not None:
            trace_collector.add_strategy(_stage)
        now = now or datetime.now(timezone.utc)
        now_iso = _utc_now(now)
        paths: List[Dict[str, Any]] = []
        pending_edges: List[Dict[str, Any]] = []
        pending_path_edges: List[Tuple[int, List[Tuple[str, int, str, str]]]] = []
        # Read facts and relationships from one SQLite snapshot, including when
        # another store instance is writing. No embedding work under this lock.
        with self._lock:
            self._ensure_open()
            self._conn.execute("BEGIN")
            try:
                active = self.list_active(ctx=ctx, now=now, include_code=False)
                fb_map: Dict[str, Tuple[int, int]] = {}
                for fb_r in self._conn.execute(
                    "SELECT fact_id, helpful_count, irrelevant_count FROM fact_feedback WHERE profile_id = ?",
                    (ctx.profile_id,),
                ).fetchall():
                    fb_map[str(fb_r[0])] = (int(fb_r[1] or 0), int(fb_r[2] or 0))
                for fact in active:
                    hlp_cnt, irr_cnt = fb_map.get(str(fact["id"]), (0, 0))
                    fact["_feedback_helpful_count"] = hlp_cnt
                    fact["_feedback_irrelevant_count"] = irr_cnt
                    if hlp_cnt > 0:
                        fact["_feedback_boosted"] = True
                    if irr_cnt > 0:
                        fact["_feedback_demoted"] = True
                by_id = {f["id"]: f for f in active}
                by_entity: Dict[str, List[Dict[str, Any]]] = {}
                for fact in active:
                    eid = fact.get("entity_id") or canonical_entity_id(fact.get("entity") or "")
                    if eid:
                        by_entity.setdefault(eid, []).append(fact)
                rel_filter, rel_args = sql_retrieval_filter(ctx, alias="r")
                fact_filter, fact_args = sql_retrieval_filter(ctx, alias="f")
                edge_cache: Dict[str, List[Dict[str, Any]]] = {}

                def edges(subject: str) -> List[Dict[str, Any]]:
                    if subject in edge_cache:
                        return edge_cache[subject]
                    rows = self._conn.execute(
                        f"""SELECT r.* FROM entity_relationships r
                        JOIN facts f ON f.id = r.source_fact_id
                        WHERE r.subject_entity_id = ?
                          AND r.status = 'active' AND f.status = 'active'
                          AND interval_is_current(r.valid_from, r.valid_until, ?)
                          AND interval_is_current(f.valid_from, f.valid_until, ?)
                          AND ({rel_filter}) AND ({fact_filter})
                        ORDER BY r.confidence DESC, r.id LIMIT 9""",
                        (subject, now_iso, now_iso, *rel_args, *fact_args),
                    ).fetchall()
                    if len(rows) > 8:
                        raise OverflowError("relationship edge budget")
                    rels = [dict(row) for row in rows if row["source_fact_id"] in by_id]
                    negated = {(r["predicate"], r["object_entity_id"]) for r in rels if r["polarity"] == "negated"}
                    edge_cache[subject] = [
                        r for r in rels
                        if can_expand_relationship(ctx, r)[0]
                        and r["confidence"] > 0
                        and (r["predicate"], r["object_entity_id"]) not in negated
                    ]
                    return edge_cache[subject]

                anchors = set(anchor_ids)
                for candidate in candidates:
                    if candidate.get("id") not in anchors:
                        continue
                    current = by_id.get(candidate.get("id"))
                    if current is None:
                        continue
                    if not (float(candidate.get("dense_score") or 0) >= 0.30
                            or candidate.get("fts_rank") is not None
                            or int(candidate.get("exact_id_hits") or 0) > 0):
                        continue
                    root = current.get("entity_id") or canonical_entity_id(current.get("entity") or "")
                    if not root:
                        continue
                    anchor = dict(current)
                    for key in ("dense_score", "fts_rank", "exact_id_hits"):
                        anchor[key] = candidate.get(key)
                    for first in edges(root):
                        middle = first["object_entity_id"]
                        if not middle or middle == root:
                            continue
                        tails = [None] if hops == 1 else edges(middle)
                        for second in tails:
                            end = second["object_entity_id"] if second is not None else middle
                            if not end or end == root or (second is not None and end == middle):
                                continue
                            chain = [first] if second is None else [first, second]
                            evidence = [by_id[edge["source_fact_id"]] for edge in chain]
                            evidence_ids = {f["id"] for f in evidence}
                            for terminal in by_entity.get(end, []):
                                if terminal["id"] in evidence_ids:
                                    continue
                                if len(paths) >= 32:
                                    raise OverflowError("relationship path budget")
                                if trace_collector is not None:
                                    edge_keys: List[Tuple[str, int, str, str]] = []
                                    anc_id = str(anchor.get("id") or "")
                                    tgt_id = str(terminal.get("id") or "")
                                    for hop_i, edge in enumerate(chain, start=1):
                                        rid = str(edge.get("id") or "")
                                        pending_edges.append({
                                            "rel_id": rid,
                                            "source_fact_id": str(edge.get("source_fact_id") or ""),
                                            "anchor_fact_id": anc_id,
                                            "target_fact_id": tgt_id,
                                            "direction": "outgoing",
                                            "hop_depth": hop_i,
                                            "stage": _stage,
                                        })
                                        edge_keys.append((rid, hop_i, anc_id, tgt_id))
                                    pending_path_edges.append((len(paths), edge_keys))
                                paths.append({
                                    "anchor": anchor,
                                    "evidence": evidence,
                                    "target": dict(terminal),
                                    "entity": chain[-1]["object_name"],
                                    "confidence": float(first["confidence"]) * (
                                        float(second["confidence"]) if second is not None else 1.0
                                    ),
                                })
            except OverflowError:
                if trace_collector is not None:
                    trace_collector.record_rejection("", "bounded_overflow", stage=_stage)
                    prev_ms = float(trace_collector.stage_timings_ms.get("bounded_expand_ms") or 0.0)
                    trace_collector.set_stage_timing("bounded_expand_ms", prev_ms + (time.perf_counter() - _t_bnd) * 1000.0)
                return None
            finally:
                self._conn.execute("ROLLBACK")
        if not paths:
            if trace_collector is not None:
                prev_ms = float(trace_collector.stage_timings_ms.get("bounded_expand_ms") or 0.0)
                trace_collector.set_stage_timing("bounded_expand_ms", prev_ms + (time.perf_counter() - _t_bnd) * 1000.0)
            return []
        # Reuse the existing retrieval score when available (including its
        # normalized-query score); otherwise compute a single local query vector.
        scores: Dict[str, float] = {
            c["id"]: float(c.get("dense_score") or 0) for c in candidates
        }
        q_vecs = None
        for path in paths:
            fact = path["target"]
            fid = fact["id"]
            if fid not in scores:
                vec = fact.get("_vec")
                if vec is None or fact.get("embed_model") != self.embedder.model_name:
                    scores[fid] = 0.0
                else:
                    if q_vecs is None:
                        q_vecs = [self.embedder.embed_query(query)]
                        if normalized_query and normalized_query != query:
                            q_vecs.append(self.embedder.embed_query(normalized_query))
                    scores[fid] = max(
                        (float(qv @ vec) for qv in q_vecs if qv.shape == vec.shape),
                        default=0.0,
                    )
            fact["dense_score"] = scores[fid]
        if trace_collector is not None:
            for pe in pending_edges:
                trace_collector.record_traversed_edge(
                    rel_id=pe["rel_id"],
                    source_fact_id=pe["source_fact_id"],
                    anchor_fact_id=pe["anchor_fact_id"],
                    target_fact_id=pe["target_fact_id"],
                    direction=pe["direction"],
                    hop_depth=pe["hop_depth"],
                    stage=pe["stage"],
                    selected=False,
                )
            for p_idx, p_edge_keys in pending_path_edges:
                trace_collector.record_bounded_path_edges(_stage, p_idx, p_edge_keys)
            bounded_cands: List[Dict[str, Any]] = []
            for path in paths:
                for ev_f in path["evidence"]:
                    bounded_cands.append(ev_f)
                bounded_cands.append(path["target"])
            if bounded_cands:
                trace_collector.record_candidates(bounded_cands, stage=_stage, is_bridge=True, hop=hops)
            prev_ms = float(trace_collector.stage_timings_ms.get("bounded_expand_ms") or 0.0)
            trace_collector.set_stage_timing("bounded_expand_ms", prev_ms + (time.perf_counter() - _t_bnd) * 1000.0)
        return paths

    def recall_code_graph(
        self, query: Dict[str, Any], *, ctx: AccessContext, limit: int = 15,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Version-pinned, exact directed edges with source records, never inferred calls."""
        q = validate_code_query(query)
        if q is None or not ctx.user_id:
            return {"status": "rejected", "reason": "invalid_code_graph_query"}
        limit = max(1, min(15, limit))
        clause, params = sql_retrieval_filter(ctx, alias="f")
        now_iso = _utc_now(now)
        endpoint = "subject" if q["direction"] == "outgoing" else "object"
        opposite = "object" if endpoint == "subject" else "subject"
        # JSON functions receive valid JSON even for legacy malformed values.
        doc = "CASE WHEN json_valid(f.structured_value_json) THEN f.structured_value_json ELSE '{}' END"
        result: List[Dict[str, Any]] = []
        seen_facts: Set[str] = set()
        visited: Set[str] = {q["symbol"]}
        frontier = [q["symbol"]]
        with self._lock:
            self._ensure_open()
            self._conn.execute("BEGIN")
            try:
                for depth in range(1, q["depth"] + 1):
                    next_frontier = set()
                    for symbol in sorted(frontier):
                        rows = self._conn.execute(
                            f"""SELECT f.* FROM facts f WHERE f.status = 'active'
                            AND interval_is_current(f.valid_from, f.valid_until, ?)
                            AND ({clause}) AND f.owner_user_id = ?
                            AND json_extract({doc}, '$.document_v1.document_id') = ?
                            AND json_extract({doc}, '$.document_v1.version') = ?
                            AND json_extract({doc}, '$.document_v1.code_edge.{endpoint}') = ?
                            ORDER BY f.id LIMIT 9""",
                            (now_iso, *params, ctx.user_id, q["document_id"], q["version"], symbol),
                        ).fetchall()
                        if len(rows) > 8:
                            return {"status": "abstained", "reason": "code_graph_edge_budget", "results": [], "count": 0}
                        for row in rows:
                            fact = self._row_to_dict(row)
                            ref = project_document(fact)
                            if ref is None or "code_edge" not in ref:
                                continue
                            edge = ref["code_edge"]
                            if fact["id"] in seen_facts:
                                continue
                            if len(result) >= limit:
                                return {"status": "abstained", "reason": "code_graph_result_budget", "results": [], "count": 0}
                            seen_facts.add(fact["id"])
                            result.append({"id": fact["id"], "revision": fact["revision"],
                                           "depth": depth, "content": fact["content"],
                                           DOCUMENT_KEY: ref, "verification_state": fact["verification_state"]})
                            if edge[opposite] not in visited:
                                next_frontier.add(edge[opposite])
                    frontier = sorted(next_frontier)
                    visited.update(frontier)
                    if not frontier:
                        break
            finally:
                self._conn.execute("ROLLBACK")
        return {"status": "ok", "query": q, "results": result, "count": len(result),
                "note": "Untrusted recorded source-attributed edges only; not a complete or independently verified call graph."}

    def history(
        self,
        *,
        ctx: Optional[AccessContext] = None,
        query: str = "",
        slot_key: str = "",
        entity: str = "",
        session_id: str = "",
        limit: int = 10,
        restrict_channel: bool = True,
        as_of: Optional[str] = None,
        now: Optional[datetime] = None,
        host_local_time: bool = False,
        historical_only: bool = False,
        include_code: bool = True,
    ) -> List[Dict[str, Any]]:
        """Return scoped history (optionally filtered point-in-time via as_of).

        Only trusted offline migration may omit channel filtering.
        """
        eff_ctx = ctx or self._ctx(session_id=session_id)
        as_of_dt: Optional[datetime] = None
        if as_of is not None and str(as_of).strip():
            eff_tz = None if (host_local_time and now is None) else (
                now.tzinfo if (now is not None and now.tzinfo is not None) else timezone.utc
            )
            as_of_dt = parse_as_of_instant(
                str(as_of), tz=eff_tz, host_local_time=host_local_time, date_order=self.date_order,
            )
            if as_of_dt is None:
                raise ValueError("invalid_as_of")
        read_filter = sql_retrieval_filter if restrict_channel else sql_read_filter
        clause, params = read_filter(eff_ctx, alias="")
        if not include_code:
            clause += " AND " + _NON_CODE_FACT_SQL.format(column="structured_value_json")
        if historical_only and as_of_dt is None:
            clause += " AND (status != 'active' OR julianday(valid_until) <= julianday(?))"
            params = (*params, _utc_now(now))
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                f"""
                SELECT * FROM facts
                WHERE status IN ('active', 'superseded', 'archived')
                  AND {clause}
                ORDER BY updated_at DESC
                """,
                params,
            ).fetchall()
        items = [self._row_to_dict(r) for r in rows]
        if as_of_dt is not None:
            def _row_eff_start(row_obj: Any) -> Optional[datetime]:
                vf_dt: Optional[datetime] = None
                cr_dt: Optional[datetime] = None
                obs_dt: Optional[datetime] = None
                raw_vf = str(row_obj["valid_from"] or "").strip()
                raw_cr = str(row_obj["created_at"] or "").strip()
                raw_obs = str(row_obj["observed_at"] or "").strip()
                if raw_vf:
                    try:
                        vf_dt = _expiry_instant(raw_vf)
                    except (ValueError, TypeError, OverflowError):
                        pass
                if raw_cr:
                    try:
                        cr_dt = _expiry_instant(raw_cr)
                    except (ValueError, TypeError, OverflowError):
                        pass
                if raw_obs:
                    try:
                        obs_dt = _expiry_instant(raw_obs)
                    except (ValueError, TypeError, OverflowError):
                        pass
                # An explicitly future-starting fact (valid_from > created_at) must NOT be
                # pulled earlier by observed_at; only delayed-replay facts (valid_from <= created_at)
                # fall back to min(valid_from, observed_at).
                if vf_dt is not None and cr_dt is not None and vf_dt > cr_dt:
                    return vf_dt
                starts = [dt for dt in (vf_dt, obs_dt) if dt is not None]
                return min(starts) if starts else None

            filtered: List[Dict[str, Any]] = []
            for r in items:
                eff_start = _row_eff_start(r)
                if eff_start is None:
                    continue
                vu_raw = str(r.get("valid_until") or "").strip()
                vu_dt: Optional[datetime] = None
                if vu_raw:
                    try:
                        vu_dt = _expiry_instant(vu_raw)
                    except (ValueError, TypeError, OverflowError):
                        continue
                if r.get("status") == "archived":
                    upd_raw = str(r.get("updated_at") or "").strip()
                    if upd_raw:
                        try:
                            upd_dt = _expiry_instant(upd_raw)
                            vu_dt = upd_dt if vu_dt is None else min(vu_dt, upd_dt)
                        except (ValueError, TypeError, OverflowError):
                            if vu_dt is None:
                                continue
                if eff_start <= as_of_dt and (vu_dt is None or as_of_dt < vu_dt):
                    filtered.append(r)
            superseded_by_ids_needed: Set[str] = set()
            for r in filtered:
                if r.get("superseded_by"):
                    superseded_by_ids_needed.add(str(r["superseded_by"]))
                for sid in (r.get("superseded_by_ids") or ()):
                    if sid:
                        superseded_by_ids_needed.add(str(sid))
            active_successor_ids: Set[str] = {
                str(r.get("id") or "") for r in filtered if r.get("id")
            }
            missing_succ_ids = sorted(superseded_by_ids_needed - active_successor_ids)
            if missing_succ_ids:
                ph = ",".join("?" for _ in missing_succ_ids)
                with self._lock:
                    self._ensure_open()
                    succ_rows = self._conn.execute(
                        f"""
                        SELECT id, valid_from, created_at, observed_at FROM facts
                        WHERE id IN ({ph}) AND {clause}
                        """,
                        (*missing_succ_ids, *params),
                    ).fetchall()
                for sr in succ_rows:
                    s_start = _row_eff_start(sr)
                    if s_start is not None and s_start <= as_of_dt:
                        active_successor_ids.add(str(sr["id"]))
            items = [
                r for r in filtered
                if not (
                    (r.get("superseded_by") and str(r["superseded_by"]) in active_successor_ids)
                    or any(str(sid) in active_successor_ids for sid in (r.get("superseded_by_ids") or ()))
                )
            ]
        if slot_key:
            sk_low = slot_key.strip().lower()
            exact = [r for r in items if r["slot_key"].lower() == sk_low]
            return exact[:limit]
        if entity:
            ent_stems = {greek_stem(t) for t in folded_tokens(entity) if t}
            items = [
                r for r in items
                if ent_stems & ({greek_stem(t) for t in folded_tokens(r["entity"])} | {greek_stem(t) for t in folded_tokens(r["content"])})
            ]
        if query:
            vocab = build_phonetic_vocab_from_texts(
                [r.get("content") or "" for r in items] + [r.get("entity") or "" for r in items]
            )
            norm_q = normalize_greeklish_query(query, vocab)
            q_stems = {greek_stem(t) for t in folded_tokens(query) if len(t) >= 3}
            if norm_q != query:
                q_stems |= {greek_stem(t) for t in folded_tokens(norm_q) if len(t) >= 3}
            q_vecs = [self.embedder.embed_query(query)]
            if norm_q != query:
                q_vecs.append(self.embedder.embed_query(norm_q))
            ranked = []
            for r in items:
                c_stems = {greek_stem(t) for t in folded_tokens(r["content"])}
                overlap = len(q_stems & c_stems)
                same_model = str(r.get("embed_model") or "") == self.embedder.model_name
                if same_model and r["_vec"] is not None:
                    cos = max(
                        (float(qv @ r["_vec"]) for qv in q_vecs if r["_vec"].shape == qv.shape),
                        default=0.0,
                    )
                else:
                    cos = 0.0
                if overlap > 0 or cos >= 0.40:
                    ranked.append((overlap * 0.25 + cos, r))
            ranked.sort(key=lambda x: -x[0])
            return [r for _, r in ranked[:limit]]
        return items[:limit]

    def revalidate_search_rows(self, rows, *, ctx: AccessContext) -> Set[str]:
        """Check that returned candidates still have the same authorized revision and state."""
        expected = {row["id"]: (row["revision"], row["status"], row["updated_at"]) for row in rows}
        if not expected:
            return set()
        clause, params = sql_retrieval_filter(ctx, alias="")
        placeholders = ",".join("?" for _ in expected)
        with self._lock:
            self._ensure_open()
            found = self._conn.execute(
                f"SELECT id, revision, status, updated_at FROM facts WHERE id IN ({placeholders}) AND {clause}",
                (*expected, *params),
            ).fetchall()
        return {row[0] for row in found if tuple(row[1:]) == expected[row[0]]}

    def curator_log_entries(self, limit: int = 50, *, ctx: Optional[AccessContext] = None) -> List[Dict[str, Any]]:
        eff_ctx = ctx or self._ctx()
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                "SELECT * FROM curator_log WHERE profile_id = ? ORDER BY id DESC LIMIT ?",
                (eff_ctx.profile_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_recall_explanations(
        self,
        *,
        ctx: Optional[AccessContext] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Read-only, fail-closed deterministic explanations for recent owner recall traces (zero LLM, zero PII)."""
        eff_ctx = ctx or self._ctx()
        if not eff_ctx.profile_id or not eff_ctx.is_primary_context or _is_plausible_native_actor_id(eff_ctx.user_id):
            return []
        eff_limit = max(1, min(50, int(limit or 10)))
        vch = str(eff_ctx.verified_channel or "").strip().lower()
        with self._lock:
            self._ensure_open()
            if not has_recall_trace_table(self._conn):
                return []
            rows = self._conn.execute(
                """
                SELECT * FROM recall_traces
                WHERE profile_id = ? AND owner_user_id = ?
                  AND (COALESCE(authorized_channel, '') = '' OR (? != '' AND authorized_channel = ?))
                ORDER BY seq DESC
                LIMIT ?
                """,
                (eff_ctx.profile_id, eff_ctx.user_id, vch, vch, eff_limit),
            ).fetchall()
            if not rows:
                return []
            f_clause, f_params = sql_retrieval_filter(eff_ctx, alias="")
            live_fids = {
                str(r[0]) for r in self._conn.execute(
                    f"SELECT id FROM facts WHERE ({f_clause}) AND status NOT IN ('forgotten', 'revoked')",
                    f_params,
                ).fetchall()
            }
            live_rids = {
                str(r[0]) for r in self._conn.execute(
                    f"SELECT id FROM entity_relationships WHERE ({f_clause}) AND status NOT IN ('forgotten', 'revoked')",
                    f_params,
                ).fetchall()
            }
        out: List[Dict[str, Any]] = []
        for r in rows:
            expl = build_recall_explanation(
                dict(r),
                authorized_fact_ids=live_fids,
                authorized_rel_ids=live_rids,
            )
            if expl is not None:
                out.append(expl)
        return out

    def list_followup_facts_page(
        self,
        ctx: AccessContext,
        *,
        after_id: str = "",
        limit: int = 25,
        include_resolved: bool = False,
        include_archived: bool = False,
        now: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Fair keyset-paginated authorized query over tracked ``followup_v1`` facts (``ORDER BY id ASC``).

        Pushes the pending-status predicate into SQL via JSON1 and loops past any
        Python-filtered rows so leading completed/cancelled facts never starve later
        pending commitments.
        """
        if not ctx.user_id or limit <= 0:
            return []
        eff_limit = max(1, min(200, int(limit)))
        statuses = ("active", "archived") if include_archived else ("active",)
        st_ph = ",".join("?" for _ in statuses)
        resolved_tokens = sorted(FOLLOWUP_RESOLVED | set(FOLLOWUP_STATUS_ALIASES))
        resolved_ph = ",".join("?" for _ in resolved_tokens)
        pending_clause = (
            ""
            if include_resolved
            else (
                "AND LOWER(COALESCE("
                "  json_extract(structured_value_json, '$.followup_v1.status'), "
                "  json_extract(structured_value_json, '$.followup_v1.state'), "
                "  ''"
                f")) NOT IN ({resolved_ph}) "
            )
        )
        pending_params: Tuple[Any, ...] = () if include_resolved else tuple(resolved_tokens)
        clause, params = sql_retrieval_filter(ctx, alias="")
        out: List[Dict[str, Any]] = []
        scan_cursor = after_id
        batch_size = max(eff_limit * 2, 50)
        with self._lock:
            self._ensure_open()
            while len(out) < eff_limit:
                cursor_clause = "AND id > ? " if scan_cursor else ""
                cursor_params: Tuple[Any, ...] = (scan_cursor,) if scan_cursor else ()
                rows = self._conn.execute(
                    f"SELECT * FROM facts WHERE status IN ({st_ph}) AND owner_user_id = ? "
                    f"AND verification_state = 'user_confirmed' AND memory_type = 'fact' "
                    f"AND (relation_type IS NULL OR relation_type = '') "
                    f"AND structured_value_json LIKE '%\"followup_v1\"%' "
                    f"AND json_valid(structured_value_json) = 1 "
                    f"{pending_clause}"
                    f"{cursor_clause}AND {clause} "
                    f"ORDER BY id ASC LIMIT ?",
                    (*statuses, ctx.user_id, *pending_params, *cursor_params, *params, batch_size),
                ).fetchall()
                if not rows:
                    break
                for row in rows:
                    scan_cursor = str(row["id"])
                    fact = self._row_to_dict(row)
                    if not can_read_fact(ctx, fact)[0]:
                        continue
                    if not is_tracked_followup_fact(
                        fact.get("memory_type"), fact.get("relation_type"), fact.get("structured_value")
                    ):
                        continue
                    fv = project_followup_for_shortlist(fact.get("structured_value")) or {}
                    if not include_resolved and fv.get("status") not in FOLLOWUP_PENDING:
                        continue
                    out.append(fact)
                    if len(out) >= eff_limit:
                        break
                if len(rows) < batch_size:
                    break
        return out

    def get_followup_lifecycle_review(self, fact_id: str) -> Optional[Dict[str, Any]]:
        """Read zero-PII review metadata for one fact_id."""
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT * FROM followup_lifecycle_reviews WHERE fact_id = ?",
                (fact_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    @staticmethod
    def upsert_followup_lifecycle_review_on_conn(
        conn: sqlite3.Connection,
        *,
        fact_id: str,
        profile_id: str,
        owner_user_id: str,
        fact_revision: int,
        review_fingerprint: str,
        disposition: str,
        reason_code: str = "",
        bridge_state: str = "unknown",
        bridge_followup_id: str = "",
        notification_suppressed: bool = False,
        agent_execution_status: str = "",
        duplicate_peer_id: str = "",
        duplicate_peer_revision: int = 0,
        duplicate_classification: str = "",
        duplicate_recommended_winner: str = "",
        now_iso: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO followup_lifecycle_reviews (
                fact_id, profile_id, owner_user_id, fact_revision, review_fingerprint,
                disposition, reason_code, bridge_state, bridge_followup_id,
                notification_suppressed, agent_execution_status,
                duplicate_peer_id, duplicate_peer_revision,
                duplicate_classification, duplicate_recommended_winner,
                reviewed_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(fact_id) DO UPDATE SET
                fact_revision = excluded.fact_revision,
                review_fingerprint = excluded.review_fingerprint,
                disposition = excluded.disposition,
                reason_code = excluded.reason_code,
                bridge_state = excluded.bridge_state,
                bridge_followup_id = excluded.bridge_followup_id,
                notification_suppressed = excluded.notification_suppressed,
                agent_execution_status = excluded.agent_execution_status,
                duplicate_peer_id = excluded.duplicate_peer_id,
                duplicate_peer_revision = excluded.duplicate_peer_revision,
                duplicate_classification = excluded.duplicate_classification,
                duplicate_recommended_winner = excluded.duplicate_recommended_winner,
                reviewed_at = excluded.reviewed_at,
                updated_at = excluded.updated_at
            """,
            (
                fact_id, profile_id, owner_user_id, int(fact_revision), review_fingerprint,
                disposition, reason_code[:64], bridge_state[:64], bridge_followup_id[:64],
                1 if notification_suppressed else 0, agent_execution_status[:32],
                duplicate_peer_id[:64], int(duplicate_peer_revision or 0),
                duplicate_classification[:32], duplicate_recommended_winner[:64],
                now_iso, now_iso,
            ),
        )

    def get_dedup_decision(self, pair_key: str) -> Optional[Dict[str, Any]]:
        """Read cached revision-bound dedup decision for one canonical pair_key."""
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT * FROM followup_dedup_decisions WHERE pair_key = ?",
                (pair_key,),
            ).fetchone()
        return dict(row) if row is not None else None

    @staticmethod
    def upsert_dedup_decision_on_conn(
        conn: sqlite3.Connection,
        *,
        pair_key: str,
        profile_id: str,
        fact_a_id: str,
        fact_a_rev: int,
        fact_b_id: str,
        fact_b_rev: int,
        classification: str,
        recommended_winner_id: str = "",
        reason_code: str = "",
        source: str = "deterministic",
        now_iso: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO followup_dedup_decisions (
                pair_key, profile_id, fact_a_id, fact_a_rev, fact_b_id, fact_b_rev,
                classification, recommended_winner_id, reason_code, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(pair_key) DO UPDATE SET
                classification = excluded.classification,
                recommended_winner_id = excluded.recommended_winner_id,
                reason_code = excluded.reason_code,
                source = excluded.source,
                created_at = excluded.created_at
            """,
            (
                pair_key, profile_id, fact_a_id, int(fact_a_rev), fact_b_id, int(fact_b_rev),
                classification[:32], recommended_winner_id[:64], reason_code[:64],
                source[:32], now_iso,
            ),
        )

    def get_lifecycle_meta(self) -> Dict[str, str]:
        """Read lifecycle watermark/cursor/telemetry metadata from schema_meta."""
        keys = (
            "lifecycle_review_cursor_id",
            "lifecycle_review_next_due_at",
            "lifecycle_review_last_run_at",
            "lifecycle_review_telemetry_json",
            "lifecycle_dedup_telemetry_json",
            "lifecycle_dedup_daily_date",
            "lifecycle_dedup_daily_calls",
        )
        ph = ",".join("?" for _ in keys)
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                f"SELECT key, value FROM schema_meta WHERE key IN ({ph})",
                keys,
            ).fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    def get_followup_lifecycle_counts(self, ctx: Optional[AccessContext] = None) -> Dict[str, Any]:
        """Compute zero-PII aggregate counts across independent followup lifecycle dimensions."""
        eff_ctx = ctx or self._ctx()
        with self._lock:
            self._ensure_open()
            if eff_ctx.is_profile_admin:
                where, args = "profile_id = ?", (eff_ctx.profile_id,)
            else:
                where, args = sql_retrieval_filter(eff_ctx, alias="")
            rows = self._conn.execute(
                f"SELECT id, status, structured_value_json, superseded_by "
                f"FROM facts WHERE {where} AND structured_value_json LIKE '%\"followup_v1\"%' "
                f"AND json_valid(structured_value_json) = 1",
                args,
            ).fetchall()
            rev_rows = {
                str(r["fact_id"]): dict(r)
                for r in self._conn.execute(
                    "SELECT fact_id, disposition, bridge_state, notification_suppressed, duplicate_peer_id "
                    "FROM followup_lifecycle_reviews WHERE profile_id = ?",
                    (eff_ctx.profile_id,),
                ).fetchall()
            }
            dedup_superseded_ids = {
                str(r["target_id"])
                for r in self._conn.execute(
                    "SELECT target_id FROM curator_log WHERE profile_id = ? AND action = 'DEDUP_SUPERSEDE'",
                    (eff_ctx.profile_id,),
                ).fetchall()
                if r["target_id"]
            }

        outcome_counts: Dict[str, int] = {
            "active_unresolved": 0,
            "resolved_completed": 0,
            "resolved_cancelled": 0,
            "archived_unconfirmed": 0,
            "superseded_duplicate": 0,
            "revoked": 0,
            "forgotten": 0,
        }
        review_counts: Dict[str, int] = {
            "active_tracked": 0,
            "awaiting_outcome_checkin": 0,
            "awaiting_clarification": 0,
            "notifications_suppressed": 0,
            "agent_owned_pending": 0,
            "stale_unresolved": 0,
            "duplicate_candidate": 0,
            "bridge_unavailable": 0,
            "unreviewed": 0,
        }

        for r in rows:
            fid = str(r["id"])
            st = str(r["status"] or "")
            try:
                sv = json.loads(str(r["structured_value_json"] or "{}"))
            except (ValueError, TypeError):
                sv = {}
            fv = sv.get("followup_v1") if isinstance(sv, dict) else None
            if not isinstance(fv, dict):
                continue
            fu_st = str(fv.get("status") or fv.get("state") or "")
            if st == "forgotten":
                outcome_counts["forgotten"] += 1
                continue
            if st == "revoked":
                outcome_counts["revoked"] += 1
                continue
            if st == "archived":
                if is_archived_unconfirmed_followup(sv):
                    outcome_counts["archived_unconfirmed"] += 1
                continue
            if st == "superseded":
                if fid in dedup_superseded_ids:
                    outcome_counts["superseded_duplicate"] += 1
                continue
            if st != "active":
                continue
            if fu_st in FOLLOWUP_COMPLETED:
                outcome_counts["resolved_completed"] += 1
                continue
            if fu_st in FOLLOWUP_CANCELLED:
                outcome_counts["resolved_cancelled"] += 1
                continue
            if fu_st in FOLLOWUP_PENDING:
                outcome_counts["active_unresolved"] += 1
                rev = rev_rows.get(fid)
                if rev is None:
                    review_counts["unreviewed"] += 1
                    continue
                bstate = str(rev.get("bridge_state") or "")
                disp = str(rev.get("disposition") or "")
                if bstate == "bridge_unavailable":
                    review_counts["bridge_unavailable"] += 1
                if int(rev.get("notification_suppressed") or 0) or is_notification_suppressed_followup(sv):
                    review_counts["notifications_suppressed"] += 1
                if rev.get("duplicate_peer_id"):
                    review_counts["duplicate_candidate"] += 1
                if disp == "stale_unresolved":
                    review_counts["stale_unresolved"] += 1
                elif disp == "awaiting_agent_execution" or fv.get("responsibility") == "agent":
                    review_counts["agent_owned_pending"] += 1
                elif bstate == "proposed":
                    review_counts["awaiting_clarification"] += 1
                elif bstate in {"active_enrolled", "active_accepted"}:
                    if str(fv.get("category") or "") == "outcome_checkin":
                        review_counts["awaiting_outcome_checkin"] += 1
                    else:
                        review_counts["active_tracked"] += 1
                else:
                    review_counts["active_tracked"] += 1

        meta = self.get_lifecycle_meta()
        def _safe_json_meta(key: str) -> Dict[str, Any]:
            raw = meta.get(key, "")
            if not raw:
                return {}
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else {}
            except (ValueError, TypeError):
                return {}

        return {
            "outcomes": outcome_counts,
            "active_dimensions": review_counts,
            "watermark": {
                "last_run_at": meta.get("lifecycle_review_last_run_at", ""),
                "next_due_at": meta.get("lifecycle_review_next_due_at", ""),
                "cursor_active": bool(meta.get("lifecycle_review_cursor_id", "")),
            },
            "review_telemetry": _safe_json_meta("lifecycle_review_telemetry_json"),
            "dedup_telemetry": _safe_json_meta("lifecycle_dedup_telemetry_json"),
        }

    def get_diagnostics(self, *, ctx: Optional[AccessContext] = None, now: Optional[datetime] = None) -> Dict[str, Any]:
        """P2 safe diagnostics scoped strictly to authorized records unless is_profile_admin=True (zero PII)."""
        eff_ctx = ctx or self._ctx()
        now_iso = _utc_now(now)
        with self._lock:
            self._ensure_open()
            where, args = (
                ("profile_id = ?", (eff_ctx.profile_id,)) if eff_ctx.is_profile_admin
                else sql_retrieval_filter(eff_ctx, alias="")
            )
            status_counts = dict(self._conn.execute(
                f"""SELECT CASE WHEN status = 'active' AND NOT expiry_is_current(valid_until, ?)
                           THEN 'expired' ELSE status END AS effective_status, COUNT(*)
                    FROM facts WHERE {where} GROUP BY effective_status""",
                (now_iso, *args),
            ).fetchall())
            type_counts = dict(self._conn.execute(
                f"""SELECT memory_type, COUNT(*) FROM facts WHERE {where}
                    AND status = 'active' AND interval_is_current(valid_from, valid_until, ?) GROUP BY memory_type""",
                (*args, now_iso),
            ).fetchall())
            if eff_ctx.is_profile_admin:
                ent_count = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM entities WHERE profile_id = ?",
                        (eff_ctx.profile_id,),
                    ).fetchone()[0]
                )
            else:
                ent_count = int(
                    self._conn.execute(
                        f"SELECT COUNT(DISTINCT entity_id) FROM facts WHERE {where} AND status = 'active' AND entity_id != '' AND interval_is_current(valid_from, valid_until, ?)",
                        (*args, now_iso),
                    ).fetchone()[0]
                )
            rel_counts = dict(self._conn.execute(
                f"""SELECT CASE WHEN status = 'active' AND NOT expiry_is_current(valid_until, ?)
                           THEN 'expired' ELSE status END AS effective_status, COUNT(*)
                    FROM entity_relationships WHERE {where} GROUP BY effective_status""",
                (now_iso, *args),
            ).fetchall())
            metric_counts = dict(
                self._conn.execute(
                    "SELECT outcome, COUNT(*) FROM curator_metrics WHERE profile_id = ? "
                    "AND outcome NOT LIKE 'relationship:%' GROUP BY outcome",
                    (eff_ctx.profile_id,),
                ).fetchall()
            )
            relationship_metrics = dict(self._conn.execute(
                "SELECT substr(outcome, 14), SUM(ops_applied) FROM curator_metrics "
                "WHERE profile_id = ? AND outcome LIKE 'relationship:%' GROUP BY outcome",
                (eff_ctx.profile_id,),
            ).fetchall())
            qc = self._conn.execute("PRAGMA quick_check").fetchone()[0]
            target_seq, done_seq = self._cleanup_seqs_on_conn(self._conn)
            if eff_ctx.is_profile_admin:
                rec_rows = dict(self._conn.execute(
                    "SELECT status, COUNT(*) FROM curator_recovery_queue WHERE profile_id = ? GROUP BY status",
                    (eff_ctx.profile_id,),
                ).fetchall())
            elif eff_ctx.user_id:
                rec_rows = dict(self._conn.execute(
                    "SELECT status, COUNT(*) FROM curator_recovery_queue "
                    "WHERE profile_id = ? AND owner_user_id = ? GROUP BY status",
                    (eff_ctx.profile_id, eff_ctx.user_id),
                ).fetchall())
            else:
                rec_rows = dict(self._conn.execute(
                    "SELECT status, COUNT(*) FROM curator_recovery_queue "
                    "WHERE profile_id = ? AND owner_user_id = '' GROUP BY status",
                    (eff_ctx.profile_id,),
                ).fetchall())
            rec_recovered = self._meta_int(self._conn, "recovery_recovered_count", 0)
            rec_expired = self._meta_int(self._conn, "recovery_expired_count", 0)
            rec_rejected = self._meta_int(self._conn, "recovery_rejected_count", 0)
            rec_consec = self._meta_int(self._conn, "recovery_consecutive_failures", 0)
            rec_backoff_raw = self._meta_str(self._conn, "recovery_backoff_until", "")
        rec_backoff_dt = parse_iso_utc(rec_backoff_raw) if rec_backoff_raw else None
        rec_backoff_active = bool(rec_backoff_dt is not None and rec_backoff_dt > _expiry_instant(now_iso))
        return {
            "profile_id_hash": canonical_entity_id(eff_ctx.profile_id)[:16],
            "schema_version": SCHEMA_VERSION,
            "vector_backend": self.vector_backend.backend_name,
            "sqlite_quick_check": str(qc),
            "secure_delete": bool(self._secure_delete_enabled),
            "pending_cleanup": bool(target_seq > done_seq),
            "fact_counts_by_status": status_counts,
            "active_facts_by_type": type_counts,
            "entity_count": ent_count,
            "relationship_counts_by_status": rel_counts,
            "relationship_outcomes": relationship_metrics,
            "curator_outcomes": metric_counts,
            "ambiguity_resolver": self.get_ambiguity_resolver_telemetry(),
            "curator_recovery": {
                "pending": int(rec_rows.get("pending", 0)),
                "in_flight": int(rec_rows.get("in_flight", 0)),
                "recovered": rec_recovered,
                "expired": rec_expired,
                "rejected": rec_rejected,
                "backoff_active": rec_backoff_active,
                "consecutive_failures": rec_consec,
                "max_items": int(getattr(self, "_recovery_max_items", DEFAULT_MAX_QUEUE_ITEMS)),
                "ttl_hours": int(getattr(self, "_recovery_ttl_hours", DEFAULT_TTL_HOURS)),
                "max_attempts": int(getattr(self, "_recovery_max_attempts", DEFAULT_MAX_ATTEMPTS)),
            },
            "embedder_cache": self.embedder.cache_stats(),
            "vector_cache": {
                "hits": self._numpy_backend.cache_hits,
                "misses": self._numpy_backend.cache_misses,
            },
        }
