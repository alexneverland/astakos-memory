"""Optional ``followup_v1`` structured-envelope validation and patch reconciliation.

Keeps Astakos Memory compatible with the Bridge M5 deterministic adapter without
introducing any runtime dependency on the Bridge package or altering the SQLite schema.
"""

from __future__ import annotations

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
}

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


def canonical_status(value: Any) -> str:
    token = _norm_token(value)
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


def sanitize_followup_v1(
    raw: Any,
    *,
    base: Optional[Dict[str, Any]] = None,
    allow_null_schedule: bool = False,
    allow_partial_update: bool = False,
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
    status = canonical_status(raw_status)
    if not status:
        return None
    if cat == "outcome_checkin" and status in FOLLOWUP_PENDING:
        # A natural check-in has event boundaries or no anchors. Explicit
        # reminders and deadlines continue through their existing categories.
        if raw.get("requires_preparation") is True or any(
            raw.get(key) is not None for key in ("check_at", "recheck_at", "due_at", "deadline", "eta", "event")
        ):
            return None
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
    return sanitize_followup_v1(raw_fv)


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


_AMBIGUITY_STOPWORDS = frozenset({
    "στο", "στη", "στην", "στον", "στου", "στησ", "στα", "στις", "στους",
    "του", "τησ", "των", "τον", "την", "τοις", "το", "τα", "τις", "τους",
    "ενα", "ενας", "μια", "για", "απο", "και", "που", "πωσ", "οτι", "εδω",
    "εκει", "αυτο", "αυτη", "αυτοσ", "οταν", "ειναι", "εχει", "ηταν", "δεν",
    "μην", "ποι", "ποια", "ποιο", "ποιοσ",
    "the", "and", "for", "with", "from", "this", "that", "what", "which",
    "when", "where", "how", "does", "are", "was", "her", "his", "its", "our",
    "your", "their", "them", "been", "have", "has", "had", "not", "yes", "all",
    "one", "already", "done", "just", "now", "about",
})
_HEX_ID_RE = re.compile(r"^[0-9a-f]{32}$", re.IGNORECASE)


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


def _owner_identifying_tokens(text: str) -> set[str]:
    """Extract identifying stems and numeric date tokens from owner-authored text."""
    raw = text or ""
    tokens = _bilingual_identifying_stems(raw)
    for num in re.findall(r"(?<!\w)\d{1,4}(?!\w)", raw):
        tokens.add(num)
        stripped = num.lstrip("0")
        if stripped:
            tokens.add(stripped)
    for iso in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", raw):
        tokens.add(iso)
        _y, m, d = iso.split("-")
        tokens.add(f"{d.lstrip('0') or '0'}/{m.lstrip('0') or '0'}")
    for dm in re.findall(r"\b(\d{1,2})/(\d{1,2})(?:/\d{2,4})?\b", raw):
        d, m = dm[0].lstrip("0") or "0", dm[1].lstrip("0") or "0"
        tokens.add(f"{d}/{m}")
        tokens.add(d)
    return tokens


def _episode_identifying_tokens(fact: Mapping[str, Any]) -> set[str]:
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
    tokens = _owner_identifying_tokens(body)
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


def _followup_is_agent_owned(fv: Mapping[str, Any]) -> bool:
    return "responsibility" in fv and normalize_followup_responsibility(fv.get("responsibility")) == "agent"


def competing_pending_followups(
    target: Mapping[str, Any],
    all_pending: Sequence[Mapping[str, Any]],
    *,
    owner_text: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return genuinely competing active pending follow-ups for ``target``.

    Rules:
    - Always scope to same ``owner_user_id`` and matching responsibility class
      (``responsibility="agent"`` tasks never compete with owner-facing follow-ups).
    - Do NOT treat unrelated non-empty entities as competing solely because they
      share a canonical category (e.g. two unrelated ``task`` items).
    - Structural competition holds when:
      1. Both share the same normalized entity (or intersecting entity stems), OR
      2. They share a canonical category AND at least one has an empty entity, OR
      3. They share a canonical category AND overlapping topic stems (attribute/title).
    - When ``owner_text`` is provided (live completion disambiguation), allow
      resolution when owner-authored evidence uniquely identifies ``target`` (via
      explicit 32-hex ID or unique identifying tokens/date anchors not present in any
      other matched candidate), while refusing to guess on bare/generic replies or
      model-selected IDs alone.
    """
    owner = str(target.get("owner_user_id") or "")
    target_id = str(target.get("id") or "")
    target_ent = fold_greek(str(target.get("entity") or "")).strip()
    target_ent_stems = _bilingual_identifying_stems(str(target.get("entity") or ""))
    target_fv = project_followup_for_shortlist(target.get("structured_value")) or {}
    target_cat = canonical_category(target_fv.get("category"))
    target_is_agent = _followup_is_agent_owned(target_fv)
    target_topic = _episode_topic_stems(target)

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
        same_cat_unscoped_ent = bool(
            target_cat and cand_cat == target_cat and (not target_ent or not cand_ent)
        )
        same_cat_shared_topic = bool(
            target_cat and cand_cat == target_cat and target_topic and (target_topic & _episode_topic_stems(candidate))
        )
        if same_entity or same_cat_unscoped_ent or same_cat_shared_topic:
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

    owner_tokens = _owner_identifying_tokens(owner_text)
    tokens_by_id = {cid: _episode_identifying_tokens(fact) for cid, fact in same_owner_by_id.items()}
    target_tokens = tokens_by_id[target_id]
    target_overlap = owner_tokens & target_tokens

    if not target_overlap:
        # Owner text names nothing from the target (e.g. bare "Done." / "The second one").
        # Refuse to guess when structurally competing items OR another item in the same
        # canonical category exists; allow when only unrelated-category items remain.
        if len(structural_by_id) >= 2:
            return sorted(structural_by_id.values(), key=followup_sort_key)
        same_cat = {
            cid: fact for cid, fact in same_owner_by_id.items()
            if cid == target_id
            or (target_cat and canonical_category(
                (project_followup_for_shortlist(fact.get("structured_value")) or {}).get("category")
            ) == target_cat)
        }
        if len(same_cat) >= 2:
            return sorted(same_cat.values(), key=followup_sort_key)
        return [same_owner_by_id[target_id]]

    # Include any structurally competing item plus any same-owner item whose tokens
    # also overlap the owner message (even if entity/category differ).
    competing: Dict[str, Dict[str, Any]] = dict(structural_by_id)
    for cid, fact in same_owner_by_id.items():
        if cid not in competing and (owner_tokens & tokens_by_id[cid]):
            competing[cid] = fact

    if len(competing) <= 1:
        return [same_owner_by_id[target_id]]

    # Allow resolution only if owner evidence matches a token unique to target and
    # matches NO unique token of any other competing candidate.
    matched_ids = [cid for cid in competing if owner_tokens & tokens_by_id[cid]]
    if len(matched_ids) <= 1:
        return [same_owner_by_id[target_id]]

    target_other_union: set[str] = set()
    for cid in competing:
        if cid != target_id:
            target_other_union |= tokens_by_id[cid]
    target_unique = owner_tokens & (target_tokens - target_other_union)
    if target_unique:
        other_unique_hit = False
        for cid in competing:
            if cid == target_id:
                continue
            other_union = target_tokens.copy()
            for ocid in competing:
                if ocid != cid and ocid != target_id:
                    other_union |= tokens_by_id[ocid]
            if owner_tokens & (tokens_by_id[cid] - other_union):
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

        if new_status in FOLLOWUP_RESOLVED:
            merged_fv.pop("acknowledged", None)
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
