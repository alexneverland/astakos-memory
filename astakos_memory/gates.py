"""Secondary read-side channel compatibility (defense-in-depth alongside authz.sql_retrieval_filter), dynamic Greek entity/stem & precision gates, and structured bridge selection."""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .authz import APPLICABLE_CHANNELS, AccessContext, can_read_fact, normalize_visibility
from .store import _MULTI_VALUE_TYPES, _is_episode, _structured_equal
from .text_norm import (
    _HISTORICAL_QUERY_RE,
    extract_comparison_signals,
    extract_query_temporal_intent,
    extract_strong_ids,
    fold_greek,
    folded_tokens,
    greek_stem,
    greek_stems,
    normalize_greeklish_query,
)

KNOWN_CHANNELS = APPLICABLE_CHANNELS
MESSAGING_CHANNELS = frozenset({"telegram", "whatsapp", "discord", "slack", "signal"})
_OVERLAP_STOPWORDS = frozenset({
    "στο", "στη", "στην", "στον", "στου", "στησ", "στα", "στις", "στους",
    "του", "τησ", "των", "τον", "την", "τοις", "το", "τα", "τις", "τους",
    "ενα", "ενας", "μια", "για", "απο", "και", "που", "πωσ", "οτι", "εδω",
    "εκει", "αυτο", "αυτη", "αυτοσ", "οταν", "ειναι", "εχει", "ηταν", "δεν",
    "μην", "ποι", "ποια", "ποιο", "ποιοσ",
    "the", "and", "for", "with", "from", "this", "that", "what", "which",
    "when", "where", "how", "does", "are", "was",
})

DEICTIC_CHANNEL_CUE_RE = re.compile(
    r"\b(?:"
    r"εδω|σε αυτο το καναλι|αυτο το καναλι|αυτου του καναλιου|"
    r"στο τρεχον καναλι|του τρεχοντοσ καναλιου|"
    r"this channel|current channel|here|"
    r"edw|edo|se auto to kanali|se afto to kanali|se ayto to kanali|"
    r"auto to kanali|afto to kanali|ayto to kanali|"
    r"sto trexon kanali|sto trechon kanali"
    r")\b"
)

HISTORICAL_QUERY_RE = _HISTORICAL_QUERY_RE


def _is_historical_query(
    query: str, normalized_query: Optional[str] = None, *,
    now: Optional[datetime] = None, date_order: Optional[str] = None,
) -> bool:
    q_ref = normalized_query or query
    return bool(
        extract_query_temporal_intent(q_ref, now=now, date_order=date_order)["is_historical"]
        or (q_ref != query and extract_query_temporal_intent(query, now=now, date_order=date_order)["is_historical"])
    )


def _has_ambiguous_date_query(
    query: str, normalized_query: Optional[str] = None, *,
    now: Optional[datetime] = None, date_order: Optional[str] = None,
) -> bool:
    q_ref = normalized_query or query
    return bool(
        extract_query_temporal_intent(q_ref, now=now, date_order=date_order)["has_ambiguous_date"]
        or (
            q_ref != query
            and extract_query_temporal_intent(query, now=now, date_order=date_order)["has_ambiguous_date"]
        )
    )


def _should_abstain_temporal_prefetch(
    query: str, normalized_query: Optional[str] = None, *,
    now: Optional[datetime] = None, date_order: Optional[str] = None,
) -> bool:
    return (
        _is_historical_query(query, normalized_query, now=now, date_order=date_order)
        or _has_ambiguous_date_query(query, normalized_query, now=now, date_order=date_order)
    )

_GREEK_PHONETIC_CHANNEL_MAP = {
    "τελεγκραμ": "telegram",
    "γουατσαπ": "whatsapp",
}
_DESKTOP_QUERY_CHANNEL_RE = re.compile(
    r"(?:καναλι|ροη|στο|για|channel|on|for|sto|gia|kanali)\s+desktop\b|\bdesktop\s+(?:καναλι|ροη|channel|kanali)"
)

_CHANNEL_NOUN_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:για\s+το\s+καναλι|στο\s+καναλι|σε\s+καναλι|για\s+τη(?:ν)?\s+ροη|στη(?:ν)?\s+ροη)\s+"
        r"(telegram|whatsapp|desktop|discord|slack|signal)\b"
    ),
    re.compile(
        r"(?:for|on|in)\s+(?:the\s+)?(telegram|whatsapp|desktop|discord|slack|signal)\s+"
        r"(?:channel|flow|surface)\b"
    ),
    re.compile(r"\b(telegram|whatsapp|desktop|discord|slack|signal)\s+(?:καναλι|ροη|channel|flow|surface)\b"),
)

_MESSAGING_PREP_PATTERN = re.compile(
    r"(?:για\s+το|για\s+τη|για|στο|στην|του|τησ|μεσω|for|on|in|via)\s+"
    r"(telegram|whatsapp|discord|slack|signal)\b"
)

# Generic attribute/precision families (no benchmark-specific entities or brittle everyday terms)
ATTRIBUTE_FAMILIES: Tuple[Tuple[str, re.Pattern[str], re.Pattern[str], frozenset[str]], ...] = (
    (
        "version",
        re.compile(r"\b(?:εκδοση|εκδοσησ|firmware|driver|οδηγου|version|release|build|ekdosi|ekdosh)\b"),
        re.compile(r"\b(?:εκδοση|firmware|driver|οδηγ|version|release|build)\b|\bv?\d+\.\d+(?:\.\d+)?\b"),
        frozenset({"version", "firmware", "driver_version"}),
    ),
    (
        "cost_price",
        re.compile(
            r"\b(?:κοστιζει|κοστοσ|τιμολογιο|συνδρομη|συνδρομησ|χρεωση|χρεωνεται|πληρωνουμε|"
            r"price|cost|pricing|fee|subscription|billing|kostizei|kostos|syndromi|xrewsi|ευρω)\b|[€$]"
        ),
        re.compile(
            r"\b(?:κοστιζ\w*|κοστοσ|τιμολογ\w*|συνδρομ\w*|χρεωσ\w*|πληρων\w*|"
            r"price|cost|pricing|fee|subscription|billing|ευρω|eur|usd|δωρεαν|free)\b|[€$]"
        ),
        frozenset({"cost", "price", "cost_price", "pricing", "fee", "subscription"}),
    ),
    (
        "timeout_ttl",
        re.compile(r"\b(?:timeout|ttl|προθεσμια|χρονικο\s+οριο|cache_warm_ttl_sec)\b"),
        re.compile(r"\b(?:timeout|ttl|δευτερολεπτ\w*|λεπτ\w*|sec|seconds?|ms|cache_warm_ttl_sec)\b"),
        frozenset({"timeout", "ttl", "timeout_ttl"}),
    ),
    (
        "port",
        re.compile(r"\b(?:πορτα|θυρα|σειριακη|port|porta|thyra|thura|thira)\b"),
        re.compile(r"\b(?:πορτα|θυρα|σειριακη|port|com\d+)\b"),
        frozenset({"port", "ssh_port", "serial_port", "network_port"}),
    ),
    (
        "timezone",
        re.compile(r"\b(?:ζωνη\s+ωρασ|timezone|time\s+zone|zwni\s+wras|zoni\s+oras)\b"),
        re.compile(r"\b(?:ζωνη\s+ωρασ|timezone|time\s+zone|utc|gmt)\b|(?:europe|america|asia|africa)/[a-z_]+"),
        frozenset({"timezone", "time_zone"}),
    ),
    (
        "format",
        re.compile(r"\b(?:μορφη|format|morfi|morfh)\b"),
        re.compile(r"\b(?:μορφη|format|markdown|json|csv|pdf|xml|yaml|html|text)\b"),
        frozenset({"format", "export_format"}),
    ),
    (
        "size_limit",
        re.compile(r"\b(?:οριο\s+αρχε\w*|μεγιστ\w*\s+οριο|μεγεθοσ\s+αρχε\w*|file\s+limit|max\s+size|orio\s+arxei\w*|megisto\s+orio)\b"),
        re.compile(r"\b(?:οριο\s+αρχε\w*|μεγιστ\w*\s+οριο|file\s+limit|max\s+size)\b|\b\d+\s*(?:mb|gb|kb|tb)\b"),
        frozenset({"size_limit", "max_upload", "file_limit"}),
    ),
    (
        "schedule_frequency",
        re.compile(r"\b(?:καθε\s+ποτε|συχνοτητα|προγραμματισμ\w*|schedule|frequency|interval|kathe\s+pote|pote\s+ekteleitai|ποτε\s+εκτελειται)\b"),
        re.compile(r"\b(?:καθε\s+\d+|καθε\s+(?:δευτερα|τριτη|τεταρτη|πεμπτη|παρασκευη|σαββατο|κυριακ)\w*|καθε\s+μερα|καθε\s+βραδ\w*|νυχτεριν\w*|συχνοτ\w*|προγραμματισμ\w*|schedule|frequency|interval|λεπτα|ωρεσ)\b|\b\d{1,2}:\d{2}\b"),
        frozenset({"schedule", "frequency", "schedule_frequency", "routine"}),
    ),
    (
        "auth_credential",
        re.compile(r"\b(?:κλειδι|token|password|κωδικοσ|κωδικο|api\s+key|secret|pin|kleidi|kwdikos)\b"),
        re.compile(r"\b(?:κλειδι|token|password|κωδικ\w*|api\s+key|secret|pin|διαχειρισ\w*|vault|env)\b"),
        frozenset({"auth_credential", "api_key", "token", "key", "credential_ref"}),
    ),
    (
        "reasoning_level",
        re.compile(r"\b(?:reasoning|συλλογισμ\w*)\b"),
        re.compile(r"\b(?:reasoning|συλλογισμ\w*|low|medium|high)\b"),
        frozenset({"reasoning", "reasoning_level"}),
    ),
    (
        "license_plan",
        re.compile(r"\b(?:αδεια\s+χρησησ|license|licence|πλανο|plan|tier|adeia\s+xrisis)\b"),
        re.compile(r"\b(?:αδεια|license|licence|πλανο|plan|tier|mit|apache|gpl|enterprise|pro|free)\b"),
        frozenset({"license", "license_plan", "plan"}),
    ),
    (
        "location_path",
        re.compile(r"\b(?:διαδρομη|φακελοσ|φακελο|path|directory|folder|diadromi|fakelos)\b"),
        re.compile(r"\b(?:διαδρομη|φακελ\w*|path|directory|folder)\b|[a-z]:\\|/[a-z0-9_.-]+"),
        frozenset({"path", "location_path", "directory"}),
    ),
)

DOMAIN_USE_CASES: Tuple[Tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "voice_speech",
        re.compile(r"\b(?:αναγνωριση\s+φωνησ|φωνητικ\w*|speech|voice|audio\s+transcription|stt|tts)\b"),
        re.compile(r"\b(?:αναγνωριση\s+φωνησ|φωνητικ\w*|speech|voice|audio\s+transcription|stt|tts)\b"),
    ),
    (
        "photo_media",
        re.compile(r"\b(?:φωτογραφ\w*|βιντεο|photo|photos|video)\b"),
        re.compile(r"\b(?:φωτογραφ\w*|βιντεο|photo|photos|video|media|εικον\w*)\b"),
    ),
    (
        "mobile_os",
        re.compile(r"\b(?:android|ios|κινητ\w*|smartphone|mobile)\b"),
        re.compile(r"\b(?:android|ios|κινητ\w*|smartphone|mobile)\b"),
    ),
    (
        "accounting_billing",
        re.compile(r"\b(?:λογιστικ\w*|τιμολογ\w*|φορολογ\w*|accounting|invoic\w*)\b"),
        re.compile(r"\b(?:λογιστικ\w*|τιμολογ\w*|φορολογ\w*|accounting|invoic\w*)\b"),
    ),
    (
        "gaming_streaming",
        re.compile(r"\b(?:gaming|παιχνιδ\w*|twitch)\b"),
        re.compile(r"\b(?:gaming|παιχνιδ\w*|twitch)\b"),
    ),
    (
        "email_calendar",
        re.compile(r"\b(?:email|ηλεκτρονικ\w*\s+ταχυδρομ\w*|ημερολογ\w*|calendar)\b"),
        re.compile(r"\b(?:email|ηλεκτρονικ\w*\s+ταχυδρομ\w*|ημερολογ\w*|calendar)\b"),
    ),
    (
        "database_analytics",
        re.compile(r"\b(?:βαση\s+δεδομεν\w*|βασεων\s+δεδομεν\w*|vasewn\s+dedomenwn|vaseis\s+dedomenwn|sql|analytics)\b"),
        re.compile(r"\b(?:βαση\s+δεδομεν\w*|βασεων\s+δεδομεν\w*|sql|analytics|database)\b"),
    ),
)

# ONLY generic technical identifier patterns (ZERO benchmark-specific entity names!)
_GENERIC_TECH_ENTITY_RE = re.compile(
    r"(?<![\w.-])(?:"
    r"gpt-[0-9a-z.-]+|gemini(?:-[0-9a-z.-]+)?|claude(?:-[0-9a-z.-]+)?|"
    r"[A-Z]{2,}-\d+|[a-z0-9]+(?:_[a-z0-9]+){2,}"
    r")(?![\w.-])",
    re.I,
)


def extract_explicit_query_channels(query: str) -> frozenset[str]:
    words = folded_tokens(query)
    found: Set[str] = set()
    for w in words:
        if w in MESSAGING_CHANNELS:
            found.add(w)
        elif w in _GREEK_PHONETIC_CHANNEL_MAP:
            found.add(_GREEK_PHONETIC_CHANNEL_MAP[w])
    if _DESKTOP_QUERY_CHANNEL_RE.search(" ".join(words)):
        found.add("desktop")
    return frozenset(found)


def fact_applicable_channel(fact: Dict[str, Any]) -> Tuple[Optional[str], str]:
    """Return (channel, attestation_source): never reads origin_channel!"""
    explicit = (fact.get("applicable_channel") or "").strip().lower()
    text = fold_greek(fact.get("content") or "")
    text_channels: Set[str] = set()
    for pat in _CHANNEL_NOUN_PATTERNS:
        for m in pat.finditer(text):
            ch = m.group(1).lower()
            if ch in APPLICABLE_CHANNELS:
                text_channels.add(ch)
    for m in _MESSAGING_PREP_PATTERN.finditer(text):
        ch = m.group(1).lower()
        if ch in MESSAGING_CHANNELS:
            text_channels.add(ch)

    if explicit in APPLICABLE_CHANNELS:
        src = "text_and_field" if explicit in text_channels else "metadata_only"
        return explicit, src
    if text_channels:
        return next(iter(sorted(text_channels))), "text_attested"
    return None, "none"


def check_channel_compat(
    query: str,
    fact: Dict[str, Any],
    *,
    verified_session_channel: Optional[str],
) -> Tuple[bool, str]:
    """Secondary read-side channel gate complementing authz.sql_retrieval_filter.

    Primary transport authorization is enforced in SQL by ``authz.sql_retrieval_filter``
    using ``applicable_channel`` (while ``origin_channel`` remains provenance-only and
    ``owner-links.json`` binds authorized cross-channel owner identity). This gate adds
    defense-in-depth for ``text_attested`` facts, explicit channel mentions, and deictic cues.
    """
    fact_ch, src = fact_applicable_channel(fact)
    if not fact_ch:
        return True, ""

    explicit_q = extract_explicit_query_channels(query)
    if explicit_q:
        return (True, "") if fact_ch in explicit_q else (False, "channel_mismatch_explicit")

    has_deictic = bool(DEICTIC_CHANNEL_CUE_RE.search(" ".join(folded_tokens(query))))
    if has_deictic:
        if verified_session_channel is None:
            return False, "channel_unverified_or_absent"
        if verified_session_channel != fact_ch:
            return False, "channel_mismatch_session"
        return True, ""

    if src == "metadata_only" and verified_session_channel != fact_ch:
        return False, "channel_metadata_unlabeled_in_text"
    return True, ""


def _entity_variants(entity: str, alias_map: Optional[Dict[str, Set[str]]] = None) -> Set[str]:
    fe = fold_greek(entity or "").strip()
    if not fe:
        return set()
    out = {fe}
    if alias_map and fe in alias_map:
        out.update(alias_map[fe])
    return out


def _entities_match(
    query_entity: str,
    fact: Dict[str, Any],
    *,
    alias_map: Optional[Dict[str, Set[str]]] = None,
) -> bool:
    f_ent = fold_greek(fact.get("entity") or "")
    f_content = fact.get("content_folded") or fold_greek(fact.get("content") or "")
    f_stems = greek_stems(f_ent) | greek_stems(f_content)
    variants = _entity_variants(query_entity, alias_map=alias_map)
    for cand in variants:
        # Compare whole words/stems, not substrings: the stem of Νικόλαος
        # is also a prefix of the unrelated name Νικολάτος.
        c_toks = folded_tokens(cand)
        if c_toks and all((greek_stem(t) in f_stems or t in f_stems) for t in c_toks):
            return True
    return False


def _extract_query_entities(
    query: str,
    extra_entities: Optional[Set[str]] = None,
    alias_map: Optional[Dict[str, Set[str]]] = None,
) -> Set[str]:
    out: Set[str] = set()
    for m in _GENERIC_TECH_ENTITY_RE.finditer(query or ""):
        val = fold_greek(m.group(0)).strip()
        if val and val not in APPLICABLE_CHANNELS:
            out.add(val)

    if extra_entities:
        q_folded = " ".join(folded_tokens(query))
        q_stems = greek_stems(query)
        candidates = set(extra_entities)
        if alias_map:
            for k in alias_map:
                candidates.add(k)
        for ent in candidates:
            e = fold_greek(ent).strip()
            if len(e) < 3 or e in APPLICABLE_CHANNELS:
                continue
            if re.search(rf"(?<!\w){re.escape(e)}(?!\w)", q_folded):
                out.add(e)
                continue
            # Greek inflection match: e.g. stored "Νικόλαος", query has "Νικολάου" / "Νικόλαο"
            e_toks = folded_tokens(e)
            if e_toks and all(
                (t in q_stems or (len(t) >= 5 and not t.isascii() and greek_stem(t) in q_stems))
                for t in e_toks
            ):
                out.add(e)
    return out


def _check_precision_with_signals(
    query: str,
    fact: Dict[str, Any],
    *,
    normalized_query: Optional[str] = None,
    extra_entities: Optional[Set[str]] = None,
    alias_map: Optional[Dict[str, Set[str]]] = None,
    bridge_entity: Optional[str] = None,
    anchor_content_low: str = "",
    now: Optional[datetime] = None,
    date_order: Optional[str] = None,
) -> Tuple[bool, str, List[str]]:
    """Verify exact strong IDs, entity/inflection/alias, requested attribute/domain, and return fired signals."""
    q_ref = normalized_query or normalize_greeklish_query(query)
    q_folded = " ".join(folded_tokens(q_ref))
    # Some cues (e.g. "zoni oras") are recognized in Greeklish but can be
    # only partially transliterated by the normalization heuristics.
    q_raw_folded = " ".join(folded_tokens(query))
    c_folded = fact.get("content_folded") or fold_greek(fact.get("content") or "")
    c_toks = " ".join(folded_tokens(c_folded))
    fired_signals: List[str] = []

    # 1. Exact IDs / paths / slugs
    c_low = (fact.get("content") or "").lower()
    a_low = (anchor_content_low or "").lower()
    sids = extract_strong_ids(query)
    for sid in sids:
        if sid not in c_low and not (bridge_entity and sid in a_low):
            return False, "missing_exact_identifier", fired_signals
    if sids:
        fired_signals.append("exact_id")

    # 2. Entity / inflection / alias check
    if bridge_entity:
        if not _entities_match(bridge_entity, fact, alias_map=alias_map):
            return False, "missing_bridge_entity", fired_signals
        fired_signals.append("entity_match")
    else:
        q_ents = _extract_query_entities(q_ref, extra_entities=extra_entities, alias_map=alias_map)
        if q_ents:
            if not any(_entities_match(qe, fact, alias_map=alias_map) for qe in q_ents):
                return False, "missing_query_entity", fired_signals
            fired_signals.append("entity_match")

    # 3. Historical or ambiguous-date query abstention in automatic prefetch (explicit history goes through astakos_history)
    if _is_historical_query(query, q_ref, now=now, date_order=date_order):
        return False, "historical_query_abstained_in_prefetch", fired_signals
    if _has_ambiguous_date_query(query, q_ref, now=now, date_order=date_order):
        return False, "ambiguous_date_abstained_in_prefetch", fired_signals

    # 4. Requested attribute family check
    f_attr = fold_greek(fact.get("attribute") or "")
    matched_attr = False
    for fam_name, q_pat, c_pat, structured_names in ATTRIBUTE_FAMILIES:
        if q_pat.search(q_folded) or q_pat.search(q_raw_folded):
            if not (c_pat.search(c_toks) or f_attr in structured_names):
                return False, f"missing_requested_attribute:{fam_name}", fired_signals
            matched_attr = True
    if matched_attr:
        fired_signals.append("attribute_match")

    # 5. Closed functional domain check
    f_dom = fold_greek(fact.get("domain") or "")
    matched_dom = False
    for dom_name, q_pat, c_pat in DOMAIN_USE_CASES:
        if q_pat.search(q_folded) or q_pat.search(q_raw_folded):
            if not (c_pat.search(c_toks) or dom_name in f_dom):
                return False, f"missing_requested_domain:{dom_name}", fired_signals
            matched_dom = True
    if matched_dom:
        fired_signals.append("domain_match")

    return True, "", fired_signals


def check_precision(
    query: str,
    fact: Dict[str, Any],
    *,
    normalized_query: Optional[str] = None,
    extra_entities: Optional[Set[str]] = None,
    alias_map: Optional[Dict[str, Set[str]]] = None,
    bridge_entity: Optional[str] = None,
    anchor_content_low: str = "",
    now: Optional[datetime] = None,
    date_order: Optional[str] = None,
) -> Tuple[bool, str]:
    """Verify exact strong IDs, entity/inflection/alias, requested attribute/domain, and historical polarity."""
    ok, reason, _ = _check_precision_with_signals(
        query,
        fact,
        normalized_query=normalized_query,
        extra_entities=extra_entities,
        alias_map=alias_map,
        bridge_entity=bridge_entity,
        anchor_content_low=anchor_content_low,
        now=now,
        date_order=date_order,
    )
    return ok, reason


_LITERAL_VALUE_RE = re.compile(r"\b\d+(?:[:./-]\d+)*\b")


def _literal_value_tokens(text: str) -> Set[str]:
    low = (text or "").lower()
    return set(_LITERAL_VALUE_RE.findall(low)) | set(extract_strong_ids(text or ""))


def _content_stems(text: str) -> Set[str]:
    return {t for t in greek_stems(text or "") if len(t) >= 3 and t not in _OVERLAP_STOPWORDS}


def _dedup_eligible(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Canonical identity/lifecycle guard: never merge distinct episodes, structured values, or scopes."""
    if _is_episode(a.get("memory_type"), str(a.get("relation_type") or "")):
        return False
    if _is_episode(b.get("memory_type"), str(b.get("relation_type") or "")):
        return False
    if not _structured_equal(a.get("structured_value"), b.get("structured_value")):
        return False
    vis_a = normalize_visibility(a.get("visibility"), a.get("scope"))
    vis_b = normalize_visibility(b.get("visibility"), b.get("scope"))
    if vis_a != vis_b:
        return False
    if str(a.get("owner_user_id") or "").strip() != str(b.get("owner_user_id") or "").strip():
        return False
    if vis_a == "session" and str(a.get("session_id") or "").strip() != str(b.get("session_id") or "").strip():
        return False
    if (a.get("applicable_channel") or "").strip().lower() != (b.get("applicable_channel") or "").strip().lower():
        return False
    if (a.get("valid_until") or "").strip() != (b.get("valid_until") or "").strip():
        return False
    e1 = str(a.get("entity_id") or fold_greek(a.get("entity") or "")).strip()
    e2 = str(b.get("entity_id") or fold_greek(b.get("entity") or "")).strip()
    if e1 and e2 and e1 != e2:
        return False
    return True


def _query_requests_attribute_or_domain(query_folded: str) -> bool:
    for _, q_pat, _, _ in ATTRIBUTE_FAMILIES:
        if q_pat.search(query_folded):
            return True
    for _, q_pat, _ in DOMAIN_USE_CASES:
        if q_pat.search(query_folded):
            return True
    return False


def select_prefetch_facts(
    query: str,
    candidates: Iterable[Dict[str, Any]],
    *,
    ctx: Optional[AccessContext] = None,
    verified_session_channel: Optional[str],
    normalized_query: Optional[str] = None,
    extra_entities: Optional[Set[str]] = None,
    alias_map: Optional[Dict[str, Set[str]]] = None,
    min_dense: float = 0.36,
    limit: int = 5,
    max_bridge_targets: Optional[int] = None,
    trace_collector: Any = None,
    now: Optional[datetime] = None,
    date_order: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]]]:
    """Authorize, filter channel/precision/confidence + structured 1-hop bridges, and dedup top-5."""
    import time as _time
    _t_gate = _time.perf_counter() if trace_collector is not None else 0.0
    cand_list = list(candidates)
    direct_cands = [c for c in cand_list if not c.get("_bridge_via")]
    bridge_cands = [c for c in cand_list if c.get("_bridge_via")]
    by_id = {c["id"]: c for c in direct_cands}

    kept: List[Dict[str, Any]] = []
    kept_ids: Set[str] = set()
    rejected: List[Tuple[str, str]] = []
    direct_rejected: List[Tuple[str, str]] = []
    bridge_rejected: List[Tuple[str, str]] = []
    accepted_bridge_paths: List[Tuple[str, str, bool, bool]] = []
    q_norm = normalized_query or normalize_greeklish_query(query)
    q_folded = " ".join(folded_tokens(q_norm))
    q_stems = greek_stems(q_norm)
    q_ents = _extract_query_entities(q_norm, extra_entities=extra_entities, alias_map=alias_map)

    for fact in direct_cands:
        if ctx is not None:
            ok_auth, auth_reason = can_read_fact(ctx, fact)
            if not ok_auth:
                reason_s = f"authz:{auth_reason}"
                rejected.append((fact["id"], reason_s))
                direct_rejected.append((fact["id"], reason_s))
                continue

        ok_ch, reason_ch = check_channel_compat(
            query, fact, verified_session_channel=verified_session_channel
        )
        if not ok_ch:
            reason_s = f"channel:{reason_ch}"
            rejected.append((fact["id"], reason_s))
            direct_rejected.append((fact["id"], reason_s))
            continue

        ok_prec, reason_prec, prec_signals = _check_precision_with_signals(
            query, fact, normalized_query=q_norm, extra_entities=extra_entities, alias_map=alias_map,
            now=now, date_order=date_order,
        )
        if not ok_prec:
            reason_s = f"precision:{reason_prec}"
            rejected.append((fact["id"], reason_s))
            direct_rejected.append((fact["id"], reason_s))
            continue

        dense = float(fact.get("dense_score") or 0.0)
        exact = int(fact.get("exact_id_hits") or 0)
        fts_rk = fact.get("fts_rank")
        c_stems = _content_stems(fact.get("content") or "")
        overlap = len({t for t in q_stems if len(t) >= 3 and t not in _OVERLAP_STOPWORDS} & c_stems)

        if exact == 0 and dense < min_dense and not (fts_rk is not None and overlap >= 2):
            reason_s = f"below_confidence_floor(dense={dense:.3f})"
            rejected.append((fact["id"], reason_s))
            direct_rejected.append((fact["id"], reason_s))
            continue

        irr_cnt = int(fact.get("_feedback_irrelevant_count") or 0)
        hlp_cnt = int(fact.get("_feedback_helpful_count") or 0)
        has_clean_kept = any(int(k.get("_feedback_irrelevant_count") or 0) == 0 for k in kept)
        if exact == 0 and irr_cnt >= 2 and hlp_cnt < irr_cnt and (dense < 0.65 or has_clean_kept):
            reason_s = "feedback_irrelevant_suppressed"
            rejected.append((fact["id"], reason_s))
            direct_rejected.append((fact["id"], reason_s))
            continue

        if trace_collector is not None and hasattr(trace_collector, "add_candidate_signal"):
            for sig in prec_signals:
                trace_collector.add_candidate_signal(fact["id"], sig)
        kept.append(fact)
        kept_ids.add(fact["id"])

    direct_kept_count = len(kept)

    # Structured 1-hop relationship bridges
    has_attr_or_dom = _query_requests_attribute_or_domain(q_folded) or _query_requests_attribute_or_domain(
        " ".join(folded_tokens(query))
    )
    if bridge_cands and not _should_abstain_temporal_prefetch(query, q_norm, now=now, date_order=date_order):
        # Rank valid bridges by (rel_confidence + bridge target dense_score)
        ranked_bridges = sorted(
            bridge_cands,
            key=lambda b: -(float(b.get("_bridge_rel_confidence") or 0.8) * 0.4 + float(b.get("dense_score") or 0.0)),
        )
        per_anchor_cap = (
            max_bridge_targets
            if max_bridge_targets is not None
            else (1 if (not has_attr_or_dom and direct_kept_count > 0) else 2)
        )
        total_bridge_cap = (
            max_bridge_targets
            if max_bridge_targets is not None
            else (per_anchor_cap if (has_attr_or_dom or direct_kept_count == 0) else max(2, per_anchor_cap))
        )
        per_anchor_added: Dict[str, int] = {}
        total_bridges_added = 0
        for bf in ranked_bridges:
            anchor = by_id.get(bf["_bridge_via"])
            if anchor is None:
                rejected.append((bf["id"], "bridge:missing_anchor"))
                bridge_rejected.append((bf["id"], "bridge:missing_anchor"))
                continue
            if ctx is not None:
                ok_aa, r_aa = can_read_fact(ctx, anchor)
                ok_ba, r_ba = can_read_fact(ctx, bf)
                if not ok_aa or not ok_ba:
                    reason_s = f"bridge_authz:{r_aa or r_ba}"
                    rejected.append((bf["id"], reason_s))
                    bridge_rejected.append((bf["id"], reason_s))
                    continue

            ok_a_ch, reason_a_ch = check_channel_compat(
                query, anchor, verified_session_channel=verified_session_channel
            )
            if not ok_a_ch:
                reason_s = f"bridge_anchor_channel:{reason_a_ch}"
                rejected.append((bf["id"], reason_s))
                bridge_rejected.append((bf["id"], reason_s))
                continue

            a_exact = int(anchor.get("exact_id_hits") or 0)
            a_dense = float(anchor.get("dense_score") or 0.0)
            a_fts = anchor.get("fts_rank")
            a_low = (anchor.get("content") or "").lower()
            sids = extract_strong_ids(query)
            if sids and not all(sid in a_low or sid in (bf.get("content") or "").lower() for sid in sids):
                rejected.append((bf["id"], "bridge_anchor_missing_exact_id"))
                bridge_rejected.append((bf["id"], "bridge_anchor_missing_exact_id"))
                continue
            if q_ents:
                if not any(_entities_match(qe, anchor, alias_map=alias_map) for qe in q_ents):
                    rejected.append((bf["id"], "bridge_anchor_entity_mismatch"))
                    bridge_rejected.append((bf["id"], "bridge_anchor_entity_mismatch"))
                    continue
            elif a_exact == 0 and a_dense < min_dense and a_fts is None:
                rejected.append((bf["id"], "bridge_anchor_low_confidence"))
                bridge_rejected.append((bf["id"], "bridge_anchor_low_confidence"))
                continue

            ok_b_ch, reason_b_ch = check_channel_compat(
                query, bf, verified_session_channel=verified_session_channel
            )
            if not ok_b_ch:
                reason_s = f"bridge_channel:{reason_b_ch}"
                rejected.append((bf["id"], reason_s))
                bridge_rejected.append((bf["id"], reason_s))
                continue

            ok_b_prec, reason_b_prec, b_prec_signals = _check_precision_with_signals(
                query,
                bf,
                normalized_query=q_norm,
                extra_entities=extra_entities,
                alias_map=alias_map,
                bridge_entity=bf["_bridge_entity"],
                anchor_content_low=a_low,
                now=now,
                date_order=date_order,
            )
            if not ok_b_prec:
                reason_s = f"bridge_precision:{reason_b_prec}"
                rejected.append((bf["id"], reason_s))
                bridge_rejected.append((bf["id"], reason_s))
                continue

            b_dense = float(bf.get("dense_score") or 0.0)
            b_stems = _content_stems(bf.get("content") or "")
            b_overlap = len({t for t in q_stems if len(t) >= 3 and t not in _OVERLAP_STOPWORDS} & b_stems)
            if not (has_attr_or_dom or b_dense >= min_dense or (bf.get("fts_rank") is not None and b_overlap >= 2)):
                rejected.append((bf["id"], "bridge_no_attribute_or_confidence"))
                bridge_rejected.append((bf["id"], "bridge_no_attribute_or_confidence"))
                continue

            b_irr_cnt = int(bf.get("_feedback_irrelevant_count") or 0)
            b_hlp_cnt = int(bf.get("_feedback_helpful_count") or 0)
            if int(bf.get("exact_id_hits") or 0) == 0 and b_irr_cnt >= 2 and b_hlp_cnt < b_irr_cnt:
                rejected.append((bf["id"], "feedback_irrelevant_suppressed"))
                bridge_rejected.append((bf["id"], "feedback_irrelevant_suppressed"))
                continue

            anc_id_s = str(anchor["id"])
            anc_ent_key = str(anchor.get("entity_id") or fold_greek(anchor.get("entity") or "") or anc_id_s)
            if bf["id"] not in kept_ids and (
                per_anchor_added.get(anc_ent_key, 0) >= per_anchor_cap
                or total_bridges_added >= total_bridge_cap
            ):
                rejected.append((bf["id"], "bridge_fanout_cutoff"))
                bridge_rejected.append((bf["id"], "bridge_fanout_cutoff"))
                continue

            added_anchor = anchor["id"] not in kept_ids
            added_target = bf["id"] not in kept_ids
            if added_anchor:
                kept.append(anchor)
                kept_ids.add(anchor["id"])
            if added_target:
                kept.append(bf)
                kept_ids.add(bf["id"])
                per_anchor_added[anc_ent_key] = per_anchor_added.get(anc_ent_key, 0) + 1
                total_bridges_added += 1
            if trace_collector is not None and hasattr(trace_collector, "add_candidate_signal"):
                for sig in b_prec_signals:
                    trace_collector.add_candidate_signal(bf["id"], sig)
                trace_collector.add_candidate_signal(bf["id"], "relationship_1hop")
            accepted_bridge_paths.append((anc_id_s, str(bf["id"]), added_anchor, added_target))

    # Canonical-guarded multilingual deduplication & subsumption across kept facts
    protected_anchor_ids: Set[str] = {str(f.get("_bridge_via")) for f in kept if f.get("_bridge_via")}
    deduped: List[Dict[str, Any]] = []
    dedup_meta: List[Tuple[Set[str], Set[str], Set[str], bool, frozenset[str]]] = []
    dedup_rejs: List[Tuple[str, str]] = []
    for fact in kept:
        toks = set(folded_tokens(fact.get("content") or ""))
        if not toks:
            continue
        stems = _content_stems(fact.get("content") or "")
        lits = _literal_value_tokens(fact.get("content") or "")
        cmp_sigs = extract_comparison_signals(fact.get("content") or "")
        f_neg = bool(cmp_sigs["negated"])
        f_wk = cmp_sigs["weekdays"]
        f_slot = str(fact.get("slot_key") or "").strip()
        dup_reason: Optional[str] = None
        replace_idx: Optional[int] = None

        for idx, existing in enumerate(deduped):
            if not _dedup_eligible(fact, existing):
                continue
            ex_toks, ex_stems, ex_lits, ex_neg, ex_wk = dedup_meta[idx]
            ex_slot = str(existing.get("slot_key") or "").strip()
            f_mtype = str(fact.get("memory_type") or "fact").strip().lower()
            ex_mtype = str(existing.get("memory_type") or "fact").strip().lower()
            if (
                f_slot
                and ex_slot
                and f_slot == ex_slot
                and f_mtype not in _MULTI_VALUE_TYPES
                and ex_mtype not in _MULTI_VALUE_TYPES
            ):
                dup_reason = "dedup_canonical_slot"
                break
            if f_neg != ex_neg:
                continue
            raw_union = max(len(toks | ex_toks), 1)
            if len(toks & ex_toks) / raw_union >= 0.72 and lits == ex_lits and f_wk == ex_wk:
                dup_reason = "dedup_jaccard"
                break
            if stems and ex_stems:
                stem_union = max(len(stems | ex_stems), 1)
                if len(stems & ex_stems) / stem_union >= 0.72 and lits == ex_lits and f_wk == ex_wk:
                    dup_reason = "dedup_stem_overlap"
                    break
                inter_len = len(stems & ex_stems)
                if len(stems) >= 3 and len(ex_stems) > len(stems) and (inter_len / len(stems)) >= 0.90 and lits <= ex_lits and f_wk <= ex_wk:
                    if str(fact["id"]) not in protected_anchor_ids:
                        dup_reason = "dedup_subsumed"
                        break
                if len(ex_stems) >= 3 and len(stems) > len(ex_stems) and (inter_len / len(ex_stems)) >= 0.90 and ex_lits <= lits and ex_wk <= f_wk:
                    if str(existing["id"]) not in protected_anchor_ids:
                        replace_idx = idx
                        break

        if dup_reason is not None:
            dedup_rejs.append((str(fact["id"]), dup_reason))
            continue
        if replace_idx is not None:
            old_fact = deduped[replace_idx]
            dedup_rejs.append((str(old_fact["id"]), "dedup_subsumed"))
            deduped[replace_idx] = fact
            dedup_meta[replace_idx] = (toks, stems, lits, f_neg, f_wk)
            continue
        deduped.append(fact)
        dedup_meta.append((toks, stems, lits, f_neg, f_wk))

    if len(deduped) > limit:
        for extra in deduped[limit:]:
            dedup_rejs.append((str(extra["id"]), "limit_cutoff"))
        deduped = deduped[:limit]
    if trace_collector is not None:
        for fid_d, r_d in dedup_rejs:
            trace_collector.record_rejection(fid_d, r_d, stage="gate_select")

    if trace_collector is not None:
        deduped_ids = {str(f["id"]) for f in deduped}
        deduped_bridge_pairs = {
            (str(f.get("_bridge_via")), str(f["id"]))
            for f in deduped
            if f.get("_bridge_via")
        }
        final_selected_paths: List[Tuple[str, str]] = []
        rescued_fact_ids: Set[str] = set()
        for anc_id, tgt_id, added_anchor, added_target in accepted_bridge_paths:
            target_survived_via_bridge = added_target and (anc_id, tgt_id) in deduped_bridge_pairs
            anchor_survived_via_bridge = added_anchor and anc_id in deduped_ids and tgt_id in deduped_ids
            if target_survived_via_bridge or anchor_survived_via_bridge:
                final_selected_paths.append((anc_id, tgt_id))
                if anchor_survived_via_bridge:
                    rescued_fact_ids.add(anc_id)
                if target_survived_via_bridge:
                    rescued_fact_ids.add(tgt_id)
        for fid, reason in direct_rejected:
            if str(fid) in rescued_fact_ids:
                if hasattr(trace_collector, "add_candidate_signal"):
                    trace_collector.add_candidate_signal(fid, "bridge_anchor_rescued")
                trace_collector.record_rejection(
                    fid, reason, stage="direct_rescued_by_bridge", rescued=True
                )
            else:
                trace_collector.record_rejection(
                    fid, reason, stage="gate_select", rescued=False
                )
        for fid, reason in bridge_rejected:
            trace_collector.record_rejection(
                fid, reason, stage="gate_select", rescued=False
            )
        if final_selected_paths:
            trace_collector.mark_selected_bridge_paths(final_selected_paths)
        trace_collector.set_stage_timing("gate_select_ms", (_time.perf_counter() - _t_gate) * 1000.0)

    return deduped, rejected

def select_bounded_anchors(
    query: str,
    candidates: Iterable[Dict[str, Any]],
    *,
    normalized_query: Optional[str] = None,
    extra_entities: Optional[Set[str]] = None,
    alias_map: Optional[Dict[str, Set[str]]] = None,
    now: Optional[datetime] = None,
    date_order: Optional[str] = None,
) -> List[str]:
    """Choose a unique named root before bounded relationship traversal.

    Semantic ranking alone can put terminal attribute facts before the root.
    Do not traverse roots that the question did not identify.
    """
    q_norm = normalized_query or normalize_greeklish_query(query)
    if _should_abstain_temporal_prefetch(query, q_norm, now=now, date_order=date_order):
        return []
    q_ents = _extract_query_entities(q_norm, extra_entities=extra_entities, alias_map=alias_map)
    if not q_ents:
        return []
    roots: Dict[str, str] = {}
    for fact in candidates:
        entity = fact.get("entity") or ""
        root = fact.get("entity_id") or fold_greek(entity)
        if not root or root in roots:
            continue
        if not any(_entities_match(qe, {"entity": entity}, alias_map=alias_map) for qe in q_ents):
            continue
        if not (float(fact.get("dense_score") or 0) >= 0.30
                or fact.get("fts_rank") is not None
                or int(fact.get("exact_id_hits") or 0) > 0):
            continue
        roots[root] = fact["id"]
        if len(roots) > 1:
            return []
    # Do not silently choose between multiple named roots.
    return list(roots.values()) if len(roots) == 1 else []


def select_bounded_facts(
    query: str,
    paths: Iterable[Dict[str, Any]],
    *,
    ctx: AccessContext,
    normalized_query: Optional[str] = None,
    extra_entities: Optional[Set[str]] = None,
    alias_map: Optional[Dict[str, Set[str]]] = None,
    min_dense: float = 0.36,
    limit: int = 5,
    abstain_on_ambiguity: bool = False,
    trace_collector: Any = None,
    trace_stage: str = "bounded",
    now: Optional[datetime] = None,
    date_order: Optional[str] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Select one complete, unambiguous evidence chain or abstain.

    This is a fallback, not an alternative ranking of existing direct hits.
    The original query must identify the root entity, not just mention it
    somewhere in an unrelated anchor's text.
    """
    q_norm = normalized_query or normalize_greeklish_query(query)
    q_folded = " ".join(folded_tokens(q_norm))
    if _should_abstain_temporal_prefetch(query, q_norm, now=now, date_order=date_order):
        return []
    q_ents = _extract_query_entities(q_norm, extra_entities=extra_entities, alias_map=alias_map)
    if not q_ents:
        return []
    has_attr_or_dom = _query_requests_attribute_or_domain(q_folded) or _query_requests_attribute_or_domain(
        " ".join(folded_tokens(query))
    )
    accepted: Dict[str, Tuple[Tuple[float, Tuple[str, ...], Tuple[str, ...]], List[Dict[str, Any]], List[Tuple[str, int, str, str]]]] = {}
    roots: Set[str] = set()
    path_list = list(paths)
    if trace_collector is not None and not path_list:
        trace_collector.record_rejection("", "bounded_no_paths", stage=trace_stage)
    for path_idx, path in enumerate(path_list):
        anchor, target = path["anchor"], path["target"]
        if not any(_entities_match(qe, {"entity": anchor.get("entity")}, alias_map=alias_map) for qe in q_ents):
            continue
        if not can_read_fact(ctx, anchor)[0] or not check_channel_compat(
            query, anchor, verified_session_channel=ctx.verified_channel
        )[0]:
            continue
        chain = []
        seen = set()
        for fact in [*path["evidence"], target]:
            if fact["id"] not in seen:
                chain.append(fact)
                seen.add(fact["id"])
        if len(chain) > limit or any(
            not can_read_fact(ctx, f)[0] or not check_channel_compat(
                query, f, verified_session_channel=ctx.verified_channel
            )[0] for f in chain
        ):
            continue
        ok_prec, reason_prec, prec_signals = _check_precision_with_signals(
            query, target, normalized_query=q_norm, extra_entities=extra_entities,
            alias_map=alias_map, bridge_entity=path["entity"],
            anchor_content_low=" ".join(f["content"] for f in chain[:-1]),
            now=now,
            date_order=date_order,
        )
        if not ok_prec:
            if trace_collector is not None:
                trace_collector.record_rejection(target["id"], f"precision:{reason_prec}", stage=trace_stage)
            continue
        dense = float(target.get("dense_score") or 0)
        if not has_attr_or_dom and dense < min_dense:
            if trace_collector is not None:
                trace_collector.record_rejection(target["id"], "bounded_low_confidence", stage=trace_stage)
            continue
        t_irr = int(target.get("_feedback_irrelevant_count") or 0)
        t_hlp = int(target.get("_feedback_helpful_count") or 0)
        if int(target.get("exact_id_hits") or 0) == 0 and t_irr >= 2 and t_hlp < t_irr:
            if trace_collector is not None:
                trace_collector.record_rejection(target["id"], "feedback_irrelevant_suppressed", stage=trace_stage)
            continue
        roots.add(anchor.get("entity_id") or fold_greek(anchor.get("entity") or ""))
        score = dense + 0.4 * float(path["confidence"])
        edge_keys = (
            list(getattr(trace_collector, "bounded_path_edge_keys", {}).get((str(trace_stage or "")[:32], path_idx)) or ())
            if trace_collector is not None
            else []
        )
        ordered_rel_ids = tuple(k[0] for k in edge_keys)
        rank_key = (-score, tuple(f["id"] for f in chain), ordered_rel_ids)
        old = accepted.get(target["id"])
        if old is None or rank_key < old[0]:
            accepted[target["id"]] = (rank_key, chain, edge_keys)
    if len(accepted) > 1 or len(roots) > 1:
        if trace_collector is not None:
            trace_collector.record_rejection("", "bounded_ambiguous", stage=trace_stage)
        return None if abstain_on_ambiguity else []
    if not accepted:
        return []
    _, chosen_chain, chosen_edge_keys = next(iter(accepted.values()))
    if trace_collector is not None:
        if chosen_edge_keys:
            trace_collector.mark_selected_edge_keys(chosen_edge_keys, stage=trace_stage)
        if hasattr(trace_collector, "add_candidate_signal") and chosen_chain:
            for ch_fact in chosen_chain:
                trace_collector.add_candidate_signal(ch_fact["id"], trace_stage)
    return chosen_chain
