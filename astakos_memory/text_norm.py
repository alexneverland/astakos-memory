"""Text normalization, Greek inflection stems, Greeklish token resolution, and secret protection."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

_GREEK_RANGE_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")
_LATIN_WORD_RE = re.compile(r"[a-zA-Z]{2,}")
_WORD_RE = re.compile(r"[^\W_]+")
_GREEK_TOKEN_RE = re.compile(r"[Α-Ωα-ωΆ-Ώά-ώϊϋΐΰ]{3,}")

STRONG_ID_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b[A-Z]{2,}-\d+\b"),
    re.compile(r"[A-Za-z]:\\[^\s;?!]+"),
    re.compile(r"https?://[^\s;?!]+"),
    re.compile(r"\b[a-z0-9]+_[a-z0-9_]+\b"),
)

# Technical patterns (case-insensitive) separated from case-sensitive Proper Nouns
# so ordinary lowercase Greeklish words like 'pote' or 'podosfairo' are NEVER protected.
_PROTECTED_TECH_RE = re.compile(
    r"(?:https?://[^\s;?!]+|"
    r"[A-Za-z]:\\[^\s;?!]+|"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"\b[A-Z]{2,}-\d+\b|"
    r"\b[a-z0-9]+(?:_[a-z0-9]+)+\b|"
    r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)+\b|"
    r"\b(?:gpt|gemini|claude|openai|codex|antigravity|hermes|telegram|whatsapp|desktop|discord|slack|signal|"
    r"chrome|chromium|playwright|firefox|ollama|fastembed|onnx|sqlite|chroma|chromadb|sqlite-vec|"
    r"synology|duplicati|restic|borg|nginx|docker|windows|linux|ubuntu|python|wireguard|ssh|backup|folder|"
    r"fallback|server|reverse|proxy|timeout|ttl|port|ticket|logs|service|model|channel|session|container|search|"
    r"backup|default|medium|low|high|reasoning|endpoint|metrics|folder|auto-reload|webhook|yaml|json|csv)"
    r"(?:-[0-9a-z.-]+)?\b|"
    r"\bcom\d+\b)",
    re.I,
)
_PROTECTED_PROPER_RE = re.compile(r"\b[A-Z][a-zA-Z0-9.-]{2,}\b")

# P0.7 Defense-in-depth secret patterns (API keys, OAuth/Bearer, JWT, SSH/WireGuard private keys,
# database credential URLs, passwords/PINs, Authorization headers, .env secret assignments).
_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("api_key", re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{18,}\b")),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{16,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{14,}\b")),
    ("aws_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("bearer_auth", re.compile(r"\b(?:Authorization\s*:\s*)?Bearer\s+[A-Za-z0-9._~+/=-]{16,}\b", re.I)),
    ("basic_auth", re.compile(r"\bAuthorization\s*:\s*Basic\s+[A-Za-z0-9+/=]{12,}\b", re.I)),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)")),
    ("ssh_private_marker", re.compile(r"\b(?:id_rsa|id_ed25519|openssh\s+private\s+key)\b.*?(?:AAAA|-----BEGIN)", re.I)),
    ("wireguard_private_key", re.compile(r"(?:\bPrivateKey\s*=\s*[A-Za-z0-9+/=_-]{16,}|\bwg-[a-z0-9_-]*-priv\b)", re.I)),
    ("db_credential_url", re.compile(r"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|https?)://[^/\s:@]{1,64}:[^/\s@]{2,128}@[^\s]+", re.I)),
    ("env_secret_assign", re.compile(r"\b(?:[A-Z][A-Z0-9_]*_)?(?:API_KEY|SECRET_KEY|ACCESS_TOKEN|REFRESH_TOKEN|CLIENT_SECRET|PRIVATE_KEY|PASSWORD|AUTH_TOKEN)\s*[:=]\s*[^\s,;'\"]{6,}")),
    ("password_or_pin", re.compile(r"(?:\b(?:password|passwd|pwd|κωδικ[οό][ςσ]?|passphrase|pin)(?:\s+(?:προσβασης|πρόσβασης|μου|του|της|τησ|μας))?\s*(?:(?:ειναι|είναι|is)\s*[:=]?|[:=])\s*['\"]?[^\s,;'\"]{4,}['\"]?)", re.I)),
    ("oauth_token_kv", re.compile(r"\b(?:oauth|access|refresh|session)_token\s*[:=]\s*['\"]?[A-Za-z0-9._~+/=-]{12,}", re.I)),
)

_TRIVIAL_EL_EN_RE = re.compile(
    r"^(?:ναι|οχι|όχι|οκ|ενταξει|εντάξει|ευχαριστω|ευχαριστώ|καλημερα|καλημέρα|καλησπερα|καλησπέρα|γεια|"
    r"μπραβο|μπράβο|τελεια|τέλεια|συνεχισε|συνέχισε|προχωρα|προχώρα|εγινε|έγινε|"
    r"yes|no|ok|okay|sure|thanks|thank you|hi|hey|hello|done|cool|great|next|lgtm|k)"
    r"[\s!?.:;,'\"~…()\[\]]*$",
    re.IGNORECASE,
)

_TRIVIAL_SMALLTALK_RE = re.compile(
    r"^(?:καλημερα|καλησπερα|καληνυχτα|γεια(?:\s+σου|\s+σασ)?|hi|hello|hey)"
    r"(?:[\s,]+(?:φιλε|ρε|παιδια|hermes|ερμη))*"
    r"(?:[\s,]+(?:πωσ\s+παμε|τι\s+κανει[σς]|τι\s+νεα|καλα\s+εισαι|how\s+are\s+you)(?:\s+(?:σημερα|today))?)?"
    r"[\s!?.:;,'\"~…()\[\]]*$",
    re.IGNORECASE,
)

_SHORT_CONFIRMATION_RE = re.compile(
    r"^(?:ναι(?:\s+(?:ετσι|αυτο|προχωρα|αποθηκευσε\s+το|συμφωνω))?|οκ|ενταξει|συμφωνω|εγινε|το\s+εκλεισα|"
    r"yes|yep|sure|ok|okay|agreed|confirmed|sounds\s+good|do\s+it|lock\s+it\s+in)[\s!?.:;,'\"~…()\[\]]*$",
    re.IGNORECASE,
)

_FORGET_INTENT_RE = re.compile(
    r"\b(?:ξεχνα|ξεχασε|διαγραψ\w*|σβησ\w*|ακυρωσ\w*|μην\s+θυμασαι|"
    r"forget|delete|remove|erase|drop\s+(?:that|this)\s+memory)\b",
    re.I,
)

_WEATHER_UTILITY_RE = re.compile(
    r"\b(?:τι\s+καιρο|καιροσ\s+σημερα|προγνωση\s+καιρου|weather\s+(?:today|forecast)|"
    r"ποια\s+ωρα\s+ειναι|what\s+time\s+is\s+it)\b"
)

_TOOL_OUTPUT_NOISE_RE = re.compile(
    r"^(?:Traceback \(most recent call last\):|\{[\"'](?:status|results|error)[\"']:|stdout:|stderr:)",
    re.IGNORECASE,
)

_GREEKLISH_MARKERS = frozenset(
    {
        "poio", "poia", "poios", "pos", "pws", "pote", "pou", "giati", "gt", "oti", "otan",
        "exw", "exo", "exei", "exoume", "eimai", "einai", "itan", "htan", "mporw", "mporei",
        "thelw", "thelo", "thelei", "kaneis", "kanei", "kanw", "edw", "edo", "auto", "afto",
        "auta", "afta", "mou", "sou", "mas", "sas", "tou", "tis", "ths", "ton", "tin", "thn",
        "gia", "apo", "se", "sto", "sth", "sthn", "stin", "sta", "ena", "mia", "enas",
        "tha", "na", "paei", "pame", "trexei", "trexi", "ergaleio", "arxeio", "arxeiou",
        "orio", "oroi", "montelo", "kanali", "porta", "morfi", "morfh", "kostos", "kostizei",
        "ekdosi", "ekdosh", "megisto", "nyxterino", "nixterino", "teleiwsei", "teleiosei",
        "teleiwnw", "exagwges", "anaforwn", "stelnontai", "akouei", "komvo", "karta",
        "grafikwn", "leitourgei", "kalimera", "euxaristw", "podosfairo", "sxoleio", "frontistirio",
        "kai", "alla",
    }
)

_GREEKLISH_KEEP_EN = frozenset(
    {
        "the", "and", "for", "with", "from", "this", "that", "what", "which", "when", "where", "how",
        "is", "are", "was", "were", "use", "used", "using", "fallback", "browser", "backend", "tools",
        "proxy", "reverse", "undervolt", "uploader", "webhook", "script", "cache", "timeout", "ttl",
        "port", "ticket", "logs", "service", "model", "channel", "session", "container", "search",
        "backup", "default", "medium", "low", "high", "reasoning", "endpoint", "metrics", "folder",
        "ssh", "tls", "cpu", "gpu", "ram", "api", "url", "path", "version", "cost", "fee", "price",
        "rate", "limit", "ubuntu", "retention", "schedule", "calendar", "email", "notes", "work", "home",
    }
)

_GREEKLISH_DIGRAPHS: Tuple[Tuple[str, str], ...] = (
    ("tch", "τσ"),
    ("th", "θ"),
    ("ch", "χ"),
    ("ps", "ψ"),
    ("ks", "ξ"),
    ("ou", "ου"),
    ("oi", "οι"),
    ("ai", "αι"),
    ("ei", "ει"),
    ("eu", "ευ"),
    ("au", "αυ"),
    ("mp", "μπ"),
    ("nt", "ντ"),
    ("gk", "γκ"),
    ("gg", "γγ"),
    ("ts", "τσ"),
    ("tz", "τζ"),
)

_GREEKLISH_CHARS: Dict[str, str] = {
    "a": "α", "b": "β", "c": "κ", "d": "δ", "e": "ε", "f": "φ", "g": "γ", "h": "η",
    "i": "ι", "j": "τζ", "k": "κ", "l": "λ", "m": "μ", "n": "ν", "o": "ο", "p": "π",
    "q": "κ", "r": "ρ", "s": "σ", "t": "τ", "u": "υ", "v": "β", "w": "ω", "x": "ξ",
    "y": "υ", "z": "ζ",
}

_GREEK_SUFFIXES: Tuple[str, ...] = (
    "ου", "ων", "οι", "εσ", "ασ", "ησ", "οσ", "ον", "α", "η", "ο", "υ", "ω", "σ",
)


def fold_greek(text: str) -> str:
    """Lowercase, strip combining accents, and fold final sigma (ς -> σ)."""
    decomposed = unicodedata.normalize("NFKD", (text or "").casefold())
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.replace("ς", "σ")


def _normalize_secret_field_name(name: str) -> str:
    return re.sub(r"[\s_-]+", "", fold_greek(name))


_SECRET_FIELD_NAMES = frozenset(map(_normalize_secret_field_name, (
    "password", "passwd", "pwd", "passphrase", "pin", "pin code", "access PIN", "device PIN", "unlock PIN",
    "κωδικός", "κωδικός πρόσβασης", "API key", "secret key", "client secret", "private key", "auth token",
    "access token", "refresh token", "session token", "OAuth token",
)))

_DAY_WORDS = (
    (re.compile(r"\b(?:προχτεσ|προχθεσ|proxtes|proxthes|day before yesterday)\b"), -2),
    (re.compile(r"(?<!day before )\b(?:χτεσ|χθεσ|xtes|xthes|yesterday)\b"), -1),
    (re.compile(r"\b(?:σημερα|simera|shmera|today)\b"), 0),
    (re.compile(r"(?<!day after )\b(?:αυριο|avrio|aurio|tomorrow)\b"), 1),
    (re.compile(r"\b(?:μεθαυριο|methavrio|methaurio|day after tomorrow)\b"), 2),
)
_DATE_ANCHOR = re.compile(
    r"(?<![\w/.-])(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}|\d{1,2}\.\d{1,2}\.\d{4})(?![\w/-]|\.[\w.])"
)
_RECURRING_EVENT_RE = re.compile(
    r"\b(?:"
    r"καθε\s+(?:δευτερα|τριτη|τεταρτη|πεμπτη|παρασκευη|σαββατο|κυριακ\w*|μερα|βδομαδα|εβδομαδα|μηνα|χρονο|πρωι|βραδυ|\d+)|"
    r"kathe\s+(?:deutera|devtera|triti|tetarti|pempti|paraskevi|paraskeui|savvato|kyriaki|kiriaki|mera|vdomada|evdomada|mina|xrono|prwi|vrady|\d+)|"
    r"every\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|day|week|month|year|morning|evening|\d+)|"
    r"weekly|daily|monthly|εβδομαδιαι\w*|καθημεριν\w*|μηνιαι\w*"
    r")\b"
)
_HISTORICAL_QUERY_RE = re.compile(
    r"\b(?:"
    r"αρχικα|παλια|παλιοτερα|πριν|τοτε|περσι|περυσι|προηγουμεν\w*|τι\s+ηταν|"
    r"formerly|previously|originally|last\s+year|"
    r"prin|palia|paliotera|arxika|persi|perusi|proigoumen\w*|ti\s+itan"
    r")\b"
    r"|(?<!\bis\s)(?<!\bare\s)(?<!\bam\s)(?<!\bbe\s)(?<!\bbeen\s)(?<!\bbeing\s)"
    r"(?<!\bget\s)(?<!\bgets\s)(?<!\bgetting\s)"
    r"(?<!\bis\snot\s)(?<!\bare\snot\s)(?<!\bam\snot\s)(?<!\bisn't\s)(?<!\baren't\s)"
    r"\bused\s+to\b"
    r"|\bback\s+in\s+(?:19|20)\d{2}\b"
)
_AS_OF_CUE_RE = re.compile(r"\bas\s+of\b(?!\s+(?:today|now)\b)")
_TRANSIENT_STATE = re.compile(
    r"\b(?:στο σπιτι|sto spiti|at home|εκτοσ γραφειου|ektos grafeiou|out of office|offline|"
    r"ακυρωθ\w*|cancelled|canceled|ειναι κλειστ\w*|einai kleist\w*|is closed|are closed|"
    r"λειπει|leipei|εφημερευ\w*|on call)\b"
)


def _slash_dates(value: str, date_order: Optional[str]) -> Set[date]:
    first, second, year = (int(part) for part in value.split("/"))
    pairs = ((first, second),) if date_order == "mdy" else ((second, first),)
    if date_order is None:
        pairs += ((first, second),)
    dates: Set[date] = set()
    for month, day in pairs:
        try:
            dates.add(date(year, month, day))
        except ValueError:
            continue
    return dates


def has_ambiguous_numeric_date(text: str, date_order: Optional[str] = None) -> bool:
    return date_order is None and any(
        "/" in value and len(_slash_dates(value, None)) > 1 for value in _DATE_ANCHOR.findall(text)
    )


def _parse_single_date_token(value: str, date_order: Optional[str] = None) -> Optional[date]:
    try:
        if "-" in value:
            dt = date.fromisoformat(value)
        elif "/" in value:
            dates = _slash_dates(value, date_order)
            if len(dates) != 1:
                return None
            dt = dates.pop()
        else:
            dt = datetime.strptime(value, "%d.%m.%Y").date()
    except ValueError:
        return None
    if not (1900 <= dt.year <= 2100):
        return None
    return dt


def is_recurring_event_text(text: str) -> bool:
    """Return True when text describes a recurring schedule or repeating event."""
    return bool(_RECURRING_EVENT_RE.search(fold_greek(text or "")))


def extract_all_dates(
    text: str, *, now: Optional[datetime] = None, date_order: Optional[str] = None,
) -> List[date]:
    """Extract sorted unique valid calendar dates from explicit anchors and optional relative day words."""
    body = fold_greek(text or "")
    found: Set[date] = set()
    for value in _DATE_ANCHOR.findall(body):
        parsed = _parse_single_date_token(value, date_order)
        if parsed is not None:
            found.add(parsed)
    if now is not None:
        today = now.date()
        for pattern, offset in _DAY_WORDS:
            if pattern.search(body):
                found.add(today + timedelta(days=offset))
    return sorted(found)


def parse_as_of_instant(
    value: Any, *, tz: Any = None, host_local_time: bool = False, date_order: Optional[str] = None,
) -> Optional[datetime]:
    """Parse ISO, dotted day-first, or a supported numeric slash date into a UTC datetime.

    Date-only inputs resolve to end-of-day (23:59:59.999999) in ``tz`` (or the host's DST-aware local
    timezone for that specific date when ``host_local_time=True`` and ``tz is None``) so all changes
    effective on that calendar date are included. Returns None on invalid input.
    """
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    eff_tz = None if (host_local_time and tz is None) else (tz if tz is not None else timezone.utc)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}|\d{1,2}\.\d{1,2}\.\d{4}", raw):
        d = _parse_single_date_token(raw, date_order)
        if d is None:
            return None
        boundary = datetime.combine(d, time(23, 59, 59, 999999), tzinfo=eff_tz)
        return boundary.astimezone(timezone.utc)
    iso_candidate = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        dt = datetime.fromisoformat(iso_candidate)
    except ValueError:
        return None
    if not (1900 <= dt.year <= 2100):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=eff_tz)
    return dt.astimezone(timezone.utc)


def extract_query_temporal_intent(
    query: str, *, now: Optional[datetime] = None, date_order: Optional[str] = None,
) -> Dict[str, Any]:
    """Classify whether a query is historical/as-of and extract explicit or relative target dates."""
    body = fold_greek(query or "")
    has_hist_cue = bool(_HISTORICAL_QUERY_RE.search(body))
    has_as_of_cue = bool(_AS_OF_CUE_RE.search(body))
    explicit_dates = extract_all_dates(body, date_order=date_order)
    all_dates = extract_all_dates(body, now=now, date_order=date_order)
    has_ambiguous_date = has_ambiguous_numeric_date(body, date_order)
    candidate_dates: Set[date] = set()
    if has_ambiguous_date:
        explicit_dates = []
        all_dates = []
        for value in _DATE_ANCHOR.findall(body):
            if "/" in value:
                candidate_dates.update(_slash_dates(value, date_order))
            else:
                parsed = _parse_single_date_token(value, date_order)
                if parsed is not None:
                    candidate_dates.add(parsed)
    if now is not None:
        today = now.date()
        all_explicit_past = (
            (bool(candidate_dates) and all(d < today for d in candidate_dates))
            if has_ambiguous_date
            else (bool(explicit_dates) and all(d < today for d in explicit_dates))
        )
        all_explicit_future_or_today = bool(explicit_dates) and all(d >= today for d in explicit_dates)
        target_dates = [d for d in all_dates if d >= today]
        as_of_is_hist = has_as_of_cue and not all_explicit_future_or_today
    else:
        all_explicit_past = False
        target_dates = list(explicit_dates)
        as_of_is_hist = has_as_of_cue
    return {
        "is_historical": bool(has_hist_cue or as_of_is_hist or all_explicit_past),
        "has_ambiguous_date": has_ambiguous_date,
        "explicit_dates": explicit_dates,
        "target_dates": target_dates,
    }


def _memory_day(text: str, today: date, date_order: Optional[str]) -> Optional[date]:
    dates = set()
    for value in _DATE_ANCHOR.findall(text):
        parsed = _parse_single_date_token(value, date_order)
        if parsed is not None:
            dates.add(parsed)
    if dates:
        return next(iter(dates)) if len(dates) == 1 else None
    days = {today + timedelta(days=offset) for pattern, offset in _DAY_WORDS if pattern.search(text)}
    return next(iter(days)) if len(days) == 1 else None


def memory_validity(
    content: str, memory_type: str, valid_until: Optional[str], *,
    now: Optional[datetime] = None, source_text: str = "", relation_type: str = "",
    host_local_time: bool = False, preserve_fact_type: bool = False, preserve_pending_lifecycle: bool = False,
    date_order: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """Return a write type and UTC expiry for a day-bound observation or temporary state."""
    local = now if now is not None else datetime.now()
    if now is not None and now.tzinfo is None:
        local = now.replace(tzinfo=timezone.utc)
    # A naive boundary lets astimezone resolve the host offset on that date.
    tz = None if host_local_time else local.tzinfo
    body = fold_greek(content)
    state = bool(_TRANSIENT_STATE.search(body))
    ambiguous_day = has_ambiguous_numeric_date(body, date_order)
    day = None if ambiguous_day else _memory_day(body, local.date(), date_order)
    if day is None and source_text and state and not ambiguous_day:
        source = fold_greek(source_text)
        ambiguous_day = has_ambiguous_numeric_date(source, date_order)
        if not ambiguous_day:
            day = _memory_day(source, local.date(), date_order)
    is_temporary = memory_type == "temporary_state" or relation_type.strip().lower() == "temporary_state"
    if state and day is not None and memory_type in {"fact", "temporary_state"}:
        is_temporary = True
    if is_temporary and not (preserve_fact_type and memory_type == "fact" and not relation_type.strip()):
        memory_type = "temporary_state"
    recurring_event = memory_type == "event" and is_recurring_event_text(body)
    if ambiguous_day and valid_until is None and not preserve_pending_lifecycle and not recurring_event:
        if state or is_temporary or memory_type == "event":
            raise ValueError("Ambiguous calendar date; use an ISO date or configure date_order")
    inferred_until = None
    if not ambiguous_day and not preserve_pending_lifecycle and not recurring_event and (
        (day is not None and (is_temporary or memory_type == "event")) or (is_temporary and valid_until is None)
    ):
        boundary = datetime.combine((day or local.date()) + timedelta(days=1), time.min, tzinfo=tz)
        inferred_until = boundary.astimezone(timezone.utc)
    explicit = None
    if valid_until is not None:
        explicit = datetime.fromisoformat(valid_until)
        if explicit.tzinfo is None:
            explicit = explicit.replace(tzinfo=tz)
        explicit = explicit.astimezone(timezone.utc)
    limits = [dt for dt in (explicit, inferred_until) if dt is not None]
    return memory_type, min(limits).isoformat() if limits else None


def folded_tokens(text: str) -> Tuple[str, ...]:
    """Extract normalized alphanumeric word tokens from text."""
    return tuple(_WORD_RE.findall(fold_greek(text)))


def greek_stem(word: str) -> str:
    """Conservative Greek inflection stemmer (ONLY on pure Greek words len >= 5; preserves ASCII/IDs)."""
    w = fold_greek(word).strip()
    if len(w) < 5 or not _GREEK_TOKEN_RE.fullmatch(w):
        return w
    # Order longest suffix first; keep >= 3 stem characters
    for suf in _GREEK_SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def greek_stems(text: str) -> Set[str]:
    """Set of folded tokens + conservative Greek stems for non-identifier Greek matching."""
    out: Set[str] = set()
    for tok in folded_tokens(text):
        out.add(tok)
        st = greek_stem(tok)
        if st:
            out.add(st)
    return out


def extract_strong_ids(text: str) -> Set[str]:
    """Extract verbatim strong technical identifiers (tickets, paths, URLs, snake_case slugs)."""
    out: Set[str] = set()
    for pat in STRONG_ID_PATTERNS:
        for m in pat.finditer(text or ""):
            val = m.group(0).rstrip(".,;!?)]}\"'")
            if val:
                out.add(val.lower())
    return out


def _is_dangerous_codepoint(cp: int) -> bool:
    """True for C0/C1 controls (except tab/LF/CR), bidi marks/overrides/isolates, stealth ZW chars, and TAG blocks."""
    return (
        cp < 0x09
        or cp in (0x0B, 0x0C)
        or (0x0E <= cp <= 0x1F)
        or (0x7F <= cp <= 0x9F)
        or cp in (0x061C, 0x200B, 0x200E, 0x200F, 0x2060, 0xFEFF)
        or (0x202A <= cp <= 0x202E)
        or (0x2066 <= cp <= 0x2069)
        or (0xE0000 <= cp <= 0xE007F)
    )


def strip_dangerous_unicode(text: str) -> str:
    """Remove C0/C1 controls (except tab/CR/LF), bidi overrides, zero-width stealth chars, and TAG blocks."""
    if not text:
        return ""
    if not any(_is_dangerous_codepoint(ord(ch)) for ch in text):
        return text
    return "".join(ch for ch in text if not _is_dangerous_codepoint(ord(ch)))


_PRIVATE_TAG_RE = re.compile(
    r"<\s*(/)?\s*private(?=(?:\s|/|>|\Z))[^>]*(?:>|\Z)",
    re.IGNORECASE,
)


def strip_private_blocks(text: str) -> Tuple[str, bool]:
    """Strip user-controlled <private>...</private> blocks fail-closed.

    Handles nested blocks, unclosed openers (discarded to end of string), unclosed
    malformed tags, self-closing tags, attributes, case-insensitivity, stray/orphan
    closers (discarding preceding text), and Unicode-obfuscated tag names.
    Astakos-specific privacy protection only: does not affect Hermes main-model egress
    or Hermes session transcripts.
    """
    if not text:
        return "", False
    original = str(text)
    normalized = strip_dangerous_unicode(original)
    if not _PRIVATE_TAG_RE.search(normalized):
        return original, False
    out: List[str] = []
    depth = 0
    pos = 0
    for match in _PRIVATE_TAG_RE.finditer(normalized):
        if depth == 0 and match.start() > pos:
            out.append(normalized[pos:match.start()])
        raw_tag = match.group(0)
        is_close = bool(match.group(1))
        is_self_close = (not is_close) and raw_tag.rstrip().endswith("/>")
        if is_close:
            if depth > 0:
                depth -= 1
            else:
                # Fail-closed on stray/orphan closing tag (e.g., typo in opening tag).
                out.clear()
        elif not is_self_close:
            depth += 1
        pos = match.end()
    if depth == 0 and pos < len(normalized):
        out.append(normalized[pos:])
    cleaned = "".join(out)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]*\r?\n[ \t]*", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, True


def contains_private_marker(text: str) -> bool:
    """True when text contains any <private> opening, closing, self-closing, or malformed marker."""
    if not text:
        return False
    return bool(_PRIVATE_TAG_RE.search(strip_dangerous_unicode(str(text))))


def payload_contains_private_marker(obj: Any) -> bool:
    """Recursively check whether any string key or value contains a <private> marker."""
    if isinstance(obj, str):
        return contains_private_marker(obj)
    if isinstance(obj, dict):
        return any(payload_contains_private_marker(k) or payload_contains_private_marker(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple, set)):
        return any(payload_contains_private_marker(x) for x in obj)
    return False


def detect_secret_kinds(text: str) -> List[str]:
    """Return list of matched secret pattern kinds (checks raw, Unicode-normalized, and Greek-folded forms)."""
    s = text or ""
    cleaned = strip_dangerous_unicode(s)
    folded = fold_greek(cleaned)
    return [
        name for name, pat in _SECRET_PATTERNS
        if pat.search(s) or (cleaned != s and pat.search(cleaned)) or pat.search(folded)
    ]


def contains_secret(text: str) -> bool:
    """Return True when text appears to carry an API key, OAuth/Bearer token, password, PIN, or private key."""
    return bool(detect_secret_kinds(text))


def redact_secrets(text: str) -> str:
    """Redact recognized secrets from text before outbound logging or LLM prompts (also after Unicode stripping)."""
    out = text or ""
    for _, pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED_SECRET]", out)
    cleaned = strip_dangerous_unicode(out)
    if cleaned != out and any(pat.search(cleaned) for _, pat in _SECRET_PATTERNS):
        out = cleaned
        for _, pat in _SECRET_PATTERNS:
            out = pat.sub("[REDACTED_SECRET]", out)
    return out


def payload_contains_secret(obj: Any) -> bool:
    """Check nested values and recognize credentials supplied under a sensitive field name."""
    if isinstance(obj, str):
        return contains_secret(obj)
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(key, str) and value is not None and not isinstance(value, bool) and value != "":
                if _normalize_secret_field_name(key) in _SECRET_FIELD_NAMES:
                    return True
            if payload_contains_secret(key) or payload_contains_secret(value):
                return True
        return False
    if isinstance(obj, (list, tuple, set)):
        return any(payload_contains_secret(x) for x in obj)
    return False


def looks_like_short_confirmation(text: str) -> bool:
    """True for brief affirmative replies ('Ναι, προχώρα', 'Έγινε', 'OK') that may confirm prior turn."""
    return bool(_SHORT_CONFIRMATION_RE.match(fold_greek((text or "").strip())))


FEEDBACK_KINDS = frozenset({"helpful", "irrelevant", "outdated", "incorrect"})

_FEEDBACK_HELPFUL_RE = re.compile(
    r"\b(?:"
    r"σωστ[αο]|αυτο\s+ισχυει|επιβεβαιων\w*|κρατα\s+το|χρησιμ\w*|"
    r"swsta|sosta|afto\s+isxyei|auto\s+isxyei|krata\s+to|epivevaiwn\w*|xrisim\w*|"
    r"that'?s?\s+right|correct|confirmed?|confirm\s+(?:it|that|this)|helpful|useful|keep\s+(?:it|that)"
    r")\b",
    re.I,
)
_FEEDBACK_INCORRECT_RE = re.compile(
    r"\b(?:"
    r"λαθοσ|δεν\s+ειναι\s+σωστ\w*|ανακριβ\w*|ψευδ\w*|διορθωσ\w*|"
    r"lathos|den\s+einai\s+s(?:w|o)st\w*|diorthos\w*|anakriv\w*|"
    r"wrong|incorrect|inaccurate|not\s+true|mistake|actually"
    r")\b",
    re.I,
)
_FEEDBACK_OUTDATED_RE = re.compile(
    r"\b(?:"
    r"δεν\s+ισχυει|παλιωσ\w*|παλιο\s+πια|εχει\s+αλλαξει|ξεπερασμεν\w*|"
    r"den\s+isxyei|den\s+ischyei|paliws\w*|palios\w*|exei\s+allaxei|"
    r"outdated|no\s+longer\s+valid|no\s+longer\s+true|stale|obsolete|expired\s+now"
    r")\b",
    re.I,
)
_FEEDBACK_IRRELEVANT_RE = re.compile(
    r"\b(?:"
    r"ασχετ\w*|μην\s+το\s+φερνεισ|δεν\s+εχει\s+σχεση|αχρηστ\w*\s+εδω|"
    r"asxet\w*|aschet\w*|min\s+to\s+ferneis|den\s+exei\s+sxesi|"
    r"irrelevant|not\s+relevant|unrelated|off[\s-]?topic|not\s+helpful\s+here"
    r")\b",
    re.I,
)
_FEEDBACK_PATTERNS: Dict[str, re.Pattern[str]] = {
    "helpful": _FEEDBACK_HELPFUL_RE,
    "incorrect": _FEEDBACK_INCORRECT_RE,
    "outdated": _FEEDBACK_OUTDATED_RE,
    "irrelevant": _FEEDBACK_IRRELEVANT_RE,
}


def looks_like_feedback_request(text: str, kind: str) -> bool:
    """True only when user text explicitly expresses the given feedback kind (never matches silence)."""
    k = str(kind or "").strip().lower()
    pat = _FEEDBACK_PATTERNS.get(k)
    if pat is None:
        return False
    cleaned = fold_greek((text or "").strip())
    if not cleaned:
        return False
    return bool(pat.search(cleaned))


def looks_like_forget_request(text: str) -> bool:
    """True when the user explicitly asks to forget or delete a memory."""
    return bool(_FORGET_INTENT_RE.search(fold_greek(text or "")))


def should_skip_prefetch(query: str) -> bool:
    """True for trivial prompts, slash commands, weather/time utilities, or tool-output blobs."""
    stripped = (query or "").strip()
    if not stripped or stripped.startswith("/") or len(stripped) < 3:
        return True
    if len(stripped) > 2500 or _TOOL_OUTPUT_NOISE_RE.search(stripped):
        return True
    folded = fold_greek(stripped)
    if _TRIVIAL_EL_EN_RE.match(folded) or _TRIVIAL_SMALLTALK_RE.match(folded):
        return True
    if _WEATHER_UTILITY_RE.search(" ".join(folded_tokens(folded))):
        return True
    return False


def is_low_signal_memory_text(text: str, *, has_value_context: bool = False) -> bool:
    """Reject noise and standalone acknowledgments, not contextual values.

    Subject/property metadata may make an acknowledgment-shaped literal
    informative (e.g. "No" for supports_uploads, or "K" for temperature_unit).
    Raw tool output and punctuation-only content remain noise even with metadata.
    """
    stripped = text.strip()
    if not any(c.isalnum() for c in stripped) or _TOOL_OUTPUT_NOISE_RE.search(stripped):
        return True
    if has_value_context:
        return False
    folded = fold_greek(stripped)
    return (bool(_TRIVIAL_EL_EN_RE.fullmatch(folded))
            or bool(_TRIVIAL_SMALLTALK_RE.fullmatch(folded))
            or looks_like_short_confirmation(stripped))


def should_skip_curate(user_text: str, *, assistant_text: str = "", has_reminder_reference: bool = False) -> bool:
    """True when user turn carries no durable factual signal (allows short confirmations with assistant context)."""
    stripped = (user_text or "").strip()
    if not stripped or stripped.startswith("/"):
        return True
    if len(stripped) > 4500 or _TOOL_OUTPUT_NOISE_RE.search(stripped):
        return True
    folded = fold_greek(stripped)
    # A verified reminder reference makes even a terse reply potentially
    # meaningful. This is structural context, not intent classification.
    if has_reminder_reference:
        return False
    # Short confirmations are NOT skipped when substantive assistant context exists!
    if looks_like_short_confirmation(stripped) and len((assistant_text or "").strip()) >= 20:
        return False
    if len(stripped) < 6:
        return True
    if _TRIVIAL_EL_EN_RE.match(folded) or _TRIVIAL_SMALLTALK_RE.match(folded):
        return True
    return False


def greek_phonetic_key(word: str) -> str:
    """Phonetic key unifying Greek & transliterated Greeklish vowel/consonant variants."""
    w = fold_greek(word)
    if not w:
        return ""
    for src, dst in (
        ("αι", "e"), ("ει", "i"), ("οι", "i"), ("υι", "i"),
        ("ου", "u"), ("αυ", "av"), ("ευ", "ev"),
        ("ε", "e"), ("η", "i"), ("ι", "i"), ("υ", "i"), ("ω", "o"), ("ο", "o"),
        ("μπ", "b"), ("ντ", "d"), ("γκ", "g"), ("γγ", "ng"),
    ):
        w = w.replace(src, dst)
    w = w.replace("β", "v").replace("δ", "d").replace("θ", "th").replace("χ", "ch")
    return w


def transliterate_greeklish_word(word: str) -> str:
    """Deterministic Latin-script Greeklish -> Greek transliteration for a single lowercase token."""
    src = word.lower()
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        matched = False
        for dg, gr in _GREEKLISH_DIGRAPHS:
            if src.startswith(dg, i):
                out.append(gr)
                i += len(dg)
                matched = True
                break
        if not matched:
            ch = src[i]
            out.append(_GREEKLISH_CHARS.get(ch, ch))
            i += 1
    res = "".join(out)
    if res.endswith("σ") and len(res) > 1:
        res = res[:-1] + "ς"
    return res


def _is_greeklish_token(low: str, vmap: Dict[str, str]) -> bool:
    """Token-level check: decide whether a single lowercase Latin token should normalize as Greeklish."""
    if not low or len(low) < 2:
        return low in {"o", "i"}
    if low in _GREEKLISH_KEEP_EN:
        return False
    if low in _GREEKLISH_MARKERS:
        return True
    # Digraph cues in lowercase Greeklish words
    if any(dg in low for dg in ("ou", "oi", "ai", "ei", "tz", "th", "ch", "ks", "ps", "xw", "yw")):
        return True
    trans = transliterate_greeklish_word(low)
    pkey = greek_phonetic_key(trans)
    if pkey and pkey in vmap:
        return True
    # Common Greeklish vowel/suffix hints when alongside other Greek/Greeklish tokens
    if low.endswith(("os", "as", "is", "hs", "ws", "ou", "wn", "on", "ei", "ai")):
        return True
    return False


def is_greeklish_query(text: str) -> bool:
    """True when text contains Greeklish markers or transliterable tokens (supports mixed Greek+Greeklish)."""
    if not text:
        return False
    words = [w.lower() for w in _LATIN_WORD_RE.findall(text)]
    if not words:
        return False
    hits = sum(1 for w in words if w in _GREEKLISH_MARKERS)
    if hits >= 2:
        return True
    joined = " ".join(words)
    if hits >= 1 and (_GREEK_RANGE_RE.search(text) or any(dg in joined for dg in ("ou", "oi", "ai", "ei", "tz", "th", "ch", "ks", "ps", "xw"))):
        return True
    return False


class _PhoneticVocab(dict):
    """Dict subclass carrying ambiguous phonetic keys that should block fallback disambiguation."""

    def __init__(self, mapping: Dict[str, str], ambiguous_keys: Iterable[str] = ()) -> None:
        super().__init__(mapping)
        self.ambiguous_keys: frozenset[str] = frozenset(ambiguous_keys)

    def copy(self) -> "_PhoneticVocab":
        return _PhoneticVocab(self, ambiguous_keys=self.ambiguous_keys)


def build_phonetic_vocab_from_texts(texts: Iterable[str]) -> Dict[str, str]:
    """Build unambiguous Greek phonetic-key -> canonical word map from allowed texts only."""
    forms_by_key: Dict[str, Dict[str, str]] = {}
    for txt in texts:
        for tok in _GREEK_TOKEN_RE.findall(unicodedata.normalize("NFC", txt or "")):
            key = greek_phonetic_key(tok)
            if key:
                forms_by_key.setdefault(key, {}).setdefault(fold_greek(tok), tok.lower())
    unambiguous = {k: next(iter(forms.values())) for k, forms in forms_by_key.items() if len(forms) == 1}
    ambiguous = frozenset(k for k, forms in forms_by_key.items() if len(forms) > 1)
    return _PhoneticVocab(unambiguous, ambiguous_keys=ambiguous)


def normalize_greeklish_query(
    query: str,
    vocab: Optional[Dict[str, str]] = None,
    *,
    ambiguous_keys: Optional[Iterable[str]] = None,
) -> str:
    """Safely convert Greeklish tokens in pure or mixed Greek/Greeklish/English queries without corrupting IDs/paths."""
    if not query:
        return query

    vmap = vocab or {}
    blocked_keys = getattr(vmap, "ambiguous_keys", frozenset())
    if ambiguous_keys is not None:
        blocked_keys = blocked_keys | frozenset(ambiguous_keys)
    latin_words = [w.lower() for w in _LATIN_WORD_RE.findall(query)]
    if not latin_words:
        return query
    # Vocabulary evidence licenses only the matched token, not neighboring English words.
    vocab_matches = {}
    for word in latin_words:
        if len(word) < 4 or word in _GREEKLISH_KEEP_EN:
            continue
        key = greek_phonetic_key(transliterate_greeklish_word(word))
        canonical = vmap.get(key)
        if canonical is None and "x" in word and key not in blocked_keys:
            # Greeklish x can also be χ. Keep the existing ξ reading unless only χ
            # matches an unambiguous word in the caller's authorized vocabulary.
            canonical = vmap.get(greek_phonetic_key(transliterate_greeklish_word(word.replace("x", "ch"))))
        if canonical is not None:
            vocab_matches[word] = canonical
    has_greek = bool(_GREEK_RANGE_RE.search(query))
    mixed_gl_articles = {"o", "i", "to", "ta", "oi", "tis", "tou", "ton", "tin", "me"}
    if not (vocab_matches or is_greeklish_query(query) or (has_greek and any(w in mixed_gl_articles for w in latin_words))):
        return query

    # Protect spans in two passes: case-insensitive tech patterns + case-sensitive Proper Nouns
    spans: List[Tuple[int, int]] = []
    for pat in (_PROTECTED_TECH_RE, _PROTECTED_PROPER_RE):
        for m in pat.finditer(query):
            s, e = m.span()
            span_txt = query[s:e]
            if pat is _PROTECTED_PROPER_RE and (span_txt.lower() in _GREEKLISH_MARKERS or span_txt.lower() in vocab_matches):
                continue
            spans.append((s, e))

    # Merge overlapping spans cleanly
    spans.sort()
    merged: List[Tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    placeholders: Dict[str, str] = {}
    parts: list[str] = []
    pos = 0
    for idx, (s, e) in enumerate(merged):
        parts.append(query[pos:s])
        mark = f"PROTECTEDSPAN{idx}Z"
        placeholders[mark] = query[s:e]
        parts.append(mark)
        pos = e
    parts.append(query[pos:])
    masked = "".join(parts)

    greek_context = bool(_GREEK_RANGE_RE.search(query)) or sum(1 for w in latin_words if w in _GREEKLISH_MARKERS) >= 1

    def _replace_word(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith("PROTECTEDSPAN") and tok.endswith("Z"):
            return tok
        low = tok.lower()
        if low in vocab_matches:
            return vocab_matches[low]
        if not greek_context and low not in _GREEKLISH_MARKERS:
            return tok
        if low in {"o", "i", "to", "ta", "oi"}:
            return {"o": "ο", "i": "η", "to": "το", "ta": "τα", "oi": "οι"}[low]
        if not _is_greeklish_token(low, vmap):
            return tok
        trans = transliterate_greeklish_word(low)
        pkey = greek_phonetic_key(trans)
        return vmap.get(pkey, trans)

    rewritten = re.sub(r"[A-Za-z0-9]+", _replace_word, masked)
    for mark, orig in placeholders.items():
        rewritten = rewritten.replace(mark, orig)
    return rewritten


def extract_comparison_signals(text: str) -> Dict[str, Any]:
    """Extract numbers/ports/times/dates and negation polarity to guard against bad semantic dedup."""
    folded = fold_greek(text or "")
    nums = frozenset(re.findall(r"\b\d+(?:[:.]\d+)?\b", folded))
    negated = bool(
        re.search(
            r"\b(?:δεν|μην|οχι|ποτέ|ποτε|καταργηθηκε|σταματησε|απενεργοποιη\w*|ακυρωθ\w*|"
            r"no\s+longer|not|never|disabled|off|removed|stopped|cancelled)\b",
            folded,
        )
    )
    weekdays = frozenset(
        re.findall(
            r"\b(?:δευτερα\w*|τριτη\w*|τεταρτη\w*|πεμπτη\w*|παρασκευη\w*|σαββατ\w*|κυριακ\w*|"
            r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
            folded,
        )
    )
    return {"numbers": nums, "negated": negated, "weekdays": weekdays}
