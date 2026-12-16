"""Bounded, agent-supplied document references; never open files or URLs."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Optional

from .text_norm import payload_contains_secret

KEY = "document_v1"
_FIELDS = {"document_id": 80, "fragment_key": 80, "title": 160,
           "version": 80, "locator": 160, "kind": 7}


def has_document(value: Any) -> bool:
    return isinstance(value, dict) and KEY in value


def document_slot_reserved(slot: Any) -> bool:
    return isinstance(slot, str) and slot.strip().lower().startswith("document.")


def validate_document(value: Any) -> Optional[Dict[str, str]]:
    """Validate labels, not the truth or availability of their source."""
    if type(value) is not dict or set(value) != set(_FIELDS) or payload_contains_secret(value):
        return None
    result = {}
    for key, maximum in _FIELDS.items():
        raw = value[key]
        if (type(raw) is not str or not raw.strip() or len(raw) > maximum
                or not all(c.isprintable() for c in raw)):
            return None
        result[key] = " ".join(raw.split())
    for key in ("document_id", "fragment_key"):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,79}", result[key]):
            return None
    if result["kind"] not in {"excerpt", "summary"}:
        return None
    return result


def document_slot(ref: Dict[str, str]) -> str:
    identity = json.dumps([ref["document_id"], ref["fragment_key"]], separators=(",", ":"))
    return "document." + hashlib.sha256(identity.encode("utf-8")).hexdigest()


def project_document(fact: Dict[str, Any]) -> Optional[Dict[str, str]]:
    value = fact.get("structured_value")
    if not has_document(value):
        return None
    return validate_document(value[KEY])
