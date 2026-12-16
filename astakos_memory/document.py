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


CODE_PREDICATES = frozenset({"defines", "imports", "calls", "depends_on"})


def valid_symbol(value: Any) -> bool:
    # Case-sensitive, repository-relative qualified names. Never resolve paths.
    return (type(value) is str and 0 < len(value) <= 180
            and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./:#-]*", value) is not None
            and ".." not in value and "//" not in value)


def valid_commit(value: Any) -> bool:
    return type(value) is str and re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", value) is not None


def validate_code_edge(value: Any) -> Optional[Dict[str, str]]:
    if (type(value) is not dict or set(value) != {"subject", "predicate", "object"}
            or not valid_symbol(value["subject"]) or not valid_symbol(value["object"])
            or type(value["predicate"]) is not str or value["predicate"] not in CODE_PREDICATES
            or payload_contains_secret(value)):
        return None
    return dict(value)


def validate_document(value: Any) -> Optional[Dict[str, Any]]:
    """Validate labels, not the truth or availability of their source."""
    if (type(value) is not dict or set(value) not in (set(_FIELDS), set(_FIELDS) | {"code_edge"})
            or payload_contains_secret(value)):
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
    if "code_edge" in value:
        edge = validate_code_edge(value["code_edge"])
        if edge is None or not valid_commit(result["version"]):
            return None
        result["code_edge"] = edge
    return result


def document_slot(ref: Dict[str, Any]) -> str:
    parts = [ref["document_id"], ref["fragment_key"]]
    if "code_edge" in ref:
        # Keep distinct immutable commit snapshots. Never replace a different
        # edge or commit by updating the label of an existing code record.
        edge = ref["code_edge"]
        parts = ["code", *parts, ref["version"], edge["subject"], edge["predicate"], edge["object"]]
    identity = json.dumps(parts, separators=(",", ":"))
    return "document." + hashlib.sha256(identity.encode("utf-8")).hexdigest()


def project_document(fact: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    value = fact.get("structured_value")
    if not has_document(value):
        return None
    return validate_document(value[KEY])

def validate_code_query(value: Any) -> Optional[Dict[str, Any]]:
    if type(value) is not dict or set(value) - {"document_id", "version", "symbol", "direction", "depth"}:
        return None
    repo = value.get("document_id")
    direction = value.get("direction", "outgoing")
    depth = value.get("depth", 1)
    if (type(repo) is not str or re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,79}", repo) is None
            or not valid_commit(value.get("version")) or not valid_symbol(value.get("symbol"))
            or direction not in ("outgoing", "incoming")
            or type(depth) is not int or depth not in (1, 2)):
        return None
    return {"document_id": repo, "version": value["version"], "symbol": value["symbol"],
            "direction": direction, "depth": depth}
