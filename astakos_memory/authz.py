"""Centralized identity context and mandatory authorization policies (P0.1 & P0.2)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

APPLICABLE_CHANNELS = frozenset({"telegram", "whatsapp", "desktop", "discord", "slack", "signal"})
VISIBILITIES = frozenset({"global", "session", "user_private"})
_SKIP_CONTEXTS = frozenset({"subagent", "cron", "flush", "skill_loop"})


def canonical_profile_id(hermes_home: Any) -> str:
    """Resolve canonical normalized profile ID from hermes_home (empty string if invalid)."""
    raw = str(hermes_home or "").strip()
    if not raw:
        return ""
    try:
        resolved = Path(raw).resolve()
    except OSError:
        resolved = Path(raw)
    return os.path.normcase(str(resolved))


def resolve_verified_channel(
    platform: str,
    gateway_session_key: str = "",
    caller_gsk: str = "",
) -> Optional[str]:
    """Bind current channel ONLY when trusted runtime platform & gateway key agree on an applicable channel."""
    plat = (platform or "").strip().lower()
    if plat not in APPLICABLE_CHANNELS:
        return None
    gsk = (caller_gsk or gateway_session_key or "").strip().lower()
    if gsk:
        if f":{plat}:" in gsk:
            return plat
        if plat == "desktop":
            parts = gsk.split(":", 4)
            if (
                len(parts) == 5
                and parts[0] == "agent"
                and parts[1]
                and parts[2] == "local"
                and parts[3] == "dm"
                and parts[4]
            ):
                return "desktop"
        return None
    # Non-gateway direct channel surface with explicit platform (e.g. 'desktop')
    if plat == "desktop":
        return "desktop"
    return None


def normalize_visibility(raw_visibility: Optional[str], legacy_scope: Optional[str] = None) -> str:
    """Normalize visibility across v2 visibility values and v1 legacy scope values."""
    val = (raw_visibility or "").strip().lower()
    if val in VISIBILITIES:
        return val
    sc = (legacy_scope or "").strip().lower()
    if sc == "session":
        return "session"
    if sc == "user_private":
        return "user_private"
    return "global"


@dataclass(frozen=True)
class AccessContext:
    """Immutable per-operation security & routing identity bound to one Hermes profile and turn."""

    profile_id: str
    agent_identity: str = "primary"
    user_id: str = ""
    session_id: str = ""
    gateway_session_key: str = ""
    origin_channel: str = ""
    verified_channel: Optional[str] = None
    agent_context: str = "primary"
    is_multiplexed: bool = False
    is_profile_admin: bool = False

    @property
    def is_primary_context(self) -> bool:
        return (self.agent_context or "primary").strip().lower() not in _SKIP_CONTEXTS

    def with_turn(
        self,
        *,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        caller_gsk: Optional[str] = None,
        origin_channel: Optional[str] = None,
    ) -> "AccessContext":
        sid = self.session_id if session_id is None else str(session_id).strip()
        uid = self.user_id if user_id is None else str(user_id).strip()
        gsk = self.gateway_session_key if caller_gsk is None else str(caller_gsk).strip()
        plat = self.origin_channel if origin_channel is None else str(origin_channel).strip().lower()
        vch = resolve_verified_channel(plat, self.gateway_session_key, gsk)
        return replace(
            self,
            session_id=sid,
            user_id=uid,
            gateway_session_key=gsk,
            origin_channel=plat,
            verified_channel=vch,
        )


def sql_read_filter(ctx: AccessContext, *, alias: str = "f") -> Tuple[str, Tuple[Any, ...]]:
    """Mandatory fail-closed SQL WHERE fragment enforcing profile, session, and owner identity."""
    p = f"{alias}." if alias else ""
    clause = (
        f"{p}profile_id = ? AND ("
        f"({p}visibility = 'global' AND ({p}owner_user_id = '' OR (? != '' AND {p}owner_user_id = ?)))"
        f" OR ({p}visibility = 'session' AND ? != '' AND {p}session_id = ?"
        f" AND ({p}owner_user_id = '' OR (? != '' AND {p}owner_user_id = ?)))"
        f" OR ({p}visibility = 'user_private' AND ? != '' AND {p}owner_user_id = ?)"
        f")"
    )
    params = (
        ctx.profile_id,
        ctx.user_id,
        ctx.user_id,
        ctx.session_id,
        ctx.session_id,
        ctx.user_id,
        ctx.user_id,
        ctx.user_id,
        ctx.user_id,
    )
    return clause, params


def can_read_fact(ctx: AccessContext, fact: Dict[str, Any]) -> Tuple[bool, str]:
    """Deterministic fail-closed read authorization matching sql_read_filter 1:1."""
    if not ctx.profile_id:
        return False, "missing_profile_context"
    f_prof = str(fact.get("profile_id") or "")
    if f_prof != ctx.profile_id:
        return False, "cross_profile_denied"

    vis = normalize_visibility(fact.get("visibility"), fact.get("scope"))
    f_sid = str(fact.get("session_id") or "")
    f_owner = str(fact.get("owner_user_id") or "")

    if vis == "global":
        if f_owner and (not ctx.user_id or f_owner != ctx.user_id):
            return False, "owner_mismatch_or_missing_identity"
        return True, ""

    if vis == "session":
        if not ctx.session_id or f_sid != ctx.session_id:
            return False, "session_mismatch"
        if f_owner and (not ctx.user_id or f_owner != ctx.user_id):
            return False, "session_owner_mismatch"
        return True, ""

    if vis == "user_private":
        if not ctx.user_id or not f_owner or f_owner != ctx.user_id:
            return False, "user_private_denied"
        return True, ""

    return False, "unknown_visibility"


def sql_retrieval_filter(ctx: AccessContext, *, alias: str = "f") -> Tuple[str, Tuple[Any, ...]]:
    """Apply identity scope plus the trusted channel boundary before returning records."""
    identity_clause, params = sql_read_filter(ctx, alias=alias)
    column = f"{alias}.applicable_channel" if alias else "applicable_channel"
    channel = ctx.verified_channel if ctx.verified_channel in APPLICABLE_CHANNELS else ""
    return (
        f"({identity_clause}) AND (COALESCE({column}, '') = '' OR (? != '' AND {column} = ?))",
        (*params, channel, channel),
    )


def can_write_fact(
    ctx: AccessContext,
    *,
    visibility: str,
    session_id: str,
    owner_user_id: str,
) -> Tuple[bool, str]:
    """Validate write authorization for ADD / UPDATE / MERGE targets."""
    if not ctx.profile_id:
        return False, "missing_profile_context"
    vis = normalize_visibility(visibility)
    if vis == "session" and not (session_id or ctx.session_id):
        return False, "session_visibility_requires_session_id"
    if vis == "user_private" and not (owner_user_id or ctx.user_id):
        return False, "user_private_requires_user_id"
    if vis == "session" and session_id and ctx.session_id and session_id != ctx.session_id:
        return False, "forged_session_id_denied"
    if owner_user_id and ctx.user_id and owner_user_id != ctx.user_id:
        return False, "forged_owner_user_id_denied"
    return True, ""


_VIS_RANK = {"user_private": 0, "session": 1, "global": 2}


def can_mutate_target(
    ctx: AccessContext,
    target_fact: Dict[str, Any],
    *,
    new_visibility: Optional[str] = None,
    allow_visibility_expansion: bool = False,
) -> Tuple[bool, str]:
    """Ensure caller can read target and does not silently widen restricted visibility."""
    ok, reason = can_read_fact(ctx, target_fact)
    if not ok:
        return False, reason
    old_vis = normalize_visibility(target_fact.get("visibility"), target_fact.get("scope"))
    eff_new = normalize_visibility(new_visibility or old_vis)
    if _VIS_RANK[eff_new] > _VIS_RANK[old_vis] and not allow_visibility_expansion:
        return False, "visibility_expansion_denied"
    return True, ""


def can_expand_relationship(ctx: AccessContext, rel: Dict[str, Any]) -> Tuple[bool, str]:
    """Authorize reading/traversing a structured relationship row (fail closed on missing owner)."""
    if not ctx.profile_id or str(rel.get("profile_id") or "") != ctx.profile_id:
        return False, "rel_cross_profile_denied"
    if str(rel.get("status") or "") != "active":
        return False, "rel_not_active"
    if str(rel.get("polarity") or "positive") != "positive":
        return False, "rel_negated"
    vis = normalize_visibility(rel.get("visibility"))
    r_sid = str(rel.get("session_id") or "")
    r_owner = str(rel.get("owner_user_id") or "")
    if vis == "session" and (not ctx.session_id or r_sid != ctx.session_id):
        return False, "rel_session_denied"
    if vis == "user_private" and (not ctx.user_id or not r_owner or r_owner != ctx.user_id):
        return False, "rel_user_private_denied"
    if r_owner and (not ctx.user_id or r_owner != ctx.user_id):
        return False, "rel_owner_mismatch"
    return True, ""
