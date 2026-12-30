"""Bounded, restart-safe, zero-PII Follow-up Lifecycle Review engine for Astakos Memory.

Key design invariants:
- Independent dimensions: Memory fact visibility, real-world outcome, Bridge notification state,
  and lifecycle review disposition are tracked separately and never conflated.
- Read-only Bridge inspection: opens ``bridge.db`` strictly ``?mode=ro`` with ``PRAGMA query_only=ON``
  and ``PRAGMA trusted_schema=OFF``. A missing, locked, corrupt, or incompatible Bridge DB always
  reports ``bridge_unavailable`` (never "no active follow-up").
- Fair bounded processing: keyset-paginated over active unresolved ``followup_v1`` facts using a
  persisted cursor in ``schema_meta`` so >25 items never starve.
- Zero unnecessary reprocessing: per-item fingerprint includes only fact revision, metadata
  timestamps (``updated_at``, ``last_recalled_at``), Bridge digest, agent receipt digest, policy
  digest, and discrete horizon bucket (no raw calendar date string).
- Zero new daemons or background services: runs via lightweight piggyback on Memory session/turn
  activity (gated by a persisted 6-hour watermark) or explicitly via the local CLI entrypoint.
  Note: piggyback review requires Memory activity and does not run autonomously while idle.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .authz import AccessContext, canonical_profile_id
from .followup import (
    FOLLOWUP_PENDING,
    get_agent_execution_status,
    get_followup_responsibility,
    is_notification_suppressed_followup,
    project_followup_for_shortlist,
)
from .recovery import parse_iso_utc
from .reminder_context import _safe_profile_file_status
from .store import AstakosStore
from .text_norm import contains_secret

EXPECTED_BRIDGE_SCHEMA = 6
POLICY_VERSION = "lifecycle_v1"

# Metadata-driven category groupings (zero domain-specific or language-specific keywords).
DEADLINE_BEARING_CATEGORIES = frozenset({
    "deadline",
    "administrative",
    "job_application",
    "dependency",
})
ONE_SHOT_DATED_CATEGORIES = frozenset({
    "appointment",
    "reply",
    "confirmation",
    "delivery",
    "recheck",
    "commitment",
    "task",
    "repair",
    "outcome_checkin",
})
ACTIVE_BRIDGE_STATES = frozenset({"active_enrolled", "active_accepted"})
SUPPRESSED_BRIDGE_STATES = frozenset({"suppressed_owner_cancelled", "suppressed_owner_dismissed"})
OWNER_LINK_TRANSPORTS = frozenset({"local", "desktop", "telegram", "whatsapp"})


@dataclass(frozen=True)
class LifecycleReviewPolicy:
    """Validated policy thresholds for deterministic lifecycle review.

    All day/hour values are review thresholds, NOT universal proof of obsolescence.
    """

    enabled: bool = True
    min_interval_hours: int = 6
    max_items_per_pass: int = 25
    dated_event_archive_days: int = 7
    undated_stale_review_days: int = 30
    agent_dated_archive_hours: int = 48
    agent_undated_stale_days: int = 7
    recent_recall_grace_days: int = 7
    high_importance_floor: float = 0.85
    enable_auto_archive: bool = True
    enable_agent_reconciliation: bool = False
    enable_duplicate_detection: bool = False
    semantic_dedup_enabled: bool = False
    dedup_resolution_mode: str = "flag_only"  # Safe default: flag only, never auto-supersede.
    dedup_max_calls_per_pass: int = 1
    dedup_max_calls_per_day: int = 3
    dedup_max_pairs_per_call: int = 3
    dedup_cosine_threshold: float = 0.86

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be bool")
        if type(self.min_interval_hours) is not int or not (1 <= self.min_interval_hours <= 168):
            raise ValueError("min_interval_hours must be int in 1..168")
        if type(self.max_items_per_pass) is not int or not (1 <= self.max_items_per_pass <= 200):
            raise ValueError("max_items_per_pass must be int in 1..200")
        if self.dedup_resolution_mode not in {"flag_only"}:
            raise ValueError("unsupported dedup_resolution_mode")
        if not (0.0 <= float(self.high_importance_floor) <= 1.0):
            raise ValueError("high_importance_floor must be in 0..1")

    def digest(self) -> str:
        payload = {
            "v": POLICY_VERSION,
            "dea": self.dated_event_archive_days,
            "usr": self.undated_stale_review_days,
            "ada": self.agent_dated_archive_hours,
            "aus": self.agent_undated_stale_days,
            "rrg": self.recent_recall_grace_days,
            "hif": round(float(self.high_importance_floor), 3),
            "aa": self.enable_auto_archive,
            "ar": self.enable_agent_reconciliation,
            "dd": self.enable_duplicate_detection,
            "sd": self.semantic_dedup_enabled,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
        ).hexdigest()[:16]


@dataclass(frozen=True)
class BridgeFactSummary:
    """Read-only per-fact Bridge notification/candidate summary."""

    state: str
    followup_id: str = ""
    candidate_decision: str = ""
    candidate_reason: str = ""
    followup_status: str = ""
    close_reason: str = ""
    sends_count: int = 0
    max_sends: int = 0
    notification_suppressed: bool = False
    updated_at: str = ""

    def digest(self) -> str:
        raw = (
            f"{self.state}|{self.followup_id}|{self.candidate_decision}|{self.candidate_reason}|"
            f"{self.followup_status}|{self.close_reason}|{self.sends_count}|{self.max_sends}|"
            f"{1 if self.notification_suppressed else 0}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class BridgeSnapshot:
    """Snapshot of read-only Bridge lifecycle state for one (profile_id, owner_user_id)."""

    available: bool
    reason: str = "ok"
    by_fact_id: Mapping[str, BridgeFactSummary] = field(default_factory=dict)

    def state_for(self, fact_id: str) -> BridgeFactSummary:
        if not self.available:
            return BridgeFactSummary(state="bridge_unavailable", candidate_reason=self.reason)
        return self.by_fact_id.get(fact_id) or BridgeFactSummary(state="untracked")


class BridgeLifecycleReader:
    """Strictly read-only inspector for ``plugin-data/astakos-followup-bridge/bridge.db``."""

    def __init__(self, hermes_home: Path, *, timeout_s: float = 0.25) -> None:
        self.hermes_home = Path(hermes_home)
        self.timeout_s = max(0.05, min(2.0, float(timeout_s)))

    def snapshot(
        self,
        *,
        profile_id: str,
        owner_user_id: str,
        allowed_fact_ids: Optional[Sequence[str]] = None,
    ) -> BridgeSnapshot:
        db_path, missing = _safe_profile_file_status(
            self.hermes_home, "plugin-data", "astakos-followup-bridge", "bridge.db"
        )
        if db_path is None:
            return BridgeSnapshot(
                available=False,
                reason="bridge_db_missing" if missing else "bridge_db_unsafe_path",
            )
        try:
            uri = f"{db_path.resolve().as_uri()}?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=self.timeout_s)) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only=ON")
                conn.execute("PRAGMA trusted_schema=OFF")
                conn.execute("BEGIN")
                ver_row = conn.execute(
                    "SELECT value FROM cursor_meta WHERE key = 'schema_version'"
                ).fetchone()
                if ver_row is None or str(ver_row[0]) != str(EXPECTED_BRIDGE_SCHEMA):
                    return BridgeSnapshot(available=False, reason="bridge_schema_mismatch")

                fu_rows = conn.execute(
                    """
                    SELECT id, bound_fact_id, root_fact_id, status, close_reason,
                           sends_count, max_sends, updated_at_utc
                    FROM followups
                    WHERE profile_id = ? AND owner_user_id = ?
                    ORDER BY updated_at_utc DESC
                    """,
                    (profile_id, owner_user_id),
                ).fetchall()
                fu_by_id: Dict[str, Dict[str, Any]] = {}
                fu_by_fact: Dict[str, Dict[str, Any]] = {}
                for row in fu_rows:
                    d = dict(row)
                    fid = str(d["id"])
                    fu_by_id[fid] = d
                    for key in ("bound_fact_id", "root_fact_id"):
                        fact_id = str(d.get(key) or "").strip()
                        if fact_id and fact_id not in fu_by_fact:
                            fu_by_fact[fact_id] = d

                # Filter candidate_cases strictly to this owner's verified fact_ids / followup_ids.
                if allowed_fact_ids is not None:
                    fids = sorted({str(x).strip() for x in allowed_fact_ids if str(x).strip()})
                    fu_ids = sorted(fu_by_id.keys())
                    clauses: List[str] = []
                    params: List[str] = []
                    if fids:
                        clauses.append(f"source_fact_id IN ({','.join('?' for _ in fids)})")
                        params.extend(fids)
                    if fu_ids:
                        clauses.append(f"followup_id IN ({','.join('?' for _ in fu_ids)})")
                        params.extend(fu_ids)
                    if clauses:
                        cand_rows = conn.execute(
                            f"SELECT source_fact_id, decision, reason, followup_id, updated_at "
                            f"FROM candidate_cases WHERE {' OR '.join(clauses)} ORDER BY updated_at DESC",
                            tuple(params),
                        ).fetchall()
                    else:
                        cand_rows = []
                else:
                    cand_rows = conn.execute(
                        """
                        SELECT source_fact_id, decision, reason, followup_id, updated_at
                        FROM candidate_cases
                        ORDER BY updated_at DESC
                        """
                    ).fetchall()
                conn.execute("ROLLBACK")
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            reason = "bridge_db_locked" if ("locked" in msg or "busy" in msg) else "bridge_db_unreadable"
            return BridgeSnapshot(available=False, reason=reason)
        except Exception:
            return BridgeSnapshot(available=False, reason="bridge_db_unreadable")

        cand_by_fact: Dict[str, Dict[str, Any]] = {}
        for row in cand_rows:
            d = dict(row)
            sfid = str(d.get("source_fact_id") or "").strip()
            if sfid and sfid not in cand_by_fact:
                cand_by_fact[sfid] = d

        by_fact: Dict[str, BridgeFactSummary] = {}
        all_fids = set(fu_by_fact.keys()) | set(cand_by_fact.keys())
        for fact_id in all_fids:
            cand = cand_by_fact.get(fact_id)
            fu = fu_by_fact.get(fact_id)
            if fu is None and cand is not None and cand.get("followup_id"):
                fu = fu_by_id.get(str(cand["followup_id"]))
            by_fact[fact_id] = _derive_bridge_fact_summary(cand, fu)
        return BridgeSnapshot(available=True, reason="ok", by_fact_id=by_fact)


def _derive_bridge_fact_summary(
    cand: Optional[Mapping[str, Any]],
    fu: Optional[Mapping[str, Any]],
) -> BridgeFactSummary:
    c_dec = str((cand or {}).get("decision") or "").strip().lower()
    c_reason = str((cand or {}).get("reason") or "").strip().lower()
    fu_id = str((fu or {}).get("id") or (cand or {}).get("followup_id") or "").strip()
    fu_st = str((fu or {}).get("status") or "").strip().lower()
    fu_close = str((fu or {}).get("close_reason") or "").strip().lower()
    sends = int((fu or {}).get("sends_count") or 0)
    max_sends = int((fu or {}).get("max_sends") or 0)
    upd = str((fu or {}).get("updated_at_utc") or (cand or {}).get("updated_at") or "")

    suppressed = False
    if (c_dec == "suppressed" and c_reason == "owner_cancelled") or fu_st == "cancelled":
        state = "suppressed_owner_cancelled"
        suppressed = True
    elif c_dec == "suppressed" and c_reason == "owner_dismissed":
        state = "suppressed_owner_dismissed"
        suppressed = True
    elif fu_st == "completed" or (c_dec == "suppressed" and c_reason == "confirmed_completion"):
        state = "terminal_completed"
    elif fu_st == "expired" or c_dec == "stale":
        state = "expired"
    elif c_dec == "enrolled" or (fu_st in {"active", "blocked", "needs_recheck", "needs_rebind_review", "uncertain_sent"} and fu_id):
        state = "active_enrolled" if c_dec == "enrolled" else "active_accepted"
    elif c_dec == "accepted":
        state = "active_accepted"
    elif c_dec == "proposed":
        state = "proposed"
    elif c_dec == "rejected" and c_reason == "not_owner_responsibility":
        state = "rejected_not_owner"
    elif c_dec == "suppressed" and c_reason == "confirmed_cancellation":
        state = "terminal_cancelled"
    else:
        state = "untracked"

    return BridgeFactSummary(
        state=state,
        followup_id=fu_id,
        candidate_decision=c_dec,
        candidate_reason=c_reason,
        followup_status=fu_st,
        close_reason=fu_close,
        sends_count=sends,
        max_sends=max_sends,
        notification_suppressed=suppressed,
        updated_at=upd,
    )


def _parse_anchor_utc(raw: Any, *, end_of_day: bool = True) -> Optional[datetime]:
    """Parse ISO date or datetime anchor conservatively into UTC."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        try:
            year, month, day = int(s[0:4]), int(s[5:7]), int(s[8:10])
            if end_of_day:
                return datetime(year, month, day, 23, 59, 59, tzinfo=timezone.utc)
            return datetime(year, month, day, 0, 0, 0, tzinfo=timezone.utc)
        except ValueError:
            return None
    return parse_iso_utc(s)


def _fact_primary_anchor(fv: Mapping[str, Any]) -> Tuple[Optional[datetime], bool, bool]:
    """Return ``(anchor_utc, is_date_anchor, has_deadline_anchor)`` from sanitized ``followup_v1``."""
    has_deadline = bool(fv.get("due_at") or fv.get("deadline"))
    end_dt = _parse_anchor_utc(fv.get("end_at"), end_of_day=True)
    if end_dt is not None:
        return end_dt, True, has_deadline
    ev = fv.get("event")
    if isinstance(ev, dict):
        ev_end = _parse_anchor_utc(ev.get("end_at"), end_of_day=True)
        if ev_end is not None:
            return ev_end, True, has_deadline
        ev_start = _parse_anchor_utc(ev.get("start_at"), end_of_day=True)
        if ev_start is not None:
            return ev_start, True, has_deadline
    for key in ("start_at", "check_at", "recheck_at", "due_at", "deadline", "eta"):
        dt = _parse_anchor_utc(fv.get(key), end_of_day=True)
        if dt is not None:
            return dt, True, has_deadline
    return None, False, has_deadline


def _is_recently_recalled(fact: Mapping[str, Any], now_dt: datetime, grace_days: int) -> bool:
    """Use ONLY explicit ``last_recalled_at`` timestamp — NEVER cumulative ``recall_count``."""
    raw = fact.get("last_recalled_at")
    if not raw:
        return False
    dt = parse_iso_utc(str(raw))
    if dt is None or dt > now_dt:
        return False
    return (now_dt - dt) < timedelta(days=max(0, int(grace_days)))


def classify_horizon(
    fact: Mapping[str, Any],
    fv: Mapping[str, Any],
    bridge: BridgeFactSummary,
    *,
    policy: LifecycleReviewPolicy,
    now_dt: datetime,
) -> Tuple[str, str, str]:
    """Determine ``(horizon_bucket, disposition, reason_code)`` purely from metadata.

    Never equates elapsed time, silence, or notification suppression with real-world
    completion or cancellation. Uncertain, deadline-bearing, high-importance, or
    bridge-unavailable items are kept as ``stale_unresolved`` rather than auto-archived.
    """
    resp = get_followup_responsibility(fact.get("structured_value"))
    category = str(fv.get("category") or "").strip().lower()
    importance = float(fact.get("importance") or 0.7)
    anchor_dt, is_dated, has_deadline = _fact_primary_anchor(fv)
    updated_dt = parse_iso_utc(str(fact.get("updated_at") or fact.get("created_at") or ""))
    last_recalled_dt = parse_iso_utc(str(fact.get("last_recalled_at") or ""))
    activity_dt = max(
        (d for d in (updated_dt, last_recalled_dt) if d is not None),
        default=None,
    )
    recently_recalled = _is_recently_recalled(fact, now_dt, policy.recent_recall_grace_days)

    # 1. Agent-owned commitments (never owner-facing reminders).
    if resp == "agent":
        if is_dated and anchor_dt is not None:
            if now_dt <= anchor_dt:
                return "within_horizon", "awaiting_agent_execution", "agent_scheduled_future"
            elapsed = now_dt - anchor_dt
            if elapsed >= timedelta(hours=policy.agent_dated_archive_hours):
                if policy.enable_auto_archive and importance < policy.high_importance_floor:
                    return "past_archive_horizon", "archived_unconfirmed", "past_agent_schedule_unconfirmed"
                return "past_stale_horizon", "stale_unresolved", "past_agent_schedule_unverified"
            return "post_event_window", "awaiting_agent_execution", "agent_past_due_grace"
        if activity_dt is not None and (now_dt - activity_dt) >= timedelta(days=policy.agent_undated_stale_days):
            return "past_stale_horizon", "stale_unresolved", "stale_agent_undated_unverified"
        return "within_horizon", "awaiting_agent_execution", "agent_undated_pending"

    # 2. Owner suppression is independent and sticky — never conflated with completion or archival.
    suppressed = bridge.notification_suppressed or is_notification_suppressed_followup(fact.get("structured_value"))

    # 3. Fail closed when Bridge state cannot be verified.
    if bridge.state == "bridge_unavailable":
        if is_dated and anchor_dt is not None and (now_dt - anchor_dt) >= timedelta(days=policy.dated_event_archive_days):
            return "past_stale_horizon", "stale_unresolved", "bridge_unavailable_hold"
        if not is_dated and activity_dt is not None and (now_dt - activity_dt) >= timedelta(days=policy.undated_stale_review_days):
            return "past_stale_horizon", "stale_unresolved", "bridge_unavailable_hold"
        return "within_horizon", "active", "bridge_unavailable_hold"

    # 4. Never auto-archive an actively tracked Bridge follow-up.
    if bridge.state in ACTIVE_BRIDGE_STATES:
        return "within_horizon", "active", "bridge_active"

    # 5. Deadline-bearing or high-importance obligations: NEVER auto-archive solely on elapsed time!
    is_protected_obligation = (
        has_deadline
        or category in DEADLINE_BEARING_CATEGORIES
        or importance >= policy.high_importance_floor
    )

    if is_dated and anchor_dt is not None:
        if now_dt <= anchor_dt:
            if suppressed:
                return "within_horizon", "notifications_suppressed", "owner_notifications_suppressed"
            return "within_horizon", "active", "within_event_horizon"
        elapsed = now_dt - anchor_dt
        if elapsed < timedelta(days=policy.dated_event_archive_days):
            if suppressed:
                return "post_event_window", "notifications_suppressed", "owner_notifications_suppressed"
            return "post_event_window", "active", "post_event_grace"
        if is_protected_obligation:
            return "past_stale_horizon", "stale_unresolved", (
                "overdue_important_obligation" if importance >= policy.high_importance_floor
                else "overdue_deadline_obligation"
            )
        if recently_recalled:
            return "past_stale_horizon", "stale_unresolved", "recently_recalled_past_event"
        if category in ONE_SHOT_DATED_CATEGORIES and policy.enable_auto_archive:
            return "past_archive_horizon", "archived_unconfirmed", "past_event_horizon_unconfirmed"
        return "past_stale_horizon", "stale_unresolved", "past_event_review_needed"

    # 6. Undated owner tasks / open-ended goals: never auto-archive solely on elapsed time.
    if suppressed:
        if activity_dt is not None and (now_dt - activity_dt) >= timedelta(days=policy.undated_stale_review_days):
            return "past_stale_horizon", "notifications_suppressed", "suppressed_undated_inactive"
        return "within_horizon", "notifications_suppressed", "owner_notifications_suppressed"

    if activity_dt is not None and (now_dt - activity_dt) >= timedelta(days=policy.undated_stale_review_days):
        return "past_stale_horizon", "stale_unresolved", "stale_undated_unconfirmed"
    return "within_horizon", "active", "undated_active"


def _compute_review_fingerprint(
    *,
    fact: Mapping[str, Any],
    bridge_digest: str,
    agent_digest: str,
    policy_digest: str,
    horizon_bucket: str,
) -> str:
    """Stable fingerprint: changes ONLY when evidence, revision, policy, or horizon bucket changes."""
    payload = "|".join((
        str(fact.get("id") or ""),
        str(int(fact.get("revision") or 1)),
        str(fact.get("updated_at") or ""),
        str(fact.get("last_recalled_at") or ""),
        bridge_digest,
        agent_digest,
        policy_digest,
        horizon_bucket,
    ))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


@dataclass
class LifecycleReviewReport:
    """Zero-PII summary of one bounded lifecycle review pass."""

    dry_run: bool
    skipped_not_due: bool = False
    bridge_available: bool = False
    bridge_reason: str = ""
    items_scanned: int = 0
    skipped_unchanged: int = 0
    dispositions_updated: int = 0
    archived_unconfirmed: int = 0
    stale_unresolved: int = 0
    notifications_suppressed: int = 0
    agent_reconciled: int = 0
    duplicate_candidates_flagged: int = 0
    semantic_calls: int = 0
    cursor_before: str = ""
    cursor_after: str = ""
    next_due_at: str = ""
    duration_ms: float = 0.0
    disposition_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "skipped_not_due": self.skipped_not_due,
            "bridge_available": self.bridge_available,
            "bridge_reason": self.bridge_reason,
            "items_scanned": self.items_scanned,
            "skipped_unchanged": self.skipped_unchanged,
            "dispositions_updated": self.dispositions_updated,
            "archived_unconfirmed": self.archived_unconfirmed,
            "stale_unresolved": self.stale_unresolved,
            "notifications_suppressed": self.notifications_suppressed,
            "agent_reconciled": self.agent_reconciled,
            "duplicate_candidates_flagged": self.duplicate_candidates_flagged,
            "semantic_calls": self.semantic_calls,
            "cursor_before": self.cursor_before,
            "cursor_after": self.cursor_after,
            "next_due_at": self.next_due_at,
            "duration_ms": round(self.duration_ms, 2),
            "disposition_counts": self.disposition_counts,
        }


def _merge_review_telemetry(existing_raw: str, report: LifecycleReviewReport) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "passes": 0,
        "items_scanned": 0,
        "skipped_unchanged": 0,
        "dispositions_updated": 0,
        "archived_unconfirmed_count": 0,
        "stale_unresolved_count": 0,
        "agent_reconciled_count": 0,
        "duplicate_candidates_flagged": 0,
        "bridge_unavailable_passes": 0,
        "duration_ms_total": 0.0,
        "duration_ms_last": 0.0,
        "duration_ms_avg": 0.0,
    }
    if existing_raw:
        try:
            parsed = json.loads(existing_raw)
            if isinstance(parsed, dict):
                base.update(parsed)
        except (ValueError, TypeError):
            pass
    base["passes"] = int(base["passes"]) + 1
    base["items_scanned"] = int(base["items_scanned"]) + report.items_scanned
    base["skipped_unchanged"] = int(base["skipped_unchanged"]) + report.skipped_unchanged
    base["dispositions_updated"] = int(base["dispositions_updated"]) + report.dispositions_updated
    base["archived_unconfirmed_count"] = int(base["archived_unconfirmed_count"]) + report.archived_unconfirmed
    base["stale_unresolved_count"] = int(base["stale_unresolved_count"]) + report.stale_unresolved
    base["agent_reconciled_count"] = int(base["agent_reconciled_count"]) + report.agent_reconciled
    base["duplicate_candidates_flagged"] = int(base["duplicate_candidates_flagged"]) + report.duplicate_candidates_flagged
    if not report.bridge_available:
        base["bridge_unavailable_passes"] = int(base["bridge_unavailable_passes"]) + 1
    total_ms = float(base["duration_ms_total"]) + float(report.duration_ms)
    base["duration_ms_total"] = round(total_ms, 2)
    base["duration_ms_last"] = round(float(report.duration_ms), 2)
    base["duration_ms_avg"] = round(total_ms / max(1, int(base["passes"])), 2)
    return base


class CronReceiptReader:
    """Strictly read-only inspector for Hermes ``cron/jobs.json`` occurrence verification."""

    def __init__(self, hermes_home: Path) -> None:
        self.hermes_home = Path(hermes_home)

    def load_jobs_by_id(self) -> Optional[Dict[str, Dict[str, Any]]]:
        jobs_path, missing = _safe_profile_file_status(self.hermes_home, "cron", "jobs.json")
        if jobs_path is None:
            return {} if missing else None
        try:
            raw = json.loads(jobs_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return None
        jobs = raw.get("jobs") if isinstance(raw, dict) else raw
        if not isinstance(jobs, list):
            return None
        out: Dict[str, Dict[str, Any]] = {}
        for job in jobs:
            if isinstance(job, dict) and isinstance(job.get("id"), str) and job["id"].strip():
                out[job["id"].strip()] = job
        return out


def evaluate_cron_receipt(
    fact: Mapping[str, Any],
    fv: Mapping[str, Any],
    jobs_by_id: Optional[Mapping[str, Mapping[str, Any]]],
) -> Tuple[str, str, bool]:
    """Evaluate verified cron receipt for an agent commitment.

    Returns ``(execution_status, reason_code, verified_complete)``.
    Never treats deletion, disablement, error, or occurrence mismatch as owner cancellation.
    """
    ref = fv.get("agent_execution_ref")
    if not isinstance(ref, dict) or ref.get("kind") != "hermes_cron":
        return "", "", False
    job_id = str(ref.get("job_id") or "").strip()
    if not job_id or jobs_by_id is None:
        return "unknown", "cron_registry_unavailable", False
    job = jobs_by_id.get(job_id)
    if job is None:
        return "unknown", "cron_job_missing", False

    schedule_kind = str(ref.get("schedule_kind") or (job.get("schedule") or {}).get("kind") or "").strip().lower()
    state = str(job.get("state") or "").strip().lower()
    last_status = str(job.get("last_status") or "").strip().lower()
    enabled = job.get("enabled")
    last_run_dt = parse_iso_utc(str(job.get("last_run_at") or ""))
    created_dt = parse_iso_utc(str(fact.get("created_at") or ""))
    verifiable_ok = ref.get("completion_verifiable_by_job_ok") is True

    if last_status == "error":
        return "failed", "cron_last_run_error", False

    if schedule_kind == "once":
        if state == "completed" and last_status == "ok":
            if created_dt is not None and (last_run_dt is None or last_run_dt < created_dt):
                return "unknown", "cron_run_before_creation", False
            if verifiable_ok:
                return "completed", "cron_once_verified_ok", True
            return "attempted", "cron_once_unverified_outcome", False
        if enabled is False and state != "completed":
            return "unknown", "cron_job_disabled", False
        return "scheduled", "cron_once_pending", False

    if schedule_kind == "cron":
        expected_dt = parse_iso_utc(str(ref.get("expected_run_at") or ""))
        if expected_dt is None:
            return "unknown", "recurring_expected_run_missing", False
        if last_run_dt is None:
            return "scheduled", "recurring_not_yet_run", False
        # Strict occurrence window: [expected - 5m, expected + 60m]
        if not (expected_dt - timedelta(minutes=5) <= last_run_dt <= expected_dt + timedelta(minutes=60)):
            return "scheduled", "recurring_occurrence_mismatch", False
        if last_status == "ok":
            if verifiable_ok:
                return "completed", "cron_recurring_verified_ok", True
            return "attempted", "cron_recurring_unverified_outcome", False
        if enabled is False:
            return "unknown", "cron_job_disabled", False
        return "scheduled", "recurring_occurrence_pending", False

    return "unknown", "cron_schedule_kind_unsupported", False


def evaluate_turn_tool_receipt(receipt: Any) -> Tuple[str, str, bool]:
    """Map one sanitized ``ToolExecutionReceipt`` to ``(execution_status, reason, verified_complete)``."""
    status = str(getattr(receipt, "status", "unknown") or "unknown")
    partial = bool(getattr(receipt, "partial", False))
    explicit_complete = bool(getattr(receipt, "has_explicit_completion_signal", False))
    if status == "error":
        return "failed", "tool_receipt_error", False
    if partial:
        return "partially_completed", "tool_receipt_partial", False
    if status == "ok" and explicit_complete:
        return "completed", "tool_receipt_verified_complete", True
    if status == "ok":
        return "attempted", "tool_receipt_ok_unverified", False
    return "unknown", "tool_receipt_unknown", False


class LifecycleReviewer:
    """Bounded, restart-safe Follow-up Lifecycle Reviewer owned by Astakos Memory."""

    def __init__(
        self,
        store: AstakosStore,
        *,
        hermes_home: Optional[Path] = None,
        policy: Optional[LifecycleReviewPolicy] = None,
        bridge_reader: Optional[BridgeLifecycleReader] = None,
        cron_reader: Optional[CronReceiptReader] = None,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self.store = store
        self.hermes_home = Path(hermes_home) if hermes_home is not None else store.db_path.parent.parent
        self.policy = policy or LifecycleReviewPolicy()
        self.bridge_reader = bridge_reader or BridgeLifecycleReader(self.hermes_home)
        self.cron_reader = cron_reader or CronReceiptReader(self.hermes_home)
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    def is_due(self, *, now: Optional[datetime] = None) -> bool:
        if not self.policy.enabled:
            return False
        now_dt = self._utc_now(now)
        meta = self.store.get_lifecycle_meta()
        if meta.get("lifecycle_review_cursor_id", ""):
            return True
        next_raw = meta.get("lifecycle_review_next_due_at", "")
        if not next_raw:
            return True
        next_dt = parse_iso_utc(next_raw)
        return next_dt is None or now_dt >= next_dt

    def _utc_now(self, now: Optional[datetime] = None) -> datetime:
        dt = now or self.clock()
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    def run_pass(
        self,
        ctx: AccessContext,
        *,
        force: bool = False,
        dry_run: bool = False,
        now: Optional[datetime] = None,
    ) -> LifecycleReviewReport:
        t0 = time.perf_counter()
        now_dt = self._utc_now(now)
        now_iso = now_dt.isoformat()
        report = LifecycleReviewReport(dry_run=dry_run)

        if not self.policy.enabled or not ctx.user_id:
            report.skipped_not_due = True
            return report

        meta = self.store.get_lifecycle_meta()
        cursor_before = meta.get("lifecycle_review_cursor_id", "")
        report.cursor_before = cursor_before

        if not force and not cursor_before:
            next_raw = meta.get("lifecycle_review_next_due_at", "")
            next_dt = parse_iso_utc(next_raw) if next_raw else None
            if next_dt is not None and now_dt < next_dt:
                report.skipped_not_due = True
                report.cursor_after = cursor_before
                report.next_due_at = next_raw
                return report

        page = self.store.list_followup_facts_page(
            ctx,
            after_id=cursor_before,
            limit=self.policy.max_items_per_pass,
            include_resolved=False,
            include_archived=False,
            now=now_dt,
        )

        bridge_snap = self.bridge_reader.snapshot(
            profile_id=ctx.profile_id,
            owner_user_id=ctx.user_id,
            allowed_fact_ids=[str(f["id"]) for f in page],
        )
        report.bridge_available = bridge_snap.available
        report.bridge_reason = bridge_snap.reason

        policy_digest = self.policy.digest()
        cron_jobs_by_id = (
            self.cron_reader.load_jobs_by_id()
            if self.policy.enable_agent_reconciliation
            else None
        )
        updates_to_persist: List[Dict[str, Any]] = []
        for fact in page:
            report.items_scanned += 1
            fid = str(fact["id"])
            frev = int(fact.get("revision") or 1)
            fv = project_followup_for_shortlist(fact.get("structured_value")) or {}
            bstate = bridge_snap.state_for(fid)
            agent_status = get_agent_execution_status(fact.get("structured_value"))
            if (
                self.policy.enable_agent_reconciliation
                and get_followup_responsibility(fact.get("structured_value")) == "agent"
                and isinstance(fv.get("agent_execution_ref"), dict)
            ):
                ae_st, ae_reason, ae_verified = evaluate_cron_receipt(fact, fv, cron_jobs_by_id)
                if ae_st:
                    agent_status = ae_st
                    if not dry_run:
                        ae_res = self.store.record_agent_execution_outcome(
                            fid,
                            frev,
                            ctx=ctx,
                            execution_status=ae_st,
                            reason_code=ae_reason,
                            verified_complete=ae_verified,
                            source="cron_receipt",
                            now=now_dt,
                        )
                        if ae_res.get("status") == "updated":
                            frev = int(ae_res.get("revision") or (frev + 1))
                            report.agent_reconciled += 1
                            if ae_res.get("completed"):
                                report.disposition_counts["resolved_completed"] = (
                                    report.disposition_counts.get("resolved_completed", 0) + 1
                                )
                                continue
                    elif ae_verified and ae_st == "completed":
                        report.agent_reconciled += 1
                        report.disposition_counts["resolved_completed"] = (
                            report.disposition_counts.get("resolved_completed", 0) + 1
                        )
                        continue
            agent_digest = agent_status or "-"

            horizon_bucket, disposition, reason_code = classify_horizon(
                fact, fv, bstate, policy=self.policy, now_dt=now_dt,
            )
            effective_disp = disposition
            effective_rev = frev
            if effective_disp == "archived_unconfirmed" and not self.policy.enable_auto_archive:
                effective_disp = "stale_unresolved"

            fp = _compute_review_fingerprint(
                fact=fact,
                bridge_digest=bstate.digest(),
                agent_digest=agent_digest,
                policy_digest=policy_digest,
                horizon_bucket=horizon_bucket,
            )
            existing = self.store.get_followup_lifecycle_review(fid)
            if (
                existing is not None
                and str(existing.get("review_fingerprint") or "") == fp
                and (effective_disp != "archived_unconfirmed" or dry_run)
            ):
                report.skipped_unchanged += 1
                report.disposition_counts[effective_disp] = report.disposition_counts.get(effective_disp, 0) + 1
                continue

            if effective_disp == "archived_unconfirmed" and self.policy.enable_auto_archive:
                if dry_run:
                    report.archived_unconfirmed += 1
                else:
                    arch_res = self.store.archive_unconfirmed_followup(
                        fid,
                        frev,
                        ctx=ctx,
                        reason_code=reason_code,
                        bridge_state=bstate.state,
                        source="lifecycle_review",
                        now=now_dt,
                    )
                    if arch_res.get("status") == "archived":
                        report.archived_unconfirmed += 1
                        effective_rev = int(arch_res.get("revision") or (frev + 1))
                    else:
                        # Concurrently updated or protected — skip without mutating review metadata.
                        continue
            elif effective_disp == "stale_unresolved":
                report.stale_unresolved += 1

            report.disposition_counts[effective_disp] = report.disposition_counts.get(effective_disp, 0) + 1
            if bstate.notification_suppressed:
                report.notifications_suppressed += 1

            updates_to_persist.append({
                "fact_id": fid,
                "fact_revision": effective_rev,
                "owner_user_id": str(fact.get("owner_user_id") or ctx.user_id),
                "fingerprint": fp,
                "disposition": effective_disp,
                "reason_code": reason_code,
                "bridge_state": bstate.state,
                "bridge_followup_id": bstate.followup_id,
                "notification_suppressed": bool(
                    bstate.notification_suppressed or is_notification_suppressed_followup(fact.get("structured_value"))
                ),
                "agent_execution_status": agent_status,
                "allow_archived": (effective_disp == "archived_unconfirmed" and not dry_run),
            })

        # Fair cursor progression: advance if page was full; reset & schedule next watermark otherwise.
        if len(page) == self.policy.max_items_per_pass:
            cursor_after = str(page[-1]["id"])
            next_due_iso = now_iso  # Continue fairly on next pass until wrap-around.
        else:
            cursor_after = ""
            next_due_iso = (now_dt + timedelta(hours=self.policy.min_interval_hours)).isoformat()

        report.cursor_after = cursor_after
        report.next_due_at = next_due_iso
        report.dispositions_updated = len(updates_to_persist)
        report.duration_ms = (time.perf_counter() - t0) * 1000.0

        if not dry_run:
            self._persist_pass(
                ctx=ctx,
                updates=updates_to_persist,
                cursor_after=cursor_after,
                next_due_iso=next_due_iso,
                now_iso=now_iso,
                report=report,
                prev_telemetry_raw=meta.get("lifecycle_review_telemetry_json", ""),
            )

        return report

    def _persist_pass(
        self,
        *,
        ctx: AccessContext,
        updates: Sequence[Mapping[str, Any]],
        cursor_after: str,
        next_due_iso: str,
        now_iso: str,
        report: LifecycleReviewReport,
        prev_telemetry_raw: str,
    ) -> None:
        telemetry = _merge_review_telemetry(prev_telemetry_raw, report)

        def _tx(conn: sqlite3.Connection) -> None:
            for item in updates:
                # Optimistic revision fence: skip item if concurrently updated by an owner turn.
                cur_row = conn.execute(
                    "SELECT status, revision FROM facts WHERE id = ?",
                    (item["fact_id"],),
                ).fetchone()
                allowed_statuses = ("active", "archived") if item.get("allow_archived") else ("active",)
                if cur_row is None or str(cur_row["status"]) not in allowed_statuses or int(cur_row["revision"]) != int(item["fact_revision"]):
                    continue
                self.store.upsert_followup_lifecycle_review_on_conn(
                    conn,
                    fact_id=item["fact_id"],
                    profile_id=ctx.profile_id,
                    owner_user_id=item["owner_user_id"],
                    fact_revision=item["fact_revision"],
                    review_fingerprint=item["fingerprint"],
                    disposition=item["disposition"],
                    reason_code=item["reason_code"],
                    bridge_state=item["bridge_state"],
                    bridge_followup_id=item["bridge_followup_id"],
                    notification_suppressed=item["notification_suppressed"],
                    agent_execution_status=item["agent_execution_status"],
                    now_iso=now_iso,
                )
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('lifecycle_review_cursor_id', ?)",
                (cursor_after,),
            )
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('lifecycle_review_next_due_at', ?)",
                (next_due_iso,),
            )
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('lifecycle_review_last_run_at', ?)",
                (now_iso,),
            )
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('lifecycle_review_telemetry_json', ?)",
                (json.dumps(telemetry, ensure_ascii=False, separators=(",", ":")),),
            )

        self.store._write_tx("lifecycle_review_pass", _tx)


def _resolve_cli_owner(hermes_home: Path) -> AccessContext:
    links_path, missing = _safe_profile_file_status(hermes_home, "astakos_memory", "owner-links.json")
    if links_path is None:
        raise ValueError("missing_owner_links" if missing else "unsafe_owner_links")
    raw = json.loads(links_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("invalid_owner_links")
    desktop = raw.get("desktop") or raw.get("local")
    if not isinstance(desktop, dict) or len(set(desktop.values())) != 1:
        raise ValueError("ambiguous_owner_links")
    owner = next(iter(desktop.values()))
    if not isinstance(owner, str) or not owner.strip() or contains_secret(owner):
        raise ValueError("invalid_owner")
    return AccessContext(
        profile_id=canonical_profile_id(hermes_home),
        user_id=owner.strip(),
        verified_channel="desktop",
        session_id="",
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a bounded, local Follow-up Lifecycle Review pass for Astakos Memory."
    )
    default_home = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
    parser.add_argument("--hermes-home", default=default_home, help="Target Hermes home directory.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect and report without writing.")
    parser.add_argument("--force", action="store_true", help="Run even if 6-hour watermark is not due.")
    parser.add_argument("--max-items", type=int, default=25, help="Max unresolved items per pass (1..200).")
    args = parser.parse_args(argv)

    home = Path(args.hermes_home).expanduser().resolve()
    db_path, missing = _safe_profile_file_status(home, "astakos_memory", "astakos_memory.db")
    if db_path is None:
        print(json.dumps({"status": "error", "reason": "db_missing" if missing else "db_unsafe_path"}))
        return 2

    from .embedder import Embedder  # Avoid importing fastembed for deterministic CLI review.

    class _NoopEmbedder(Embedder):
        model_name = "noop"
        dim = 1

        def embed_documents(self, texts: Sequence[str]):  # pragma: no cover - never invoked in Stage A
            raise RuntimeError("embeddings_not_used_in_deterministic_review")

        def embed_query(self, text: str):  # pragma: no cover - never invoked in Stage A
            raise RuntimeError("embeddings_not_used_in_deterministic_review")

    ctx = _resolve_cli_owner(home)
    store = AstakosStore(db_path, _NoopEmbedder(), profile_id=ctx.profile_id)
    try:
        policy = LifecycleReviewPolicy(max_items_per_pass=max(1, min(200, int(args.max_items))))
        reviewer = LifecycleReviewer(store, hermes_home=home, policy=policy)
        report = reviewer.run_pass(ctx, force=bool(args.force), dry_run=bool(args.dry_run))
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
