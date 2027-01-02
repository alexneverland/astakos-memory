# Future roadmap

Phases 1 (reliability/security), 2 (memory intelligence and Bridge hardening), 3.1 (natural outcome check-ins), 3.2 ([Markdown / Obsidian export](MARKDOWN-EXPORT.md), released in `v0.2.0-rc.14`), 3.3 ([on-demand unified search](UNIFIED-SEARCH.md)), 3.4 ([shared multi-agent memory](SHARED-MULTI-AGENT-MEMORY.md), released in `v0.2.0-rc.13`), and 3.5 (Explorer improvements, released as Explorer `v1.0.0-rc.3`) are completed. Phase 3 real-world follow-up reliability hardening was released in Memory `v0.2.0-rc.15` and Follow-up Bridge `v0.1.0-rc.8`. Follow-up regression simplification was released in Memory `v0.2.0-rc.16`, crowded-context follow-up resolution hardening was released in Memory `v0.2.0-rc.17`, and the bounded provider-neutral second-stage LLM ambiguity resolver was released in Memory `v0.2.0-rc.18` (Bridge `v0.1.0-rc.8` and Explorer `v1.0.0-rc.3` unchanged). Phase 2.4 local reranker was evaluated and intentionally skipped.

Follow-up Lifecycle Management (Stages A–D) was released in Memory `v0.2.0-rc.19` and Follow-up Bridge `v0.1.0-rc.9` (Explorer `v1.0.0-rc.3` unchanged). It adds independent multi-dimensional lifecycle tracking (`followup_lifecycle_reviews` & `followup_dedup_decisions` additive schema-v3 tables), fail-closed read-only Bridge inspection, safe diagnostic-only defaults (`enable_auto_archive=False`), fair cursor-bounded deterministic review with a 6-hour piggyback watermark and standalone local CLI (`python -m astakos_memory.lifecycle_review --dry-run` / `--enable-auto-archive`), nuanced archival (`archived_unconfirmed` with late explicit owner resolution and protected overdue/important obligations), opt-in Bridge post-event `outcome_checkin` with consent-scoped fingerprints, verified 7-state agent execution reconciliation, two-layer duplicate detection with bounded provider-neutral semantic verification (`flag_only` default), a separate `supersede_duplicate_followup()` primitive with rollback-safe suppression preservation, and companion winner `UPDATE` changelog events.

Memory v0.2.0-rc.20 wires the Memory hook to owner-selected lifecycle policies,
connects bounded semantic verification and recovers original episode identity
from authorized revision lineage. It pairs with Bridge v0.1.0-rc.9 and
Explorer v1.0.0-rc.3. See the [safe upgrade sequence](INSTALLATION.md#controlled-upgrade-from-memory-rc19)
and [legacy downgrade gate](BACKUP-AND-ROLLBACK.md#legacy-lifecycle-downgrade-gate).


Memory v0.2.0-rc.21 adds opt-in verified automatic duplicate resolution with
flag_only as the default. Bridge v0.1.0-rc.10 enforces explicit source suppression
for follow-up creation and dispatch. Explorer v1.0.0-rc.4 reads the installed
Bridge's consent policy for delivery status.

Memory v0.2.0-rc.22 adds optional Curator-suggested `followup_v1.checkin_delay_hours`
(`1..48`) inside the existing single LLM call (zero extra calls, Schema v3 unchanged).
Paired Bridge v0.1.0-rc.11 adds opt-in deterministic adaptive outcome check-in
scheduling (`automatic_adaptive_outcome_checkin: false` by default, consent-scoped
fingerprint, fallback to `automatic_recheck_hours.outcome_checkin`). Memory v0.2.0-rc.23 extends the `verified_auto` Bridge compatibility gate to
accept both Bridge v0.1.0-rc.10 and v0.1.0-rc.11; Explorer v1.0.0-rc.5 adds
authoritative Bridge v0.1.0-rc.11 live and automatic policy status support.

Memory `v0.2.0-rc.24` (PR #80) fixes contextual short-reply resolution, scopes
`arrived` to event-like categories, flattens nested `event.{start_at,end_at}`
timestamps, hardens structured tool execution receipts without shell stdout
heuristics, enforces the `allow_tool_receipts` privacy veto, and extends
`verified_auto` to accept Bridge `v0.1.0-rc.10`, `v0.1.0-rc.11`, and
`v0.1.0-rc.12`. Paired Bridge `v0.1.0-rc.12` (PR #45) adds bounded
consent-renewal grant reconciliation without resetting schedules or send
budgets, and Explorer `v1.0.0-rc.6` adds authoritative Bridge `v0.1.0-rc.12`
policy status support.

Planned future enhancements (documented only, not yet implemented):

1. **Dedicated structured execution receipt for `personal-messenger`**: expose
   an explicit, non-shell structured JSON receipt contract with action-level
   correlation and verification flags, without weakening existing shell-output
   safeguards.
2. **Explicit capability-based compatibility negotiation** *(released in Memory `v0.2.0-rc.25`, Bridge `v0.1.0-rc.13`, and Explorer `v1.0.0-rc.7`)*: Bridge publishes `astakos_capabilities.json` (`contract_version: 1`) with independently versioned `verified_dedup_safety` and `authoritative_policy_status` contracts. Memory and Explorer validate these contracts first (with strict fail-closed rejection and zero fallback when present/malformed/unsafe) and retain bounded legacy version allowlists solely for older Bridge releases lacking the manifest. Breaking changes to `contract_version`, schema versions, or capability versions legitimately require upgrading consumers.

Separately scoped follow-up items remain open for dedicated design/review: (1) date-only `appointment → outcome_checkin` category transitions, and (2) Bridge `REVOKE`/`RESTORE` proposal reactivation (kept separate so existing revocation safety invariants are not weakened).

Hermes SDK/Marketplace publication remains a separate future track once the official SDK supports the required capabilities. Keep official mechanisms, avoid core patches, new dependencies or extra LLM calls without justified benefit. No hardcoded example-specific policy. Implement only reproduced gaps using isolated branches, tests and review. Release in batches.
