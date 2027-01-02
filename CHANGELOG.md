# Changelog

All notable changes to Astakos Memory are documented in this file.

## [0.2.0-rc.25] - 2027-01-02

- Replace hardcoded Bridge release-version allowlists in `BridgeLifecycleReader.verified_dedup_ready()` with explicit, versioned capability-based compatibility negotiation (`astakos_capabilities.json`, `contract_version: 1`, `verified_dedup_safety.version: 1`, `schema.bridge_db: 6`, `schema.memory_db: 3`) via `inspect_bridge_capabilities()` in `astakos_memory/diagnostics.py` ([PR #82](https://github.com/alexneverland/astakos-memory/pull/82)).
- Retain the bounded legacy release-version allowlist (`0.1.0-rc.10`–`0.1.0-rc.12`) strictly when `astakos_capabilities.json` is genuinely absent. When the manifest exists, is malformed, oversized, deeply nested, symlinked, or incompatible, fail closed with zero fallback to the legacy allowlist.
- Harden capability manifest parsing with bounded reads (`fh.read(_MAX_CAPABILITIES_BYTES + 1)`), `RecursionError` handling, duplicate-key/non-finite rejection, strict integer/bool type checks, and symlink guards.
- Strengthen runtime `verified_dedup_ready()` safety gates in `lifecycle_review.py` to also check `claimed`/`uncertain` `delivery_attempts`, `uncertain_sent`, active/corrupt leases, and overlapping active/quarantined `owner_delivery_reservations`.
- Surface read-only `capability_negotiation` metadata in unified diagnostics without PII.
- Pair with Astakos Follow-up Bridge `v0.1.0-rc.13` (CI pinned to immutable merged Bridge commit `8ceb4ee9911392049fd6ec299e2232d1c6891624`) and Astakos Memory Explorer `v1.0.0-rc.7` (Schema v3 unchanged, zero new dependencies, zero extra LLM calls).

## [0.2.0-rc.24] - 2027-01-01

- Fix contextual short-reply resolution, scope `arrived` -> `in_progress` strictly to event-like categories (`outcome_checkin`, `appointment`, `commitment`) without altering `delivery` completion semantics, and flatten nested `event.{start_at,end_at}` timestamps ([PR #80](https://github.com/alexneverland/astakos-memory/pull/80)).
- Harden tool execution receipts by removing all arbitrary shell/terminal stdout heuristics (`_UNTRUSTED_SHELL_TOOLS`), requiring non-shell structured JSON verification flags with action-level metadata correlation (recipient alone is never sufficient), propagating the `allow_tool_receipts` privacy veto (`had_private`/`had_secret`) into `curate_turn()`, neutralizing `<`/`>` inside `<untrusted_previous_assistant_turn>`, and reporting `stale_revision` accurately in the NOOP fallback.
- Extend `BridgeLifecycleReader.verified_dedup_ready()` allowlist to accept Astakos Follow-up Bridge `0.1.0-rc.10`, `0.1.0-rc.11`, and `0.1.0-rc.12` while preserving all fail-closed safety checks (schema v6, read-only SQLite, unsafe-path guard, claimed delivery deferral, and rejection of unsupported versions). Update CI paired delivery-fence fixture to Bridge `bf7c5091b3703fe30b9595f6f2f11cdb3759c1e2`.
- Pair with Astakos Follow-up Bridge `v0.1.0-rc.12` and Astakos Memory Explorer `v1.0.0-rc.6` (Schema v3 unchanged; zero extra LLM calls on normal turns).
- Future enhancements documented (not implemented yet): (1) dedicated structured execution receipt for `personal-messenger` without weakening shell-output safeguards, and (2) explicit capability-based compatibility negotiation between Memory, Bridge, and Explorer so compatible Bridge releases do not repeatedly require version allowlist updates.

## [0.2.0-rc.23] - 2026-12-31

- Explicitly allow both Astakos Follow-up Bridge `0.1.0-rc.10` and `0.1.0-rc.11` in `BridgeLifecycleReader.verified_dedup_ready()` so `verified_auto` duplicate resolution stays compatible with Bridge `v0.1.0-rc.11` while preserving all existing safety checks (schema v6, read-only SQLite, unsafe-path guard, claimed delivery deferral, and fail-closed rejection of unsupported versions).
- Add regression coverage for Bridge `0.1.0-rc.10` and `0.1.0-rc.11` acceptance, unsupported version rejection, and safety checks on `rc.11`, and update CI paired delivery-fence fixture to Bridge `v0.1.0-rc.11` (`0686c46eca20f32b880e1d4e72b200136465572b`).
- Pair with Astakos Follow-up Bridge `v0.1.0-rc.11` and Astakos Memory Explorer `v1.0.0-rc.5` (Schema v3 unchanged; zero additional LLM calls).

## [0.2.0-rc.22] - 2026-12-31

- Add optional structured `followup_v1.checkin_delay_hours` (integer `1..48`) guidance to the existing single-call Memory Curator prompt for adaptive `outcome_checkin` scheduling with zero additional LLM calls, provider neutrality, no hardcoded event-type rules, and Schema v3 unchanged.
- Validate and sanitize `checkin_delay_hours` in `astakos_memory/followup.py` strictly for pending `outcome_checkin`, `appointment`, `commitment`, and `task` envelopes; drop invalid or out-of-range values safely without discarding valid facts, reconcile updates and explicit `null` removals in `reconcile_followup_patch()`, and strip the field on resolution.
- Pair with Astakos Follow-up Bridge `v0.1.0-rc.11` (opt-in `automatic_adaptive_outcome_checkin: false` by default with automatic fallback to `automatic_recheck_hours.outcome_checkin`, preserving existing consent fingerprints until opted in) and remain compatible with Explorer `v1.0.0-rc.4`.
- [Memory PR #77](https://github.com/alexneverland/astakos-memory/pull/77) passed GitHub CI (3/3) and Codex code review (0 findings). Paired Hermes runtime verification ran 679 tests with 0 failures and 0 errors.

## [0.2.0-rc.21] - 2026-12-31

- Add opt-in verified automatic deduplication for unresolved duplicates of confirmed completions. Require a current positive cached semantic decision and independent evidence of the same original episode and action. Keep flag_only as the installation default.
- Preserve canonical outcomes, history, suppression and owner acknowledgment semantics. Remove copied episode aliases across erased historical revisions while retaining a content-free delivery stop.
- Require Bridge v0.1.0-rc.10 for automatic resolution when Bridge is installed. Pair with Explorer v1.0.0-rc.4. Follow the [controlled upgrade and opt-in instructions](docs/INSTALLATION.md#controlled-opt-in-to-verified-automatic-deduplication).
- [Memory PR #75](https://github.com/alexneverland/astakos-memory/pull/75) passed GitHub CI and Codex review. The paired Hermes run passed 674 tests with one POSIX-only skip on Windows. The synthetic cache regression made no additional provider calls.

## [0.2.0-rc.20] - 2026-12-31

- Apply the configured lifecycle policy in the Hermes provider at initialization and after authorized turns. Preserve the existing diagnostic defaults, fair review cursor and safe opt-in.
- Connect the existing semantic verifier with a persistent revision cache and daily request budget. Limit each pass to one dispatch and three pairs. Semantic duplicate decisions remain flag-only.
- Preserve original episode calendar anchors on terminal revisions and recover missing identity only through an authorized, unambiguous revision chain. Keep separate recurring events and related commitments distinct.
- Preserve notification suppression and lifetime send budgets independently of owner acknowledgment. The rollback gate refuses an unsafe downgrade to Memory rc.18 or Bridge rc.8.
- Require a [controlled upgrade from rc.19](docs/INSTALLATION.md#controlled-upgrade-from-memory-rc19) when action flags were already configured. Pause review before replacing plugin files, preview on a disposable snapshot and reactivate only approved policies.
- A synthetic real-model run through the Hermes hook flagged one duplicate in one provider dispatch (556 tokens). A second due review after reopening reused the cached decision and made zero provider calls. Both facts, their revisions and their pending outcomes were preserved.
- Pair with Follow-up Bridge v0.1.0-rc.9 and Memory Explorer v1.0.0-rc.3. See [Memory PR #73](https://github.com/alexneverland/astakos-memory/pull/73) and [Bridge PR #40](https://github.com/alexneverland/astakos-followup-bridge/pull/40).

## [0.2.0-rc.19] - 2026-12-30

Follow-up Lifecycle Management (Stages A–D, PR #71, merged at `4287b74`), paired with Follow-up Bridge `v0.1.0-rc.9` (schema v6, unchanged) and Memory Explorer `v1.0.0-rc.3` (unchanged). Schema v3 unchanged; zero new dependencies.

- **Additive schema-v3 lifecycle tracking & safe opt-in defaults (`astakos_memory/lifecycle_review.py`, `astakos_memory/store.py`, `astakos_memory/__init__.py`, `astakos_memory/diagnostics.py`)**:
  - Adds zero-PII auxiliary tables `followup_lifecycle_reviews` and `followup_dedup_decisions` (both purged in `_hard_delete_facts_on_conn()`).
  - Separates fact visibility, real-world commitment outcome, Bridge notification state (read strictly `?mode=ro` + `PRAGMA query_only=ON`, failing closed to `bridge_unavailable`), and lifecycle review disposition.
  - Safe first-startup defaults: `lifecycle_review_enabled` defaults to `True` (diagnostic-only disposition tracking), while `enable_auto_archive`, `enable_agent_reconciliation`, `enable_duplicate_detection`, and `semantic_dedup_enabled` all default to `False` everywhere (parsed safely via `_parse_bool_flag()`). Local CLI (`python -m astakos_memory.lifecycle_review`) defaults to diagnostic-only and supports `--dry-run` (zero DB writes) and explicit `--enable-auto-archive`.
  - Keyset-paginated `list_followup_facts_page()` pushes a JSON1 `NOT IN (FOLLOWUP_RESOLVED | FOLLOWUP_STATUS_ALIASES)` exclusion filter into SQL so 100+ leading resolved facts never starve later pending commitments while preserving accented Greek/hyphenated pending statuses.
  - Adds `lifecycle_review.py` to `scripts/install_plugin.py` (`25` installed entries, `23` Python files).
- **Safe archival & late explicit owner resolution (`store.py`, `curator.py`)**:
  - `archive_unconfirmed_followup()` preserves the original pending `followup_v1.status` (never fabricating completion/cancellation); deadline-bearing, high-importance (`>= 0.85`), undated, recently recalled (`last_recalled_at`), and active Bridge commitments are protected from auto-archival.
  - `resolve_archived_followup()` allows late explicit owner resolution via curator while keeping `archived_unconfirmed` out of active ambiguity pools and enforcing `pending_completion_validator` transactionally.
  - Suppressed commitments remain `active` and visible to conversational resolution and `rc.18` ambiguity checks.
- **Verified 7-state agent execution reconciliation (`hygiene.py`, `lifecycle_review.py`, `store.py`)**:
  - `ToolExecutionReceipt` maps generic `exit_code=0` to `attempted` (never `completed`). `CronReceiptReader` requires exact `job_id` correlation and matching occurrence windows (`record_agent_execution_outcome()`).
- **Two-layer duplicate detection & rollback-safe suppression (`lifecycle_review.py`, `store.py`)**:
  - Layer-1 deterministic pre-filter (exact scope, matching responsibility, anti-recurring date veto, entity/signal conflict veto, cosine `>= 0.86` or title+date+category). Optional Layer-2 provider-neutral semantic verification defaults to `flag_only`, capped at `<= 1` call/pass, `<= 3`/UTC day, `<= 3` pairs/call, revision-cached.
  - `supersede_duplicate_followup()` preserves both episode keys, entity, relationships, and suppression, emits a companion `UPDATE` `curator_log` entry for `winner_id` so Bridge always re-evaluates the winning episode, and sets `acknowledged=True` (clearing `check_at`/`recheck_at`) on pending suppressed winners so rollback to `rc.18` sanitizer or `rc.8` Bridge never silently reactivates notifications.
  - `LifecycleReviewer` persists `dup_only_updates` independently when duplicate metadata changes even if a fact's horizon fingerprint is unchanged.
- **Verification (Hermes Python `3.14.9`)**:
  - Complete paired Memory suite (`HERMES_WORKSPACE`, `ASTAKOS_BRIDGE_REPO`, `ASTAKOS_EXPLORER_REPO`, `BRIDGE_TEST_HERMES=1`, `ASTAKOS_REQUIRE_PAIRED_MEMORY=1`): `655` ran (`654` passed, `0` failed, `0` errors, `1` skipped: POSIX-only `test_markdown_export.py::test_posix_permission_fail_closed` on Windows; runs on Linux CI).
  - Paired Bridge suite (`ASTAKOS_REQUIRE_LIFECYCLE_TESTS=1`): `326/326` passed (`0` skipped).
  - Explorer `v1.0.0-rc.3`: `38/38` Python + `1/1` Node JS (`0` skipped).
  - Isolated plugin install (`25` entries, `23` `.py` files) and namespace import verified; `tools.plugin_guard.scan_plugin`: `verdict=safe` (`5` pre-existing baseline findings, `0` new).
  - Rollback gate verified against archived `v0.2.0-rc.18` `sanitize_followup_v1()` and `v0.1.0-rc.8` Bridge `candidate_rules`.
  - Bounded 1-call real-model dedup eval (`openai-codex/gpt-6.2-sol`, `allow_fallback=False`): `3/3` correct in `1` call (`1,014` tokens).
  - GitHub CI `3/3` green on PR #71 (`d47c066`); all 3 Codex review threads resolved.

## [0.2.0-rc.18] - 2026-12-30

Bounded, provider-neutral second-stage LLM ambiguity resolution for pending follow-ups (PR #69, merged at `bead1dc`), paired with Follow-up Bridge `v0.1.0-rc.8` (schema v6, unchanged) and Memory Explorer `v1.0.0-rc.3` (unchanged). Schema v3 unchanged; zero new dependencies.

- **Bounded ambiguity resolver (`astakos_memory/ambiguity_resolver.py`, `astakos_memory/curator.py`)**:
  - Preserves the single-call Curator path (`0` extra LLM calls) for routine chat, `NOOP`, ordinary `ADD`, unambiguous follow-ups, bare zero-overlap replies (`<= 3` tokens or short confirmations), strict native swipe-replies, and all hard safety rejections (`conflicting_completion_date`, authorization, bot turns, stale revisions, secrets, `<private>`).
  - Escalates at most once per eligible owner turn (`max_retries=0`, `max_tokens=450`, batched across all escalated proposals), reusing the exact configured Curator provider, model, and `allow_fallback` setting strictly outside any SQLite write transaction (`network_window()`).
  - Language-agnostic and domain-neutral (no hardcoded model names, object rules, or verb lists). Sends only owner-authored text, optional advisory reminder texts, and compact redacted summaries of the proposed resolution and authorized competing candidates (Tier 1 target → Tier 2 close siblings → Tier 3 same-entity/topic structural competitors; fails closed with `0` extra calls if relevant competitors exceed the cap of `8`).
  - Enforces strict unique JSON output (`resolve`/`abstain`), exact authorized target match, verbatim substantive owner `evidence_span`, non-conflicting dates, and disjoint targets/spans across multi-proposal turns. Snapshots merged lexical + structural competitor revisions and revalidates target and competitor revisions at commit time, failing closed (`stale_revision` / `target_not_active:*` / `StaleCuratorResponse`, zero partial writes) on concurrent changes.
- **Zero-PII telemetry & installer (`astakos_memory/store.py`, `astakos_memory/diagnostics.py`, `scripts/install_plugin.py`)**:
  - Persists aggregate counters in `schema_meta['ambiguity_resolver_telemetry_json']` via `stats_only` writes (invocations, `resolved`/`abstained`/`failed` outcomes, safe detail codes, provider/model, latency, measured token usage, and extra calls per turn). Exposed in `get_diagnostics()` and live/standalone `collect_unified_diagnostics()`.
  - Added `ambiguity_resolver.py` to `scripts/install_plugin.py` (`PLUGIN_FILES`, `23` installed files).
- **Intentional boundary & measured overhead**:
  - Extraction misses where the primary Curator emits only `ADD` or `NOOP` (without a pending-completion `UPDATE`) intentionally stay at `0` additional LLM calls to avoid paying a second model call on routine `ADD`/`NOOP` turns.
  - Isolated synthetic live-LLM evaluation (`openai-codex` / `gpt-6.2-sol`, `allow_fallback=False`, local cached MPNet): `0` extra calls / tokens on clear follow-ups, genuine `NOOP`s, and routine chat; `+1` call (`~881–1,023` total tokens: `800–935` prompt + `71–88` completion; `~2.45–2.84 s` latency) only when an eligible ambiguous `UPDATE` escalates.
- **Verification (Hermes Python `3.14.9`, full integration env vars)**:
  - Complete Memory suite (`HERMES_WORKSPACE`, `ASTAKOS_BRIDGE_REPO`, `ASTAKOS_EXPLORER_REPO`, `BRIDGE_TEST_HERMES=1`, `ASTAKOS_REQUIRE_PAIRED_MEMORY=1`): `626` ran (`625` passed, `0` failed, `0` errors, `1` skipped: POSIX-only `test_markdown_export.py::test_posix_permission_fail_closed` on Windows).
  - Paired Bridge `v0.1.0-rc.8` (`074ce7c`) suite: `311/311` passed (`0` skipped).
  - Explorer `v1.0.0-rc.3` compatibility suite: `38/38` Python (`0` skipped, `54.7ms` perf) + `1/1` Node JS (`v24.13.0`, `81.3ms`).
  - Isolated plugin install (`23/23` files) and synthetic namespace import verified (`register` callable, `ambiguity_resolver` loaded).
  - Hermes `plugins_install_scan.scan_plugin`: `verdict=safe` (`5` pre-existing baseline findings, `0` new).
  - GitHub CI `3/3` green on PR #69 (`d9e5cae`); Codex review thread `#5100746357` resolved after aligning `AGENTS.md`.

## [0.2.0-rc.17] - 2026-12-30

Crowded-context follow-up resolution fix (PR #67, merged at `1ad7f43`), paired with Follow-up Bridge `v0.1.0-rc.8` (schema v6, unchanged) and Memory Explorer `v1.0.0-rc.3` (unchanged). Schema v3 unchanged; zero new dependencies; zero extra runtime LLM calls.

- **Crowded-context ambiguity detection (`astakos_memory/followup.py`, `astakos_memory/curator.py`)**:
  - Folded `_AMBIGUITY_STOPWORDS` through `fold_greek()` so Greek final-sigma stopwords (e.g. `στις` → `στισ`) no longer leak as identifying tokens.
  - Removed global single-token competitor expansion in `competing_pending_followups()` and restricted `other_unique_hit` vetoes strictly to close same-category siblings (`_is_close_sibling()`), eliminating incidental lexical collisions from unrelated pending obligations.
  - Required at least one distinguishing token beyond category stems and tokens shared with other same-category pending items whenever 2+ pending follow-ups share a category (rejecting generic replies such as `"The task is done."` with `clarification_required`).
  - Added transient (never persisted) verbatim `evidence_span` grounding with secret/private checks, disjoint peer resolution for multi-completion messages, and full-identity episode contradiction grouping `(owner_user_id, canonical_category, episode_key, applicable_channel)`.
  - Listed `evidence_span` in `_CURATOR_SYSTEM_PROMPT`'s `Allowed keys` line while trimming redundant phrasing (`5,859` chars `< 5,900`).
- **Year-aware, `date_order`-aware completion date validation (`astakos_memory/followup.py`, `astakos_memory/curator.py`, `astakos_memory/__init__.py`)**:
  - Honored configured `store.date_order` (`dmy` / `mdy` / `None`) across ISO, dotted, and slash dates, masking valid date spans before bare-number extraction.
  - Upgraded `_text_calendar_dates()` / `_has_conflicting_date()` to year-aware `(year|None, month, day)` tuples so explicit wrong-year references always reject across all categories.
  - Distinguished fixed-date `appointment` anchors and competing siblings from unique non-appointment tasks, allowing plausible retrospective actual completion dates within `[min(target_anchor, observed_at, created_at), max(ref_dates)]` while rejecting pre-creation, wrong-year, and future dates.
  - Tightened `_CALENDAR_SLASH_RE` and added `_is_fractional_measurement()` so fractional measurements (e.g. `3/8-inch`, `3/8"`, `1 3/8 wrench`, `1/2 tablet`, `1/2 κιλό`) and partial regex boundaries are excluded without affecting legitimate DMY/MDY dates (including `"on 3/8 in Athens"`).
  - Validated every explicit date mention in the full owner message — including dates outside a truncated `evidence_span` — excluding only peer-owned confirmation dates.
- **Separately tracked (out of scope)**:
  - Date-only `appointment → outcome_checkin` category transitions.
  - Bridge `REVOKE`/`RESTORE` proposal reactivation (kept separate so revocation safety invariants are not weakened).
- **Verification (Hermes Python `3.14.9`)**:
  - Full Memory suite (complete paired env: `HERMES_WORKSPACE`, `ASTAKOS_BRIDGE_REPO`, `ASTAKOS_EXPLORER_REPO`): `612` ran (`611` passed, `0` failed, `0` errors, `1` skipped: POSIX-only `test_markdown_export.py::test_posix_permission_fail_closed` on Windows; runs on Linux CI Python `3.11` & `3.12`).
  - Paired Bridge `v0.1.0-rc.8` suite (`BRIDGE_TEST_HERMES=1`, `ASTAKOS_REQUIRE_PAIRED_MEMORY=1`): `311/311` passed (`0` skipped).
  - Explorer `v1.0.0-rc.3` compatibility suite: `38/38` Python + `1/1` Node JS (`0` skipped).
  - Hermes `plugins_install_scan.scan_plugin`: `verdict=safe` (`5` pre-existing baseline findings, `0` new).
  - Bounded 4-call isolated live curator evaluation (`openai-codex` / `gpt-6.2-sol`, `allow_fallback=False`, real MPNet embedder, 18-fact anonymized crowded DB, `prod_untouched=True`): all 3 writing calls emitted top-level `evidence_span=True` (`1_separate_call` `ops_applied=1`, `2_separate_football` `ops_applied=1`, `3_combined_both` `ops_applied=2`, `4_genuinely_ambiguous` `ok_noop` `ops_applied=0`); zero-LLM replay against real Bridge binding hashes + `track_status` rule closed completed items cleanly as `completed / structured_status_completed` and kept ambiguous items `active` (`errors=0`).
  - GitHub CI `3/3` green on PR #67 (`5f30dda`); Codex review threads resolved (`#5095825608`, `#5095897217`, `#5096048561`, `#5096167255`, `#5096260449`, `#5096260455`, `#5096260464`).

## [0.2.0-rc.16] - 2026-12-30

Follow-up regression simplification (PR #65, merged at `bd188fc`), paired with Follow-up Bridge `v0.1.0-rc.8` (schema v6, unchanged) and Memory Explorer `v1.0.0-rc.3` (unchanged). Schema v3 unchanged; zero new dependencies; zero extra runtime LLM calls.

- **Ambiguity detection simplification (`astakos_memory/followup.py`, `astakos_memory/__init__.py`)**:
  - Removed unconditional category-only competition from `competing_pending_followups()` (correcting the `37be563` / `a7d5fef` regression).
  - Excluded `responsibility="agent"` tasks from owner-facing ambiguity detection.
  - Allowed explicit authorized `astakos_remember(replaces_id, expected_revision)` updates to proceed when unrelated tasks exist, while still refusing to guess on genuinely ambiguous same-entity items even when a model supplies an ID.
- **Strict native/batch binding vs. advisory unthreaded reminders (`astakos_memory/reminder_context.py`, `astakos_memory/batch_confirmation.py`, `astakos_memory/curator.py`)**:
  - Kept strict target binding for native Telegram swipe replies (`reply_to_message_id`) and interactive multi-item batch confirmations (`astakos_confirm_batch`), including genuine `batch_size > 1` and shared `message_id` batches.
  - Treated unthreaded consecutive and Hermes-merged single `Astakos · ` reminders as advisory context pinned alongside normal retrieval (`<untrusted_recent_reminders>`), so stale/closed single receipts never suppress ordinary memory extraction.
  - Evaluated candidate receipts individually inside the 5-second receipt window before declaring `BATCH`, returning `("AMBIGUOUS", 0, "")` → `_unresolved("receipt_ambiguous")` for distinct single deliveries with identical text (preserving fail-closed blocking).
  - Supported digest-backed truncated `last_sent_summary` values (`<= 240` chars ending in `…`) when verifying Hermes-merged reminders longer than 240 characters (`observed=None`), keeping full SHA-256 verification and negative-control rejection intact.
- **Abandoned status canonicalization & privacy-safe observability (`astakos_memory/followup.py`, `astakos_memory/curator.py`)**:
  - Canonicalized `abandoned`, `εγκαταλείφθηκε`, and `egkataleifthike` to `cancelled` in `canonical_status()` without weakening envelope validation.
  - Replaced collapsed `invalid_op` metrics with static ASCII outcome codes (`clarification_required`, `reminder_target_mismatch`, `invalid_schema`, `stale_revision`, `auth_rejected`) with zero private user text in metrics or logs.
- **Separately tracked (out of scope)**:
  - Date-only `appointment → outcome_checkin` category transitions.
  - Bridge `REVOKE`/`RESTORE` proposal reactivation (kept separate so revocation safety invariants are not weakened).
- **Verification (Hermes Python `3.14.9`)**:
  - Full Memory suite (complete paired env: `HERMES_WORKSPACE`, `ASTAKOS_BRIDGE_REPO`, `ASTAKOS_EXPLORER_REPO`): `580` ran (`579` passed, `0` failed, `0` errors, `1` skipped: POSIX-only `test_markdown_export.py::test_posix_permission_fail_closed` on Windows; runs on Linux CI Python `3.11` & `3.12`).
  - Paired Bridge `v0.1.0-rc.8` suite (`BRIDGE_TEST_HERMES=1`, `ASTAKOS_REQUIRE_PAIRED_MEMORY=1`): `311/311` passed (`0` failed, `0` errors, `0` skipped).
  - Explorer `v1.0.0-rc.3` compatibility suite: `38/38` Python + `1/1` Node JS (`0` skipped).
  - Hermes `plugins_install_scan.scan_plugin`: `verdict=safe` (`5` pre-existing baseline findings, `0` new).
  - Bounded isolated live curator evaluation on `fb2c001` (`openai-codex` / `gpt-6.2-sol`, `allow_fallback=False`, real MPNet embedder, synthetic anonymized fixtures, `prod_untouched=True`): `3/3` passed (nearby consecutive single reminders 1s apart, Hermes-merged 283-char truncated reminder + short reminder, explicit Greek cancellation alongside unrelated owner & agent tasks). Prior `2b7b40a` evaluation also passed `5/5`.
  - GitHub CI `3/3` green on PR #65 (`fb2c001`); Codex review clean (`0` findings).

## [0.2.0-rc.15] - 2026-12-29

Phase 3 real-world follow-up reliability hardening (PR #63), paired with Follow-up Bridge `v0.1.0-rc.8` (schema v6) and Memory Explorer `v1.0.0-rc.3`. Schema v3 unchanged; zero new dependencies; zero extra LLM calls.

- **Underway / acknowledged follow-up tracking (`astakos_memory/store.py`, `astakos_memory/followup.py`, `astakos_memory/__init__.py`)**:
  - Support `acknowledged=True` for started/in-progress commitments without falsely closing ongoing commitments.
  - Separate notification suppression from unresolved-episode eligibility via `include_acknowledged=True` across explicit rescheduling (`_schedule_reminder_tool()`), lifecycle validity preservation (`preserve_pending_lifecycle`), `competing_pending_followups()`, `update_fact()`, `record_feedback("outdated")`, and curator completion validation/ambiguity checks.
  - Align SQL `list_active_pending_followups()` filtering with the Python validator's `check_at`/`recheck_at` precedence.
- **Broadened `outcome_checkin` & indirect completion contracts (`astakos_memory/curator.py`)**:
  - Extract `outcome_checkin` with `responsibility="owner"` for important ongoing personal/family events and date-only or approximate-time plans (even when the underlying event involves another person), avoiding duplicate check-ins per episode and keeping routine/resolved remarks as `NOOP`.
  - Use `verification_state="user_confirmed"` when unmistakable owner-stated evidence resolves a unique pending tracked follow-up, while preserving `NOOP` / clarification on ambiguous or competing evidence.
  - Added regression coverage in `tests/test_phase3_followup_reliability.py`.
- **Verification (Hermes Python `3.14.9`)**:
  - Full Memory suite: `570` ran (`569` passed, `0` failed, `1` skipped: POSIX-only `test_markdown_export.py` permission test on Windows).
  - Paired Bridge `v0.1.0-rc.8` suite (`BRIDGE_TEST_HERMES=1`, `ASTAKOS_REQUIRE_PAIRED_MEMORY=1`): `311/311` passed (`0` skips).
  - Explorer `v1.0.0-rc.3` compatibility suite: `38/38` Python + `1/1` Node JS (`0` skips).
  - Hermes `tools.plugin_guard.scan_plugin`: `verdict=safe` (`5` pre-existing baseline findings, `0` new).
  - Isolated unmocked live curator evaluation (`openai-codex` / `gpt-6.2-sol`, synthetic anonymized scenarios): `6/6` passed end-to-end.
  - GitHub CI `3/3` green on PR #63 (`a1f5434`); Codex review clean (`👍`).

## [0.2.0-rc.14] - 2026-12-29

Phase 3.2 [Markdown / Obsidian Export](docs/MARKDOWN-EXPORT.md), paired with Follow-up Bridge `v0.1.0-rc.7` (schema v6) and Memory Explorer `v1.0.0-rc.3` (PR #61). Schema v3 unchanged; zero new dependencies; zero extra LLM calls.

- **Optional, owner-authorized, strictly read-only CLI export (`astakos_memory/markdown_export.py`, `scripts/install_plugin.py`, `docs/MARKDOWN-EXPORT.md`)**:
  - Run via `python -m astakos_memory.markdown_export --output <DIR> [--channel ...] [--include-historical] [--dry-run] [--owner ...] [--as-of ...]`.
  - Fail-closed owner verification via `owner-links.json` (refusing missing, corrupt, symlinked, or conflicting mappings); strictly excludes `forgotten`, `revoked`, erased, `session`, foreign-owner, other-profile, unverified-channel, secret, and `<private>` rows, plus embeddings, `structured_value_json` (`followup_v1` / Bridge data), `provenance_ref`, `last_feedback_by`, recall traces, and recovery queues.
  - Defaults to currently valid (`active`) records; historical (`expired`, `future`, `superseded`, `archived`) export requires explicit `--include-historical` opt-in.
  - Generates deterministic UTF-8 Obsidian-compatible Markdown notes (`README.md`, `memories/`, `entities/`, `categories/`) with YAML-safe frontmatter, escaped wikilinks/inline Markdown, Greek/Greeklish/emoji preservation, and collision-safe `<slug>--<hash8>.md` filenames (including Windows reserved-name protection).
  - Enforces `--output` safety (no overwrite of non-empty dirs, no path traversal, no symlink/reparse points, no overlap with `$HERMES_HOME`), atomic sibling staging swap with cleanup on failure, and zero database writes or LLM calls.
  - **Fail-closed private permissions**: POSIX enforces and verifies `0700`/`0600` via `os.chmod` + `lstat()`. Windows (Python `3.11–3.14`) verifies `FILE_PERSISTENT_ACLS`, creates directories atomically via Win32 `CreateDirectoryW` with protected owner-only NTFS DACLs (`SY`, `BA`, current user SID), applies `SetNamedSecurityInfoW` with `PROTECTED_DACL_SECURITY_INFORMATION` to files, and verifies SDDLs via `GetNamedSecurityInfoW` during staging and after swap (does not rely on `os.chmod()` or Python `<3.13` `os.mkdir(mode=0o700)`).
  - Clearly documents that exported Markdown is a static external copy (later forgetting/erasure cannot revoke already exported files).
  - Added `markdown_export.py` to `scripts/install_plugin.py` `PLUGIN_FILES` and regression suite `tests/test_markdown_export.py`.
- **Verification (Hermes Python `3.14.9`)**:
  - Paired Memory suite (`HERMES_WORKSPACE`, `ASTAKOS_BRIDGE_REPO`, `ASTAKOS_EXPLORER_REPO`): `562` ran (`561` passed, `0` failed, `0` errored, `1` skipped: POSIX-only `test_posix_permission_fail_closed` on Windows, verified on Linux CI Python `3.11` & `3.12`).
  - Paired Bridge `v0.1.0-rc.7` suite (`ASTAKOS_REQUIRE_PAIRED_MEMORY=1`, `BRIDGE_TEST_HERMES=1`): `296/296` passed (`0` skips).
  - Explorer `v1.0.0-rc.3` compatibility suite: `38/38` Python + `1/1` Node JS (`test_activity_refresh.js`), `0` skips.
  - Hermes `plugins_install_scan.scan_plugin` on installed `plugins/astakos-memory`: `verdict=safe` (`5` pre-existing `unicode_escape_chain` baseline findings, `0` new).
  - GitHub CI `3/3` green on PR #61 (`f74df32`); Codex review completed with `0` findings.

## [0.2.0-rc.13] - 2026-12-29

Phase 3.4 [shared multi-agent memory](docs/SHARED-MULTI-AGENT-MEMORY.md), paired with Follow-up Bridge `v0.1.0-rc.7` and Memory Explorer `v1.0.0-rc.2` (PR #59). Schema v3 unchanged; zero new dependencies; zero extra LLM calls.

- Add `astakos_memory/delegation.py` with a process-local, weakref-backed `DelegationRegistry`, fail-closed multiplexed caller resolution, live parent turn & `owner-links.json` revalidation, `MAX_DELEGATION_DEPTH = 4` (cycle rejected), and `MAX_CHILD_LINKS_PER_PROFILE = 128`.
- Register official Hermes `pre_tool_call` (`delegate_task` enrichment for multi-task and legacy single-task shapes, non-mutating, idempotent, skips non-spawn actions and explicit `profile`-routed tasks), `subagent_start`, and `subagent_stop` hooks.
- Borrow the live parent provider's store and embedder read-only for authorized `subagent` providers (`_owns_store = False`, `_owns_embedder = False`, `_curator = None`); keep orphan, cross-profile, group-chat, bot, synthetic, all-private, and `cron` contexts fail closed.
- Expose only `READ_ONLY_WORKER_TOOLS` on non-primary contexts, reject non-primary writes (`read_only_non_primary_context`, preserving `missing_trusted_author` for unauthenticated linked-owner write attempts), skip `mark_recalled()`/recall traces, strip `followup_v1`/`followups`, skip `_bridge_status()` (`sources["bridge"] = "restricted"`), match primary document/learned-procedure labeling, and enforce `max_worker_context_chars` (`400–4000`) / `max_worker_facts` (`1–8`) / `delegated_memory_enabled` opt-out on both parent and child.
- Cascade-revoke descendants on parent scope change, `on_session_end()`, `on_session_switch()`, `shutdown()`, `on_delegation()`, and `subagent_stop`; strip echoed `<astakos-shared-memory>` blocks in `hygiene.py`.
- Document real Hermes `2026.8665.2170.0` delegation behavior (default `skip_memory=True` relies on `pre_tool_call` enrichment; `MemoryManager._fork_turn_hooks_suppressed()` suppresses automatic fork `prefetch_all`/`sync_all` when a child provider is loaded).
- Verification (Hermes Python `3.14.9`): Memory `550/550` (including native Hermes delegation end-to-end test), paired Bridge `296/296`, Explorer `35/35`, Hermes `scan_plugin`: `safe` (5 pre-existing medium `unicode_escape_chain` findings, 0 new), GitHub CI `3/3` green, and all 4 Codex review findings addressed and resolved.

## [0.2.0-rc.12] - 2026-12-28

Phase 3.3 [on-demand unified search](docs/UNIFIED-SEARCH.md), compatible with Follow-up Bridge `v0.1.0-rc.7` and Memory Explorer `v1.0.0-rc.2` (PR #57).

- Add `astakos_search` for current and historical Memory evidence with verified linked follow-up status and document attribution.
- Keep conversation retrieval in Hermes `session_search` under its own retention rules.
- Reuse existing owner and channel scope and reject revoked owner links. Keep schema v3 with zero additional model calls or dependencies.

## [0.2.0-rc.11] - 2026-12-27

Portable temporal date handling and locale-aware check-in questions, paired with Astakos Follow-up Bridge `v0.1.0-rc.7` and Explorer `v1.0.0-rc.2`. Schema v3 retained, no new dependencies or extra LLM calls.

- Support explicit profile `date_order` (`dmy` or `mdy`) for slash dates in temporal recall, `astakos_history`, date-driven writes, and content-date ranking (PR #55).
- Abstain on ambiguous slash dates across prefetch precision checks (`ambiguous_date_abstained_in_prefetch`, mapped in recall traces), 1-hop bridges, bounded traversal, and `as_of` history queries when no date order is configured (PR #55).
- Mark ambiguous slash dates whose candidate interpretations are all strictly in the past as historical while keeping resolved date lists empty (PR #55).
- Accept common localized question punctuation (including Greek, Arabic, full-width, and Spanish opening question marks) in display-only `notification_question` fields (PR #55).

## [0.2.0-rc.10] - 2026-12-27

Phase 3.1 natural outcome check-ins, paired with Astakos Follow-up Bridge `v0.1.0-rc.6` and Explorer `v1.0.0-rc.2`. Schema v3 retained, no new dependencies or extra LLM calls.

- Capture confirmed, owner-private unresolved plans with an outcome check-in envelope using the existing curator call (PR #53).
- Preserve existing explicit reminders, episode identity, verified owner boundaries, cross-channel resolution and private scope on updates.
- Remaining optional features are deferred in [the roadmap](docs/ROADMAP.md).

## [0.2.0-rc.9] - 2026-12-27

Consolidated Phase 2 release, paired with Astakos Follow-up Bridge `v0.1.0-rc.5` and Explorer `v1.0.0-rc.2`. Schema v3 retained; additive `fact_feedback` table, no new dependencies or extra LLM calls.

- Explainable recall, guarded deduplication, query-scored relationships and soft context budget (PR #48).
- Temporal intent, as-of history, recurring events, delayed replay and date-aware retrieval (PR #49).
- Verified owner feedback, correction and trust guards, bounded ranking feedback and privacy deletion (PR #50).
- Local reranker evaluated and intentionally skipped: no measured recall gain, higher resource cost.
- Require valid revision and follow-up envelope for tracked schedule corrections; prevent stale schedule cloning (PR #51).

## [0.2.0-rc.8] - 2026-12-27

Consolidated Phase 1 release (Phases 1.1–1.5). Paired with Astakos Follow-up Bridge `v0.1.0-rc.4` (schema v6) and Astakos Memory Explorer `v1.0.0-rc.2`. Primary Memory schema v3 unchanged; zero new mandatory dependencies; zero extra LLM calls during normal operation.

- **Write-lock concurrency & stale-response protection (Phase 1.2, PR #41)**: Move curator LLM network inference outside SQLite write locks while preserving transaction ordering, stale-response rejection, and authorization boundaries.
- **Standalone installer completeness fix (PR #42)**: Add missing `hygiene.py` to `scripts/install_plugin.py` `PLUGIN_FILES` (fixes `v0.2.0-rc.7` standalone install failure) and add runtime module completeness coverage. Also includes `recovery.py` and `diagnostics.py` (19/19 exact match).
- **User-controlled `<private>...</private>` exclusion (Phase 1.3A, PR #43)**: Exclude marked passages fail-closed across curation, embeddings, recall traces, persistent storage, and Bridge follow-up capture while preserving non-private content from the same message. Astakos-specific only: does not prevent the original message from reaching Hermes's main conversation model or session history.
- **Reversible revocation, authorized restoration & permanent erasure (Phase 1.3B, PR #44)**: Add `astakos_revoke`, `astakos_restore`, and `astakos_erase` (12 runtime tools total). Reuses `forget_fact()`/`purge_forgotten_facts()`, requires `explicit_confirm=True` for permanent erasure, leaves only content-free audit tombstones, enables SQLite `secure_delete`, keeps cross-DB embedding cache cleanup idempotent/recoverable, and prevents Bridge delivery for revoked/erased follow-ups without auto-reactivating completed/cancelled/dispatched reminders. Does not rewrite backups or Hermes session history.
- **Bounded curator outage recovery (Phase 1.4, PR #45)**: Add bounded, privacy-screened `curator_recovery_queue` and `fact_replay_chronology` tables (schema v3 unchanged) for transient curator outages (`quota_exhausted`, `timeout`, `provider_unavailable`) with strict `allow_fallback=False`, exponential backoff, live `owner-links.json` revalidation, atomic lease fencing, chronological/episodic/follow-up overdue guards, erasure-time purging, and zero-PII `curator_recovery` diagnostics.
- **One-way native memory mirroring & unified read-only diagnostics (Phase 1.5, PR #46)**:
  - Add `AstakosMemoryProvider.on_memory_write(action, target, content, metadata=None)` (default `native_memory_mirror_enabled: true`, strict boolean parsing) for foreground built-in `memory` tool writes (`add`, `replace`/`patch`, `remove`), with strict origin/session/bot/private/synthetic/grouped-turn fences, fail-closed linked-owner `_TurnSlot` checks, cross-visibility non-resurrection (`sql_retrieval_filter`), replace deduplication, circular-ADD suppression, zero LLM calls, and zero reverse writes to `MEMORY.md`/`USER.md`.
  - Add `astakos_memory/diagnostics.py` (reusing `store.get_diagnostics()`) and CLI `python -m astakos_memory.diagnostics --hermes-home <path> [--explorer-dir <path>]`; wire `astakos_stats` to return backward-compatible top-level keys plus zero-PII `ecosystem` health, version, recovery, compatibility, and configuration diagnostics.
  - **Documented Hermes SDK gaps**: (1) `agent/background_review.py:835` (`build_memory_write_metadata()`) omits caller identity — mitigated by requiring an active `_TurnSlot` in linked-owner/multiplexed mode; (2) out-of-band writes (`/memory approve`, `/memory` slash commands, `agent/learning_mutations.py:93`, direct `MEMORY.md`/`USER.md` edits) bypass `on_memory_write()`; (3) no official SDK API exists to suppress native `MEMORY.md`/`USER.md` prompt snapshots or propagate Astakos revocations/erasures back to native files.
- **Verification (Hermes Python `3.14.9`)**:
  - Memory suite: `483/483 OK` (0 failed, 0 errored, 0 skipped).
  - Paired Bridge suite (`BRIDGE_TEST_HERMES=1`, `ASTAKOS_REQUIRE_PAIRED_MEMORY=1`): `278/278 OK` (0 failed, 0 errored, 0 skipped).
  - Explorer suite (`test_explorer`, `test_lifecycle_buckets`, `test_phase4_recall_traces`): `35/35 OK` (0 failed, 0 errored, 0 skipped).
  - Hermes `scan_plugin`: `verdict=safe` (`5` pre-existing `unicode_escape_chain` baseline findings, `0` new).
  - Offline MPNet benchmarks: `benchmark_multilingual.py` `16/16` positive, `0` leaks, `p50=29.48 ms`, `p95=64.3 ms`; `benchmark_two_hop.py --require-all` `8/8` pass (`two_hop_en` `p50=11.84 ms`, `two_hop_el` `p50=13.75 ms`, `two_hop_grl` `p50=11.74 ms`); `benchmark_vectors.py` NumPy `top5_agreement=1.0` (`p50=0.084/0.382/1.224 ms` at `200/1k/3k`).
  - Isolated `v0.2.0-rc.7` → `v0.2.0-rc.8` in-place upgrade test: verified `schema_version=3`, active facts/history/relationships preserved, revoke/restore/erase, recovery tables, native mirror default, and zero-PII CLI (`exit 0`, `healthy`).

## [0.2.0-rc.7] - 2026-12-26

Paired with Astakos Follow-up Bridge `v0.1.0-rc.4` and Astakos Memory Explorer `v1.0.0-rc.2`. Schema v3 unchanged, 9 tools unchanged, zero extra LLM calls, zero new dependencies.

- **Recall render sanitization & curator fence hardening (`hygiene.py`, `__init__.py`, `curator.py`)**: Treat recalled memory as untrusted data without mutating stored SQLite rows. Neutralize embedded XML delimiter tags (`memory-context`, `system`, `assistant`, `developer`, `untrusted_*`) and Hermes bracket control frames, strip dangerous invisible Unicode controls/bidi overrides/TAG blocks (preserving ZWJ emoji, Greek accents, Greeklish, and punctuation), and harden untrusted JSON fencing. Defense-in-depth only; does not eliminate all semantic prompt-injection risks.
- **Unicode-normalized secret screening (`text_norm.py`, `curator.py`, `__init__.py`)**: Centralize `strip_dangerous_unicode()` in `text_norm.py` so `detect_secret_kinds()`, `contains_secret()`, and `redact_secrets()` screen raw, Unicode-normalized, and Greek-folded forms. Sanitize before redacting across `user_text`, `assistant_text`, `previous_assistant_text`, `owner_edge_evidence`, and `on_pre_compress()`; route `_complete_split_partition()` through `_safe_untrusted_json(..., compact=False)` with secret screening; enforce a final fail-closed `contains_secret(prompt)` gate before curator LLM egress.
- **Circular memory reinjection guard & canonical scope alignment (`hygiene.py`, `curator.py`, `__init__.py`)**: Strip injected `<memory-context>` blocks before curation (skipping injected-memory-only turns with zero LLM calls). Block circular verbatim `ADD`s using `RecalledMemoryItem` while reusing canonical `store._is_episode`, `store._structured_equal`, `store._expiry_is_current`, and `authz.normalize_visibility` so owner-confirmed historical reassertions, distinct episodic `slot_key`s, distinct `structured_value` objects, deadline tightenings, and owner-confirmed channel-neutral reassertions under `shared_owner_channels=True` (from non-session owner curator records only) remain allowed. Add fail-closed `recalled_visibility_widening()` (`recalled_scope_widening_denied`) so recalled content alone cannot widen restricted visibility.
- **Synthetic Hermes notification filtering & verified steering preservation (`hygiene.py`, `__init__.py`, `curator.py`)**: Filter metadata-marked synthetic notices (`display_metadata.presentation="notice"`, machinery `display_kind`s, scaffolding flags, `turn_origin`, `author.is_bot`) and strict Hermes structural notice envelopes before curator LLM calls while preserving `_previous_assistant_by_identity`. Preserve verified linked Telegram DM owner steers validated by `current_steered_turn()` (`verified_steering=True`) while excluding the synthetic notification text itself.
- **Verification**: Memory suite `421` ran (`406` passed, `0` failed, `0` errored, `15` skipped), complete paired Bridge suite `278` ran (`271` passed, `0` failed, `0` errored, `7` skipped), Hermes `scan_plugin` `verdict=safe` (`5` baseline findings, `0` new), GitHub CI (3/3) and Codex Review clean on PR #39 (`96c71ef`).

## [0.2.0-rc.6] - 2026-12-24

Paired with Astakos Follow-up Bridge `v0.1.0-rc.4` and Astakos Memory Explorer `v1.0.0-rc.2`. Schema v3 unchanged, 9 tools unchanged, zero extra LLM calls, zero new dependencies.

- **Viewer-originated Telegram DM reminder settlement (`batch_confirmation.py`)**: Accept attested Hermes Viewer (`prompt.submit`) turns into linked Telegram DM sessions when the live route matches `HERMES_SESSION_KEY`, instead of failing closed as unresolved. Keep `_native_event(actor)` strict and fail closed for unlinked/foreign actors, internal wakes, bots, cron sessions, and mismatched routes.
- **Optional `end_at` / `event.end_at` sanitization (`followup.py`)**: Support optional event end boundaries in `sanitize_followup_v1`.
- **Distinct completion vs. downstream follow-up on verified delivery receipts (`curator.py`)**: Order bound `UPDATE` before `ADD` on single verified delivery receipts and permit a companion `user_confirmed` `ADD` with a distinct `episode_key` (without widening visibility or channel scope) only after the bound resolving `UPDATE` commits. Guard slot-only `ADD -> UPDATE` coercion when `referenced is None`.
- **Verification**: 401/401 local Memory tests (Hermes host integration + paired Bridge, 0 skips), GitHub CI (3/3) & Codex Review clean on PR #37 (`e56bfb2`).

## [0.2.0-rc.5] - 2026-12-23

Paired with Astakos Follow-up Bridge `v0.1.0-rc.3` and Astakos Memory Explorer `v1.0.0-rc.2`. Schema v3 unchanged, 9 tools unchanged, zero extra LLM calls, zero new dependencies.

- Authorize ordinary turn-write policy and same-turn explicit schedule confirmation receipts for verified, explicitly linked Desktop/local DM turns, accepting the host's attested non-internal `MessageEvent.message_id` when `HERMES_SESSION_MESSAGE_ID` is empty on `Platform.LOCAL` turns. Fail closed for internal wakes, bots, unlinked/foreign actors, cron sessions, and mismatched chat/actor bindings.
- **Verification**: 396/396 local Memory tests (Hermes host integration + paired Bridge, 0 skips) and GitHub CI + Codex Review clean on PR #35 (`8b3edd6`).

## [0.2.0-rc.4] - 2026-12-23

Paired with Astakos Follow-up Bridge `v0.1.0-rc.2` and Astakos Memory Explorer `v1.0.0-rc.2`. Schema v3 unchanged, 9 tools unchanged, zero extra LLM calls, zero hardcoded multilingual completion keywords.

- **Follow-up lifecycle reliability & final simplification (`store.py`, `curator.py`, `__init__.py`)**:
  - Add `AstakosStore.list_active_pending_followups()` (exact `sql_retrieval_filter` + `can_read_fact` boundary, filtering resolved `followup_v1` statuses in SQL before applying caller limits) and relevance-aware pending-episode selection with compact `existing_block` JSON.
  - Preserve validity (`valid_until=None` unless explicitly supplied) on confirmed `UPDATE`s closing tracked `followup_v1` facts so completed dated outcomes are not retroactively expired before Bridge reconciliation.
  - Remove the temporary custom clarification state machine, `astakos_clarify_followup` tool, and completion-text/token-boundary linguistic heuristics (`a7d5fef`), returning to the original 9 tools.
  - Retain purely structural transactional safeguards: `competing_pending_followups` check inside `update_fact()`'s `BEGIN IMMEDIATE` write transaction (`clarification_required` when `>= 2` competing active owner-confirmed pending episodes match), mixed-operation order independence (two-phase batch execution), `followup_handled` duplicate-write prevention, and verified receipt/reschedule paths.
  - Support short contextual replies and bounded overflow metadata, with omitted pending-episode labels safely serialized inside `<untrusted_existing_memories>` JSON via `_safe_untrusted_json()` (escaping `<`/`>` as `\u003c`/`\u003e`) and trusted-only abstention guidance outside the fence.
  - Support verified late steering corrections after `astakos_remember` tracked updates via `committed_followup=(id, revision)` mirroring `committed_schedule`, verifying pre-projection `raw_messages` tool ordering and following `superseded_ids` across successive updates to the same episode while keeping distinct-episode updates ambiguous and non-steered duplicates blocked.
- **Verification**: 395/395 local Memory tests (Hermes host integration + paired Bridge, 0 skips) and GitHub CI + Codex Review clean on PR #33 (`c4439a0`).


## [0.2.0-rc.3] - 2026-12-19

- Delete malformed trace rows containing invalid edge normalization values or non-finite JSON instead of blocking authorized forget/purge. Keep real SQLite write failures transactional.

## [0.2.0-rc.2] - 2026-12-19

- Add optional local recall tracing, disabled by default, using an auxiliary v2 table inside the existing schema-v3 Memory database. No primary schema migration, new dependency or extra LLM call.
- Record bounded, non-empty recall telemetry with opaque fact and relationship references, explicit selection and exact bounded graph path attribution. Prioritize selected paths before persisted caps (32 candidates, 16 edges, 16 KiB per trace, up to 500 traces per profile). Zero-result and code-graph recalls are not tracked.
- Restrict traces to verified owners and supported scopes; revalidate live references and atomically scrub or delete traces with forget/purge, including malformed rows.
- Prepare telemetry outside the existing recall bookkeeping transaction; persist via a savepoint. Tracing is best effort; SQLite remains single-writer.
- SQLite authorization is authoritative. Explicit installer CLI enable/disable operations do not read or mirror config.json. Rollback requires stopped providers, revokes authorization, removes legacy v1 trace storage and the v2 table, and fences stale providers.
- Compatible with Astakos Memory Explorer and unchanged Astakos Follow-up Bridge rc.1.
- Independent integrated review: 369 Memory, 25 Explorer and 237 Bridge tests passed on installed Hermes in isolated profiles. Production tracing remains opt-in; real-world extraction accuracy and recall quality are not established by synthetic tests.

## [0.2.0-rc.1] - 2026-12-18

- First release candidate, including the relationship reliability improvements tested in the local beta.12 preview.
- Validate assertion spans inside whole-sentence evidence, preserving direct multilingual assertions and bounded two-hop retrieval.
- Disambiguate common Greeklish conditionals from English articles, including technical initialisms and inline code names.
- Preserve explicit negative reinforcement while rejecting retracted statements; add regression controls for denials and quotes.
- Schema v3 unchanged; no additional routine LLM calls, dependencies or automatic relationship backfill.
- Release candidate status does not imply perfect linguistic extraction or production-stable certification.

## [0.2.0-beta.12] - 2026-12-18

- Evidence-backed multilingual relationship extraction and conservative validation; scoped negation and bounded recall.
- Revision-safe enrichment, split/merge lineage and stale-edge retirement; relationship diagnostics.
- Explicit curator scope and entity/attribute metadata; safe private alias normalization.
- Schema v3, no new dependencies or routine model calls; no automatic backfill.
- Synthetic real-model smoke test verified relationship persistence and two-hop recall.

## [0.2.0-beta.11] - 2026-12-16

- Bounded evidence-backed two-hop recall, document excerpts and version-pinned code graph memory.
- Session learning with Greek/Greeklish grounding, conservative quality gates and concise compression hints.
- Opt-in shared owner capture across linked channels, preserving explicit restrictions and correction provenance.
- Shorter curator prompts/tool schemas; deterministic evaluation harness with exact reschedule and provider-failure checks.
- No new dependencies, storage schema or routine LLM calls. Actual LLM evaluation remains pending.

## [0.2.0-beta.10] - 2026-12-16

- Grouped confirmation uses the native Hermes-authorized responder, including a session viewer granted response permission; no separate owner-only responder attestation is promised. Existing linked-owner turn, receipt, revision and atomicity checks remain mandatory.

- Optional validated natural notification questions and explicit owner/agent/unknown responsibility.
- Receipt-bound grouped reminder changes with one native host authorization card, source evidence, interruption/deadline fencing and atomic lifecycle commits.
- Preserve trusted in-turn user steering and explicit single reminder scheduling/rescheduling with a durable id/revision receipt.
- Keep standalone timer intent on native Hermes paths; discover the optional deferred Bridge confirmation tool using the host registry.
- Add `astakos_confirm_batch` to `astakos_memory/plugin.yaml` `provides_tools` to match all nine runtime tool schemas.
- Allow ordinary non-reminder native Telegram swipe-replies when `bridge.db` is genuinely absent while still failing closed on recognized `Astakos · ` replies or unsafe/symlinked journal paths.
- Restore verified linked WhatsApp DM ordinary-write turn policy (`ordinary_write_allowed`) for companion tool interoperability without enabling Telegram batch capture, explicit scheduling, or live delivery on WhatsApp. Match native WhatsApp JID routes using the host canonical identifier while retaining exact actor and chat authorization.
- Preserve owner-private, channel-neutral explicit reminders across linked owner channels. Bridge reports disabled unscoped tracking accurately rather than silently restricting shared Memory facts to the originating channel.
- No storage schema migration, host-core change or extra auxiliary model call for these changes. Grouped live approval, clean-host distribution and real-world timing remain verification gates.

## [0.2.0-beta.9] - 2026-12-13

- Optional bounded notification subjects in the existing curator output.
- Correlate a unique recent delivered Bridge reminder in a verified linked Telegram DM with its authorized active fact and revision; supply context to the existing semantic curator, without completion keyword lists. Recognized ambiguous or stale reminders skip that turn; valid references restrict curation to the exact fact and revision. Non-reminders retain ordinary curation.
- Routine recall-count notifications are quiet by default; opt in with `show_recall_notification: true`. Retrieval, counters and diagnostics are unchanged.
- See [notification titles](docs/FOLLOWUP-NOTIFICATION-TITLE.md) and [reminder context](docs/REMINDER-CONTEXT.md) for limitations. Live model closure accuracy is not established by mocked tests.

## [0.2.0-beta.8] - 2026-12-12

- Clarify that ordinary future recheck requests use the single curator lifecycle rather than a parallel plain event written for the manual Bridge tool.
- Keep the explicit recheck, expected reply ETA, and event start together in the same envelope; preserve protected event handling and the existing compact single-call curator prompt.
- Add a three-anchor replay regression. Guidance is not proof of live-model compliance; verify with a fresh owner conversation after installing the matching Bridge release. No storage migration or additional model call.

## [0.2.0-beta.7] - 2026-12-12

- Prefer authorized existing lifecycle facts in curator shortlists, expose their sanitized envelope and revision on owner recall, and require explicit matching ID/revision and envelope for direct tool updates.
- Guard repeated structured episode identities, preserve dedicated lifecycle fact types on cancellation, and avoid inferring premature expiry for pending lifecycle facts from dated transient prose. No storage schema change or extra model call.
- Distinguish expected arrival/reply, explicit rechecks, deadlines and event anchors. Add synthetic regression coverage; real curator inference remains unverified.

## [0.2.0-beta.6] — 2026-12-11

- Require `followup_v1` for eligible curator ADD/UPDATE output. In ordinary turns, keep a new confirmed pending item about a protected event in its own fact and update that fact through closure.
- Preserve confirmed date-only event information, the optional storage schema, protected episode UPDATE authorization, and the single-call curator pipeline.
- Preserve the visibility and channel restrictions of protected events in the curator shortlist when adding a follow-up.
- Add isolated lifecycle, owner-scope and Bridge compatibility regression coverage. Synthetic replay measures contract compatibility. Two earlier live probes verified emission and validation only.

## [0.2.0-beta.5] — 2026-12-11

- **Optional `followup_v1` Curator Support (`astakos_memory/followup.py`, `curator.py`, `store.py`)**: Extended `_CURATOR_SYSTEM_PROMPT` so the existing write-side curation call optionally emits `structured_value.followup_v1` for owner-confirmed pending items, updates, reschedules, and confirmed completions/cancellations across Greek, Greeklish, and English without adding any extra LLM call or changing SQLite schema v3.
- **Validation, Resilience & Shortlist Continuity (`followup.py`, `curator.py`)**: Normalized categories, aliases, and lifecycle statuses matching `astakos-followup-bridge` M5 (`reply`, `job_application`, `confirmation`, `delivery`, `repair`, `deadline`, `appointment`, `commitment`, `task`, `dependency`, `administrative`, `recheck`); stripped invalid `followup_v1` envelopes without discarding valid parent facts (`sanitize_structured_value_for_curator`); preserved secret blocking (`blocked_secret_in_op`); projected clean `followup_v1` context into curator shortlists without leaking unrelated private structured keys; and guarded `_parse_ops_json` / `curate_turn` against non-dict operations, bad `replaces_id` types, and non-finite `importance`/`confidence` values.
- **Scoped Patch Reconciliation (`store.py`, `followup.py`)**: On `UPDATE`, preserved omitted `category`/`episode_key`/`requires_preparation`, separated independent schedule field groups (`check_at`/`recheck_at`, `due_at`/`deadline`, `start_at`/`event`, `eta`) so updating a recheck timestamp preserves `due_at`/`deadline`, supported explicit `null` clearing on schedule keys without leaving tombstones, cleared stale pending statuses and schedule fields on confirmed resolution, and enforced semantic category plus stored/patched `episode_key` matching (including nested section `episode_key` fallback) so completing an unrelated category or episode never closes a distinct pending `followup_v1`.
- **Installer & Verification (`scripts/install_plugin.py`, `tests/test_curator_followup_v1.py`, `tests/test_hardening_p0_p1.py`)**: Included `followup.py` in `PLUGIN_FILES` and `test_hermes_real_loader_isolation`; expanded the offline + Hermes integration test suite (`128` passing tests, `0` skipped with `HERMES_WORKSPACE` + `ASTAKOS_BRIDGE_REPO`) and verified compatibility with Bridge M5 (`test_m5_candidates`, `test_m5_benchmark`). *Compatibility caveat*: the `29/29` synthetic `m5_curator_benchmark.json` score reflects schema and Bridge adapter compatibility with mocked `followup_v1` JSON outputs (`0` false positives), not live LLM recall; live A/B inference evaluation will run separately during Bridge integration testing.

## [0.2.0-beta.4] — 2026-12-10

- Allow Greeklish `x` → `χ` vocabulary fallback in `normalize_greeklish_query` when the caller's authorized vocabulary unambiguously supports `χ` and the `ξ` reading is neither present nor ambiguous (`_PhoneticVocab` carrying `ambiguous_keys`, `.copy()`, optional `ambiguous_keys` argument, `ξ` precedence, and protected technical IDs).
- Add a `+0.20` ranking boost in `AstakosStore.search_active` for authorized FTS candidates whose full multiword normalized `entity` appears in the Greeklish-normalized query (and not in raw tokens), while `strong_ids` retains precedence and `sql_retrieval_filter` authorization runs first.
- Expand `tests/test_multilingual_retrieval.py` (113 tests total) with Telegram Greeklish recall, `x` → `χ` ambiguity/precedence/protected-ID safety, and strong-ID boost suppression regressions.

## [0.2.0-beta.3] — 2026-12-10

- Version structured-only corrections and preserve omitted nested JSON fields. Reject invalid JSON shapes and make whole-object replacement explicit.
- Add optional structured payloads and an expected revision guard to `astakos_remember`; keep structured values in scoped history and preserve omitted visibility/type on explicit correction.
- Reject explicit updates outside the target's verified channel and stop exact deduplication from hiding a differing structured value.
- Preserve independent episodes, require explicit lineage for episode corrections, and permit a confirmed, bounded reschedule without reusing the old expiry. Recall checks both ends of the validity window.
- Validate split field coverage and merge compatibility before retiring sources; preserve authorized structure, provenance and lineage. Scope lifecycle maintenance and relationship recall more tightly.
- Improve Greeklish matching for authorized entities, aliases and attribute cues; preserve technical IDs and do not resolve ambiguous homophones by fiat.
- Prevent `AstakosCurator` from copying `origin_channel` into `applicable_channel` on `ADD` (`_resolve_curated_add_channel`), keeping ordinary personal/project memories shared (`applicable_channel=None`) across attested linked-owner channels (`owner-links.json`, e.g., Desktop ↔ Telegram) while preserving explicit channel restrictions.
- Filter generic Greek and English stopwords out of FTS stem-overlap fallback in `gates.select_prefetch_facts` so prepositions/articles cannot satisfy `overlap >= 2` below `min_dense`.
- Remove overly broad `διακοπ\w*` from the `photo_media` domain query regex (`gates.py`) so words like «διακόπτης», «διακοπή ρεύματος», and bare «διακοπές» do not trigger false domain rejections while vacation-photo searches still match via `φωτογραφ\w*`/`βιντεο`/`photo`/`video`.
- Expand Greeklish deictic and desktop channel cues (`edo`, `se ayto to kanali`, `ayto to kanali`, `sto desktop`) in `gates.py` so `_resolve_curated_add_channel` and `check_channel_compat` preserve Greek, unaccented, and Greeklish channel restrictions.
- Align `scripts/benchmark_multilingual.py` to PR #4's verified-channel security boundary (34 cases: `16/16` positive hits, `0` forbidden leaks, `0` irrelevant hits on negatives, adding linked Desktop ↔ Telegram cases + `--json-out`/`--csv-out`) and expand the test suite to 108 tests including real Hermes `MemoryManager` cross-channel roundtrip and regression E2E coverage.

## [0.2.0-beta.2] — 2026-12-10

- Expire day-bound temporary states and events at local midnight or an earlier cutoff. Resolve the host UTC offset on the expiry date.
- Keep expired memories available in authorized history and exclude them from current recall and active diagnostics.
- Preserve earlier deadlines during corrections and splits. Reject merges that would discard a deadline or create a day-bound canonical fact.

## [0.2.0-beta.1] — 2026-12-10

### Security & Authorization Hardening
- **Fail-closed owner checks (`authz.py`)**: Missing `ctx.user_id` no longer passes SQL or Python authorization filters for owner-restricted (`owner_user_id != ''`) facts or structured relationships.
- **Per-turn `ContextVar` isolation & secret-screened reply context (`__init__.py`, `curator.py`)**: Binds overlapping multiplexed turns to immutable per-turn slots, clears missing caller identity, isolates and screens complete `previous_assistant_text` for secrets before caching/embedding/prompting, and preserves module-level Hermes `register(ctx)`.
- **Verified channel boundary & attested direct-channel `owner-links.json` (`authz.py`, `store.py`, `__init__.py`)**: Enforces `applicable_channel` via `sql_retrieval_filter` before ranking/output across prefetch, explicit recall, history, compression, non-admin fact/relationship diagnostics, and 1-hop relationship expansion (aggregate `curator_metrics` telemetry and explicit `is_profile_admin=True` counts remain profile-wide); supports Hermes Desktop (`platform="desktop"`) over attested `local:dm` routes while keeping `cli` fail-closed.
- **Verified fail-closed curator routing (`curator.py`)**: Explicit `resolve_provider_client(...)` probe and direct client invocation before personal data egress when `allow_fallback=false`, preventing silent provider/model fallback or unauthorized routing.
- **Strict JSON op validation (`curator.py`)**: Enforced allowlisted operation fields on top-level ops and `SPLIT_UPDATE` `replacement_facts`, with explicit target-ID validation, secret scrubbing, and prompt-injection fencing.
- **Schema v3 & conservative upgrades (`store.py`)**: Owner-scoped canonical single-slot uniqueness (`idx_facts_canonical_single_slot` includes `owner_user_id` across all visibilities), `fact_entity_aliases` table for authorized fact-scoped aliases, and atomic `v1 → v2 → v3` migrations preserving legacy `scope='session'` and stored `observed_at`.
- **Store-level canonical slot resolution (`store.py`, `curator.py`)**: Resolves implicit slot corrections transactionally in the store across all compatible active rows, rejecting ambiguous or zero-target updates without silent fallback to `ADD`.
- **Scoped maintenance & diagnostics (`store.py`, `__init__.py`)**: `archive_stale_facts`, `purge_forgotten_facts`, and `get_diagnostics` obey caller visibility/owner filters unless `allow_profile_wide=True` and `ctx.is_profile_admin=True`.
- **Identity-aware cache keys (`store.py`)**: Scoped vocabulary and entity caches by `(mutation_seq, data_version, profile_id, session_id, user_id, active_sig)` with bounded `OrderedDict` storage and write-commit invalidation.

### Migration & Portability
- **Portable selective migration CLI (`migration.py`)**: Supports explicit `--target-db`, `--target-hermes-home`, `--profile-db`, `--chroma-db`, `--memory-md`, `--user-md`, and `--apply` (dry-run default), separates stable `provenance_ref` from `migration_batch_id`, imports conservatively with `uncertain` default verification state, detects order-independent deferred compound conflicts, and provides `rollback_migration_batch`.

### Retrieval, CI & Benchmarks
- Kept NumPy exact cosine search (`VectorSearchBackend`) as default after 13×–36× latency advantage over optional `sqlite-vec` with `1.0` Top-5 agreement up to 3,000 facts.
- Verified local `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768-dim) + Greek/Greeklish normalization (`17/17` positive, `0` leaks, `28–32 ms` median full prefetch).
- Packaging and 44-test offline unit/security/regression suite verified in CI on Python 3.11–3.12 (compatible with Python 3.11–3.14).

## [0.1.0-alpha.1] — Initial Prototype
- Initial SQLite WAL + FTS5 + ONNX MPNet store, write-side LLM curator, 1-hop structured entity relationships, and precision/channel gates.
