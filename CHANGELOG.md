# Changelog

All notable changes to Astakos Memory are documented in this file.

## [Unreleased]

- **Follow-up lifecycle reliability (`store.py`, `curator.py`)** — Schema v3 unchanged, zero extra LLM calls, zero hardcoded completion keywords:
  - Add `AstakosStore.list_active_pending_followups()` (exact `sql_retrieval_filter` + `can_read_fact` authz boundary, capped at 6) and merge recent authorized pending `followup_v1` facts into the write-side curator shortlist with `observed_at` temporal anchors, without touching `search_active`, `prefetch`, `recall`, or ranking.
  - Tighten `_CURATOR_SYSTEM_PROMPT` (`5,861` chars, under `5,900` limit) to distinguish tracked `followup_v1` facts from protected events, direct unambiguous delayed/indirect/cross-channel outcomes to `UPDATE` the exact shortlist fact ID (never `ADD` an unlinked event), and abstain when multiple distinct episodes match.
  - Preserve validity (`valid_until=None` unless explicitly supplied) on confirmed `UPDATE`s closing tracked `followup_v1` facts so completed dated outcomes are not retroactively expired before Bridge reconciliation.
  - **Codex review hardening**:
    - Filter resolved `followup_v1` statuses in SQL (JSON1) and verify pending status/authorization BEFORE applying any caller `limit` in `list_active_pending_followups()`, preventing completed history from crowding out competing active pending episodes.
    - Replace unconditional pending injection with relevance-aware, language-independent Greek/Greeklish/English selection (`_select_relevant_pending_followups`) that adds zero unrelated pending items on ordinary turns while preserving all competing episodes sharing an entity/category+topic stem for ambiguous completions.
    - Compact `existing_block` JSON (omit empty/null optional fields, date-only `observed_at` for lifecycle/event facts, `separators=(",", ":")`), reducing unrelated turn context below the `1e242c5` baseline.
  - **Curator ambiguity & contextual short replies**:
    - Support short contextual non-question replies (`1 <= tokens <= 5`, e.g., `"Πήρε μετάλλιο."` / `"Pire metallio."`) without hardcoded completion keywords or requiring `previous_assistant_text`: surface a single pending episode cleanly, or cap full records (`<= 4`) with an ambiguity note when multiple active pending episodes exist.
    - Emit compact non-prose ambiguity metadata (`episode_key|category|entity|date`) in the user prompt whenever competing pending episodes overflow `max_extra=6`, instructing the Curator to return `NOOP` unless uniquely identified. `_CURATOR_SYSTEM_PROMPT` stays at `5,861` chars (`< 5,900`), zero extra LLM calls, zero retrieval ranking changes.
  - **Deterministic completion ambiguity guard**: Add `_completion_ambiguity_error()` before durable curator writes in `curate_turn()` so resolving a competing pending `followup_v1` episode requires distinguishing identifying stems or numeric date tokens in the owner message (or an explicit short confirmation replying to an unambiguous assistant turn). A model-supplied `episode_key` alone cannot close an ambiguous competing episode (`ambiguous_pending_followup_completion`). Zero hardcoded completion keywords, zero extra LLM calls.
  - **Multi-episode contrastive exclusion**: Replaced by the simplified `completion_evidence` decision contract and transactional revalidation below (removes the clause/negation/disjunction regex parser from `curator.py`).
  - **Lifecycle simplification & transactional pending-episode revalidation (`store.py`, `curator.py`)** — Schema v3 unchanged, zero extra LLM calls, zero hardcoded completion/negation/uncertainty keyword parsers:
    - Removed `_explicitly_excludes_competitor()`, `_COMPLETION_NEG_TOKENS`, `_CLAUSE_PUNCT_SPLIT_RE`, `_CONTRASTIVE_SPLIT_RE`, `_INLINE_NEG_SPLIT_RE`, `_LEADING_DISJUNCTION_RE`, and the `_NEGATION_TOKENS`/`_has_hypothetical_or_quote_cue` imports from `curator.py`.
    - Added optional `completion_evidence` (literal owner-message excerpt, 4–240 chars, verified verbatim and never persisted) to the existing single-call curator schema; tightened `_CURATOR_SYSTEM_PROMPT` from `5,861` to `5,386` chars (`-475` chars, `-8.1%`).
    - Extracted `AstakosStore._list_active_pending_followups_tx()` and added `pending_completion_validator` inside `update_fact()`'s `BEGIN IMMEDIATE` write transaction so competing episodes added or modified during LLM inference are caught atomically (zero write lock held during inference). Single-episode completions, unambiguous explicit confirmations, assistant-prompted short confirmations, contrastive corrections via verbatim `completion_evidence`, and multiple explicit outcomes in one turn all work cleanly; ungrounded dual-episode mentions conservatively abstain.
    - **Structural hardening (transactional freshness, proposal-order independence, token-boundary evidence)**:
      - Sample fresh UTC time inside `update_fact._tx()` after acquiring the write lock when `now is None or host_local_time`, so concurrent competing episodes created with normal timestamps after LLM inference began or while waiting for the write lock are never hidden by `valid_from > now_dt`.
      - Union the turn's initial authorized `turn_pending` snapshot with fresh transactional `live_pending` observations (by fact ID, preferring fresh rows) inside `_validate_live_completion()` so earlier completion proposals in the same turn never weaken ambiguity protection for subsequent proposals.
      - Require normalized `completion_evidence` to match a contiguous owner-text excerpt at Unicode token boundaries (`_matches_verbatim_at_token_boundaries`), rejecting partial-word matches such as `West Hall` inside `Northwest Hall` while preserving Greek/Greeklish/English punctuation and diacritic folding.
      - **Simplified two-phase batch execution, event-date separation, and Unicode `Pc` word boundaries**:
        - Replaced speculative `_collect_batch_introduced_pending()` preflight logic with two-phase execution in `curate_turn()`: validated non-completion ops execute first and completion `UPDATE` ops execute second (preserving original `results` order), so only actually committed ops enter transactional `live_pending` while preserving original `turn_pending` and fresh post-lock UTC timestamps.
        - Removed `fact.observed_at` from `_episode_identifying_tokens()`, using only lifecycle/event schedule anchors (`start_at`, `due_at`, `check_at`, `eta`) so observation timestamps never impersonate event dates.
        - Switched `_is_token_char()` and `_message_identifying_tokens()` strictly to standard Unicode general categories (`L*`, `N*`, `M*`, `Pc`) via `_unicode_word_tokens()` so connector punctuation (`Pc`, e.g., `_`, `‿`, `⁀`, `⁔`) joins tokens instead of creating fake word boundaries.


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
