# Architecture

Astakos Memory separates **write-side curation** (LLM-assisted extraction + deterministic guardrails) from **read-side hybrid retrieval** (purely local, sub-40 ms median latency, zero mandatory LLM calls).

## Core Components

| Module | Responsibility |
| --- | --- |
| [`astakos_memory/__init__.py`](../astakos_memory/__init__.py) | `AstakosMemoryProvider` implementing the Hermes `MemoryProvider` contract, per-turn immutable `AccessContext`, lifecycle hooks (`/new`, `/reset`, `/resume`, rewind/branching), serialized turn sync, and tool routing. |
| [`astakos_memory/authz.py`](../astakos_memory/authz.py) | Centralized authorization layer (`resolve_verified_channel`, `sql_read_filter`, `sql_retrieval_filter`, `can_read_fact`, `can_write_fact`, `can_mutate_target`, `can_expand_relationship`). Distinguishes `origin_channel`, `applicable_channel`, and `visibility` (`global`, `session`, `user_private`) and enforces verified `applicable_channel` on retrieval. |
| [`astakos_memory/store.py`](../astakos_memory/store.py) | SQLite WAL schema v3 (`facts`, `facts_fts`, `entities`, `fact_entity_aliases`, `entity_relationships`, `curator_log`, `curator_metrics`, `schema_meta`, plus auxiliary `fact_revocations`, `revoked_relationships`, `curator_recovery_queue`, and `recovery_seen_turns`), `PRAGMA secure_delete=ON`, `BEGIN IMMEDIATE` atomic write transactions, owner-aware canonical slot uniqueness, conflict-safe dedup, supersession, `SPLIT_UPDATE`, `MERGE`, reversible `revoke`/`restore`, terminal `forget`, unified permanent `erase`/`purge` with content-free tombstones, outage recovery queue operations with chronological/anti-resurrection guards, crash-recoverable cache cleanup (`recover_pending_cleanup`, `compact_storage`), and identity-aware caches. |
| [`astakos_memory/curator.py`](../astakos_memory/curator.py) | `AstakosCurator` + fail-closed `invoke_hermes_aux_llm` provider probe before egress, `<untrusted_*>` prompt fencing, strict JSON op schema validation, and short confirmation recovery via `previous_assistant_text`. |
| [`astakos_memory/followup.py`](../astakos_memory/followup.py) | Standalone optional `followup_v1` envelope validator, curator shortlist projection, and semantic category/`episode_key`-scoped `UPDATE` schedule reconciliation for Bridge M5 interoperability. |
| [`astakos_memory/gates.py`](../astakos_memory/gates.py) | Read-side precision filter (`check_precision`), channel compatibility (`check_channel_compat`) alongside the verified-channel SQL pre-filter (`sql_retrieval_filter`), `greek_stem` entity matching, and authorized 1-hop structured relationship expansion. |
| [`astakos_memory/hygiene.py`](../astakos_memory/hygiene.py) | Defense-in-depth render sanitization (invisible Unicode controls, delimiter/control-frame neutralization without mutating stored facts), `<memory-context>` block stripping, circular recall-`ADD` detection, and metadata-first synthetic Hermes notification filtering. |
| [`astakos_memory/text_norm.py`](../astakos_memory/text_norm.py) | NFKD Greek folding (`ς -> σ`), conservative inflection stemmer, token-level Greeklish normalization preserving technical tokens, trivial-turn prefilter, canonical `strip_dangerous_unicode()`, fail-closed `<private>...</private>` exclusion (`strip_private_blocks`), and defense-in-depth secret scrubber. |
| [`astakos_memory/embedder.py`](../astakos_memory/embedder.py) | Thread-safe local ONNX pool (`paraphrase-multilingual-mpnet-base-v2`, 768-dim) with bounded in-memory L1 cache and SQLite L2 embedding cache. |
| [`astakos_memory/vector_backend.py`](../astakos_memory/vector_backend.py) | `VectorSearchBackend` abstraction (`NumpyExactCosineBackend` default, `SqliteVecBackend` optional). |
| [`astakos_memory/delegation.py`](../astakos_memory/delegation.py) | Process-local, weakref-backed `DelegationRegistry` and official Hermes hooks (`pre_tool_call`, `subagent_start`, `subagent_stop`) providing strictly read-only, bounded shared memory retrieval for authorized delegated subagents without extra stores or LLM calls. |
| [`astakos_memory/diagnostics.py`](../astakos_memory/diagnostics.py) | Read-only, zero-PII unified ecosystem diagnostics reusing `store.get_diagnostics()` across Memory, Bridge, Explorer, embeddings, native memory mirroring, and configuration health (plus standalone CLI). |
| [`astakos_memory/recovery.py`](../astakos_memory/recovery.py) | Bounded, privacy-screened outage recovery queue helpers (`curator_recovery_queue`, `recovery_seen_turns`), exponential backoff, compact payload screening, and overdue delayed-followup checks. |
| [`astakos_memory/lifecycle_review.py`](../astakos_memory/lifecycle_review.py) | Bounded, zero-PII follow-up lifecycle review (`LifecycleReviewer`), fail-closed read-only `BridgeLifecycleReader` (negotiating Bridge `astakos_capabilities.json` with runtime delivery/lease/reservation fencing and bounded legacy fallback), read-only `CronReceiptReader`, Layer-1 deterministic duplicate detector, optional bounded Layer-2 semantic duplicate verifier (`flag_only` default), and local CLI (`python -m astakos_memory.lifecycle_review`). |
| [`astakos_memory/migration.py`](../astakos_memory/migration.py) | Portable CLI for read-only dry-run audit, conservative migration apply, idempotency, and batch rollback. |

## Data Flow & Concurrency

```mermaid
sequenceDiagram
    participant H as Hermes Agent
    participant P as AstakosMemoryProvider
    participant S as AstakosStore (SQLite WAL)
    participant C as AstakosCurator

    H->>P: prefetch(query, session_id)
    P->>S: search_active(query, ctx) [FTS5 + MPNet NumPy + sql_retrieval_filter]
    S-->>P: authorized candidates + 1-hop positive rels
    P-->>H: <memory-context> (<= 5 verified lines)

    H->>P: sync_turn(user_text, assistant_text) [queued worker]
    P->>S: search_active(shortlist, ctx)
    P->>C: verify pinned provider -> chat.completions.create()
    C->>C: deterministic JSON schema & authz validation
    C->>S: BEGIN IMMEDIATE atomic ADD/UPDATE/SPLIT_UPDATE/MERGE
```

1. Embedding generation and curator inference run outside SQLite write transactions. The provider serializes curator turns, but releases its write lock during each existing LLM call so manual writes and shutdown can proceed.
2. The curator checks the store revision after inference and again inside each write transaction. An intervening mutation invalidates the remaining proposals, including `ADD`. Already committed operations keep their original order. Existing authorization and per-fact revision checks still apply.
3. `schema_meta.mutation_seq` and SQLite `data_version` keep cross-instance reads coherent. Local recall and curator statistics still advance the cache sequence but do not invalidate the same store's curator response.
4. Repeat recall statistics without a trace use a non-waiting write attempt. First-recall counts protect against archival and retain durable writes. Trace-enabled recalls keep the existing atomic count and trace transaction.

## Bounded relationship fallback

Ordinary direct and one-hop prefetch remain the first pass. Only an empty
selection invokes the new fallback. It selects a unique named root from the
existing top-16 candidates before applying traversal limits. It tries one directed positive edge first, then two only when the shorter
search has no qualifying evidence, using the existing relationship table and
one SQLite read snapshot per depth. All edge sources and terminal facts must be current
and authorized (including verified channel) before ranking. Visible negations
block their matching positive edges; repeated entities, expired sources,
ambiguous roots/terminal facts and edge/path overflow cause abstention.
Limits: at most 8 visible outgoing relationships per expanded entity, 32
candidate paths, and the existing 5-fact recall budget. A successful result
includes the actual supporting facts and the terminal fact as related evidence,
not a new inferred assertion. No new graph, schema, runtime dependency, or LLM
call. The ordinary recall path and explicit history are not replaced.

The curator can propose directed relationships from direct owner assertions
within current owner messages (including steered updates). It supplies the
literal supporting clause as transient `evidence`. The store verifies that the
clause occurs outside quotes, questions, hypotheticals, or example disclaimers,
and that both the clause and saved fact structurally match the predicate,
direction, and polarity before persisting the edge. Rejected proposals leave
the fact write intact. See [relationship lifecycle and rollout](RELATIONSHIP-LIFECYCLE.md).

Synthetic reproducible evaluation: scripts/benchmark_two_hop.py, run against
each checkout using --repo and an existing --cache-dir. It is not a universal
accuracy benchmark. The initial evaluation also exposed a one-hop miss already
present on beta.10: the named root ranked fourth, outside the legacy three-anchor
cutoff. The bounded one-hop fallback addresses this without changing successful
legacy selections. Ambiguity or budget overflow stops the fallback, rather than
silently advancing to a longer path.

## Session learning (owner-evidenced procedures)

The existing write-side curator can extract one reusable procedural lesson
from a completed ordinary turn when the current owner reports a tested result
or correction. Earlier assistant text remains interpretive context, never
standalone evidence. The proposal uses the existing procedure memory type,
attribute learned_lesson, a stable lesson.* slot, and a transient literal
owner excerpt. The excerpt must appear in the supplied current user message
and identify the subject and a shared procedural detail. The curator decides
semantic relevance; lexical overlap does not independently establish truth.
No additional model request, session transcript ingestion, background learner,
database schema, runtime dependency, or follow-up tool is introduced.

The evidence excerpt is discarded before writing. The ordinary fact lineage,
owner authorization and retrieval rules apply, with private owner scope by
default and conservative retention of session/channel restrictions from the
shortlist. Corrections require the exact matching lesson ID, scope and
revision; automatic split/merge and implicit updates of marked lessons are
not allowed. Explicit forget remains available. Prefetch labels learned
procedures as context-dependent rather than instructions. This first version
does not learn from a bare acknowledgment, unconfirmed assistant advice,
unreported tool execution or an entire completed session; ambiguous or
insufficient reports should be omitted. Extraction quality requires separate
real-model evaluation; offline mocked-judge tests verify the contract and
storage/recall behavior, not the model's semantic accuracy.

## Selective document memory

Document knowledge is explicitly captured through astakos_remember after
an authorized host reader provides the selected content. Astakos does not
open files or URLs. A reserved document_v1 envelope in the existing fact
structured_value holds document identity, fragment identity, title, version,
locator and kind. A deterministic identity-derived slot prevents silent
replacement and separates otherwise identical claims from distinct sources.
The existing storage, embeddings, retrieval and history paths are reused.
Source labels are agent-supplied, not independently verified; verification
state remains uncertain, and recall labels the content as untrusted
document-reported data. No document text is automatically treated as an
owner-confirmed outcome or used to create a reminder.

Document updates require the explicit tool, matching identity and expected
revision, preserve owner/session/channel scope, and retain prior source
metadata in history. Ordinary updates, split and merge cannot erase or
reassign the reserved source. The curator cannot create document records;
its prompt also distinguishes document claims from ordinary memories.
These boundaries are not semantic proof of attribution, injection immunity,
or automatic verification of document access. User/agent must select and
read the source, then request ingestion. No new tool, schema, dependency,
additional LLM call or raw full-document persistence.

## Version-pinned code graph

Code graph memory is a selective extension of document memory. The optional
code_edge in document_v1 represents one explicitly supplied source-attributed
edge. Its slot includes repository, fragment, full commit SHA and exact
case-sensitive edge identity. No edges are inserted into the ordinary entity
relationship graph. A dedicated mode of astakos_recall traverses recorded
edges at one exact repository and commit under a single SQLite read snapshot.
All rows are filtered by active interval and existing AccessContext, including
owner and verified channel, before bounded expansion. The traversal supports
one or two incoming or outgoing hops, returns actual evidence, does not infer
new edges, and abstains on edge or result overflow. Code records are excluded
from ordinary semantic/FTS ranking, alias vocabulary, curator candidates and
ordinary relationship expansion. Explicit history and existing document
mutation safeguards apply.

This is source-labelled, manually/agent-selected graph knowledge, not a static
analyzer or a repository index. The host must inspect the exact code revision
before ingestion and verify any claim that matters. A full hash is a required
label, not proof of actual source access. No new tool, database schema,
dependency, model request, or autonomous scan is introduced.

## Curator quality gate

A small deterministic gate protects the existing write-side curator rather
than introducing a second judge. The existing curator prompt asks for durable
useful statements and uncertainty preservation. The JSON parser rejects
duplicate object keys and non-finite numeric literals. Supplied operation
fields must have the expected types and enums; optional malformed ranking
scores are discarded for otherwise valid owner-confirmed content rather
than losing that content. Explicit invalid ranking scores in an inferred
proposal reject the proposal. Existing structured-value and follow-up
sanitization and omitted-field defaults remain in place.

Before an ordinary automatic ADD, reuse the existing anchored trivial
message and tool-output filters to reject non-informative content, reject
question-shaped non-procedural content, and reject explicitly uncertain or
inferred proposals if both supplied confidence and importance are below 0.5.
Keep short useful values and confirmed facts, including low-ranked ones.
Acknowledgment-shaped literals such as "No" or "K" are not standalone chat
when nonempty subject and attribute identify a value. A slot alone is
insufficient. This exception does not bypass raw-tool-output, punctuation,
question, inference-quality or document-copy checks.
Reject an exact folded-text copy of a document claim in the current shortlist
as a plain new memory; keep its original source attribution. Existing lesson,
episode, follow-up, and explicit tool-write contracts continue to own their
specialized semantics. A rejected operation does not block independent
valid operations in the same response.

The shortlist and explicit recall expose verification_state. Prefetch marks
inferred and uncertain non-document memories as unconfirmed, with a request
to verify before relying on them. The existing source label for document
memory remains separate. These checks do not prove semantic entailment,
detect arbitrary paraphrases or guarantee that the model assigns calibrated
scores or correct verification states. The punctuation-based question check
is deliberately conservative but may require tuning after real-model tests.
There is no new LLM call, schema, model, dependency or automatic deletion
of existing memories.

## Bounded Curator Outage Recovery (Phase 1.4)

When the pinned curator provider fails transiently (`quota_exhausted`, `timeout`, or `provider_unavailable`) with strict `allow_fallback=False`, Astakos Memory preserves eligible turns in a bounded, durable recovery queue inside `astakos_memory.db` (`curator_recovery_queue`, content-free `recovery_seen_turns`, and `fact_replay_chronology`), keeping `schema_meta.schema_version = '3'` with zero companion changes required for Bridge or Explorer.

- **No daemon, zero normal-path overhead**: Replay is piggybacked on existing `sync_turn()` calls after a healthy curator probe succeeds (and available explicitly via `recover_pending_turns()`). Normal healthy turns perform the exact same single LLM call.
- **Justified defaults** (configurable and clamped): `max_items = 64` (1–256, buffers multi-day personal outages without unbounded history), `ttl_hours = 72` (1–168, spans quota resets without retaining stale turns), `max_attempts = 5` (1–10, paired with exponential backoff), `max_replay_per_turn = 2` (1–8, avoids stalling live turns), and `lease_seconds = 120` (matches curator timeout for crash-safe reclamation).
- **No retry storms**: Exponential backoff (`quota_exhausted`: 5 min base, capped 60 min; `timeout` / `provider_unavailable`: 1 min base, capped 30 min) persists in `schema_meta`. While cooldown is active, eligible turns enqueue with zero LLM calls. Non-transient failures (`auth_rejected`, `invalid_json`) are never enqueued.
- **Chronological & Bridge follow-up safety**: Every replayed write carries `replay_observed_at`. Older delayed turns never overwrite newer canonical slots or unslotted conflicting facts, never resurrect revoked/forgotten/erased records, preserve `observed_at` while keeping `created_at` / `updated_at` / `valid_from` monotonic, respect `scheduling_handled` / `followup_handled`, and reject overdue pending `followup_v1` reminders or already-resolved episodes.
- **Diagnostics**: `get_diagnostics()` / `astakos_stats` exposes zero-PII `curator_recovery` counts (`pending`, `in_flight`, `recovered`, `expired`, `rejected`, `backoff_active`, `consecutive_failures`, limits) scoped to the caller unless `is_profile_admin=True`.

## Hermes Native Memory Integration & Unified Diagnostics (Phase 1.5)

### One-Way Native Memory Mirroring (`on_memory_write`)
Astakos implements Hermes's official `MemoryProvider.on_memory_write(action, target, content, metadata)` hook to mirror **foreground `assistant_tool` built-in `memory` tool writes** (`add`, `patch`→`replace`, `replace`, `remove`, including batched `operations[]`) one-way into Astakos Memory with **zero LLM calls** and **zero writes back to `MEMORY.md` / `USER.md`**.

- Mirrored rows carry `provenance_source = 'hermes_native_memory'`, opaque `provenance_ref = 'native:<target>:<sha256>'`, `verification_state = 'assistant_inferred'`, `visibility = 'user_private'` (or `'session'` when ownerless), and `applicable_channel = None`.
- Authoritative `metadata["previous_content"]` is required for `replace` and `remove` (never guessing from `old_text`). `remove` reversibly revokes only active mirrored native rows; `user_confirmed` Astakos facts are never overwritten or revoked.
- Mirrored items are recorded in the active turn slot (`recalled_tool_items` + `memory` tool marker) so `sync_turn()` does not circularly duplicate the entry on the same turn.
- Verified **Hermes SDK gaps** (documented honestly without core patches, monkey patches, or file watchers):
  1. `agent/background_review.py:build_memory_write_metadata()` omits caller identity (`user_id`, `author_id`, `author_is_bot`, `gateway_session_key`, `verified_channel`). In linked-owner mode, `on_memory_write()` relies on the active `_TurnSlot` and fails closed when absent.
  2. Out-of-band native writes (`/memory approve` via `apply_memory_pending`, `/memory` slash commands, `agent/learning_mutations.py`, and manual edits to `MEMORY.md`/`USER.md`) do not invoke `on_memory_write()`.
  3. No official SDK API exists to suppress native `MEMORY.md`/`USER.md` prompt snapshots or propagate Astakos revocations/erasures back to native files.

### Unified Read-Only Ecosystem Diagnostics
`astakos_stats` and `python -m astakos_memory.diagnostics --hermes-home <path>` reuse `AstakosStore.get_diagnostics()` and append a read-only `ecosystem` report covering installed/loaded versions (Memory, Bridge, Explorer, Python/Hermes), database integrity and schema compatibility (Memory v3, Bridge v6, Explorer contracts), embedding backend availability (without downloading/loading ONNX), curator recovery queue/backoff, native mirror counters/scope versions, configuration health, `overall_status` (`healthy` / `degraded` / `incompatible`), and actionable warning codes. No automatic repairs, no background polling, zero PII/credentials.

## Explainable & Token-Efficient Recall (Phase 2.1)

Primary `schema_version = 3` and auxiliary `recall_trace_schema_version = 2` (`recall_traces` DDL) remain unchanged, preserving full compatibility with Bridge `v0.1.0-rc.4` and Explorer `v1.0.0-rc.2`.

- **Deterministic zero-PII explanations (`recall_trace.py`, `store.py`)**: Persisted trace candidates carry allowlisted opaque `signals` (`semantic_dense`, `lexical_fts`, `exact_id`, `greeklish_entity_boost`, `entity_match`, `attribute_match`, `domain_match`, `relationship_1hop`, `bounded_1hop`, `bounded_2hop`, `bridge_anchor_rescued`), enum-only `eligibility` (`vis`, `channel`, `verified`), and `decision` (`selected` / `rescued` / `rejected`). Rejections emit granular opaque codes (`precision_missing_entity`, `precision_missing_attribute`, `channel_mismatch_explicit`, `dedup_canonical_slot`, `dedup_stem_overlap`, `dedup_subsumed`, `bridge_fanout_cutoff`, `context_budget_cutoff`, etc.). `AstakosStore.get_recent_recall_explanations()` and `build_recall_explanation()` format deterministic summaries while live-filtering against authorized, non-revoked/non-forgotten records. Diagnostic explanations are never injected into normal LLM context.
- **Query-scored 1-hop expansion & fan-out control (`store.py`, `gates.py`)**: `expand_structured_relationships()` accepts `normalized_query`, lazily computes query vectors at most once outside `self._lock`, scores up to 32 target facts per anchor, and interleaves top matches round-robin across anchors so older relevant targets are never dropped behind newer unrelated facts. `select_prefetch_facts()` caps tangential bridge fan-out per canonical anchor entity (`bridge_fanout_cutoff`).
- **Canonical-guarded multilingual deduplication & subsumption (`gates.py`)**: Before deduplicating, checks `not _is_episode`, `_structured_equal`, visibility, `applicable_channel`, `valid_until`, entity compatibility, and literal number/ID equality so distinct episodes, ports, dates, and `followup_v1` records are never collapsed. Deduplicates same `slot_key` (`dedup_canonical_slot`), Greek-stem near-duplicates (`dedup_stem_overlap`), and replaces shorter subset facts with richer supersets (`dedup_subsumed`, preserving required bridge anchors).
- **Soft prefetch character budget (`__init__.py`)**: `max_prefetch_chars` (default `1600`, clamped `400–8000`) drops trailing atomic display units (never splitting rescued 1-hop pairs or bounded chains, and always retaining the `#1` unit), records `context_budget_cutoff` rejections, and keeps `slot.prefetched_items`, recall counters, and traces aligned 1:1 with injected context.

## Temporal Intelligence (Phase 2.2)

Reuses existing `valid_from`, `valid_until`, `observed_at`, `memory_type`, and authorization helpers while keeping `schema_version = 3` and `recall_trace_schema_version = 2` unchanged. Zero additional LLM calls, zero new dependencies, zero Bridge/Explorer breaking changes.

- **Multilingual date & recurrence handling (`text_norm.py`)**: Extends relative day words (`προχτές`/`day before yesterday` `-2`, `μεθαύριο`/`day after tomorrow` `+2`, with non-overlapping lookbehinds for multi-word English phrases), adds Greeklish transient phrase `ektos grafeiou`, adds strict European `DD.MM.YYYY` parsing (`1900–2100`, rejecting software versions), preserves recurring `event`s (no auto-expiry at midnight after their start date when `valid_until` is unset), and exposes `extract_all_dates()`, `is_recurring_event_text()`, `parse_as_of_instant()`, and `extract_query_temporal_intent()`.
- **Historical & past-date abstention (`gates.py`)**: Expands `_HISTORICAL_QUERY_RE` (`πέρσι`, `περύσι`, `προηγούμεν*`, `τι ήταν`, `used to`, `last year`, `as of`, `back in YYYY`, Greeklish variants) and treats queries whose explicit dates are all strictly before `today` as historical so automatic `prefetch()` defers to `astakos_history` instead of injecting current facts.
- **Point-in-time `as_of` history & Greeklish search (`store.py`, `__init__.py`)**: `AstakosStore.history()` and the `astakos_history` tool accept optional `as_of` (ISO datetime, `YYYY-MM-DD`, `DD.MM.YYYY`, `DD/MM/YYYY`), filtering authorized `active`/`superseded`/`archived` rows by `min(valid_from, observed_at) <= as_of < valid_until` (preserving delayed-replay `observed_at` semantics) and normalizing Greeklish queries against the authorized candidate vocabulary.
- **Temporal ranking, trace signal & render tags (`store.py`, `recall_trace.py`, `__init__.py`)**: `search_active()` applies a conservative `+0.15` boost and emits the allowlisted `temporal_match` recall-trace signal when an active fact explicitly matches a non-historical query's future/today date (from content, `valid_until - 1s`, or `followup_v1` event/due/check dates). `AstakosMemoryProvider` threads `read_now = self._now()` through `prefetch()`, `astakos_recall`, and `astakos_history`, and renders compact `temporary`, `recurring`, and `observed=YYYY-MM-DD` (when `observed_at` precedes `updated_at`) tags.

## Memory Feedback (Phase 2.3)

Preserves `schema_version = 3`, `recall_trace_schema_version = 2`, `_TOOL_SCHEMAS = 12`, and full Bridge/Explorer compatibility. Zero extra LLM calls, zero new dependencies, zero mandatory user ratings or confirmation dialogs.

- **Explicit owner feedback lifecycle (`store.py`, `fact_feedback` auxiliary table)**: `AstakosStore.record_feedback(fact_id, kind, ...)` requires a verified non-bot primary owner and enforces `sql_retrieval_filter` + `can_mutate_target` + `_source_channel_allowed`. Distinguishes:
  - `helpful`: promotes non-document `assistant_inferred`/`uncertain` facts to `user_confirmed` and increments bounded `helpful_count` (resetting `irrelevant_count`).
  - `incorrect`: supersedes via canonical `update_fact()` when replacement content is provided (preserving history), or reversibly revokes via `revoke_fact()` otherwise.
  - `outdated`: supersedes via `update_fact()` when replacement content is provided, or archives (`status = 'archived'`, `valid_until = MIN(COALESCE(valid_until, now), now)`) while preserving `as_of` history (refusing silent close on pending tracked `followup_v1`).
  - `irrelevant`: records per-fact `irrelevant_count` without mutating content, status, or relationships.
  - Terminal `forget_fact()` and permanent `_hard_delete_facts_on_conn()` clean up `fact_feedback` atomically inside the same SQLite transaction.
- **Clean declarative corrections & trust guards (`store.py`, `curator.py`, `text_norm.py`)**: Expands `_CORRECTION_RE` with EN/EL/Greeklish incorrectness and outdatedness cues, converts owner-confirmed slot-only `ADD` corrections using `user_text` (not only `op["content"]`), blocks `uncertain`/`assistant_inferred` from overwriting `user_confirmed`/`verified`, and gates curator `FEEDBACK` ops through `looks_like_feedback_request(user_text, kind)` (silence and assistant-only cues fail closed).
- **Non-circular retrieval scoring & selective suppression (`store.py`, `gates.py`, `recall_trace.py`)**: `search_active()` applies bounded verification priors (`user_confirmed`/`verified` `+0.03`, `assistant_inferred` `-0.02`, `uncertain` `-0.04`) and explicit owner feedback (`+min(3, helpful)*0.03`, `-min(3, irrelevant)*0.12`). Raw `recall_count` is never used in scoring, preventing circular reinforcement. `select_prefetch_facts()` suppresses only repeatedly irrelevant facts (`irrelevant >= 2`, `helpful < irrelevant`, `exact_id_hits == 0`) from automatic `prefetch()` (`feedback_irrelevant_suppressed`) while keeping them active for explicit `astakos_recall` and leaving unrelated facts untouched. Trace records emit `owner_verified`, `feedback_helpful`, and `feedback_demoted`.

## Local AI Reranker Decision (Phase 2.4 — Skipped)

`BAAI/bge-reranker-v2-m3-int8` was evaluated offline on a 24-case multilingual/distractor/multi-hop/temporal workload (see [BENCHMARKS.md](BENCHMARKS.md#6-phase-24-local-ai-reranker-evaluation-evaluated--intentionally-skipped)) and **intentionally skipped**. Existing MPNet + FTS5 + `gates.py` already achieved `24/24` top-1 accuracy; the cross-encoder added `0` full-pass gains, `0` duplicate reduction, `+818.6 MB` RAM RSS, `+560.6 MB` disk, `+15–26 ms` recall latency (`1,705.5%` CPU spike on CPU-only `onnxruntime 1.32.0` without CUDA EP), near-tie overconfidence on confusable numeric/port pairs, and score collapse on a required multi-entity comparison fact (`0.022`). No second permanent model or runtime dependency is added.

## Follow-up Tracking Protection on Plain-Text Corrections (Phase 2.5)

In addition to `source == "tool"`, `AstakosStore.update_fact()` enforces `tracked_followup_requires_revision_and_envelope` for plain-text `record_feedback()` replacements (`require_followup_envelope_if_tracked=True`) and slot-only (`replaces_id=None`) updates targeting pending `user_confirmed` tracked `followup_v1` facts without a valid `followup_v1` envelope, preventing stale schedule cloning onto replacement revisions. Explicit `replaces_id` updates with a `followup_v1` envelope and replacement-free `record_feedback(..., "incorrect")` revocations remain unchanged.

## On-demand Unified Search (Phase 3.3)

`astakos_search` combines the existing scoped Memory retrievers with a read-only projection of Bridge v6 status for verified fact bindings. It carries the Memory lifecycle and verification state through to the result and rechecks authorization and revision before returning it. See [the audit and benchmark](UNIFIED-SEARCH.md).

## Phase 3 Follow-up Reliability Semantics (`v0.2.0-rc.15`)

- **Acknowledged vs. unresolved tracked follow-ups (`store.py`, `followup.py`, `__init__.py`)**: An underway reply sets `acknowledged=True` inside `followup_v1` to suppress duplicate reminder notifications without falsely marking an ongoing commitment completed. Notification suppression stays separated from unresolved-episode eligibility: explicit rescheduling (`_schedule_reminder_tool()`), lifecycle validity preservation (`preserve_pending_lifecycle`), completion validation, and competing-episode ambiguity checks (`competing_pending_followups()`) pass `include_acknowledged=True`, and SQL listing mirrors the Python validator's precedence when an explicit `check_at`/`recheck_at` exists.
- **Owner-facing `outcome_checkin` extraction (`curator.py`)**: Uses `responsibility="owner"` for owner-facing check-ins on important ongoing personal/family events and date-only or approximate-time plans (even when the underlying event involves another person), avoiding duplicate check-ins per episode while keeping routine/resolved remarks as `NOOP`.
- **Indirect owner-confirmed completion (`curator.py`)**: Unmistakable owner-stated evidence resolving a unique pending tracked follow-up uses `verification_state="user_confirmed"`, while ambiguous or competing evidence remains `NOOP` / clarification.

## Follow-up Regression Simplification (`v0.2.0-rc.16`)

- **Ambiguity detection (`followup.py`, `__init__.py`)**: `competing_pending_followups()` excludes `responsibility="agent"` tasks from owner-facing ambiguity and drops unconditional category-only competition. Explicit authorized `replaces_id` + `expected_revision` writes are unblocked by unrelated tasks while still requiring unambiguous owner evidence when genuine structural competitors exist.
- **Strict vs. advisory reminder correlation (`reminder_context.py`, `batch_confirmation.py`, `curator.py`)**: Verified native Telegram swipe replies (`reply_to_message_id`) and interactive multi-item batch confirmations (`astakos_confirm_batch`, `batch_size > 1`, or shared `message_id`) stay strictly bound. Unthreaded consecutive and Hermes-merged single `Astakos · ` reminders resolve via `resolve_advisory_reminders()` as non-strict `<untrusted_recent_reminders>` context pinned alongside normal retrieval; stale or closed single receipts return `None` so ordinary extraction proceeds. Candidate receipts in the 5-second window are matched individually before classifying a batch, duplicate identical-text single receipts fail closed (`receipt_ambiguous`), and >240-char Hermes-merged lines (`observed=None`) allow truncated `…` summaries pending full SHA-256 digest verification.
- **Cancellation canonicalization & privacy-safe rejection codes (`followup.py`, `curator.py`)**: `abandoned`, `εγκαταλείφθηκε`, and `egkataleifthike` canonicalize to `cancelled` inside `canonical_status()` without relaxing envelope validation. `curator_metrics.outcome` records static ASCII codes (`clarification_required`, `reminder_target_mismatch`, `invalid_schema`, `stale_revision`, `auth_rejected`) with no private conversation text persisted.

## Crowded-Context Follow-up Resolution (Post-`v0.2.0-rc.16`)

- **Close-sibling ambiguity scoping (`followup.py`)**: Fixes the crowded-context regression where `competing_pending_followups()` expanded `competing` globally on any single body-token overlap and allowed unrelated pending facts to veto valid targets via `other_unique_hit`. `_AMBIGUITY_STOPWORDS` is now Greek-folded (fixing final-sigma words like `στις`→`στισ`), global candidate expansion is removed, `structural_by_id` restricts one-empty-entity matches to items that actually mention the scoped entity or topic, and `other_unique_hit` checks only close same-category siblings (`_is_close_sibling`). Full content tokens remain preserved for close siblings (e.g., `East Hall` vs `West Hall`).
- **Operation-specific transient `evidence_span` & safety checks (`curator.py`, `__init__.py`)**: Pending follow-up `UPDATE`s may supply a transient verbatim `evidence_span` excerpt grounded in the owner message (never persisted; secrets/private markers/ungrounded spans rejected with `ungrounded_evidence_span`). Disjoint verified `evidence_span`s allow multiple independent resolutions in one turn (`peer_resolved_ids`). Explicit conflicting calendar dates reject with `conflicting_completion_date` (while permitting reference date `now`), and contradictory multi-ops targeting the same fact/episode reject with `conflicting_followup_ops`. Zero extra runtime LLM calls and zero schema changes.

## Bounded LLM Ambiguity Resolution (Post-`v0.2.0-rc.17`)

- **Single-call default + narrow escalation (`ambiguity_resolver.py`, `curator.py`)**: Normal `ADD`, `NOOP`, unambiguous follow-ups, bare confirmations, strict native swipe-replies, and turns hitting hard safety errors (`conflicting_completion_date`, authz, stale revision, secrets, `<private>`) stay on the existing single-call Curator path (`0` extra LLM calls). Only when a primary pending-completion `UPDATE` passes all hard safety/date/schema checks and still fails deterministic lexical disambiguation (`clarification_required`) does `AstakosCurator` invoke **at most one** batched second-stage call (`max_retries=0`, `max_tokens=450`) reusing the exact configured provider/model with `allow_fallback` preserved.
- **Minimal fenced prompt & fail-closed verification**: Sends only owner-authored text, optional advisory reminder texts, and compact summaries of the proposed op and authorized competing candidates (capped at 8, close siblings first) — never assistant replies, unrelated memories, or full history. Requires strict unique JSON decisions (`resolve`/`abstain`), matching `proposed_target_id` inside authorized candidates, verbatim grounded substantive `evidence_span`, non-conflicting dates, and disjoint targets/spans across multiple proposals.
- **Transaction safety & zero-PII telemetry (`store.py`, `diagnostics.py`)**: Escalation runs inside `network_window()` outside any SQLite write transaction. Commit-time validation rechecks target revision and every competing candidate snapshot revision, failing closed (`stale_revision` / `StaleCuratorResponse`) on concurrent changes. Aggregate telemetry (invocations, outcomes, detail codes, provider/model, latency, measured token usage, extra calls per turn) is stored in `schema_meta['ambiguity_resolver_telemetry_json']` (schema v3 unchanged) and surfaced in `get_diagnostics()` and `collect_unified_diagnostics()`.
- **Intentional extraction-miss boundary**: Escalation triggers *only* when the primary Curator proposes a pending-completion `UPDATE` that passes all hard safety/authorization/date/schema checks and hits `clarification_required`. Turns where the primary Curator emits only `ADD` or `NOOP` (an extraction miss, such as noisy speech-to-text or capturing a separate lesson without emitting a follow-up `UPDATE`) intentionally remain at `0` additional LLM calls to avoid paying a second model call on routine `ADD`/`NOOP` turns.
- **Measured overhead (isolated synthetic evaluation, `openai-codex/gpt-6.2-sol`, `allow_fallback=False`)**: `0` additional LLM calls and `0` extra tokens on clear follow-ups, genuine `NOOP`s, and routine chat; `+1` call (`~881–1,023` total tokens: `800–935` prompt + `71–88` completion; `~2.45–2.84 s` latency) only when an eligible ambiguous pending-completion `UPDATE` escalates.

## Follow-up Lifecycle Management (Additive Schema v3)

Memory keeps `SCHEMA_VERSION = 3` and adds two zero-PII auxiliary tables (`followup_lifecycle_reviews` and `followup_dedup_decisions`, both purged cleanly on permanent erasure). Four dimensions remain strictly independent:

1. **Memory fact visibility** (`active`, `archived`, `superseded`, `forgotten`, `revoked`).
2. **Real-world commitment outcome** (`followup_v1.status`: pending vs `completed` / `cancelled`).
3. **Bridge notification / suppression state** (read strictly `?mode=ro` + `PRAGMA query_only=ON`; missing/locked/corrupt/incompatible DB maps fail-closed to `bridge_unavailable`, never "no active follow-up").
4. **Lifecycle review disposition** (`active`, `stale_unresolved`, `archived_unconfirmed`, `notifications_suppressed`, `awaiting_agent_execution`, `duplicate_candidate`).

Key invariants:
- Notification suppression (`owner_cancelled` / `owner_dismissed`) is **not** task cancellation; suppressed commitments remain `active` and visible to conversational resolution and `rc.18` ambiguity validation.
- Archival (`archived_unconfirmed`) is **not** completion; original pending `followup_v1.status` is preserved, and archived unconfirmed items stay historically accessible for late explicit owner resolution (`resolve_archived_followup()`).
- Deadline-bearing (`deadline`, `administrative`, `job_application`, `dependency`, or explicit `due_at`/`deadline`), high-importance (`importance >= 0.85`), and undated owner tasks are routed to `stale_unresolved` rather than auto-archived. Recent recall grace checks strictly `facts.last_recalled_at`, never cumulative `recall_count`.
- **Safe opt-in defaults:** `lifecycle_review_enabled` defaults to `true` for diagnostic tracking. Archival, agent reconciliation, duplicate flagging and semantic verification default to `false`. Settings are read at provider initialization and applied by both lifecycle entry points. Follow the [controlled upgrade procedure](INSTALLATION.md#controlled-upgrade-from-memory-rc19) when these flags are already enabled.
- **Rollback suppression safety:** Explicit duplicate supersession preserves `notification_suppressed` and episode-key lineage and removes recheck anchors for suppressed commitments. Genuine owner acknowledgment is recorded independently. Run the [mandatory legacy downgrade check](BACKUP-AND-ROLLBACK.md#legacy-lifecycle-downgrade-gate) before considering Memory rc.18 or Bridge rc.8.
- **Scheduling:** Memory initialization and natural turn activity can trigger a review after the persisted six-hour watermark, with a fair cursor of up to 25 entries per pass. The hook runs outside the turn and write locks. An expiring SQLite claim serializes review passes, including separate processes. The watermark remains effective when configuration changes. Gateway idle time alone does not trigger a pass.
- **Agent execution reconciliation (7-state):** Generic tool `exit_code=0` maps to `attempted` (never `completed`). Only verified correlated receipts (`completion_verifiable_by_job_ok=True` one-shot or matching-window recurring `cron/jobs.json` occurrences) may complete an agent task (`provenance_source='cron_receipt'`). Deletion, disablement, or error never imply owner abandonment.
- **Duplicate detection:** Layer 1 checks authorized scope, responsibility, calendar anchors, entity and conflicting signals before testing title or embedding similarity. For a terminal revision it can use the original assertion from a bounded chain of authorized, user-confirmed single-parent revisions. The edges must be reciprocal and match episode, scope, category and responsibility. Conflicts and ambiguous branches cannot supply identity. Terminal updates retain an original event anchor separately from delivery schedule fields.
- **Semantic verification:** With both dedup flags enabled, Layer 2 sends up to three eligible pairs in one curator dispatch per pass, up to three per UTC day. Budget and revision reservations persist before dispatch. Current authorization, fact revisions and historical evidence are checked again before accepting a result. The selected curator route is reused. Explicit fallback permits route resolution before dispatch. Provider failures cannot retry the same reserved revision pair indefinitely. Dry-run stays deterministic. The policy remains `flag_only` and the hook cannot supersede duplicates.
