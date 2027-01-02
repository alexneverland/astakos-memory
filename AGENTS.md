# Agent Guide (`AGENTS.md`) — Astakos Memory

This file provides self-contained architectural, security, and testing instructions for coding agents working on `astakos-memory`.

## 1. Repository Structure

```text
astakos-memory/
├── astakos_memory/
│   ├── __init__.py        # AstakosMemoryProvider, Hermes register(ctx), sync queue, 9 runtime tool schemas
│   ├── ambiguity_resolver.py # Bounded provider-neutral 2nd-stage LLM disambiguator for pending follow-ups
│   ├── authz.py           # AccessContext, resolve_verified_channel, sql_read_filter, sql_retrieval_filter, read/write/mutate/rel checks
│   ├── store.py           # SQLite WAL v3 store, FTS5, fact-scoped aliases, rels, maintenance, cache keys
│   ├── curator.py         # Write-side LLM curator, prompt fencing, strict JSON validation
│   ├── followup.py        # Optional followup_v1 schema normalization, shortlist projection & UPDATE reconciliation
│   ├── gates.py           # Verified-channel compatibility, precision, and 1-hop bridge gates
│   ├── text_norm.py       # Greek folding/stemming, Greeklish normalization, secret scrubbing
│   ├── embedder.py        # Shared thread-safe ONNX MPNet pool + bounded L1/L2 caches
│   ├── vector_backend.py  # VectorSearchBackend (NumPy default, optional sqlite-vec)
│   ├── hygiene.py         # Recall render sanitization, circular reinjection guards, synthetic turn filters
│   ├── markdown_export.py # Optional owner-authorized read-only Markdown / Obsidian export CLI (Phase 3.2)
│   ├── migration.py       # Portable selective migration CLI (dry-run default / --apply; Python rollback_migration_batch helper)
│   └── plugin.yaml        # Hermes plugin manifest (name: astakos-memory)
├── tests/                 # Offline unit & security hardening suite (fictional data only)
├── scripts/               # Plugin installer & reproducible benchmark runners
├── docs/                  # Architecture, installation, configuration, security, rollback guides
├── examples/              # Example plugin config & standalone Python usage
└── .github/workflows/     # CI test workflow
```

## 2. Architectural Invariants

1. **Curated Atomic Memory, Not Raw Transcripts**: Never ingest raw conversation turns as durable facts without LLM curation or explicit structured tool calls (`astakos_remember`).
2. **Preserve Relative Package Imports**: Modules inside `astakos_memory/` must use relative imports (`from .authz import ...`) so Hermes Agent's synthetic user-plugin namespace loads cleanly without manipulating `sys.path`.
3. **Fail-Closed Hermes Host Contract**: Import `agent.memory_provider` strictly when `agent` is present; only fall back to the local shim when `agent` is absent (standalone unit tests).
4. **Vector Backend Parity**: `NumpyExactCosineBackend` is the default (`use_sqlite_vec: false`). Never compare embeddings across differing `embed_model` values.
5. **Single Authoritative SQLite WAL File**: Keep all persistent profile state under `$HERMES_HOME/astakos_memory/` (`astakos_memory.db` + `embeddings_cache.db` + `config.json`, plus optional `owner-links.json`). Never hold SQLite write transactions open across LLM inference or embedding calls.

## 3. Security & Authorization Model

Every read, prefetch, history lookup, curator candidate query, relationship expansion, archive, purge, and diagnostics path MUST enforce `AccessContext`:

- **Separate Identity Dimensions**: Keep `profile_id`, `agent_identity`, `user_id`, `session_id`, `gateway_session_key`, `origin_channel`, `verified_channel`, and `is_profile_admin` strictly distinct. Never treat `gateway_session_key` as a substitute for `session_id`.
- **Fail-Closed Missing Identity**: When `ctx.user_id` is empty, both `sql_read_filter` and `can_read_fact` / `can_expand_relationship` MUST deny facts/relationships with a non-empty `owner_user_id`. SQL and Python authorization must remain identical.
- **No Silent Scope Expansion or Downgrade**:
  - `UPDATE` / `SPLIT_UPDATE` / `MERGE` must never promote `session` or `user_private` visibility to `global` without explicit authorization (`allow_visibility_expansion=True`).
  - Failed `UPDATE` operations must return `"rejected"` — never silently fall back to `ADD`.
- **Verified Fail-Closed Curator Routing**: When `allow_fallback=False`, resolve and verify the pinned provider client BEFORE transmitting personal text (`invoke_hermes_aux_llm`), and reject mismatches or provider errors before calling `chat.completions.create()`.
- **Untrusted Data Fencing & Schema Validation**: Treat user messages, assistant replies, and retrieved facts strictly as untrusted data. Enforce `_ALLOWED_OP_KEYS` on top-level ops and `SPLIT_UPDATE` `replacement_facts`.
- **Zero Persisted Secrets**: `contains_secret` / `payload_contains_secret` must block credentials before outbound curator prompts, embeddings, audit logs, and database writes — even under `visibility="session"` or `"user_private"`.
- **Identity-Aware Caches & Fact-Scoped Aliases**: Include `(mutation_seq, data_version, profile_id, session_id, user_id, active_sig)` in cache keys, and build recall aliases solely from `fact_entity_aliases` rows belonging to active facts authorized in the caller's scope (ignoring unattributed legacy `entities.aliases_json`).
- **Verified Channel Boundary & Optional Owner Links**: `sql_retrieval_filter` enforces verified `applicable_channel` before ranking/output across automatic prefetch, explicit recall, history, compression, non-admin fact/relationship diagnostics, and 1-hop relationship expansion (query text never grants channel access; aggregate `curator_metrics` telemetry and explicit `is_profile_admin=True` counts remain profile-wide). `origin_channel` is strictly provenance: `AstakosCurator` never copies `origin_channel` into `applicable_channel` on `ADD`, leaving ordinary personal memories shared (`applicable_channel=None`) across attested channels in `$HERMES_HOME/astakos_memory/owner-links.json` (including Hermes Desktop `platform="desktop"` over attested `agent:<id>:local:dm:<chat>` routes, checking `"desktop"` then `"local"`, while unmapped `cli` routes and unauthorized cron contexts fail closed).

## 4. Database Schema & Migration Conventions

- Current schema version is `3` (`schema_meta.schema_version = '3'`).
- Any schema upgrade must run inside an atomic transaction (`BEGIN IMMEDIATE`), preserve legacy `scope='session'` records conservatively (`visibility='session'`), keep original `observed_at` and provenance, and resolve conflicting active `canonical_single_slot` duplicates before creating `idx_facts_canonical_single_slot`.
- Schema v3 includes `owner_user_id` directly in `idx_facts_canonical_single_slot` across all visibilities so different owners hold independent canonical slots while profile-shared records (`owner_user_id=''`) stay distinct. Records already collapsed during an earlier Schema v2 startup are preserved in history and are never ownership-guessed or auto-revived.
- Maintenance (`archive_stale_facts`, `purge_forgotten_facts`, `get_diagnostics`) must apply caller authorization filters unless explicitly called with `allow_profile_wide=True` and `ctx.is_profile_admin=True`.

## 5. Atomic Memory Semantics

- Support `memory_type` values: `fact`, `preference`, `decision`, `event`, `procedure`, `relationship`, `temporary_state`.
- Multi-value and episodic types (`preference`, `event`, `temporary_state`, `follow_up`, `milestone`) must not be collapsed into single-value slots.
- Contradictory numeric/port/time/polarity updates (`_signals_conflict`) must never deduplicate as `noop_duplicate`.
- Only positive, active, authorized rows in `entity_relationships` may participate in 1-hop bridge retrieval. The two-hop fallback also requires current authorized source facts on both edges, a unique explicitly named root and terminal fact, and the complete supporting chain within the existing recall budget. Never write inferred edges or relax scope during traversal.
- Eligible curator ADD/UPDATE output requires `followup_v1`. A new pending item about a protected event gets its own fact and episode key in ordinary turns. Existing event UPDATE authorization still applies. Preserve date-only anchors as dates.
- For implicit pending items and rechecks, the automatic curator owns capture; explicit single owner reminders use astakos_schedule_reminder, with a durable receipt and separate Bridge verification. Do not use parallel timers for that explicit request; do not make a parallel event solely for Bridge. Explicit reminders are owner-private and channel-neutral (`applicable_channel=None`) across linked owner channels; origin is provenance only. Bridge requires its existing opt-in for unscoped tracking. Never relax an existing explicit channel restriction on reschedule. Standalone countdowns, alarms, and exact-time alerts without outcome tracking remain native Hermes actions; the curator must not turn them into durable owner follow-ups. For paired Bridge confirmation use the host native tool discovery/invocation path if the tool is deferred. Explicit changes to an existing tracked item preserve episode identity and use its current fact ID/revision. Never infer a hard deadline from ETA or a check time.
- The curator quality gate rejects malformed proposals and non-informative ordinary ADDs; preserve valid confirmed content when only optional ranking metadata is invalid. Keep specialized lifecycle/lesson/document contracts, expose uncertainty during recall, and never add another judge or delete existing memories automatically.

- Code graph memory is a version-pinned extension of document_v1; keep exact case-sensitive edges isolated from ordinary recall and relations. Require a specific repository and full commit hash, apply existing scope checks before bounded traversal, and return source evidence rather than inferred edges. No automatic source scan.

- Document memory uses reserved document_v1 metadata and identity-derived document.* slots; only explicit scoped memory-tool ingestion, exact revision-fenced corrections, no ordinary split/merge or lifecycle envelope. Treat source labels as supplied, not verified; never open files or URLs from the memory store.

- Session learning uses existing procedure facts (attribute `learned_lesson`, `lesson.*` slots). The curator requires current owner evidence (matching Greek, English, or Greeklish-to-Greek phonetic stems), discards the transient excerpt before persistence, retains explicit or session/tool scope, uses explicit versioned corrections, and does not generate follow-ups. Direct `astakos_remember` / `source="tool"` writes cannot claim the reserved `learned_lesson` / `lesson.*` namespace. No new auxiliary model call. Treat retrieved lessons as context-dependent evidence.
- `on_pre_compress()` surfaces only `user_confirmed` non-document, non-lesson personal facts (capped at 3) and excludes unverified document excerpts, uncertain inferences, and learned procedures.

- Optional `structured_value.followup_v1` metadata is validated and reconciled by `astakos_memory/followup.py` in the existing curator call (`0` extra LLM calls on the normal single-call path, schema v3 unchanged) for Bridge M5 interoperability; invalid envelopes are dropped safely without discarding valid facts, `"abandoned"` canonicalizes to `"cancelled"`, and crowded-context ambiguity detection excludes `responsibility="agent"` tasks, category-only competition, and unrelated-fact incidental lexical overlap (checking `other_unique_hit` strictly against close same-category siblings, with folded Greek stopwords and transient verbatim `evidence_span` grounding for multi-resolution turns) while rejecting conflicting explicit dates, contradictory multi-ops, ungrounded spans, and genuinely ambiguous items (including model-selected IDs alone). When a pending-completion `UPDATE` passes all hard safety, authorization, date, privacy, and schema guards yet fails deterministic lexical disambiguation (`clarification_required`), `astakos_memory/ambiguity_resolver.py` may issue **at most one** bounded, batched second-stage verifier call per eligible owner turn (`max_retries=0`, `max_tokens=450`, reusing the exact configured Curator provider/model and `allow_fallback` setting, strictly outside any DB write transaction) with owner-authored evidence and up to `8` competing candidates (failing closed on overflow, abstention, failure, malformed output, ungrounded evidence, or concurrent revision changes).
- Reminder context is implemented by `reminder_context.py`, `batch_intent.py` and `batch_confirmation.py`. Strict single/batch target locking applies only to verified native swipe-replies (`reply_to_message_id`) and interactive multi-item batch confirmations (`astakos_confirm_batch`, host authorization, current member revisions, one atomic transaction; canceled or timed-out cards write nothing). Unthreaded transcript adjacency (including consecutive or Hermes-merged `Astakos · ` rows) is advisory context pinned alongside normal retrieval so ordinary turns and earlier reminders are never suppressed; stale single receipts degrade cleanly instead of blocking turns.
- Curator rejections record precise static ASCII reason codes (`clarification_required`, `reminder_target_mismatch`, `invalid_schema`, `auth_rejected`, `stale_revision`) in `curator_metrics.outcome` and `rejection_reasons` without persisting private text.
- Preserve the host clarification timeout and the separate five-minute proposal deadline. Never hold the database write lock while waiting for the person or during any LLM inference. No host-core patch or hardcoded intent matcher is needed.

## 6. Testing Commands & Regression Expectations

Run the offline unit and security suite before any commit:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Optional local Hermes integration checks (requires a Hermes workspace checkout):

```bash
HERMES_WORKSPACE=/path/to/hermes/workspace python -m unittest discover -s tests -p "test_*.py" -v
ASTAKOS_BRIDGE_REPO=/path/to/astakos-followup-bridge python -m unittest discover -s tests -p "test_*.py" -v
```

Optional benchmark scripts (require `paraphrase-multilingual-mpnet-base-v2` cached locally or network download):

```bash
python scripts/benchmark_vectors.py --skip-mpnet   # fast deterministic vector backend latency parity
python scripts/benchmark_multilingual.py           # full 34-case 768-dim multilingual MPNet eval
```

Rules when editing tests:
- Use **only synthetic/fictional data**. Never embed real user profiles, machine paths, or credentials.
- Close `AstakosStore` and `FastEmbedMultilingualEmbedder` cleanly in `tearDown` / `finally` so SQLite WAL files unlock on Windows.
- Any security or regression fix requires a targeted unit test covering both allow and fail-closed deny cases.

## 7. Dependencies & Release Workflow

- Runtime dependencies: `numpy>=1.26.0,<3`, `fastembed>=0.5.0,<1` (plus `sqlite-vec>=0.1.6` optional extra). Do not add heavy external services or runtime daemons.
- When preparing a release:
  1. Update version in `pyproject.toml` and `astakos_memory/plugin.yaml`, plus `CHANGELOG.md` and README badge. Keep runtime dependency bounds consistent between the manifest and pyproject.
  2. Run full test suite + privacy/secret grep checks (ensure zero `.db`, `.onnx`, `.env`, or local path artifacts).
  3. Verify clean install into an isolated temporary `$HERMES_HOME` via `scripts/install_plugin.py --dry-run`.

## 8. Bridge Capability-Based Compatibility Negotiation

- `astakos_memory/diagnostics.py:inspect_bridge_capabilities()` validates `$HERMES_HOME/plugins/astakos-followup-bridge/astakos_capabilities.json` (`contract_version: 1`, `verified_dedup_safety.version: 1`, `schema.bridge_db: 6`, `schema.memory_db: 3`, exact `int`/`bool` types, duplicate-key rejection, symlink/size safety).
- When `astakos_capabilities.json` exists or its path is unsafe, NEVER fall back to `_LEGACY_VERIFIED_DEDUP_BRIDGE_VERSIONS` (`0.1.0-rc.10`–`rc.12`); fail closed instead. Legacy allowlist applies strictly when the capability manifest is genuinely absent.
- `BridgeLifecycleReader.verified_dedup_ready()` still enforces every runtime safety check (read-only SQLite, schema v6, `claimed`/`uncertain` delivery attempts, `uncertain_sent`, active/corrupt delivery leases, and active/quarantined `owner_delivery_reservations`) regardless of capability declarations.
