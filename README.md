# Astakos Memory

**Remember knowledge, not conversations.**

Local retrieval. Structured facts. Memory that can evolve.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-3776AB.svg)](pyproject.toml)
[![Status: Release Candidate](https://img.shields.io/badge/status-0.2.0--rc.22-orange.svg)](CHANGELOG.md)
[![Hermes Plugin](https://img.shields.io/badge/Hermes_Agent-Community_Plugin-6f42c1.svg)](docs/INSTALLATION.md)

A multilingual, privacy-aware long-term `MemoryProvider` plugin for **Hermes Agent**. Astakos Memory replaces raw conversation dumps with **curated atomic knowledge**, **temporal version chains**, **structured one-hop entity relationships**, and **local hybrid lexical + semantic retrieval** tuned for Greek, Greeklish, English, and mixed-language workflows.

> **Independent Community Project**: Astakos Memory is an independent open-source community plugin (originating from the `Astakos v2` write-side curation model) and is **not** an official Hermes or Nous Research product.

---

## From memory to action

Astakos Memory is also the knowledge layer for [Astakos Follow-up Bridge](https://github.com/alexneverland/astakos-followup-bridge). You can naturally tell Hermes that you are waiting for an answer, that a delivery has moved, or that a task is complete. The optional Bridge uses structured pending facts to reconcile and review eligible follow-ups. Its real notifications are disabled by default and require explicit owner consent.

Memory works independently; the Bridge is optional. Both projects are independent community pre-releases, not official Hermes Marketplace listings.

- [Latest pre-release](https://github.com/alexneverland/astakos-memory/releases/tag/v0.2.0-rc.22)
- [Install and configure](docs/INSTALLATION.md)
- [Privacy and security](docs/PRIVACY-AND-SECURITY.md)

## Table of Contents

- [Why Astakos Memory Exists](#why-astakos-memory-exists)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [How the Curator Extracts Knowledge](#how-the-curator-extracts-knowledge)
- [How Hybrid Retrieval Works](#how-hybrid-retrieval-works)
- [Examples: Greek, Greeklish, Temporal & 1-Hop Recall](#examples-greek-greeklish-temporal--1-hop-recall)
- [Compatibility & System Requirements](#compatibility--system-requirements)
- [Quick Installation](#quick-installation)
- [Provider & Model Configuration](#provider--model-configuration)
- [Memory Tools](#memory-tools)
- [Reproducible Benchmarks & Vector Backend Comparison](#reproducible-benchmarks--vector-backend-comparison)
- [Privacy Model & Cloud Egress Limitations](#privacy-model--cloud-egress-limitations)
- [Backup & Rollback](#backup--rollback)
- [Known Limitations](#known-limitations)
- [Documentation Index](#documentation-index)
- [Contributing & License](#contributing--license)

---

## Why Astakos Memory Exists

Conversation-dump memory plugins often save raw user messages verbatim into working memory. Over time, that causes three practical problems:

1. **Contradictions accumulate**: updating a server port, schedule, or TTL appends another chunk instead of superseding the old one, causing stale values to leak back into prompt context.
2. **Compound edits corrupt untouched facts**: changing one detail inside a multi-clause note can overwrite unrelated configuration stored in the same record.
3. **Multilingual inflection and transliteration gaps**: queries in Greek inflections (e.g., *Νικολάου* vs stored *Νικόλαος*) or mixed Greeklish (*"poia thira exei o Atlas?"*) frequently miss strict English tokenizers and narrow lexical gates.

Astakos Memory separates **write-side LLM curation** from **fast, deterministic, authorization-enforced local retrieval** inside a single SQLite WAL database.

---

## Key Features

- **Curated Atomic Storage (`AstakosCurator`)**: Distills completed turns into `ADD`, `UPDATE`, partial `SPLIT_UPDATE`, `MERGE`, `FORGET`, or `NOOP` operations instead of storing raw chat logs. Requires `structured_value.followup_v1` in eligible curator ADD/UPDATE output in the same LLM call (zero extra calls, no schema migration) for Greek/Greeklish/English pending items, reschedules, and confirmed delayed/indirect/cross-channel completions/cancellations (with bounded active pending `followup_v1` shortlist surfacing, `observed_at` anchors, disambiguation/abstention rules, and validity preservation on confirmed closures) compatible with `astakos-followup-bridge` M5.
- **Temporal History & Supersession**: Replaced single-value slots retain `status='superseded'` chains with `valid_from` / `valid_until`, queryable on demand via `astakos_history`.
- **Structured 1-Hop Entity Relationships**: Maintains an explicit `entity_relationships` graph (positive and negated links) so queries about a project resolve facts on its host server without unsafe substring guessing.
- **Multilingual Greek / Greeklish / English Support**:
  - Local 768-dimensional ONNX embeddings via `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (`fastembed`).
  - NFKD accent/final-sigma folding (`ς -> σ`), conservative inflection stemming (`greek_stem`), and token-level Greeklish normalization (`text_norm.py`).
- **Mandatory Authorization & Fail-Closed Design**:
  - Immutable per-turn `AccessContext` separates `profile_id`, `agent_identity`, `user_id`, `session_id`, `gateway_session_key`, `origin_channel`, `applicable_channel`, and `visibility` (`global`, `session`, `user_private`).
  - Missing caller identity fails closed for owner-restricted records.
  - Strict JSON schema validation and untrusted-data prompt fencing against prompt injection.
  - Regex secret scrubbing (`API_KEY`, OAuth/Bearer, JWT, SSH/WireGuard private keys, credential URLs, passwords/PINs) before persistence, logging, and LLM calls.
- **Sub-40 ms Local Prefetch**: Cached exact NumPy cosine similarity + FTS5/BM25 hybrid ranking with no mandatory LLM call on the read path.
- **Bounded Curator Outage Recovery (Phase 1.4)**: Preserves eligible turns during transient curator outages (`quota_exhausted`, `timeout`, `provider_unavailable`) in a bounded, privacy-screened SQLite queue (`curator_recovery_queue`, keeping `schema_version = '3'`) with strict `allow_fallback=False`, exponential backoff (zero retry storms, zero background daemons, zero extra LLM calls on normal turns), live `owner-links.json` revalidation, chronological & Bridge follow-up overdue guards, erasure-time queue purging, and zero-PII `curator_recovery` diagnostics in `astakos_stats`.
- **Native Memory Integration & Unified Diagnostics (Phase 1.5)**: One-way, zero-LLM mirroring of foreground Hermes built-in `memory` tool writes (`on_memory_write`) with fail-closed origin, identity, privacy, and non-resurrection guards, plus read-only zero-PII ecosystem health checks in `astakos_stats` and `python -m astakos_memory.diagnostics --hermes-home <path>`.
- **Markdown / Obsidian Export (Phase 3.2)**: Optional, explicitly owner-authorized, strictly read-only CLI export (`python -m astakos_memory.markdown_export --output <DIR>`) producing a deterministic, collision-safe, Obsidian-compatible Markdown folder with `--dry-run`, `--channel`, and opt-in `--include-historical`. Never exports forgotten/revoked/session/secret/`<private>` rows or Bridge scheduling data; see [docs/MARKDOWN-EXPORT.md](docs/MARKDOWN-EXPORT.md).
- **Opt-In Recall Tracing (Phase 4, disabled by default)**: Optional bounded auxiliary table `recall_traces` inside `astakos_memory.db` (`recall_trace_schema_version = '2'`, preserving primary `schema_version = '3'`; max `recall_trace_max_per_profile` `1–500` traces/profile, max 16 KB/trace). **Authorization is SQLite-authoritative** (`schema_meta('recall_trace_authorized')`): stale `config.json` entries, unrelated Hermes `save_config()` writes, and stale startup kwargs can never enable or restore tracing after rollback/revocation; enable/disable requires explicit operator CLI actions (`--enable-recall-tracing` / `--disable-recall-tracing`). Tracing runs only for positively verified owners (unknown/unverified transports never produce traces). Pre-selection collection buffers up to 256 candidates/edges and applies post-selection priority truncation (`MAX_CANDIDATES=32`, `MAX_EDGES=16`) so winning paths/facts are never evicted by exploration order. Trace preparation, path/actor checks, truncation, and JSON serialization run strictly **outside** the SQLite write transaction (`prepare_for_persistence()`); `mark_recalled()` executes only a rollback-fence/authz check, cached schema flag, live-ID verification (fast path performs zero JSON parse/dumps), insert, and covering-index `OFFSET` prune inside a `SAVEPOINT` (note: SQLite still permits only one active writer at a time, so a deliberately suspended writer blocks any other writer in both tracing-disabled and tracing-enabled modes). Zero-result recalls perform zero DB writes and are not persisted (reported as untracked rather than `0%`). Records strictly opaque `fact_id` / `rel_id` / `anchor_fact_id` / `target_fact_id` references, raw scores, sanitized rejection codes (`rescued` only when rescued by an accepted surviving bridge path), ordered exact path-attributed traversal edges with `stages` provenance, context inclusion (`prefetch_injected` / `tool_returned` / `null` when redacted), and stage timings — never raw query text, prompts, fact content, native actor IDs, readable entity names, textual predicates, credentials, or embeddings. Forgetting/purging scrubs `recall_traces` inside the exact same SQLite transaction and atomically deletes malformed trace rows (never skips them). Refuses symlinks/reparse points and buffers bounded traversal edges so `OverflowError` never leaks partial paths. Note: `astakos_recall` with `code_graph` and zero-result recalls are untraced. **Upgrade / Rollback**: `scripts/install_plugin.py` and `AstakosStore` mandatorily delete legacy v1 `recall_traces.db*` files on upgrade; before downgrading to pre-Phase-4 releases, stop Hermes/providers and run `python scripts/install_plugin.py --rollback-recall-tracing --hermes-home "$HERMES_HOME"` — rollback requires exclusive quiescence (`PRAGMA locking_mode=EXCLUSIVE` + `BEGIN EXCLUSIVE` + WAL `TRUNCATE` checkpoint), atomically revokes `recall_trace_authorized = '0'`, advances `recall_trace_rollback_seq`, and drops `recall_traces` without reading or modifying `config.json` (see [docs/BACKUP-AND-ROLLBACK.md](docs/BACKUP-AND-ROLLBACK.md)).

---

## Architecture

```mermaid
flowchart TD
    T["Completed Turn (User + Assistant)"] --> SF["Secret & Noise Prefilter (text_norm.py)"]
    SF -->|"Blocked / Trivial"| SKIP["NOOP (0 LLM calls)"]
    SF -->|"Candidate Turn"| SC["Authorized Shortlist (store.search_active)"]
    SC --> CUR["Write-Side Curator (Pinned LLM Provider, allow_fallback=false)"]
    CUR --> VAL["Deterministic Validator (JSON schema, allowed IDs, authz, secret check)"]
    VAL -->|"ADD / UPDATE / SPLIT_UPDATE / MERGE / FORGET"| DB[("SQLite WAL: facts + FTS5 + entity_relationships + audit_log")]

    Q["Incoming Turn Query + AccessContext"] --> QF["Secret & Small-Talk Skipper"]
    QF --> RET["Hybrid Search (FTS5/BM25 + Local 768-dim MPNet + NumPy Cosine)"]
    RET --> AUTH["Fail-Closed Authz & Verified-Channel Filter (profile, user, session, visibility, channel)"]
    AUTH --> GATES["Precision, Channel & 1-Hop Bridge Gates"]
    GATES --> CTX["First-Turn <memory-context> (max 5 lines)"]
```

---

## How the Curator Extracts Knowledge

On completed turns (queued sequentially through Hermes's memory worker):

1. **Deterministic Pre-Filter**: Trivial greetings/acknowledgments and turns containing detectable secrets are blocked locally (`0` LLM calls).
2. **Scoped Shortlist Retrieval**: Up to 10 currently active, **authorized** facts matching the turn are serialized inside `<untrusted_existing_memories>` tags.
3. **Pinned Fail-Closed LLM Probe**: `AstakosCurator` verifies that the configured provider/model matches before sending turn text (`allow_fallback=false` by default).
4. **Prompt Isolation & Deterministic Validation**:
   - The LLM returns JSON `{"ops": [...]}` with strictly allowlisted keys.
   - Any unexpected key, invalid `replaces_id` / `source_ids` outside the caller's authorized shortlist, unauthorized visibility expansion, or secret payload is rejected in Python before touching SQLite.
   - Partial edits to multi-clause facts use `SPLIT_UPDATE`, preserving unaffected clauses as active atomic rows while linking the parent as `superseded`.

---

## How Hybrid Retrieval Works

First-turn memory injection runs **entirely locally** with zero LLM calls:

1. **Query Normalization**: `normalize_greeklish_query()` transliterates ordinary Greeklish tokens while preserving technical identifiers (`ssh`, `nginx`, `D:\Builds\...`, `PRO-142`, URLs). Both original and normalized queries are embedded using cached MPNet ONNX vectors (`query: ...` prefix handling is automatic).
2. **Candidate Scoring**: SQLite applies `sql_retrieval_filter` first, then computes normalized FTS5/BM25 rank + NumPy exact cosine similarity over eligible active rows, and merges entity/alias boosts.
3. **Safety & Precision Gates (`gates.py`)**:
   - **Channel boundary**: A fact with `applicable_channel` is retrievable only from that verified transport. Neither a neutral question nor explicitly naming another channel overrides the boundary. Channel-neutral facts still follow their owner and session scope.
   - **Property/entity precision**: Drops false-positive entity overlaps where the requested attribute is absent or belongs to an incompatible domain, while supporting Greek inflection stems.
   - **1-Hop Bridge**: Uses authorized positive rows in `entity_relationships` (up to `1` bridged line within the `5`-line cap).

---

## Examples: Greek, Greeklish, Temporal & 1-Hop Recall

*(All examples below use strictly fictional systems and personas.)*

### 1. Temporal Supersession & Explicit History

- **Turn 1**: `"Ο server Meridian έχει timeout όριο 15 δευτερόλεπτα."` -> `ADD` (`slot_key="meridian.timeout"`, `status="active"`).
- **Turn 2**: `"Τελικά ο Meridian έχει πλέον timeout όριο 45 δευτερόλεπτα, όχι 15."` -> `UPDATE` replaces old row (`status="superseded"`) and stores `"45 δευτερόλεπτα"`.
- **Automatic prefetch for `"Τι timeout έχει ο Meridian;"`** returns only `45`.
- **Explicit `astakos_history(entity="Meridian")`** returns both `[ΕΝΕΡΓΟ] 45` and `[ΙΣΤΟΡΙΚΟ] 15`.

### 2. Partial `SPLIT_UPDATE` Preservation

- **Stored**: `"Για το Cedar NAS το backup τρέχει με Borg στις 02:30, αποθηκεύει στο /mnt/vault και κρατάει retention 30 ημέρες."`
- **User correction**: `"Άλλαξε μόνο η ώρα του backup του Cedar NAS σε 03:45 — όλα τα υπόλοιπα μένουν ίδια."`
- **Result**: Parent is `superseded`; atomic child records keep `Borg`, `/mnt/vault`, `30 ημέρες`, and the updated `03:45` schedule intact.

### 3. Greek Inflection & Mixed Greeklish

- **Stored fact**: `"Ο Νικόλαος έχει προπόνηση ποδοσφαίρου κάθε Τετάρτη στις 18:00."`
- **Greek inflected query**: `"Πότε είναι η προπόνηση ποδοσφαίρου του Νικολάου;"` -> recalled cleanly via `greek_stem` + MPNet cosine.
- **Mixed Greeklish query**: `"pote exei o nikolaos podosfairo?"` -> normalized locally to `"ποτε εχει ο νικολαοσ ποδοσφαιρο?"` while retaining verbatim IDs (`SSH`, `TLS`, paths) untouched.

### 4. Structured 1-Hop Entity Relationship

- **Fact A**: `"Το project Vortex φιλοξενείται στον server Atlas."` (`relationship: Vortex -> hosted_on -> Atlas [positive]`)
- **Fact B**: `"Ο server Atlas έχει SSH στη θύρα 2222."`
- **Query**: `"Σε ποια θύρα συνδέομαι με SSH για το project Vortex;"`
- **Result**: 1-hop relationship bridge connects `Vortex -> Atlas` and recalls port `2222`. If a relationship is marked `negated` or `superseded`, traversal stops automatically.

---

## Compatibility & System Requirements

- **Python**: `>=3.11, <3.15` (CI verified on Python 3.11–3.12)
- **Hermes Agent**: External `MemoryProvider` contract (`plugins/memory`, `agent/memory_provider.py`, `agent/memory_manager.py`, `agent/auxiliary_client.py`); compatible with Hermes workspaces exposing `MemoryProvider` and `MemoryManager`.
- **Paired Astakos Ecosystem**: Tested with Astakos Follow-up Bridge `v0.1.0-rc.11` and compatible with Astakos Memory Explorer `v1.0.0-rc.4` (Schema v3 unchanged; additive `followup_lifecycle_reviews` & `followup_dedup_decisions` tables).
- **Dependencies**: `numpy>=1.26.0,<3`, `fastembed>=0.5.0,<1`; optional `sqlite-vec>=0.1.6`.
- **Disk & RAM**: ~1.1 GB disk space for the cached `paraphrase-multilingual-mpnet-base-v2` ONNX model; ~600–900 MB RSS when ONNX Runtime loads the 768-dim encoder.
- **Offline Usage**: Works completely offline on reads once the ONNX model is cached (`local_files_only: true`).

---

## Quick Installation

**Upgrading from rc.19?** Complete the [controlled lifecycle upgrade](docs/INSTALLATION.md#controlled-upgrade-from-memory-rc19) before copying plugin files. Pause lifecycle review first, then preview and approve the intended policies in a disposable profile.

1. Start from the released source and follow the [installation prerequisites](docs/INSTALLATION.md). Use the actual Hermes Python environment; the standalone source installer copies plugin files but does not install dependencies.

   ```bash
   git clone --branch v0.2.0-rc.22 https://github.com/alexneverland/astakos-memory.git
   cd astakos-memory
   ```

   Copy the plugin package into your Hermes plugins directory:
   ```bash
   python scripts/install_plugin.py --hermes-home ~/.hermes
   ```
   *(Or use [`scripts/install_plugin.ps1`](scripts/install_plugin.ps1) on Windows / [`scripts/install_plugin.sh`](scripts/install_plugin.sh) on Linux/macOS. Use `--dry-run` to inspect first.)*
2. Configure your curator provider/model in `$HERMES_HOME/astakos_memory/config.json` (see [examples/config.example.json](examples/config.example.json)).
3. Enable `memory.provider: astakos-memory` in Hermes `config.yaml` (see [docs/INSTALLATION.md](docs/INSTALLATION.md)).

To run standalone tests locally without Hermes installed:

```bash
pip install -e ".[dev]"
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## Provider & Model Configuration

Astakos Memory lets you configure any auxiliary LLM provider and model supported by your Hermes setup via `$HERMES_HOME/astakos_memory/config.json`:

```json
{
  "curator_provider": "openai-codex",
  "curator_model": "gpt-6.2-sol",
  "allow_fallback": false,
  "model_name": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
  "local_files_only": true,
  "use_sqlite_vec": false,
  "show_recall_notification": false
}
```

- Set `curator_provider` and `curator_model` to your preferred provider (e.g., `openai-codex`, `openrouter`, `anthropic`, or a local OpenAI-compatible server).
- Keeping `"allow_fallback": false` ensures failed provider probes or quota/auth errors fail closed instead of silently routing your turn text to a different fallback provider.

See [docs/CONFIGURATION.md](docs/CONFIGURATION.md) for full details.

---

## Memory Tools

Astakos Memory exposes twelve runtime tool schemas through the MemoryProvider:

| Tool | Purpose |
| --- | --- |
| `astakos_schedule_reminder` | Commit one explicitly requested tracked owner-task reminder or reschedule during the current verified turn. Returns a durable fact ID, revision and requested time; paired Bridge confirmation is separate and may use native tool discovery. Standalone countdowns/alarms remain native Hermes actions. |
| `astakos_remember` | Store or update an authorized atomic fact. Pass `replaces_id` and optionally `expected_revision` for a targeted correction; `structured_value` supports nested JSON patches without discarding omitted fields. |
| `astakos_recall` | Explicit top-K active fact search respecting caller visibility and owner rules. |
| `astakos_forget` | Terminally soft-mark a specific authorized fact as `forgotten` (non-restorable) with audit trail (`forget_reason`). |
| `astakos_revoke` | Reversibly revoke an active authorized fact (blocks recall and Bridge delivery; eligible for `astakos_restore`). |
| `astakos_restore` | Restore a reversibly revoked fact with authorization, monotonic revision bump, and canonical slot-conflict protection (never restores forgotten or erased facts). |
| `astakos_erase` | Permanently erase an authorized fact from Astakos Memory (`confirm=true` required), leaving only a content-free audit tombstone (does not alter backups or Hermes session history). |
| `astakos_history` | Inspect active, `superseded`, and `archived` timeline chains for a slot, entity, or query. |
| `astakos_merge` | Consolidate compatible active facts into one canonical record with compatibility checks. |
| `astakos_archive_stale` | Scoped archival of low-importance, stale, non-recalled facts (`dry_run` supported). |
| `astakos_confirm_batch` | Propose lifecycle changes for a verified grouped Bridge reminder and apply them atomically only after the native host confirmation. |
| `astakos_stats` | Scoped zero-PII diagnostics: fact counts by status, relationship count, `secure_delete`, `pending_cleanup`, `curator_recovery`, curator telemetry, and unified `ecosystem` health/compatibility checks. |

See [docs/MEMORY-TOOLS.md](docs/MEMORY-TOOLS.md) for parameters and examples, and [reminder context](docs/REMINDER-CONTEXT.md) for authorization, host compatibility and timing limits. Beta.10 includes explicit scheduling and batch confirmation; use the paired Bridge dev12 for the integrated reminder workflow. A committed reminder or approved batch does not guarantee delivery or exact notification time.

---

## Reproducible Benchmarks & Vector Backend Comparison

All measurements below were collected **after the final security and Phase 1 reliability hardening changes** on synthetic test corpora using cached `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768-dim) embeddings. They demonstrate behavior on controlled synthetic cases and **do not guarantee 100% recall or security on arbitrary real-world workloads**.

### Multilingual Retrieval & Everyday Evaluation (`scripts/benchmark_multilingual.py`, `scripts/benchmark_vectors.py`)

| Suite | Scope | Positive Recall | Negative / Leak Rate | Median (`p50`) | `p95` |
| --- | --- | --- | --- | --- | --- |
| **Multilingual MPNet (34 cases, policy-aligned)** | 16 positive (Greek, Greeklish, EN, 1-hop, linked Desktop ↔ Telegram) + 18 negative/channel-denied/private/expired | **16 / 16** | **0** forbidden leaks, **0** irrelevant in negatives | **31.46 ms** | **61.67 ms** |
| **Historical baseline (pre-PR #4, 29 cases)** | Legacy expectations prior to strict SQL channel boundary (`b4fd9f5`) | **17 / 17** | **0** forbidden leaks, **0** irrelevant in negatives | **32.2 ms** | **67.11 ms** |
| **Phase 1 pre-alignment run (29 cases)** | Same legacy 29 cases under strict SQL channel boundary (4 blocked cross-channel positives) | **13 / 17** | **0** forbidden leaks, **0** irrelevant in negatives | **34.38 ms** | **72.17 ms** |
| **Everyday Retrieval Eval** | 8 positive (inflections, aliases, mixed Greeklish) + negative abstentions | **8 / 8 (1.0)** | **0** false positives, **0** leaks | **28.13 ms** | **60.09 ms** |
| **Post-Hardening Live Curator Smoke** | Pinned `openai-codex` / `gpt-6.2-sol`, `allow_fallback=false` (4 live LLM calls) | **7 / 7 checks** | Secret/noise prefilter: **0 LLM calls** | — | — |
| **Bridge M5 Compatibility (51 cases, offline)** | Frozen M5 synthetic corpus vs. mocked `followup_v1` contract replay (zero network) | **23/29** frozen · **29/29** mocked contract | **0** false positives | — | — |

> **Compatibility Benchmark Note**: The `29/29` (`0` false positives) Bridge M5 compatibility check uses *mocked* `followup_v1` curator JSON outputs on the `b16`–`b21` gap cases (`ASTAKOS_BRIDGE_REPO`) to validate schema parsing, validation, storage, and deterministic Bridge classification — it is **not** a measurement of live LLM generation recall. Two controlled live probes confirmed envelope emission and validation. Live end-to-end enrollment, rescheduling and confirmed completion were subsequently exercised on the maintainer's Hermes installation with beta.8 and Bridge dev8/dev9. One real Telegram pilot delivery was also verified. This is a limited smoke test, not a population-wide recall benchmark.

> **Policy Alignment Note**: Updating the 4 legacy benchmark expectations from `13/17` (on the 29-case set) to `16/16` (on the 34-case set) reflects aligning the benchmark with PR #4's verified-channel security boundary (`sql_retrieval_filter`) and adding linked-owner Desktop ↔ Telegram cases — not a change in the MPNet embedding model itself.

### NumPy Exact Cosine vs. Optional `sqlite-vec` (`scripts/benchmark_vectors.py`)

Measured with 768-dim normalized vectors and `top_k=5`:

| Corpus Size | NumPy `p50` | NumPy `p95` | `sqlite-vec` `p50` | `sqlite-vec` `p95` | Top-5 Agreement |
| --- | --- | --- | --- | --- | --- |
| **200 facts** | `0.121 ms` | `0.222 ms` | `4.020 ms` | `6.328 ms` | `1.0` |
| **1,000 facts** | `0.653 ms` | `0.824 ms` | `8.863 ms` | `14.598 ms` | `1.0` |
| **3,000 facts** | `1.418 ms` | `1.812 ms` | `18.376 ms` | `29.291 ms` | `1.0` |

**Recommendation**: Keep `use_sqlite_vec: false` (default NumPy backend). Exact Top-5 ordering matches `1.0` while avoiding per-query SQLite extension overhead.

---

## Privacy Model & Cloud Egress Limitations

Be explicit about what stays local and what leaves your machine:

- **Runs 100% Locally**: SQLite WAL storage, FTS5 indexing, `AccessContext` filtering, ONNX MPNet embedding generation (`local_files_only: true`), vector scoring, precision/channel gates, and audit logs.
- **External LLM Egress During Write Curation**: Whenever `AstakosCurator` runs on a non-skipped turn, redacted user/assistant text and the authorized active shortlist are transmitted to your **configured LLM provider** (which may be a cloud API such as Codex, OpenAI, Anthropic, or OpenRouter).
- **User-Controlled `<private>...</private>` Opt-Out**: Passages wrapped in `<private>...</private>` are excluded fail-closed from Astakos curation, embeddings, recall traces, persistent storage, and Bridge follow-up capture while preserving non-private content from the same message. This is **Astakos-specific privacy protection only** — it does **not** prevent the original message from reaching Hermes's main conversation model or being stored in Hermes session history.
- **Mitigations & Honest Limits**: Regex scrubbing blocks recognized secrets before egress, and `allow_fallback: false` prevents unapproved provider switching on errors. However, regex filtering cannot detect every possible secret format, and this project has not undergone a formal third-party security certification. For sensitive air-gapped environments, point `curator_provider` at a local endpoint.

See [docs/PRIVACY-AND-SECURITY.md](docs/PRIVACY-AND-SECURITY.md).

---

## Backup & Rollback

Phase 1 changes are schema-v3 compatible: no schema migration, data backfill, backend change or installer change is required. Review the [Phase 1 verification and rollback notes](docs/PHASE-1-RELIABILITY.md) before deploying any candidate.

- Astakos Memory stores all state under `$HERMES_HOME/astakos_memory/` (`astakos_memory.db` + `embeddings_cache.db` + `config.json`, plus optional `owner-links.json`).
- Back up safely online using Python's `sqlite3.Connection.backup()` API (never naive `cp` while SQLite WAL writes are active).
- Rolling back to Hermes's previous provider is a single change in `config.yaml` (`memory.provider: mnemosyne` or built-in) plus restarting Hermes — existing databases remain untouched.

See [docs/BACKUP-AND-ROLLBACK.md](docs/BACKUP-AND-ROLLBACK.md).

---

## Known Limitations

- First-run cold startup of the 768-dim ONNX encoder takes ~3–4 s on CPU and requires ~1.1 GB disk space for cached model weights.
- `AstakosCurator` extraction quality depends on your chosen LLM provider's JSON compliance and multilingual reasoning accuracy.
- Built-in NumPy exact cosine search is benchmarked up to ~3,000 active facts per profile; tens of thousands of facts per profile will increase read scan latency linearly.
- Regex-based secret protection is defense-in-depth, not infallible DLP.
- Markdown / Obsidian exports are static external copies: later forgetting, revocation, or permanent erasure inside Astakos Memory cannot automatically update or delete already exported files.
- Native memory mirroring (`native_memory_mirror_enabled: true` by default) is strictly one-way for foreground built-in `memory` tool writes only. Due to current Hermes SDK limits, `build_memory_write_metadata()` omits caller identity (mitigated by requiring an active `_TurnSlot` in linked-owner/multiplexed mode), out-of-band native writes (`/memory approve`, slash commands, direct `MEMORY.md`/`USER.md` edits) bypass `on_memory_write()`, and no official SDK API suppresses native snapshots or propagates Astakos revocations/erasures back to `MEMORY.md`/`USER.md`.
- Selective migration from external legacy stores imports records conservatively as `uncertain` (unless explicitly marked `user_confirmed` or `assistant_inferred` by the source) and flags compound records for manual split review rather than treating imports as blindly verified.

---

## Documentation Index

- [Architecture](docs/ARCHITECTURE.md)
- [Installation](docs/INSTALLATION.md)
- [Configuration](docs/CONFIGURATION.md)
- [Memory Tools](docs/MEMORY-TOOLS.md)
- [Migration](docs/MIGRATION.md)
- [Markdown / Obsidian Export](docs/MARKDOWN-EXPORT.md)
- [Benchmarks](docs/BENCHMARKS.md)
- [Privacy & Security](docs/PRIVACY-AND-SECURITY.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Backup & Rollback](docs/BACKUP-AND-ROLLBACK.md)
- [Agent Guide (`AGENTS.md`)](AGENTS.md)

---

## Contributing & License

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) before opening a pull request.

Released under the [MIT License](LICENSE). Copyright (c) 2026 Lazaros Avramidis (`alexneverland`).

Future optional work: [Roadmap](docs/ROADMAP.md).
