# Privacy & Security

## Local Execution vs. External LLM Curation

Astakos Memory clearly separates local and network operations:

| Stage | Where It Runs | Data Handled |
| --- | --- | --- |
| SQLite WAL + FTS5 storage | **Local disk** | Curated facts, relationships, audit log |
| ONNX 768-dim MPNet embeddings | **Local CPU (`fastembed`)** | Fact & query text when generating embeddings |
| Hybrid retrieval, authz & gates | **Local Python + NumPy** | Active facts authorized for current `AccessContext` |
| Write-side curation (`AstakosCurator`) | **Configured LLM provider** *(may be cloud)* | Secret-redacted turn excerpt + up to 10 authorized shortlist facts |

If your threat model requires **zero cloud egress**, set `curator_provider` in `config.json` to a local LLM endpoint or omit write-side LLM curation and write facts explicitly with `astakos_remember`.

## Authorization Invariants (`authz.py`)

- **Fail-closed missing identity**: When `ctx.user_id` is empty, caller queries are blocked from accessing any fact or relationship carrying a non-empty `owner_user_id`.
- **SQL and Python parity**: Pre-filtering (`sql_read_filter`) and row validation (`can_read_fact`) apply identical visibility, session, owner, and expiry rules.
- **No scope widening on mutation**: `UPDATE` and `SPLIT_UPDATE` preserve `visibility="session"` / `"user_private"` and `applicable_channel` unless explicitly authorized in trusted code.
- **Channel vs. provenance**: `origin_channel` records where a fact was discussed (provenance only). Ordinary shared memories leave `applicable_channel=None` so attested direct channels mapped in `owner-links.json` (e.g., Desktop ↔ Telegram for the same owner) share personal recall, whereas `AstakosCurator` never copies `origin_channel` into `applicable_channel`. When `applicable_channel` is explicitly set, `sql_retrieval_filter` (primary) and `gates.check_channel_compat` (secondary) enforce it before ranking/output across prefetch, explicit recall, and history. Text in a query never grants channel access, and missing/foreign/unlinked identities or unauthorized cron contexts fail closed.

## Pinned Provider Routing (`allow_fallback: false`)

When `allow_fallback: false`:
1. `"auto"` provider routing is rejected before any network call.
2. `invoke_hermes_aux_llm` verifies `resolve_provider_client(provider, model)` matches the configured provider before transmitting prompt content.
3. Quota errors, timeouts, or probe failures return typed error telemetry (`quota_exhausted`, `timeout`, `provider_unavailable`) without falling back to secondary providers.

## Prompt Injection, Render Hygiene & Secret Scrubbing

- User turns, assistant replies, and retrieved facts are placed inside `<untrusted_*>` delimiters, and embedded `<untrusted_*>` / `<memory-context>` tags inside untrusted payloads are neutralized before fencing (`astakos_memory/hygiene.py`).
- **Render-time sanitization without mutating stored facts**: `prefetch()` and `on_pre_compress()` wrap recalled facts with explicit untrusted-data framing headers, collapse multi-line breakouts, strip dangerous invisible Unicode controls (C0/C1 controls except tab/CR/LF, bidi marks/overrides/isolates, zero-width stealth characters, and Unicode TAG blocks while preserving ZWJ emoji sequences, Greek accents, Greeklish, and ordinary punctuation), and neutralize delimiter/control-frame markers (`</memory-context>`, `<system>`, `[System note:`, `[IMPORTANT:`, etc.). Stored SQLite facts remain unaltered.
- **Circular memory reinjection guard**: Block-shaped `<memory-context>` spans and Hermes recall boilerplate are stripped from turn text prior to curation (preserving inline prose mentions and genuine user text). Turns containing only injected memory blocks skip curation with zero LLM calls. When prefetch or memory read tools (`astakos_recall`, `astakos_history`, `astakos_stats`, `memory`, `session_search`) ran in the turn, the curator prompt marks those outputs as previously stored data and a deterministic post-LLM check blocks redundant `ADD` proposals that repeat already-recalled facts verbatim (without blocking genuine `UPDATE` corrections, new `followup_v1` items, or new relationships).
- **Synthetic Hermes turn filtering**: User-role turns produced by Hermes runtime machinery (background-process completions, heartbeats, delegation results, cron deliveries, compaction/model-switch notices) are skipped before shortlist retrieval and LLM calls. Explicit human declarations (`display_metadata.presentation == "user"`), mid-turn owner steering (`display_kind == "steer"`), and verified Bridge reminder references always take precedence over filtering; trusted metadata (`turn_origin`, `display_metadata.presentation == "notice"`, `display_kind`, scaffolding flags, `author.is_bot`, non-primary `agent_context`) is checked before strict structural envelope matching. Rejected synthetic turns preserve prior assistant confirmation context (`_previous_assistant_by_identity`).
- Every LLM-returned operation must pass deterministic validation (`_ALLOWED_OP_KEYS`, shortlisted `replaces_id` / `source_ids`, valid visibility/type ranges).
- `text_norm.contains_secret()` blocks API keys (`sk-`, `AIza`, `ghp_`, `xox`, `AKIA`), OAuth/Bearer/Basic headers, JWTs, SSH/WireGuard private keys, credential URLs, and common `.env`/password patterns prior to persistence, logs, caches, or LLM transmission.
- *Limitations*: Render sanitization, delimiter fencing, and structural envelope matching are **defense-in-depth** measures and **do not eliminate all prompt-injection risks**. Determined adversarial text inside trusted user inputs or unlabelled legacy runtime messages may still influence downstream model behavior. Regex secret scrubbing is heuristic and cannot identify unknown custom token formats.

## User-Controlled `<private>...</private>` Content Exclusion (Phase 1.3A)

Users can mark sensitive passages with `<private>...</private>` tags to exclude them from Astakos Memory:

- **Fail-closed parsing (`text_norm.strip_private_blocks`)**: Handles nested blocks, case-insensitive tags with attributes, self-closing `<private/>`, unclosed openers or malformed `<private...` tags (discarded to end of string), stray/orphan `</private>` closers (discarding preceding text), and Unicode-obfuscated tag names (normalized via `strip_dangerous_unicode()` first). Similar unrelated tags (e.g., `<privateers>`) are preserved.
- **Excluded before every Astakos stage**: `<private>` content is stripped before curator LLM egress, embedding generation and `embeddings_cache.db`, fact extraction, relationship evidence, `curator_log` reasons, recall traces, `on_pre_compress()`, `prefetch()`, `astakos_recall`/`astakos_history`, verified steering, and Bridge follow-up batch capture. Non-private Greek, Greeklish, and English content in the same message is preserved.
- **Echo and explicit-write protection**: On mixed turns containing `<private>` markers in user input or verified steering, the main assistant reply is withheld from curation and `_previous_assistant_by_identity` so model echoes cannot re-enter Astakos Memory. On purely private turns, explicit write tools (`astakos_remember`, `astakos_schedule_reminder`, `astakos_merge`, `astakos_confirm_batch`) fail closed with `private_turn_excluded`. Direct store/tool payloads containing `<private>` markers fail closed with `private_content_excluded`.
- **Important Scope Limitation**: `<private>...</private>` is **Astakos-specific privacy protection only**. It does **not** prevent the original message from reaching Hermes's main conversation model, tool calls outside Astakos, or being stored in Hermes session transcripts/history.

## Reversible Revocation, Restoration & Permanent Erasure (Phase 1.3B)

Astakos Memory keeps `schema_meta.schema_version = '3'` (no coordinated Bridge or Explorer migration required) by storing reversible lifecycle metadata in auxiliary tables `fact_revocations` and `revoked_relationships`:

- **Reversible revocation (`revoke_fact` / `astakos_revoke`)**: Reuses the shared deactivation path with `forget_fact()`, sets `facts.status = 'revoked'`, clamps `valid_until <= now`, increments `revision` monotonically, retires only currently active `entity_relationships` (recording their `previous_valid_until`), scrubs `recall_traces`, deletes from `sqlite-vec`, invalidates NumPy vector caches, and immediately blocks both recall and Bridge follow-up delivery.
- **Authorized restoration (`restore_fact` / `astakos_restore`)**: Requires `can_mutate_target` and matching channel authorization. Restores **only** explicitly revoked facts (never `forgotten`, `superseded`, `archived`, or erased rows). Fails closed with `canonical_slot_conflict` when a newer active fact occupies the same canonical slot. Increments `revision` monotonically and restores only relationships retired by the exact matching `revocation_id`.
- **Terminal soft-forget (`forget_fact` / `astakos_forget`)**: Preserves its terminal, non-restorable meaning. Forgetting an already-revoked fact deletes its revocation metadata and promotes revoked relationships to `forgotten`.
- **Permanent erasure (`erase_fact` / `astakos_erase`, `purge_forgotten_facts`)**: Requires strict boolean `explicit_confirm=True` (`confirm=true`) and mutation authorization. Both paths share `_hard_delete_facts_on_conn()`, deleting `facts` (triggering `facts_ad`), `fact_entity_aliases`, `entity_relationships`, `revoked_relationships`, `fact_revocations`, orphan `entities`, `recall_traces` (including malformed rows), and `sqlite-vec` entries, running FTS5 `optimize`, and scrubbing mutable `curator_log` columns (`slot_key = NULL, reason = 'erased', session_id = ''`) **without** altering `(id, action, target_id, ts)` (preserving Bridge cursor/anchor integrity). Appends only a **content-free audit tombstone** (`ERASE` / `PURGE_FORGOTTEN` — no original text, no private excerpts, no content-derived hashes).
- **Storage hygiene & crash-recoverable cleanup**: Opens `astakos_memory.db` and `embeddings_cache.db` with `PRAGMA secure_delete=ON`, checkpoints WAL with `PRAGMA wal_checkpoint(TRUNCATE)` after erasure, and ref-checks shared embedding text before purging cache keys. Cross-database cleanup between `astakos_memory.db` and `embeddings_cache.db` is **idempotent and crash-recoverable** (tracked via monotonic `embed_cache_cleanup_target_seq` / `embed_cache_cleanup_done_seq` in `schema_meta` and resumed on startup via `recover_pending_cleanup()`), **not** cross-database two-phase atomic. `compact_storage(vacuum=True, rebuild_fts=True)` provides explicit maintenance compaction.
- **Bridge delivery safety**: Revocation or erasure immediately blocks `PreSendVerifier` and causes `Reconciler` to cancel open follow-ups (`FACT_MISSING_OR_REVOKED`) or move dependent follow-ups to `needs_recheck` (`DEPENDENCY_FACT_CHANGED`) while deferring active in-flight leases safely. Restoring a revoked fact increments `revision` and never reactivates `completed`, `cancelled`, `expired`, `uncertain_sent`, or previously dispatched reminders.
- **Honest Limitations**: `PRAGMA secure_delete=ON`, WAL truncation, FTS5 `optimize`/`rebuild`, and `VACUUM` reduce residual plaintext inside SQLite files, **not** guaranteed forensic/physical-media erasure (SSD wear leveling, OS page caches, filesystem journals, and concurrent readers delaying WAL truncation remain out of scope). Astakos **never** automatically deletes, rewrites, or rotates backups or Hermes session transcripts (`state.db`).

## Bounded Curator Outage Recovery (Phase 1.4)

- **Strict provider pinning preserved**: Only transient outages (`quota_exhausted`, `timeout`, `provider_unavailable`) enqueue a turn; `allow_fallback=False` is never weakened and models/providers are never switched automatically.
- **Pre-enqueue screening & compact payload**: `astakos_memory/recovery.py` never persists raw `messages` transcripts. Every queued field is stripped of `<private>...</private>` blocks and `<memory-context>` wrappers, fence-sanitized, length-capped, and checked with `contains_secret()` / `contains_private_marker()`. On mixed `<private>` turns, assistant replies are suppressed before enqueue. Synthetic Hermes notifications and non-primary contexts (`cron`, `subagent`, `flush`, `skill_loop`) are rejected.
- **Live authorization revalidation**: Before replaying any queued turn, `_revalidate_recovery_item()` reconstructs `AccessContext`, re-verifies channel agreement and secret/private screening, re-reads `owner-links.json` live via symlink-safe inspection (failing closed on deleted, invalid, or revoked links, including across provider restarts when `turn_author` was omitted on `sync_turn`), and recomputes `share_owner_channels` without ever widening scope.
- **Erasure coupling & content-free deduplication**: `erase_fact()` and `purge_forgotten_facts()` atomically increment `recovery_erasure_epoch` and hard-delete matching pending/in-flight queued turns (`observed_at <= now_iso`) inside the same transaction under `PRAGMA secure_delete=ON`. Concurrent in-flight replays abort via `StaleCuratorResponse`. Completed, expired, rejected, and erased-purged turns leave only an opaque hashed `turn_id` in `recovery_seen_turns` (bounded to 512 rows per profile and pruned by TTL).
- **Honest Limitations**: Screened pending turn excerpts remain on local SQLite disk until recovered, expired, rejected, or erased. As with `erase_fact()`, `secure_delete=ON` reduces residual plaintext but does not guarantee forensic erasure, and backups / Hermes `state.db` are never rewritten.

## Native Memory Mirroring & Unified Diagnostics (Phase 1.5)

- **Fail-closed trust boundaries on `on_memory_write()`**: Mirrors only `write_origin == "assistant_tool"` and `execution_context == "foreground"` (rejecting `background_review`, `side_question`, background contexts, bot turns, mismatched `session_id`, and unattested linked-owner calls without an active turn slot). Screens all `content` / `previous_content` for secrets and `<private>` markers, skips turns marked `user_all_private`, and never resurrects revoked/forgotten entries or overwrites `user_confirmed` Astakos facts. Can be disabled via `native_memory_mirror_enabled: false`.
- **No reverse writes or dual-write corruption**: Astakos never modifies `MEMORY.md` or `USER.md`. Because Hermes lacks an SDK API to suppress native prompt snapshots or propagate Astakos erasures back to native files, users who permanently erase a fact in Astakos must separately remove any copy in `MEMORY.md` / `USER.md`.
- **Read-only, zero-PII unified diagnostics**: `astakos_memory/diagnostics.py` opens foreign/standalone databases with `mode=ro`, `PRAGMA query_only=ON`, and `PRAGMA trusted_schema=OFF`, uses symlink-safe checks (`_safe_profile_file_status`), inspects `MEMORY.md`/`USER.md` for existence only (never content), and emits only versions, schema numbers, integrity flags, channel names, and aggregate counters—never fact text, credentials, `.env` values, or native actor/owner IDs.

## Shared Multi-Agent Memory Delegation (Phase 3.4)

- **Single owner, strictly read-only workers**: Authorized delegated subagents borrow the live parent provider's store and embedder read-only (`_owns_store = False`, `_owns_embedder = False`, `_curator = None`). Non-primary contexts never expose write schemas and unconditionally reject write tools (`read_only_non_primary_context`, preserving `missing_trusted_author` for unauthenticated linked-owner write attempts).
- **Live revocation & isolation**: `DelegationRegistry` resolves callers fail-closed on multiplexed gateways, revalidates live parent session state (non-bot, non-synthetic, non-all-private, DM route) and live `owner-links.json` on every access, enforces `MAX_DELEGATION_DEPTH = 4`, and cascades revocation on parent `shutdown()`, `on_session_end()`, `on_session_switch()`, `on_delegation()`, and `subagent_stop`.
- **No Bridge, write, or circular leakage**: Read-only worker retrieval never calls `mark_recalled()`, never records recall traces, strips `followup_v1` / `followups` metadata, filters out private/secret/expired/revoked/forgotten/erased facts, and wraps `delegate_task` context inside `<astakos-shared-memory>` tags stripped by `hygiene.py`. See [Shared multi-agent memory](SHARED-MULTI-AGENT-MEMORY.md).

## Grouped reminder confirmation

Grouped turns deny ordinary Memory writes and share their mutation verdict with
Bridge's registered agent tools. A native reply must match the scoped delivery
journal and a durable current user row. The confirmation card uses only
verified subjects and specific proposed actions and times. The approved writes
use one revision-fenced transaction. The native Hermes form callback is the
trusted human authorization boundary: authorized host responders, including
privileged attached session viewers, may approve. The text-only result does
not attest the individual responder or distinguish a selected choice from
typed text. Restrict host responder permissions to trusted operators. This is
not owner-only attestation; see [Reminder context](REMINDER-CONTEXT.md).

- The optional shared_owner_channels capture preference applies only to
  attested linked owner turns. It is an owner authorization for new automatic
  personal ADDs across their own linked channels, including reuse of their own
  non-session source knowledge. It does not expose existing channel-bound
  records, session-private or foreign-owner records or change delivery grants.
  Explicitly scoped tool writes and updates remain subject to normal checks.
