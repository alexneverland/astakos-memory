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
