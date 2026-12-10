# Memory Tools Reference

Astakos Memory exposes 7 tools through Hermes's tool registry. Every tool enforces the active turn's `AccessContext` (trusted profile, user, session, and visibility policies).

## 1. `astakos_remember`

Store or update an explicit structured atomic fact.

- **Arguments**:
  - `content` *(required)*: Self-contained declarative statement (no secrets).
  - `slot_key` *(optional)*: Canonical identifier for single-value updates (e.g., `cedar.ssh_port`).
  - `entity`, `attribute`, `domain`, `memory_type` (`fact|preference|decision|event|procedure|relationship|temporary_state`)
  - `visibility`: `global` (default), `session`, or `user_private`
  - `applicable_channel`: `telegram|whatsapp|desktop|discord|slack|signal` (or omit for channel-neutral)
  - `replaces_id`, `importance`
  - `valid_until` *(optional)* uses an ISO 8601 timestamp with an explicit UTC offset, e.g. `2026-12-10T18:00:00+02:00`.
- Use `temporary_state` for a short-lived observation and `event` for a dated one-off event. Include its date in the content. Day-bound memories default to local midnight unless an earlier cutoff applies.
- **Guarantees**: Never promotes `session` or `user_private` targets to `global` silently; rejects detected secrets.

## 2. `astakos_recall`

Explicit semantic + lexical search across active authorized memories, enforcing caller visibility, owner, and verified transport channel (`applicable_channel`) boundaries.

- **Arguments**: `query` *(required)*, `limit` *(1–15, default 5)*.
- **Returns**: Ordered matches with `id`, `revision`, `slot_key`, `entity`, `attribute`, `content`, `visibility`, `applicable_channel`, `score`, and `dense_score`.

## 3. `astakos_forget`

Soft-delete (`status='forgotten'`) a specific authorized fact ID with audit logging.

- **Arguments**: `fact_id` *(required)*, `reason` *(optional)*.

## 4. `astakos_history`

Inspect version history (`[ΕΝΕΡΓΟ]` active vs `[ΙΣΤΟΡΙΚΟ]` expired, superseded or archived rows) for temporal auditing within the caller's authorized scope and verified transport channel.

- **Arguments**: `query`, `slot_key`, `entity`, `limit` *(1–20, default 8)*.

## 5. `astakos_merge`

Consolidate two or more compatible active facts (`source_ids`) into one canonical record while marking sources `superseded` (`status='superseded'` with `superseded_by` on source rows and `merged_from` on the new canonical record).

- **Guardrails**: Rejects mixed visibilities, incompatible applicable channels, missing source authorization, or distinct dated events.

## 6. `astakos_archive_stale`

Move low-importance, stale, non-recalled facts within the caller's authorized scope to `status='archived'`.

- **Arguments**: `older_than_days` *(default 30)*, `max_importance` *(default 0.5)*, `dry_run` *(default false)* (VIP `>= 0.8` protected).

## 7. `astakos_stats`

Return scoped diagnostics: active/superseded/archived/forgotten fact counts, relationship count, and curator telemetry counts (`ok_write`, `blocked_secret`, `timeout`, `quota_exhausted`, etc.). Ordinary callers receive only counts visible to their `AccessContext`.
