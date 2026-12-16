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

## Prompt Injection & Secret Scrubbing

- User turns, assistant replies, and retrieved facts are placed inside `<untrusted_*>` delimiters.
- Every LLM-returned operation must pass deterministic validation (`_ALLOWED_OP_KEYS`, shortlisted `replaces_id` / `source_ids`, valid visibility/type ranges).
- `text_norm.contains_secret()` blocks API keys (`sk-`, `AIza`, `ghp_`, `xox`, `AKIA`), OAuth/Bearer/Basic headers, JWTs, SSH/WireGuard private keys, credential URLs, and common `.env`/password patterns prior to persistence, logs, caches, or LLM transmission.
- *Limitation*: Regex scrubbing is heuristic defense-in-depth and cannot identify unknown custom token formats.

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
