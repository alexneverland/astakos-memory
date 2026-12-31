# Configuration

Astakos Memory reads non-secret runtime settings from:

```text
$HERMES_HOME/astakos_memory/config.json
```

All options have safe defaults and can also be overridden programmatically via `AstakosMemoryProvider.initialize(..., **kwargs)`.

## Configuration Reference

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `curator_provider` | `string` | `"openai-codex"` | Auxiliary LLM provider ID resolved through Hermes (`openai-codex`, `openrouter`, `anthropic`, custom local endpoint, etc.). |
| `curator_model` | `string` | `"gpt-6.2-sol"` | Exact model name passed to the curator provider. |
| `allow_fallback` | `boolean` | `false` | **Recommended `false`.** When `false`, refuses `"auto"` routing and fails closed before sending personal data if the configured provider is unavailable or mismatches. |
| `model_name` | `string` | `"sentence-transformers/paraphrase-multilingual-mpnet-base-v2"` | Local `fastembed` ONNX embedding model (768 dimensions). Changing models requires reindexing embeddings (`store.reindex()`). |
| `local_files_only` | `boolean` | `true` | Prevents network downloads at runtime once the ONNX model is cached in `$HERMES_HOME/cache/fastembed`. Set `false` for initial model download. |
| `use_sqlite_vec` | `boolean` | `false` | Enables optional `sqlite-vec` table sync alongside exact cosine scoring. Keep `false` for best speed (13×–36× faster in benchmarks). |
| `show_recall_notification` | `boolean` | `false` | Suppress routine recall-count notifications by default; set true to display them. Recall and counters remain active. |
| `date_order` | `string` | auto | Set `dmy` for day/month/year or `mdy` for month/day/year. Without a setting, slash dates are accepted only when they have one calendar interpretation. ISO `YYYY-MM-DD` always works. Dotted dates retain their day-first format. |
| `recovery_max_items` | `integer` | `64` | Maximum queued turns retained during transient curator outages (`1–256`). |
| `recovery_ttl_hours` | `integer` | `72` | Maximum hours a queued outage turn is retained before expiry (`1–168`). |
| `recovery_max_attempts` | `integer` | `5` | Maximum replay attempts per queued outage turn (`1–10`). |
| `recovery_max_replay_per_turn` | `integer` | `2` | Maximum queued outage turns replayed per live turn (`1–8`). |
| `native_memory_mirror_enabled` | `boolean` | `true` | One-way, zero-LLM mirror of foreground built-in `memory` tool writes into Astakos Memory. Parses `"false"`, `"0"`, `"no"`, and `"off"` as `false`. Never writes back to `MEMORY.md`/`USER.md`, and fails closed for non-foreground/synthetic/grouped-turn/unattested writes (see Hermes SDK gaps in `README.md`). |
| `delegated_memory_enabled` | `boolean` | `true` | Allow authorized delegated subagents strictly read-only access to parent owner memory (zero extra DBs, ONNX models, or LLM calls). Set `false` to disable. See [Shared multi-agent memory](SHARED-MULTI-AGENT-MEMORY.md). |
| `max_worker_context_chars` | `integer` | `1200` | Hard character budget (including wrapper tags) for delegated worker shared memory blocks (`400–4000`). |
| `max_worker_facts` | `integer` | `4` | Maximum facts injected per delegated worker task (`1–8`). |
| `max_prefetch_chars` | `integer` | `1600` | Soft character budget for rendered first-turn prefetch memory context (`400–8000`). Always retains the `#1` atomic display unit (or complete bounded chain); trailing units exceeding the budget are logged as `context_budget_cutoff` in recall traces. |

## Example (`config.json`)

```json
{
  "curator_provider": "openai-codex",
  "curator_model": "gpt-6.2-sol",
  "allow_fallback": false,
  "local_files_only": true,
  "use_sqlite_vec": false,
  "show_recall_notification": false
}
```

## Linking the same owner across direct channels

`$HERMES_HOME/astakos_memory/owner-links.json` holds the optional owner mapping. It is separate from `config.json` so saving ordinary settings cannot restore a revoked link. Link accounts only after the profile owner has confirmed that they control each account. Use the actual transport and the exact sender ID supplied by Hermes. Never use a display name as an account ID.

```json
{
  "local": {"example-desktop-sender": "example-owner"},
  "telegram": {"example-telegram-sender": "example-owner"},
  "whatsapp": {"example-whatsapp-sender": "example-owner"}
}
```

The `local` transport is used by Desktop on some Hermes installations. When Hermes Desktop (`platform="desktop"`) runs over an attested `agent:<id>:local:dm:<chat>` route, Astakos resolves `verified_channel="desktop"` and checks `owner-links.json` under `"desktop"` (falling back to `"local"`), while unmapped `cli` routes never inherit Desktop owner links or channel access. Linked identities apply to direct gateway conversations only, with an explicit turn author and an agreeing transport and gateway key. A linked account can access the owner's private facts, but session-scoped facts still require the original session. A channel-bound fact keeps its application channel. No account is linked by default. Links are read at provider initialization. Revoke a link in this file and restart the provider to apply the revocation.

## Selecting Your Own Provider / Model

Eligible curator output includes `structured_value.followup_v1` within the existing call. Protected events keep their existing UPDATE rules. Related pending facts have separate lifecycles in ordinary turns. Date-only event anchors remain dates. This needs no new setting.

Because Hermes resolves auxiliary providers via `agent.auxiliary_client.resolve_provider_client(...)`, you can point `curator_provider` and `curator_model` to any provider configured and authenticated in your Hermes environment—including a local OpenAI-compatible runtime if you require zero external egress.

## Never Store Secrets in `config.json`

Store API keys and tokens only in Hermes's standard credential/env configuration, never inside `$HERMES_HOME/astakos_memory/config.json`.

### Shared owner automatic capture (opt-in)

Set `"shared_owner_channels": true` in `astakos_memory/config.json` only when the
owner wants their ordinary personal memories shared across their verified linked
Desktop, Telegram and WhatsApp identities. Default `false`. New automatic ADDs
become owner-private, with no `applicable_channel`, including new lifecycle facts
and learned lessons, **unless** the owner explicitly specifies a channel restriction
or an explicitly tool-scoped (`provenance_source="tool"`) / document-scoped source
requires retaining its channel. Origin remains recorded as provenance only.

The opt-in covers reuse of that same owner's non-session curator records during
automatic capture without letting unrelated old channel-bound curator memories
restrict new facts; it does not backfill or remove channel restrictions from existing
records. Session-scoped records, explicit user channel restrictions, explicit
tool-scoped records, and revision-fenced updates retain their narrower scope. Use
explicit scoped `astakos_remember` writes (`applicable_channel="..."`) for
information that must remain channel-bound.

**Pairing with Astakos Follow-up Bridge:** When enabling `"shared_owner_channels": true`
with automatic Bridge follow-ups, you MUST also set `automatic_include_unscoped: true`
in the Bridge plugin settings (under `plugins.entries.astakos-followup-bridge.settings`
in `config.yaml`) and renew `/bridge auto enable enroll` from the linked Telegram DM.
Otherwise Bridge's default `automatic_include_unscoped: false` ignores channel-unbound
curated `followup_v1` items.

The flag is read at initialization and never links accounts, grants delivery,
bypasses SQL read authorization, or backfills existing facts.


## Follow-up lifecycle review

Configure these keys in `$HERMES_HOME/astakos_memory/config.json`. A new provider
initialization reads the settings. Review starts on eligible owner activity and
uses the existing persisted watermark.

| Key | Default | Effect |
|---|---|---|
| `lifecycle_review_enabled` | `true` | Allow scheduled-by-watermark diagnostic review on owner activity |
| `lifecycle_auto_archive_enabled` | `false` | Archive eligible historical work as unconfirmed |
| `lifecycle_agent_reconciliation_enabled` | `false` | Apply correlated execution receipts from authorized cron work |
| `lifecycle_duplicate_detection_enabled` | `false` | Flag deterministic duplicate candidates |
| `lifecycle_semantic_dedup_enabled` | `false` | Use the configured curator to verify candidates when duplicate detection is also enabled |
| `dedup_resolution_mode` | `"flag_only"` | Flag findings for review. Opt in to "verified_auto" only after a controlled paired upgrade. |

With deduplication and semantic verification enabled, "verified_auto" can retire an unresolved duplicate of a verified completion. It requires a revision-bound positive verdict, an authorized completion lineage and independently matching episode evidence. It leaves pending-only, conflicting, ambiguous and graph-dependent pairs flagged. If Bridge is installed, this mode requires Bridge rc.10's final delivery fence. Cached verdicts are reused and normal semantic budgets apply.

See the [controlled upgrade procedure](INSTALLATION.md#controlled-upgrade-from-memory-rc19)
before loading a profile with previously enabled flags. Semantic verification
can include authorized fact excerpts and may use a remote curator provider if
configured. It omits operational metadata and excludes private-marked and
secret-bearing candidates.
