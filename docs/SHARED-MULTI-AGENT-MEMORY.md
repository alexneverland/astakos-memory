# Shared Multi-Agent Memory (Phase 3.4)

Astakos Memory follows a **single-owner, single-store** model: when an authorized primary owner turn delegates work to Hermes subagents, workers receive bounded, read-only access to the parent owner's existing memory without creating separate worker databases, extra ONNX embedding runtimes, additional LLM calls, or Hermes core patches.

## What Hermes `2026.8665.2170.0` Already Supports

- `DELEGATE_BLOCKED_TOOLS` (`agent/subagents/toolsets.py`) strips `memory`, `delegate_task`, `clarify`, `send_message`, `cronjob_manage`, and `desktop_project` from child subagents.
- `agent/subagents/spawn.py` marks children with `platform="subagent"`, `memory_agent_context="subagent"`, `parent_session_id`, `skip_context_files=True`, and `side_agent=True` (`skip_memory=True` unless `compression.checkpoint_required` is enabled).
- `MemoryManager._fork_turn_hooks_suppressed()` suppresses `prefetch`, `sync_turn`, `queue_prefetch`, and `on_delegation` on `subagent` forks when a provider is loaded.
- `agent/subagents/results.py` invokes parent-side `memory.on_delegation(task=..., result=redacted_summary, child_session_id=...)`.
- `agent/memory_caller_scope.py` enforces profile-scoped isolation on multiplexed gateways.
- Official plugin hooks `pre_tool_call` (`{"action": "modify", "args": ...}`), `subagent_start`, and `subagent_stop` are available directly via `register(ctx)`.

## Gaps Addressed in Phase 3.4

1. **Provider-less `delegate_task` subagents received zero Astakos memory**: `register(ctx)` now registers `pre_tool_call` to inject bounded, sanitized, read-only `<astakos-shared-memory>` blocks into matching `delegate_task` tasks (multi-task `tasks[]` and legacy single-task `goal`/`context` shapes) without mutating input dicts or touching non-spawn actions (`send`, `stop`, `list`).
2. **Subagent `AstakosMemoryProvider` instances could not read parent memory**: When Hermes loads a provider for a `subagent` (e.g. under `compression.checkpoint_required`), `astakos_memory/delegation.py` binds it to the live parent provider's store and embedder (`_owns_store = False`, `_owns_embedder = False`, `_curator = None`). `prefetch`, `astakos_search`, `astakos_recall`, `astakos_history`, and `astakos_stats` operate strictly read-only via the parent's authorized owner scope.
3. **Non-primary write defense-in-depth**: `get_tool_schemas()` exposes only `READ_ONLY_WORKER_TOOLS` (`astakos_search`, `astakos_recall`, `astakos_history`, `astakos_stats`) on non-primary contexts, and `handle_tool_call()` unconditionally rejects write tools with `read_only_non_primary_context` (preserving `missing_trusted_author` for unauthenticated linked-owner write attempts).
4. **Circular ingestion hygiene**: `hygiene.py` strips echoed `<astakos-shared-memory ...>...</astakos-shared-memory>` blocks and neutralizes embedded shared-memory tags during rendering and curator fencing.
5. **Lifecycle cleanup without persisting worker claims**: `AstakosMemoryProvider.on_delegation()` explicitly unbinds `child_session_id` without writing worker output or calling the curator LLM. Worker `shutdown()` never closes the borrowed store or embedder; parent `shutdown()`, `on_session_end()`, and `on_session_switch()` revoke all descendant bindings.
6. **Zero Bridge exposure**: Workers never receive `followup_v1` scheduling envelopes or live Bridge `followups` metadata, and cannot invoke scheduling or confirmation tools.

## Security & Authorization Invariants

- Process-local, thread-safe `DelegationRegistry` keyed by `(profile_id, session_id)` holding weak references to live primary providers.
- Fails closed on multiplexed gateways when the caller's profile cannot be resolved explicitly.
- Revalidates live parent provider state (open, primary, matching session, not bot/synthetic/all-private, DM gateway route) and live `owner-links.json` on every access.
- Enforces `MAX_DELEGATION_DEPTH = 4` (with cycle rejection) and `MAX_CHILD_LINKS_PER_PROFILE = 128`.
- Read-only worker retrieval never calls `mark_recalled()`, never writes recall traces, and screens out secrets, `<private>` blocks, expired/revoked/forgotten/erased facts, and `followup_v1` payloads.
- Unauthorized, orphan, wrong-profile, group-chat, bot, synthetic, all-private, and `cron` contexts are denied read access.

## Configuration

| Key | Default | Range | Description |
| --- | --- | --- | --- |
| `delegated_memory_enabled` | `true` | boolean | Enable read-only shared memory delegation for authorized subagents. Set `false` to opt out completely. |
| `max_worker_context_chars` | `1200` | `400–4000` | Hard character cap (including wrapper tags) per delegated task memory block. |
| `max_worker_facts` | `4` | `1–8` | Maximum facts injected per delegated task. |

Does **not** enable additional agents or change Hermes delegation settings by default.

## Limitations

- Memory sharing is strictly read-only and process-local (in-memory `DelegationRegistry`); cross-process workers do not inherit parent bindings.
- By default, Hermes spawns subagents with `skip_memory=True` (provider-less), so delegated tasks receive shared memory via the official `pre_tool_call` `delegate_task` enrichment hook at spawn time. Mid-run follow-up messages (`action="send"`) are intentionally not modified.
- When `compression.checkpoint_required` causes Hermes to load a child `AstakosMemoryProvider`, Hermes `MemoryManager._fork_turn_hooks_suppressed()` still suppresses automatic `prefetch_all()`, `sync_all()`, `queue_prefetch()`, and child-side `on_delegation()` hooks; on-demand read-only tools (`astakos_search`, `astakos_recall`, `astakos_history`, `astakos_stats`) remain available through the borrowed parent store and embedder.
- Read-only context blocks inherit the same defense-in-depth caveats as primary render sanitization (they reduce prompt-injection risk but do not eliminate it).
- Conversation history search remains under native Hermes `session_search`.
