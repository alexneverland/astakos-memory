# Architecture

Astakos Memory separates **write-side curation** (LLM-assisted extraction + deterministic guardrails) from **read-side hybrid retrieval** (purely local, sub-40 ms median latency, zero mandatory LLM calls).

## Core Components

| Module | Responsibility |
| --- | --- |
| [`astakos_memory/__init__.py`](../astakos_memory/__init__.py) | `AstakosMemoryProvider` implementing the Hermes `MemoryProvider` contract, per-turn immutable `AccessContext`, lifecycle hooks (`/new`, `/reset`, `/resume`, rewind/branching), serialized turn sync, and tool routing. |
| [`astakos_memory/authz.py`](../astakos_memory/authz.py) | Centralized authorization layer (`resolve_verified_channel`, `sql_read_filter`, `sql_retrieval_filter`, `can_read_fact`, `can_write_fact`, `can_mutate_target`, `can_expand_relationship`). Distinguishes `origin_channel`, `applicable_channel`, and `visibility` (`global`, `session`, `user_private`) and enforces verified `applicable_channel` on retrieval. |
| [`astakos_memory/store.py`](../astakos_memory/store.py) | SQLite WAL schema v3 (`facts`, `facts_fts`, `entities`, `fact_entity_aliases`, `entity_relationships`, `curator_log`, `curator_metrics`, `schema_meta`), `BEGIN IMMEDIATE` atomic write transactions, owner-aware canonical slot uniqueness, conflict-safe dedup, supersession, `SPLIT_UPDATE`, `MERGE`, soft archive, and identity-aware caches. |
| [`astakos_memory/curator.py`](../astakos_memory/curator.py) | `AstakosCurator` + fail-closed `invoke_hermes_aux_llm` provider probe before egress, `<untrusted_*>` prompt fencing, strict JSON op schema validation, and short confirmation recovery via `previous_assistant_text`. |
| [`astakos_memory/followup.py`](../astakos_memory/followup.py) | Standalone optional `followup_v1` envelope validator, curator shortlist projection, and semantic category/`episode_key`-scoped `UPDATE` schedule reconciliation for Bridge M5 interoperability. |
| [`astakos_memory/gates.py`](../astakos_memory/gates.py) | Read-side precision filter (`check_precision`), channel compatibility (`check_channel_compat`) alongside the verified-channel SQL pre-filter (`sql_retrieval_filter`), `greek_stem` entity matching, and authorized 1-hop structured relationship expansion. |
| [`astakos_memory/text_norm.py`](../astakos_memory/text_norm.py) | NFKD Greek folding (`ς -> σ`), conservative inflection stemmer, token-level Greeklish normalization preserving technical tokens, trivial-turn prefilter, and defense-in-depth secret scrubber. |
| [`astakos_memory/embedder.py`](../astakos_memory/embedder.py) | Thread-safe local ONNX pool (`paraphrase-multilingual-mpnet-base-v2`, 768-dim) with bounded in-memory L1 cache and SQLite L2 embedding cache. |
| [`astakos_memory/vector_backend.py`](../astakos_memory/vector_backend.py) | `VectorSearchBackend` abstraction (`NumpyExactCosineBackend` default, `SqliteVecBackend` optional). |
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

1. **No long-held write locks**: Embedding generation and auxiliary LLM calls complete before opening `BEGIN IMMEDIATE` transactions.
2. **Optimistic revision checks**: Conflicting concurrent edits detect stale revisions and reject rather than silently overwriting newer turns.
3. **Cross-instance consistency**: `schema_meta` (`mutation_seq`) increments on every write commit so separate `AstakosStore` instances invalidate identity-scoped caches immediately.
