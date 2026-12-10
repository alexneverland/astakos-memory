# Changelog

All notable changes to Astakos Memory are documented in this file.

## [0.2.0-beta.1] — 2026-12-10

### Security & Authorization Hardening
- **Fail-closed owner checks (`authz.py`)**: Missing `ctx.user_id` no longer passes SQL or Python authorization filters for owner-restricted (`owner_user_id != ''`) facts or structured relationships.
- **Verified fail-closed curator routing (`curator.py`)**: Explicit `resolve_provider_client(...)` probe and direct client invocation before personal data egress when `allow_fallback=false`, preventing silent provider/model fallback or unauthorized routing.
- **Strict JSON op validation (`curator.py`)**: Enforced allowlisted operation fields on top-level ops and `SPLIT_UPDATE` `replacement_facts`, with explicit target-ID validation, secret scrubbing, and prompt-injection fencing.
- **Conservative v1 → v2 schema migration (`store.py`)**: Preserves `scope='session'` records under `visibility='session'`, retains original provenance/timestamps, and deduplicates conflicting active canonical single-slots before creating unique partial indexes.
- **Scoped maintenance & diagnostics (`store.py`, `__init__.py`)**: `archive_stale_facts`, `purge_forgotten_facts`, and `get_diagnostics` obey caller visibility/owner filters unless `allow_profile_wide=True` and `ctx.is_profile_admin=True`.
- **Identity-aware cache keys (`store.py`)**: Scoped vocabulary and entity caches by `(mutation_seq, durable_version, profile_id, session_id, user_id)` with bounded `OrderedDict` storage and write-commit invalidation.

### Migration & Portability
- **Portable selective migration CLI (`migration.py`)**: Removed machine-specific defaults in favor of explicit `--source` / `--dest` / `--hermes-home` flags, separated stable `provenance_ref` from `migration_batch_id`, conservative verification states (`inferred`/`pending_review`), compound-candidate flagging, and batch rollback.

### Retrieval & Benchmarks
- Kept NumPy exact cosine search (`VectorSearchBackend`) as default after 13×–36× latency advantage over optional `sqlite-vec` with `1.0` Top-5 agreement up to 3,000 facts.
- Verified local `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768-dim) + Greek/Greeklish normalization (`17/17` positive, `0` leaks, `28–32 ms` median full prefetch).

## [0.1.0-alpha.1] — Initial Prototype
- Initial SQLite WAL + FTS5 + ONNX MPNet store, write-side LLM curator, 1-hop structured entity relationships, and precision/channel gates.
