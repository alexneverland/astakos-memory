# Migration Guide

Astakos Memory includes [`astakos_memory/migration.py`](../astakos_memory/migration.py) for **conservative, selective, idempotent migration** from Mnemosyne SQLite databases (and optionally external long-term JSON/CSV/Chroma exports).

Migration is completely optional—fresh Hermes installations can start cleanly with an empty database.

## Conservative Safety Rules

Migrated records are **candidates**, not blindly verified truth:

- Original source IDs are preserved in `provenance_ref`, independent of `migration_batch_id`.
- Unchecked historical or legacy records default to `verification_state="inferred"` or `"pending_review"`, preserving historical timestamps and `valid_until` where present.
- Legacy session-private records stay restricted (`visibility="session"`).
- Compound multi-clause records (long strings, multiple semicolons/conjunctions) are flagged as `compound_candidates` for manual atomic splitting.
- Secrets (`API_KEY`, tokens, passwords, private keys) and conversational fluff (`[USER] ...`) are rejected automatically.
- **Protection against live writes**: `--hermes-home` and `--target-hermes-home` enforce safety guards and refuse unsafe defaults unless explicitly targeted.

## CLI Workflow

Always start with `--dry-run`:

```bash
python -m astakos_memory.migration \
  --hermes-home /path/to/staging-hermes \
  --mnemosyne-db /path/to/backup/mnemosyne.db \
  --dry-run \
  --report ./migration_dryrun_report.json
```

Apply accepted candidates to an isolated target store:

```bash
python -m astakos_memory.migration \
  --hermes-home /path/to/staging-hermes \
  --mnemosyne-db /path/to/backup/mnemosyne.db \
  --apply \
  --batch-id batch_2026_01 \
  --report ./migration_apply_report.json
```

The report separates `accepted_candidates`, `inserted_count` (new SQLite rows actually committed), `duplicates_skipped`, `conflicts_needing_review`, `compound_candidates`, and `excluded_count`.

## Rolling Back a Batch

Every applied migration batch records its `migration_batch_id` inside `structured_value_json`. Roll back safely by batch ID without touching other facts:

```bash
python -m astakos_memory.migration \
  --hermes-home /path/to/staging-hermes \
  --rollback batch_2026_01
```
