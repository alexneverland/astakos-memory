# Migration Guide

The [`astakos_memory.migration`](../astakos_memory/migration.py) CLI reads legacy Astakos profile SQLite, Chroma SQLite and Hermes `MEMORY.md`/`USER.md`. Migrating a Mnemosyne SQLite database requires a separate extraction step.

- Source IDs stay in `provenance_ref`, independently of the generated `migration_batch_id`.
- Confidence guides candidate selection. Imported records default to `uncertain` unless the source explicitly marks them `user_confirmed` or `assistant_inferred`.
- Compound candidates appear in the report for manual splitting and are excluded from insertion until split.
- Secrets and raw conversational snippets are rejected. Recognized historical rows are excluded from current recall.
- Writes require `--apply` and `--target-db`. The CLI refuses destinations inside the active Hermes home unless explicitly overridden.

## Dry run and import

Dry run is the default. Point `--memory-md` and `--user-md` at staged copies if you want to avoid reading the default Hermes Markdown sources.

```bash
python -m astakos_memory.migration \
  --target-hermes-home /path/to/staging-hermes \
  --profile-db /path/to/snapshot/astakos_profile.db \
  --chroma-db /path/to/snapshot/chroma.sqlite3 \
  --report-out ./migration_dryrun_report.json
```

Add `--apply --target-db /path/to/staging-hermes/astakos_memory/astakos_memory.db` to import accepted records into the isolated destination. The report includes `accepted_candidates`, `inserted_count`, `duplicate`, `conflicting`, `compound_candidates`, and `requires_manual_review`.

## Rolling Back a Batch

Each inserted fact records its `migration_batch_id` inside `structured_value_json`. The Python helper `rollback_migration_batch(store, batch_id, ctx=ctx)` retires that batch in the authorized store.
