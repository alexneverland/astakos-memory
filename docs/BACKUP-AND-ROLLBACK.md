# Backup & Rollback

## Safe Online SQLite Backup

Never copy an active WAL database (`astakos_memory.db`) with plain file copy while Hermes is running—pending `-wal` frames could produce an inconsistent backup.

Use Python's built-in online SQLite backup API:

```python
import sqlite3
from pathlib import Path

src = sqlite3.connect(str(Path.home() / ".hermes" / "astakos_memory" / "astakos_memory.db"))
dst = sqlite3.connect(str(Path.home() / ".hermes" / "backups" / "astakos_memory.backup.db"))
with dst:
    src.backup(dst)
dst.close()
src.close()
```

Keep `$HERMES_HOME/astakos_memory/config.json`, optional `$HERMES_HOME/astakos_memory/owner-links.json`, and `$HERMES_HOME/config.yaml` alongside your database backup.

## Restoring from Backup

1. Stop the Hermes gateway cleanly so all SQLite handles close.
2. Restore `astakos_memory.db` (and remove stale `-wal` / `-shm` sidecars belonging to the replaced DB).
3. Restart the Hermes gateway and inspect `astakos_stats`.

## Legacy lifecycle downgrade gate

Memory rc.18 can drop lifecycle suppression fields. Bridge rc.8 cannot enforce
these fields or carry deduplicated episode budgets across bindings. Before
installing either legacy component, stop the Gateway, Explorer and Bridge
workers, keep them stopped, and make verified backups of current code and data.
Run this command from the newer Memory source with the database offline and
checkpointed.

```bash
python scripts/install_plugin.py --check-legacy-lifecycle-rollback --hermes-home "$HERMES_HOME"
```

Exit code 2 blocks replacement. Active or archived raw suppression markers,
dedup episode lineage, and unreadable or unsafe database state block the
downgrade. Use a code version that preserves those states. Keep both live
databases, delivery attempts and lifetime budgets. Never replace the database
with an older snapshot as part of a code rollback. Keep the same owner grants.
The check reads the current data without cleaning up, rewriting or adding
acknowledgment. Old records where acknowledgment was previously synthesized
are left intact because the field cannot safely be recategorized in bulk.

Exit code 0 only clears this lifecycle compatibility check. Keep writers
stopped until the code-only rollback and separate compatibility checks finish.
Reassess if any writer was restarted after the check.

## Rolling Back / Downgrading Recall Tracing (Mandatory Before Downgrade)

Before downgrading to a pre-Phase-4 release (`v0.2.0-rc.1` or earlier) or disabling recall tracing permanently, run the mandatory rollback command so no forgotten references can survive in abandoned trace storage:

```bash
python scripts/install_plugin.py --rollback-recall-tracing --hermes-home "$HERMES_HOME"
```

Use `--dry-run` first to preview actions. This command requires **verified provider/gateway quiescence** (stop Hermes and all Astakos Memory processes first):
1. Refuses symlinks / Windows reparse points on the data dir, `config.json`, DB, companion WAL/SHM/journal files, and legacy v1 files.
2. Acquires an immediate exclusive SQLite lock (`PRAGMA busy_timeout=0`, `PRAGMA locking_mode=EXCLUSIVE`, `BEGIN EXCLUSIVE`). If any provider or process still holds an open connection (even an idle WAL connection), rollback **fails closed** (exit code `2`) without modifying `config.json`, removing files, or dropping tables.
3. While holding the exclusive lock, executes `DROP TABLE IF EXISTS recall_traces; DELETE FROM schema_meta WHERE key = 'recall_trace_schema_version';`, sets authoritative `schema_meta('recall_trace_authorized', '0')`, advances the monotonic stale-provider fence `schema_meta('recall_trace_rollback_seq')`, and removes any abandoned legacy v1 `recall_traces.db{,-wal,-shm,-journal}` files before `COMMIT`. Rollback **never** reads or modifies `config.json` (SQLite is the sole authority).
4. Commits, runs `PRAGMA wal_checkpoint(TRUNCATE)` (failing if `busy != 0`), and verifies post-conditions (`recall_traces` absent, `recall_trace_authorized == '0'`, no legacy v1 files remain) before releasing the lock and exiting `0`.
5. **SQLite-authoritative startup authorization**: `schema_meta('recall_trace_authorized')` in `astakos_memory.db` is the sole authoritative source of tracing authorization. None of `--enable-recall-tracing`, `--disable-recall-tracing`, or `--rollback-recall-tracing` mirror or modify `config.json`, and `save_config()` strips `recall_tracing_enabled` so concurrent or stale unrelated Hermes settings saves can never affect tracing authorization. `read_config_fields()` reads the authoritative SQLite state read-only (`?mode=ro`). Re-enabling tracing after rollback/revocation requires an explicit operator action (`python scripts/install_plugin.py --enable-recall-tracing --hermes-home "$HERMES_HOME"`); explicit revocation uses `--disable-recall-tracing`. Stale `config.json` files or startup kwargs can never override SQLite revocation.
6. Any stale `AstakosStore` instance that was already open and later sees a changed `recall_trace_rollback_seq` or `recall_trace_authorized == '0'` inside `mark_recalled()` aborts trace insertion without recreating `recall_traces` and permanently disables tracing on that instance.

Upgrading via `scripts/install_plugin.py` (or opening `AstakosStore`) also mandatorily removes any legacy v1 `recall_traces.db*` sidecars.

## Rolling Back to Hermes Default / Mnemosyne Provider

1. Restore `$HERMES_HOME/config.yaml` (or change `memory.provider:` back to your prior provider).
2. Restart Hermes gateway.
3. Optionally remove `$HERMES_HOME/plugins/astakos-memory/`. Your `$HERMES_HOME/astakos_memory/` database remains preserved if you decide to re-enable later.

### Verified duplicate resolution and Bridge downgrade

When a verified automatic resolution has been applied, Bridge rc.9 and earlier cannot enforce the final-send fence on manual bindings. Stop writers and run the installed Memory version's "check-legacy-lifecycle-rollback" installer option against the offline checkpointed profile. If it blocks, retain the compatible Bridge and current databases. The "flag_only" setting stops future automatic resolutions while preserving existing delivery suppression.
