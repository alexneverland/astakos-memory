# Installation Guide

Astakos Memory runs as an external `MemoryProvider` plugin in **Hermes Agent** (`$HERMES_HOME/plugins/astakos-memory/`).

## 1. Prerequisites

- Python `3.11` – `3.14`
- Hermes Agent workspace with `MemoryProvider` / `MemoryManager` support
- Python dependencies installed inside Hermes's environment:
  ```bash
  pip install "numpy>=1.26.0,<3" "fastembed>=0.5.0,<1"
  ```
- ~1.1 GB disk space for the cached ONNX model (`sentence-transformers/paraphrase-multilingual-mpnet-base-v2`)

## 2. Back Up Your Existing Profile First

Before modifying your Hermes profile:

1. Stop the Hermes gateway cleanly.
2. Copy `$HERMES_HOME/config.yaml` to `$HERMES_HOME/config.yaml.bak`.
3. Back up any existing SQLite memory database using Python's `sqlite3.Connection.backup()` API (see [Backup & Rollback](BACKUP-AND-ROLLBACK.md)).

## 3. Install Plugin Files

Use the cross-platform installer from the tagged checkout or the verified
release source distribution. Verify downloaded artifacts against the
`SHA256SUMS.txt` asset before extraction. An upgrade from Memory rc.19 must
follow the [controlled lifecycle upgrade](#controlled-upgrade-from-memory-rc19)
before copying files. Upgrade from rc.20 to rc.21 with lifecycle review paused.
Keep flag_only through verification and follow the [paired upgrade and opt-in
instructions](#controlled-opt-in-to-verified-automatic-deduplication). Upgrading from rc.21–rc.24 to `v0.2.0-rc.25` preserves Schema v3 and existing
records, enables capability-based `verified_auto` compatibility with Bridge
`v0.1.0-rc.13` and future compatible releases via `astakos_capabilities.json`
(retaining the bounded legacy allowlist for Bridge `v0.1.0-rc.10`–`rc.12`),
pairs with Explorer `v1.0.0-rc.7`, and keeps adaptive outcome check-in delays
opt-in (`automatic_adaptive_outcome_checkin: false` by default) in Bridge
`v0.1.0-rc.11`+.

### Safe deployment sequence for already-confirmed commitments (Bridge `rc.12`)

Bridge `v0.1.0-rc.12` reconciles eligible active follow-ups whose stored grant
belongs to an older consent epoch. If an underlying commitment was already
confirmed in conversation but remains `active`/`committed` in Memory with a
past-due scheduled evaluation time, the first Bridge `rc.12` tick after
reconciliation can queue an overdue notification.

To avoid an unwanted overdue notification during deployment (requires separate
explicit owner approval before any production change):

1. Pause the Bridge cron job and back up both SQLite databases cleanly.
2. Upgrade Astakos Memory (`v0.2.0-rc.24`), Follow-up Bridge (`v0.1.0-rc.12`),
   and Memory Explorer (`v1.0.0-rc.6`).
3. Before resuming Bridge cron, resolve any already-confirmed commitment via
   an authorized, owner-approved Memory update (`status=completed`,
   `verification_state=user_confirmed`) — do not directly edit SQLite or
   fabricate receipts.
4. Resume the Bridge cron job so its first `rc.12` tick closes the follow-up
   cleanly as `confirmed_completion` with zero notification.

### Capability-based Bridge compatibility (`astakos_capabilities.json`)

Starting with Memory `v0.2.0-rc.25`, Bridge `v0.1.0-rc.13`, and Explorer
`v1.0.0-rc.7`, Astakos Memory validates
Bridge's sibling `astakos_capabilities.json` (`contract_version: 1`,
`verified_dedup_safety.version: 1`, `schema.bridge_db: 6`, `schema.memory_db: 3`)
rather than requiring hardcoded Bridge release-version updates. Existing Bridge
`v0.1.0-rc.10`–`rc.12` installs without `astakos_capabilities.json` continue to
work through the bounded legacy allowlist. A malformed, symlinked, or
incompatible capability manifest fails closed without falling back to the legacy
allowlist, and all runtime delivery/lease/reservation safety checks remain
mandatory. A future breaking capability version bump requires upgrading Memory
and Explorer together.

```bash
# Preview changes without writing anything:
python scripts/install_plugin.py --hermes-home ~/.hermes --dry-run

# Copy plugin files to ~/.hermes/plugins/astakos-memory/:
python scripts/install_plugin.py --hermes-home ~/.hermes
```

Platform convenience wrappers are also included:
- Linux / macOS: `./scripts/install_plugin.sh`
- Windows PowerShell: `.\scripts\install_plugin.ps1`

## 4. Warm Up the Local ONNX Embedding Cache (Recommended)

Pre-cache the local multilingual ONNX encoder into `$HERMES_HOME/cache/fastembed` once so production turns work cleanly with `"local_files_only": true`:

```bash
python -c "from pathlib import Path; import os; os.environ['FASTEMBED_CACHE_PATH'] = str(Path.home()/'.hermes'/'cache'/'fastembed'); from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/paraphrase-multilingual-mpnet-base-v2')"
```

## 5. Configure Provider & Enable in `config.yaml`

Create `$HERMES_HOME/astakos_memory/config.json` from [examples/config.example.json](../examples/config.example.json), then set in `$HERMES_HOME/config.yaml`:

```yaml
memory:
  provider: astakos-memory
```

Start Hermes gateway and verify that `astakos_stats` is registered cleanly before migrating historical records.

## 6. Upgrading from `v0.2.0-rc.7` (In-Place, Schema v3)

- `v0.2.0-rc.8` keeps primary `schema_version = 3` and is paired with Astakos Follow-up Bridge `v0.1.0-rc.4` (schema v6) and Astakos Memory Explorer `v1.0.0-rc.2`.
- Stop Hermes cleanly, back up `$HERMES_HOME/astakos_memory/` (SQLite `Connection.backup()`), and re-run `python scripts/install_plugin.py --hermes-home ~/.hermes`.
- The standalone `v0.2.0-rc.7` installer omitted `hygiene.py`; `v0.2.0-rc.8` installs all 19 runtime files including `hygiene.py`, `recovery.py`, and `diagnostics.py`, and lazily adds auxiliary `curator_recovery_queue` / `fact_replay_chronology` tables on first startup without altering existing facts, history, or relationships.
- After upgrading, run the read-only health check:
  ```bash
  python -m astakos_memory.diagnostics --hermes-home ~/.hermes
  ```
  Exit code `0` indicates `healthy` or `degraded` (check `ecosystem.warnings`); exit code `2` indicates a schema/path/database incompatibility.

## 7. Upgrading from v0.2.0-rc.8 to v0.2.0-rc.9

Use the same stopped-host backup and installer procedure above. Schema v3 remains unchanged; the additive fact_feedback table is created on startup. Upgrade Memory before Bridge v0.1.0-rc.5; keep Explorer v1.0.0-rc.2. Verify the paired lifecycle and read-only diagnostics before resuming normal operation.


## Controlled upgrade from Memory rc.19

This procedure is mandatory when upgrading from rc.19 to rc.20 with lifecycle
action flags already configured. Earlier rc.19 runtimes could leave those flags
ineffective. Memory rc.20 applies them at initialization and on ordinary owner
activity. A due pass can change historical commitments as soon as the upgraded
provider loads.

1. Drain and stop every writer for the profile. Take verified SQLite backups of
   Memory and Bridge and save the current plugin files and configuration.
2. Set `"lifecycle_review_enabled": false` in
   `$HERMES_HOME/astakos_memory/config.json` before copying any plugin files.
   Remove any host initialization override that would turn review back on.
   Keep the same pause for a manual installation. The Python installer rejects
   both preview and installation when review and any lifecycle action flag are
   already enabled in the profile file.
3. Preview the intended deterministic policies with the candidate code on a
   disposable profile copy with its correct canonical profile scope and owner
   bindings. Use the same verified Bridge and cron snapshots. The standalone
   CLI initializes a store, so run this command on the disposable copy:

   ```bash
   python -m astakos_memory.lifecycle_review --hermes-home "$PREVIEW_HOME" \
     --snapshot-original-home "$HERMES_HOME" --preview-after-id "" \
     --dry-run --force --enable-auto-archive --preview-agent-reconciliation \
     --preview-duplicate-detection
   ```

   Repeat with the returned `cursor_after` as `--preview-after-id` until the
   cursor is empty. Review the bounded aggregate counts against the authorized
   historical commitments in the disposable profile. Confirm each proposed
   archival with the owner and separately check evidence for agent completion.
   Keep the action flags paused until the review is complete.
4. Install and start with review paused. Verify health, paired Bridge access
   and existing notification budgets before enabling lifecycle review.
5. In a separate owner-approved operation, turn on review with the approved
   action flags. Verify the first naturally due owner pass. Keep semantic
   verification disabled until separately approved. Its results are flags for
   review. Existing scheduling and Bridge delivery consent remain independent.

Use the [legacy lifecycle downgrade gate](BACKUP-AND-ROLLBACK.md#legacy-lifecycle-downgrade-gate)
before switching to a version that cannot represent suppression or lineage.

## Controlled opt-in to verified automatic deduplication

1. Set lifecycle review to paused using the supported Memory setting. Drain current Gateway and Bridge work and back up the offline/checkpointed databases and plugin files. Install Memory rc.21 and Bridge rc.10 before opting in, then verify both effective runtime versions.
2. Keep "flag_only" during verification. On disposable scoped database copies, run the ordinary lifecycle pass with synthetic or previously cached verifier decisions to inspect the exact eligibility behavior. The diagnostic dry-run does not run the semantic verifier or execute automatic supersession.
3. Enable "verified_auto" only after owner approval. Leave lifecycle review, duplicate detection and semantic verification enabled when resuming the ordinary watermarked lifecycle hook. Completion, receipts, budgets and uncertainty remain separate from owner acknowledgment.
4. To stop automatic resolution, return to "flag_only". This does not undo prior resolutions and never restores delivery eligibility. Before rolling back to Bridge rc.9 or older, stop writers and run the existing installer legacy lifecycle rollback check. Any blocker requires keeping a compatible Bridge and preserving the current databases. Restoring an old backup would discard newer data and is not an in-place rollback.

The conservative automatic path only handles an authorized pair with a verifiable completed canonical. It keeps both delivery histories and leaves the combined episode suppressed. A transport invocation that already started before the last source check cannot be recalled.
