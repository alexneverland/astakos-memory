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

Use the cross-platform installer script from the repository root:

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
