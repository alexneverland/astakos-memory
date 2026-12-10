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

## Rolling Back to Hermes Default / Mnemosyne Provider

1. Restore `$HERMES_HOME/config.yaml` (or change `memory.provider:` back to your prior provider).
2. Restart Hermes gateway.
3. Optionally remove `$HERMES_HOME/plugins/astakos-memory/`. Your `$HERMES_HOME/astakos_memory/` database remains preserved if you decide to re-enable later.
