"""Cross-platform installer for copying astakos-memory into $HERMES_HOME/plugins/astakos-memory."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil

PLUGIN_FILES = (
    "__init__.py",
    "authz.py",
    "curator.py",
    "document.py",
    "embedder.py",
    "followup.py",
    "reminder_context.py",
    "batch_intent.py",
    "batch_confirmation.py",
    "gates.py",
    "migration.py",
    "store.py",
    "text_norm.py",
    "vector_backend.py",
    "plugin.yaml",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Install astakos-memory plugin into a Hermes Agent profile.")
    default_home = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
    parser.add_argument("--hermes-home", default=default_home, help="Target Hermes home directory.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned copy actions without writing files.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    src_pkg = repo_root / "astakos_memory"
    target_dir = Path(args.hermes_home).expanduser().resolve() / "plugins" / "astakos-memory"

    print(f"Source package : {src_pkg}")
    print(f"Target plugin  : {target_dir}")

    for fname in PLUGIN_FILES:
        src = src_pkg / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing expected plugin file: {src}")
        dst = target_dir / fname
        if args.dry_run:
            print(f"[DRY-RUN] copy {src} -> {dst}")
        else:
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f"[COPIED] {dst}")

    cfg_dst = Path(args.hermes_home).expanduser().resolve() / "astakos_memory" / "config.json"
    if not cfg_dst.exists():
        ex_cfg = repo_root / "examples" / "config.example.json"
        if args.dry_run:
            print(f"[DRY-RUN] copy {ex_cfg} -> {cfg_dst}")
        else:
            cfg_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ex_cfg, cfg_dst)
            print(f"[CREATED] {cfg_dst}")

    print("Done. Next: verify cache/fastembed and set 'memory.provider: astakos-memory' in config.yaml.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
