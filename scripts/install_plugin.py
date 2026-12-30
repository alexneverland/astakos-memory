"""Cross-platform installer for copying astakos-memory into $HERMES_HOME/plugins/astakos-memory."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys

PLUGIN_FILES = (
    "__init__.py",
    "ambiguity_resolver.py",
    "authz.py",
    "curator.py",
    "delegation.py",
    "diagnostics.py",
    "document.py",
    "embedder.py",
    "followup.py",
    "reminder_context.py",
    "batch_intent.py",
    "batch_confirmation.py",
    "gates.py",
    "hygiene.py",
    "lifecycle_review.py",
    "markdown_export.py",
    "migration.py",
    "recall_trace.py",
    "recovery.py",
    "store.py",
    "text_norm.py",
    "unified_search.py",
    "vector_backend.py",
    "plugin.yaml",
)


def check_legacy_lifecycle_rollback(hermes_home: Path) -> int:
    """Return blockers for Memory rc.18 / Bridge rc.8 without rewriting live data."""
    from contextlib import closing
    from astakos_memory.reminder_context import _safe_profile_file_status

    db, _ = _safe_profile_file_status(hermes_home, "astakos_memory", "astakos_memory.db")
    if db is None:
        raise ValueError("Memory database missing or unsafe")
    for suffix in ("-wal", "-journal"):
        sidecar = db.with_name(db.name + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError("Memory database is not offline and checkpointed")
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        if conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("Memory database integrity check failed")
        # Inspect raw fields so a legacy sanitizer cannot hide the rollback blockers.
        return conn.execute(
            """
            SELECT COUNT(*) FROM facts
            WHERE status IN ('active', 'archived') AND (
                NOT json_valid(COALESCE(structured_value_json, '{}'))
                OR json_type(structured_value_json, '$.followup_v1.notification_suppressed') = 'true'
                OR json_array_length(structured_value_json, '$.followup_v1.dedup_lineage_episode_keys') > 0
            )
            """
        ).fetchone()[0]


def check_lifecycle_upgrade_config(hermes_home: Path) -> None:
    from astakos_memory import _parse_bool_flag

    config = hermes_home / "astakos_memory" / "config.json"
    if not config.exists():
        return
    settings = json.loads(config.read_text(encoding="utf-8-sig"))
    if not isinstance(settings, dict):
        raise ValueError("Memory config must be a JSON object")
    if _parse_bool_flag(settings.get("lifecycle_review_enabled"), default=True) and any(
        _parse_bool_flag(settings.get(key), default=False) for key in (
            "lifecycle_auto_archive_enabled", "lifecycle_agent_reconciliation_enabled",
            "lifecycle_duplicate_detection_enabled", "lifecycle_semantic_dedup_enabled",
        )
    ):
        raise ValueError(
            "Lifecycle policies are already enabled. Pause lifecycle_review_enabled before installing, "
            "then follow the documented dry-run and activation sequence."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Install astakos-memory plugin into a Hermes Agent profile.")
    default_home = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
    parser.add_argument("--hermes-home", default=default_home, help="Target Hermes home directory.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions without writing files.")
    op_group = parser.add_mutually_exclusive_group()
    op_group.add_argument(
        "--check-legacy-lifecycle-rollback",
        action="store_true",
        help="Read-only rollback gate for Memory rc.18 / Bridge rc.8. Stop all database writers first.",
    )
    op_group.add_argument(
        "--rollback-recall-tracing",
        action="store_true",
        help="Mandatory pre-downgrade cleanup: revoke SQLite tracing authz, delete legacy v1 files, and drop v2 recall_traces table.",
    )
    op_group.add_argument(
        "--enable-recall-tracing",
        action="store_true",
        help="Explicitly authorize optional recall tracing in astakos_memory.db (schema_meta).",
    )
    op_group.add_argument(
        "--disable-recall-tracing",
        action="store_true",
        help="Explicitly revoke optional recall tracing authorization in astakos_memory.db and advance fence.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))
    from astakos_memory.recall_trace import (
        cleanup_legacy_v1_trace_files,
        rollback_recall_tracing,
        set_recall_tracing_authorized,
    )

    hermes_home = Path(args.hermes_home).expanduser().resolve()

    if args.check_legacy_lifecycle_rollback:
        try:
            blocked_records = check_legacy_lifecycle_rollback(hermes_home)
        except (OSError, sqlite3.Error, ValueError) as exc:
            print(f"[ERROR] Legacy lifecycle rollback blocked: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"legacy_rollback_allowed": blocked_records == 0, "blocking_records": blocked_records}))
        return 2 if blocked_records else 0

    if args.rollback_recall_tracing:
        try:
            report = rollback_recall_tracing(hermes_home, dry_run=args.dry_run)
        except (RuntimeError, ValueError) as exc:
            print(f"[ERROR] Rollback aborted: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.enable_recall_tracing or args.disable_recall_tracing:
        try:
            report = set_recall_tracing_authorized(
                hermes_home,
                bool(args.enable_recall_tracing),
                dry_run=args.dry_run,
            )
        except (RuntimeError, ValueError) as exc:
            print(f"[ERROR] Recall tracing update failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    try:
        check_lifecycle_upgrade_config(hermes_home)
    except (OSError, ValueError) as exc:
        print(f"[ERROR] Unsafe lifecycle upgrade: {exc}", file=sys.stderr)
        return 2

    src_pkg = repo_root / "astakos_memory"
    target_dir = hermes_home / "plugins" / "astakos-memory"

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

    cfg_dst = hermes_home / "astakos_memory" / "config.json"
    if not cfg_dst.exists():
        ex_cfg = repo_root / "examples" / "config.example.json"
        if args.dry_run:
            print(f"[DRY-RUN] copy {ex_cfg} -> {cfg_dst}")
        else:
            cfg_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ex_cfg, cfg_dst)
            print(f"[CREATED] {cfg_dst}")

    # Mandatory legacy v1 recall_traces.db* cleanup on every install/upgrade
    removed_v1 = cleanup_legacy_v1_trace_files(hermes_home / "astakos_memory", dry_run=args.dry_run)
    for path_str in removed_v1:
        prefix = "[DRY-RUN] remove legacy v1 trace" if args.dry_run else "[REMOVED LEGACY V1 TRACE]"
        print(f"{prefix} {path_str}")

    print("Done. Next: verify cache/fastembed and set 'memory.provider: astakos-memory' in config.yaml.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
