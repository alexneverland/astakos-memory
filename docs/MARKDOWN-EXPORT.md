# Markdown / Obsidian Export (Phase 3.2)

Astakos Memory provides an **optional, explicitly owner-authorized, strictly read-only** CLI exporter that writes a portable, Obsidian-compatible Markdown folder from existing SQLite knowledge.

> **Static External Copy Notice:** Exported Markdown is a **static external copy**. Later forgetting, revocation, or permanent erasure inside Astakos Memory will **NOT** automatically update, redact, or delete files already written to an export folder. Delete obsolete export folders manually when needed.

---

## Guarantees & Scope

- **Read-only SQLite snapshot**: opens `$HERMES_HOME/astakos_memory/astakos_memory.db` with `?mode=ro`, `PRAGMA query_only=ON`, `PRAGMA trusted_schema=OFF`, and a single `BEGIN` snapshot. Never instantiates `AstakosStore`, runs migrations, or writes to any database.
- **Zero background activity**: no automatic exports, no cron/background jobs, no import or bidirectional synchronization, no new runtime dependencies, and **zero LLM calls**.
- **Owner-verified & fail-closed**: validates `$HERMES_HOME/astakos_memory/owner-links.json` (single unambiguous `desktop`/`local` owner; refuses missing, corrupt, symlinked, or conflicting mappings).
- **Session & lifecycle boundaries**:
  - `visibility='session'`, foreign-owner, other-profile, `forgotten`, `revoked`, and erased records are **never** exported (even with `--include-historical`).
  - Default mode exports **currently valid** (`active`) records only; `expired`, `future`, `superseded`, `archived`, and `invalid_timestamp` records are excluded unless `--include-historical` is explicitly passed.
  - Default channel scope is `neutral` (`applicable_channel` unset). Verified owner channels (`desktop`, `telegram`, `whatsapp`) require explicit `--channel <name>` or `--channel all-verified`; unverified channels fail closed.
- **Excluded data**: credentials/secrets and `<private>` markers (defense-in-depth screening), raw actor/owner identifiers, `last_feedback_by`, embeddings, `structured_value_json` (including Bridge `followup_v1` scheduling envelopes), `provenance_ref`, internal prompts, recovery queues, recall traces, and raw conversations.
- **Destination safety & private permissions**: requires explicit `--output`, rejects path traversal (`..`), symlinks/reparse points on ancestors or targets, destinations overlapping `$HERMES_HOME`, and non-empty directories (no accidental overwrites). Writes to a sibling staging directory and atomically renames into place so failures leave zero partial exports.
  - **POSIX**: creates staging/subdirectories with `0700` and files with `0600` via `os.open`, enforces `os.chmod`, and verifies `lstat()` modes fail-closed before and after swap.
  - **Windows (Python `3.11–3.14`)**: does **not** rely on `os.chmod()` (which does not enforce NTFS ACLs) or Python `<3.13` `os.mkdir(mode=0o700)` (which older versions ignore). Verifies `FILE_PERSISTENT_ACLS` support (failing closed on FAT32/exFAT or non-ACL volumes, including `--dry-run`), creates staging and subdirectories atomically via Win32 `CreateDirectoryW` with a protected owner-only DACL (`D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;<current-user-SID>)`), applies `SetNamedSecurityInfoW` with `PROTECTED_DACL_SECURITY_INFORMATION` to each exported file, and verifies every directory and note DACL via `GetNamedSecurityInfoW` both during staging and after swap (failing closed and cleaning up on any error).
- **Deterministic & Unicode-safe**: preserves Greek, Greeklish, accents, and emoji in UTF-8 (LF), escapes YAML scalars and inline Markdown/wikilinks, and uses collision-safe `<slug>--<hash8>.md` filenames (safe against reserved Windows names like `CON`/`NUL`).

---

## Usage

Always start with `--dry-run` to review aggregate counts and destination before writing any files:

```bash
# Dry-run preview (writes zero files or directories)
python -m astakos_memory.markdown_export \
  --hermes-home "$HERMES_HOME" \
  --output /path/to/obsidian-export \
  --dry-run

# Export currently valid channel-neutral memories
python -m astakos_memory.markdown_export \
  --hermes-home "$HERMES_HOME" \
  --output /path/to/obsidian-export

# Export all verified owner channels including historical records
python -m astakos_memory.markdown_export \
  --hermes-home "$HERMES_HOME" \
  --output /path/to/obsidian-export-hist \
  --channel all-verified \
  --include-historical \
  --as-of 2026-12-29T12:00:00Z
```

### Options

| Flag | Default | Description |
| --- | --- | --- |
| `--output` | *(required)* | Explicit non-existing or empty target directory outside `$HERMES_HOME`. |
| `--hermes-home` | `$HERMES_HOME` or `~/.hermes` | Target Hermes profile directory. |
| `--owner` | *(none)* | Optional expected owner ID check (must match verified `owner-links.json` owner). |
| `--channel` | `neutral` | One of `neutral`, `desktop`, `telegram`, `whatsapp`, `all-verified`. |
| `--include-historical` | off | Opt in to exporting `expired`, `future`, `superseded`, and `archived` records (never `forgotten`/`revoked`). |
| `--dry-run` | off | Run authorization, snapshot, filtering, and destination checks without writing files. |
| `--as-of` | current UTC time | Optional ISO 8601 timestamp for deterministic temporal evaluation. |

---

## Output Layout (Obsidian-Compatible)

```text
<output>/
├── README.md                # Navigable index, summary counts, static-copy notice
├── categories/<slug>--<h>.md
├── entities/<slug>--<h>.md  # Linked memories, outgoing & incoming authorized relationships
└── memories/<slug>--<h>.md  # YAML frontmatter, content, temporal/provenance metadata, lineage, relationships
```

Notes without a `valid_until` timestamp explicitly state `unset (does not imply permanent validity)`.

---

## Limitations

- Static one-way snapshot only; no import or live sync back into Astakos Memory.
- On Windows, volumes without persistent NTFS ACL support (e.g. FAT32/exFAT) are rejected fail-closed; on POSIX, filesystems where `0700`/`0600` cannot be enforced or verified are rejected fail-closed.
- Regex secret screening is defense-in-depth, not infallible DLP — review exported folders before sharing or backing them up to third-party cloud storage.
- Does not create an LLM-facing tool or modify Hermes Core, Bridge, or Explorer.
