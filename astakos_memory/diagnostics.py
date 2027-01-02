"""Read-only, zero-PII unified ecosystem diagnostics for Astakos Memory, Bridge & Explorer.

Reuses ``AstakosStore.get_diagnostics()`` without duplicating store queries. Never triggers
model downloads, writes to any database, repairs state, starts background polling, or emits
memory contents, credentials, or native actor/owner identifiers.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .ambiguity_resolver import empty_ambiguity_telemetry
from .authz import AccessContext, canonical_profile_id
from .embedder import DEFAULT_MODEL, _SHARED_MODEL_POOL
from .recovery import parse_iso_utc
from .reminder_context import _safe_profile_file_status
from .store import AstakosStore, SCHEMA_VERSION
from .text_norm import contains_secret

EXPECTED_MEMORY_SCHEMA = SCHEMA_VERSION
EXPECTED_BRIDGE_SCHEMA = 6
BRIDGE_PLUGIN_NAME = "astakos-followup-bridge"
BRIDGE_CAPABILITIES_FILENAME = "astakos_capabilities.json"
CAPABILITY_CONTRACT_VERSION = 1
VERIFIED_DEDUP_SAFETY_VERSION = 1
_MAX_CAPABILITIES_BYTES = 65536
_LEGACY_VERIFIED_DEDUP_BRIDGE_VERSIONS = frozenset({"0.1.0-rc.10", "0.1.0-rc.11", "0.1.0-rc.12"})
_VALID_OWNER_LINK_CHANNELS = frozenset({"local", "desktop", "telegram", "whatsapp"})
_YAML_NAME_RE = re.compile(r'^\s*name\s*:\s*["\']?([^"\'#\r\n]+)["\']?\s*(?:#.*)?$', re.MULTILINE)
_YAML_VERSION_RE = re.compile(r'^\s*version\s*:\s*["\']?([^"\'#\r\n]+)["\']?\s*(?:#.*)?$', re.MULTILINE)
_FALSE_STRINGS = frozenset({"false", "0", "no", "off"})
_TRUE_STRINGS = frozenset({"true", "1", "yes", "on"})


def _parse_bool_flag(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in _FALSE_STRINGS:
            return False
        if norm in _TRUE_STRINGS:
            return True
    return default


def _read_yaml_scalar(path: Path, pattern: re.Pattern[str]) -> Optional[str]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    m = pattern.search(text)
    if not m:
        return None
    val = m.group(1).strip()
    if not val or contains_secret(val) or len(val) > 64:
        return None
    return val


def _read_yaml_version(path: Path) -> Optional[str]:
    return _read_yaml_scalar(path, _YAML_VERSION_RE)


def _read_yaml_name(path: Path) -> Optional[str]:
    return _read_yaml_scalar(path, _YAML_NAME_RE)


def _read_package_manifest_version() -> Optional[str]:
    return _read_yaml_version(Path(__file__).resolve().parent / "plugin.yaml")


def _parse_json_no_duplicates(raw: str) -> Any:
    def _no_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        obj: Dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError("duplicate_json_key")
            obj[k] = v
        return obj

    def _bad_const(_token: str) -> Any:
        raise ValueError("non_finite_json_constant")

    return json.loads(raw, object_pairs_hook=_no_dups, parse_constant=_bad_const)


def _read_installed_plugin_version(home: Path, plugin_name: str) -> Tuple[bool, Optional[str], str]:
    """Return ``(installed, version, status)`` using symlink-safe path checks."""
    p, missing = _safe_profile_file_status(home, "plugins", plugin_name, "plugin.yaml")
    if p is None:
        return (False, None, "missing" if missing else "unsafe_path")
    return (True, _read_yaml_version(p), "present")


def inspect_bridge_capabilities(home: Path) -> Dict[str, Any]:
    """Validate Bridge ``astakos_capabilities.json`` with bounded legacy fallback.

    Fail closed whenever the manifest exists (or its path is unsafe, symlinked,
    oversized, malformed, or incompatible): NEVER fall back to the legacy version
    allowlist when a capability manifest is present or unsafe.
    """
    manifest_path, manifest_missing = _safe_profile_file_status(
        home, "plugins", BRIDGE_PLUGIN_NAME, "plugin.yaml",
    )
    if manifest_path is None:
        if manifest_missing:
            return {
                "installed": False,
                "compatible": None,
                "source": "none",
                "reason": "not_installed",
                "contract_version": None,
                "verified_dedup_safety_version": None,
                "bridge_version": None,
            }
        return {
            "installed": False,
            "compatible": False,
            "source": "none",
            "reason": "unsafe_plugin_path",
            "contract_version": None,
            "verified_dedup_safety_version": None,
            "bridge_version": None,
        }

    plugin_name = _read_yaml_name(manifest_path)
    bridge_version = _read_yaml_version(manifest_path)
    if plugin_name != BRIDGE_PLUGIN_NAME:
        return {
            "installed": True,
            "compatible": False,
            "source": "none",
            "reason": "plugin_name_mismatch",
            "contract_version": None,
            "verified_dedup_safety_version": None,
            "bridge_version": bridge_version,
        }

    # Check raw presence via lexists before safe-path check so broken symlinks never trigger legacy fallback.
    raw_caps = home / "plugins" / BRIDGE_PLUGIN_NAME / BRIDGE_CAPABILITIES_FILENAME
    caps_path, caps_missing = _safe_profile_file_status(
        home, "plugins", BRIDGE_PLUGIN_NAME, BRIDGE_CAPABILITIES_FILENAME,
    )
    if caps_path is None:
        if not caps_missing or os.path.lexists(raw_caps):
            return {
                "installed": True,
                "compatible": False,
                "source": "capability_manifest",
                "reason": "unsafe_capability_path",
                "contract_version": None,
                "verified_dedup_safety_version": None,
                "bridge_version": bridge_version,
            }
        # Genuinely absent: bounded legacy allowlist fallback only.
        ok = bridge_version in _LEGACY_VERIFIED_DEDUP_BRIDGE_VERSIONS
        return {
            "installed": True,
            "compatible": ok,
            "source": "legacy_version_allowlist",
            "reason": "legacy_allowlist" if ok else "unsupported_bridge_version",
            "contract_version": None,
            "verified_dedup_safety_version": None,
            "bridge_version": bridge_version,
        }

    try:
        with caps_path.open("rb") as fh:
            raw_bytes = fh.read(_MAX_CAPABILITIES_BYTES + 1)
    except OSError:
        return {
            "installed": True,
            "compatible": False,
            "source": "capability_manifest",
            "reason": "capability_unreadable",
            "contract_version": None,
            "verified_dedup_safety_version": None,
            "bridge_version": bridge_version,
        }
    if len(raw_bytes) > _MAX_CAPABILITIES_BYTES:
        return {
            "installed": True,
            "compatible": False,
            "source": "capability_manifest",
            "reason": "capability_oversized",
            "contract_version": None,
            "verified_dedup_safety_version": None,
            "bridge_version": bridge_version,
        }
    try:
        payload = _parse_json_no_duplicates(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return {
            "installed": True,
            "compatible": False,
            "source": "capability_manifest",
            "reason": "malformed_capability_manifest",
            "contract_version": None,
            "verified_dedup_safety_version": None,
            "bridge_version": bridge_version,
        }

    if not isinstance(payload, Mapping):
        return {
            "installed": True,
            "compatible": False,
            "source": "capability_manifest",
            "reason": "invalid_capability_payload",
            "contract_version": None,
            "verified_dedup_safety_version": None,
            "bridge_version": bridge_version,
        }

    cv = payload.get("contract_version")
    cv_out = cv if type(cv) is int else None
    if type(cv) is not int or cv != CAPABILITY_CONTRACT_VERSION:
        return {
            "installed": True,
            "compatible": False,
            "source": "capability_manifest",
            "reason": "unsupported_contract_version",
            "contract_version": cv_out,
            "verified_dedup_safety_version": None,
            "bridge_version": bridge_version,
        }
    if payload.get("plugin") != BRIDGE_PLUGIN_NAME:
        return {
            "installed": True,
            "compatible": False,
            "source": "capability_manifest",
            "reason": "capability_plugin_mismatch",
            "contract_version": cv_out,
            "verified_dedup_safety_version": None,
            "bridge_version": bridge_version,
        }

    schema = payload.get("schema")
    if (
        not isinstance(schema, Mapping)
        or type(schema.get("bridge_db")) is not int
        or schema.get("bridge_db") != EXPECTED_BRIDGE_SCHEMA
        or type(schema.get("memory_db")) is not int
        or schema.get("memory_db") != EXPECTED_MEMORY_SCHEMA
    ):
        return {
            "installed": True,
            "compatible": False,
            "source": "capability_manifest",
            "reason": "incompatible_schema_contract",
            "contract_version": cv_out,
            "verified_dedup_safety_version": None,
            "bridge_version": bridge_version,
        }

    caps = payload.get("capabilities")
    vd = caps.get("verified_dedup_safety") if isinstance(caps, Mapping) else None
    if not isinstance(vd, Mapping):
        return {
            "installed": True,
            "compatible": False,
            "source": "capability_manifest",
            "reason": "missing_verified_dedup_safety",
            "contract_version": cv_out,
            "verified_dedup_safety_version": None,
            "bridge_version": bridge_version,
        }
    vd_ver = vd.get("version")
    vd_ver_out = vd_ver if type(vd_ver) is int else None
    if type(vd_ver) is not int or vd_ver != VERIFIED_DEDUP_SAFETY_VERSION:
        return {
            "installed": True,
            "compatible": False,
            "source": "capability_manifest",
            "reason": "unsupported_verified_dedup_safety_version",
            "contract_version": cv_out,
            "verified_dedup_safety_version": vd_ver_out,
            "bridge_version": bridge_version,
        }
    for flag in ("suppression_enforcement", "final_send_fencing", "lineage_budget_preservation"):
        if vd.get(flag) is not True:
            return {
                "installed": True,
                "compatible": False,
                "source": "capability_manifest",
                "reason": f"disabled_{flag}",
                "contract_version": cv_out,
                "verified_dedup_safety_version": vd_ver_out,
                "bridge_version": bridge_version,
            }

    return {
        "installed": True,
        "compatible": True,
        "source": "capability_manifest",
        "reason": "ok",
        "contract_version": cv_out,
        "verified_dedup_safety_version": vd_ver_out,
        "bridge_version": bridge_version,
    }


def _read_hermes_version() -> Optional[str]:
    for dist_name in ("hermes-agent", "hermes"):
        try:
            ver = importlib.metadata.version(dist_name)
            if ver and not contains_secret(ver):
                return str(ver)
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    mod = sys.modules.get("hermes_constants")
    ver = getattr(mod, "VERSION", None) if mod is not None else None
    if isinstance(ver, str) and ver.strip() and not contains_secret(ver):
        return ver.strip()[:64]
    return None


def _inspect_config_health(home: Path, cfg: Mapping[str, Any]) -> Dict[str, Any]:
    cfg_path, cfg_missing = _safe_profile_file_status(home, "astakos_memory", "config.json")
    if cfg_path is None:
        cfg_status = "missing" if cfg_missing else "unsafe_path"
    else:
        try:
            parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_status = "present_valid" if isinstance(parsed, dict) else "invalid"
        except Exception:
            cfg_status = "invalid"

    links_path, links_missing = _safe_profile_file_status(home, "astakos_memory", "owner-links.json")
    link_channels: List[str] = []
    if links_path is None:
        links_status = "missing" if links_missing else "unsafe_path"
    else:
        try:
            raw_links = json.loads(links_path.read_text(encoding="utf-8"))
            if not isinstance(raw_links, dict):
                links_status = "invalid"
            else:
                valid = True
                for ch, mp in raw_links.items():
                    if ch not in _VALID_OWNER_LINK_CHANNELS or not isinstance(mp, dict):
                        valid = False
                        break
                    link_channels.append(str(ch))
                links_status = "present_valid" if valid else "invalid"
                if not valid:
                    link_channels = []
        except Exception:
            links_status = "invalid"

    raw_provider = str(cfg.get("curator_provider") or "openai-codex")
    raw_model = str(cfg.get("curator_model") or "gpt-6.2-sol")
    return {
        "curator_provider": "[REDACTED]" if contains_secret(raw_provider) else raw_provider,
        "curator_model": "[REDACTED]" if contains_secret(raw_model) else raw_model,
        "allow_fallback": _parse_bool_flag(cfg.get("allow_fallback"), False),
        "shared_owner_channels": _parse_bool_flag(cfg.get("shared_owner_channels"), False),
        "recall_tracing_enabled": _parse_bool_flag(cfg.get("recall_tracing_enabled"), False),
        "local_files_only": _parse_bool_flag(cfg.get("local_files_only"), False),
        "use_sqlite_vec": _parse_bool_flag(cfg.get("use_sqlite_vec"), False),
        "native_memory_mirror_enabled": _parse_bool_flag(cfg.get("native_memory_mirror_enabled"), True),
        "config_file_status": cfg_status,
        "owner_links_status": links_status,
        "owner_links_channels": sorted(link_channels),
    }


def _inspect_bridge_db(home: Path, *, bridge_installed: bool) -> Dict[str, Any]:
    db_path, missing = _safe_profile_file_status(home, "plugin-data", "astakos-followup-bridge", "bridge.db")
    if db_path is None:
        if missing:
            status = "db_missing" if bridge_installed else "not_installed"
            return {
                "installed": bridge_installed,
                "db_present": False,
                "db_status": status,
                "schema_version": None,
                "expected_schema_version": EXPECTED_BRIDGE_SCHEMA,
                "compatible": None,
            }
        return {
            "installed": bridge_installed,
            "db_present": False,
            "db_status": "unsafe_path",
            "schema_version": None,
            "expected_schema_version": EXPECTED_BRIDGE_SCHEMA,
            "compatible": False,
        }
    try:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=0.25)) as conn:
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA trusted_schema=OFF")
            row = conn.execute("SELECT value FROM cursor_meta WHERE key = 'schema_version'").fetchone()
        if row is None:
            return {
                "installed": bridge_installed,
                "db_present": True,
                "db_status": "schema_mismatch",
                "schema_version": None,
                "expected_schema_version": EXPECTED_BRIDGE_SCHEMA,
                "compatible": False,
            }
        raw_ver = str(row[0])
        try:
            ver: Optional[int] = int(raw_ver)
        except ValueError:
            ver = None
        compat = ver == EXPECTED_BRIDGE_SCHEMA
        return {
            "installed": bridge_installed,
            "db_present": True,
            "db_status": "ok" if compat else "schema_mismatch",
            "schema_version": ver if ver is not None else raw_ver[:16],
            "expected_schema_version": EXPECTED_BRIDGE_SCHEMA,
            "compatible": compat,
        }
    except Exception:
        return {
            "installed": bridge_installed,
            "db_present": True,
            "db_status": "unreadable",
            "schema_version": None,
            "expected_schema_version": EXPECTED_BRIDGE_SCHEMA,
            "compatible": False,
        }


def _read_explorer_info(explorer_dir: Optional[Path]) -> Dict[str, Any]:
    raw_dir = explorer_dir
    if raw_dir is None:
        env_dir = os.environ.get("ASTAKOS_EXPLORER_REPO", "").strip()
        if env_dir:
            raw_dir = Path(env_dir)
    detected = False
    version: Optional[str] = None
    if raw_dir is not None:
        try:
            resolved = raw_dir.expanduser().resolve()
            srv = resolved / "server.py"
            br = resolved / "bridge_reader.py"
            if srv.is_file() and br.is_file() and not srv.is_symlink() and not br.is_symlink():
                detected = True
                changelog = resolved / "CHANGELOG.md"
                if changelog.is_file() and not changelog.is_symlink():
                    text = changelog.read_text(encoding="utf-8", errors="ignore")
                    m = re.search(r"^##\s+\[?v?([0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.]+)?)\]?", text, re.MULTILINE)
                    if m and not contains_secret(m.group(1)):
                        version = m.group(1)
        except OSError:
            detected = False
    return {
        "detected": detected,
        "version": version,
        "schema_contract": {
            "memory": EXPECTED_MEMORY_SCHEMA,
            "bridge": EXPECTED_BRIDGE_SCHEMA,
        },
    }


def _read_standalone_store_diagnostics(home: Path, *, now: Optional[datetime] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Read minimal memory diagnostics directly in read-only mode when no live AstakosStore exists."""
    db_path, missing = _safe_profile_file_status(home, "astakos_memory", "astakos_memory.db")
    if db_path is None:
        return (
            {
                "schema_version": None,
                "sqlite_quick_check": "missing" if missing else "unsafe_path",
                "secure_delete": None,
                "pending_cleanup": None,
                "vector_backend": None,
                "ambiguity_resolver": empty_ambiguity_telemetry(),
                "curator_recovery": None,
                "embedder_cache": None,
            },
            {"counters": {}, "scope_versions": {"memory": "", "user": ""}},
        )
    try:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=0.5)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA trusted_schema=OFF")
            meta = dict(conn.execute("SELECT key, value FROM schema_meta").fetchall())
            qc = conn.execute("PRAGMA quick_check").fetchone()[0]
            try:
                sv: Any = int(meta.get("schema_version") or 0) or None
            except ValueError:
                sv = str(meta.get("schema_version") or "")[:16]
            try:
                tgt_seq = int(meta.get("embed_cache_cleanup_target_seq") or 0)
                done_seq = int(meta.get("embed_cache_cleanup_done_seq") or 0)
                pending_cleanup: Optional[bool] = tgt_seq > done_seq
            except ValueError:
                pending_cleanup = None
            has_q = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='curator_recovery_queue'"
            ).fetchone() is not None
            pending_q = 0
            in_flight_q = 0
            if has_q:
                q_counts = dict(conn.execute(
                    "SELECT status, COUNT(*) FROM curator_recovery_queue GROUP BY status"
                ).fetchall())
                pending_q = int(q_counts.get("pending", 0))
                in_flight_q = int(q_counts.get("in_flight", 0))
            now_dt = (
                now.astimezone(timezone.utc)
                if (now is not None and now.tzinfo is not None)
                else (now.astimezone().astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc))
            )
            backoff_raw = str(meta.get("recovery_backoff_until") or "").strip()
            backoff_dt = parse_iso_utc(backoff_raw) if backoff_raw else None
            backoff_active = bool(backoff_dt is not None and backoff_dt > now_dt)
            raw_amb = str(meta.get("ambiguity_resolver_telemetry_json") or "").strip()
            amb_tel = empty_ambiguity_telemetry()
            if raw_amb:
                try:
                    parsed_amb = json.loads(raw_amb)
                    if isinstance(parsed_amb, dict):
                        amb_tel = {**amb_tel, **parsed_amb}
                except (ValueError, TypeError):
                    pass
            has_flr = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='followup_lifecycle_reviews'"
            ).fetchone() is not None
            fl_disp_counts: Dict[str, int] = {}
            fl_suppressed = 0
            fl_bridge_unavail = 0
            fl_dup_cands = 0
            if has_flr:
                for row in conn.execute(
                    "SELECT disposition, bridge_state, notification_suppressed, duplicate_peer_id "
                    "FROM followup_lifecycle_reviews"
                ).fetchall():
                    d = str(row["disposition"] or "")
                    fl_disp_counts[d] = fl_disp_counts.get(d, 0) + 1
                    if int(row["notification_suppressed"] or 0):
                        fl_suppressed += 1
                    if str(row["bridge_state"] or "") == "bridge_unavailable":
                        fl_bridge_unavail += 1
                    if row["duplicate_peer_id"]:
                        fl_dup_cands += 1

            def _parse_meta_dict(key: str) -> Dict[str, Any]:
                raw_val = str(meta.get(key) or "").strip()
                if not raw_val:
                    return {}
                try:
                    parsed = json.loads(raw_val)
                    return parsed if isinstance(parsed, dict) else {}
                except (ValueError, TypeError):
                    return {}

            followup_lifecycle_standalone: Dict[str, Any] = {
                "review_dispositions": fl_disp_counts,
                "notifications_suppressed": fl_suppressed,
                "bridge_unavailable": fl_bridge_unavail,
                "duplicate_candidate": fl_dup_cands,
                "watermark": {
                    "last_run_at": str(meta.get("lifecycle_review_last_run_at") or ""),
                    "next_due_at": str(meta.get("lifecycle_review_next_due_at") or ""),
                    "cursor_active": bool(str(meta.get("lifecycle_review_cursor_id") or "")),
                },
                "review_telemetry": _parse_meta_dict("lifecycle_review_telemetry_json"),
                "dedup_telemetry": _parse_meta_dict("lifecycle_dedup_telemetry_json"),
            }
            base = {
                "schema_version": sv,
                "sqlite_quick_check": str(qc),
                "secure_delete": None,
                "pending_cleanup": pending_cleanup,
                "vector_backend": None,
                "ambiguity_resolver": amb_tel,
                "followup_lifecycle": followup_lifecycle_standalone,
                "curator_recovery": {
                    "pending": pending_q,
                    "in_flight": in_flight_q,
                    "recovered": int(meta.get("recovery_recovered_count") or 0),
                    "expired": int(meta.get("recovery_expired_count") or 0),
                    "rejected": int(meta.get("recovery_rejected_count") or 0),
                    "backoff_active": backoff_active,
                    "consecutive_failures": int(meta.get("recovery_consecutive_failures") or 0),
                },
                "embedder_cache": None,
            }
            native = {
                "counters": {
                    k: int(meta.get(f"native_mirror_{k}") or 0)
                    for k in (
                        "added", "replaced", "removed", "skipped_origin",
                        "skipped_authz", "skipped_privacy", "skipped_dedup_or_revoked",
                        "skipped_unmatched",
                    )
                },
                "scope_versions": {
                    "memory": str(meta.get("native_mirror_scope_memory") or ""),
                    "user": str(meta.get("native_mirror_scope_user") or ""),
                },
            }
            return base, native
    except Exception:
        return (
            {
                "schema_version": None,
                "sqlite_quick_check": "unreadable",
                "secure_delete": None,
                "pending_cleanup": None,
                "vector_backend": None,
                "ambiguity_resolver": empty_ambiguity_telemetry(),
                "curator_recovery": None,
                "embedder_cache": None,
            },
            {"counters": {}, "scope_versions": {"memory": "", "user": ""}},
        )


def collect_unified_diagnostics(
    *,
    store: Optional[AstakosStore] = None,
    ctx: Optional[AccessContext] = None,
    hermes_home: Optional[Path] = None,
    provider_config: Optional[Mapping[str, Any]] = None,
    hermes_host_present: Optional[bool] = None,
    explorer_dir: Optional[Path] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Build a unified, read-only, zero-PII health snapshot reusing ``store.get_diagnostics()``."""
    cfg = dict(provider_config or {})
    if hermes_home is not None:
        home = Path(hermes_home)
    elif store is not None:
        home = store.db_path.parent.parent
    else:
        raw_home = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
        home = Path(raw_home)

    if store is not None:
        base = store.get_diagnostics(ctx=ctx, now=now)
        native_stats = store.get_native_mirror_stats()
        followup_lifecycle = store.get_followup_lifecycle_counts(ctx=ctx)
        db_path: Optional[Path] = store.db_path
        emb_model = str(getattr(store.embedder, "model_name", DEFAULT_MODEL))
        emb_dim = getattr(store.embedder, "dim", None)
    else:
        base, native_stats = _read_standalone_store_diagnostics(home, now=now)
        followup_lifecycle = base.get("followup_lifecycle")
        db_path, _ = _safe_profile_file_status(home, "astakos_memory", "astakos_memory.db")
        emb_model = str(cfg.get("model_name") or DEFAULT_MODEL)
        emb_dim = None

    if db_path is not None and db_path.exists() and not db_path.is_symlink():
        db_exists = True
        try:
            db_size_bytes: Optional[int] = int(db_path.stat().st_size)
        except OSError:
            db_size_bytes = None
    else:
        db_exists = False
        db_size_bytes = None

    mem_loaded = _read_package_manifest_version()
    mem_installed_flag, mem_installed_ver, mem_installed_status = _read_installed_plugin_version(home, "astakos-memory")
    mem_ver_match: Optional[bool] = (
        (mem_loaded == mem_installed_ver) if (mem_loaded and mem_installed_ver) else None
    )

    bridge_installed, bridge_installed_ver, _ = _read_installed_plugin_version(home, "astakos-followup-bridge")
    bridge_mod = sys.modules.get("astakos_followup_bridge")
    bridge_loaded_ver = getattr(bridge_mod, "__version__", None) if bridge_mod is not None else None
    if bridge_loaded_ver is not None and (not isinstance(bridge_loaded_ver, str) or contains_secret(bridge_loaded_ver)):
        bridge_loaded_ver = None

    explorer_info = _read_explorer_info(explorer_dir)
    bridge_info = _inspect_bridge_db(home, bridge_installed=bridge_installed)
    bridge_caps = inspect_bridge_capabilities(home)
    bridge_info["capability_negotiation"] = bridge_caps
    cfg_health = _inspect_config_health(home, cfg)

    mem_md_path, mem_md_missing = _safe_profile_file_status(home, "memories", "MEMORY.md")
    user_md_path, user_md_missing = _safe_profile_file_status(home, "memories", "USER.md")

    mem_schema = base.get("schema_version")
    mem_schema_ok = mem_schema == EXPECTED_MEMORY_SCHEMA
    bridge_compat = bridge_info.get("compatible")

    fastembed_installed = importlib.util.find_spec("fastembed") is not None
    runtime_loaded = any(key[0] == emb_model for key in _SHARED_MODEL_POOL.keys())

    warnings: List[str] = []
    incompatible = False
    if not mem_schema_ok:
        incompatible = True
        warnings.append("memory_schema_mismatch")
    qc_val = base.get("sqlite_quick_check")
    if qc_val != "ok":
        if qc_val not in {"missing", "unsafe_path", "unreadable"}:
            qc_val = "corrupt"
        incompatible = True
        warnings.append(f"memory_db_check:{qc_val}")
    if base.get("pending_cleanup") is True:
        warnings.append("embed_cache_cleanup_pending")
    if mem_ver_match is False:
        warnings.append("memory_version_mismatch")
    if bridge_compat is False:
        incompatible = True
        warnings.append(f"bridge_incompatible:{bridge_info.get('db_status')}")
    if cfg_health["config_file_status"] in {"invalid", "unsafe_path"}:
        warnings.append(f"config_file:{cfg_health['config_file_status']}")
    if cfg_health["owner_links_status"] in {"invalid", "unsafe_path"}:
        warnings.append(f"owner_links:{cfg_health['owner_links_status']}")
    rec_block = base.get("curator_recovery") or {}
    if rec_block.get("backoff_active"):
        warnings.append("curator_recovery_backoff_active")
    if int(rec_block.get("pending") or 0) > 0:
        warnings.append("curator_recovery_pending_items")
    if not fastembed_installed and not runtime_loaded:
        warnings.append("fastembed_not_installed")

    overall_status = "incompatible" if incompatible else ("degraded" if warnings else "healthy")

    out = dict(base)
    out["ecosystem"] = {
        "overall_status": overall_status,
        "warnings": warnings,
        "versions": {
            "memory_loaded": mem_loaded,
            "memory_installed": mem_installed_ver,
            "memory_installed_status": mem_installed_status if mem_installed_flag or mem_installed_status != "present" else "missing",
            "memory_version_match": mem_ver_match,
            "bridge_installed": bridge_installed_ver,
            "bridge_loaded": bridge_loaded_ver,
            "explorer_detected": explorer_info["detected"],
            "explorer_version": explorer_info["version"],
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "hermes_host_present": bool(hermes_host_present) if hermes_host_present is not None else ("agent.memory_provider" in sys.modules),
            "hermes_version": _read_hermes_version(),
        },
        "memory_health": {
            "schema_version": mem_schema,
            "expected_schema_version": EXPECTED_MEMORY_SCHEMA,
            "sqlite_quick_check": qc_val,
            "secure_delete": base.get("secure_delete"),
            "pending_cleanup": base.get("pending_cleanup"),
            "vector_backend": base.get("vector_backend"),
            "db_exists": db_exists,
            "db_size_bytes": db_size_bytes,
        },
        "embeddings": {
            "model_name": emb_model,
            "dim": emb_dim,
            "fastembed_installed": fastembed_installed,
            "runtime_loaded": runtime_loaded,
            "local_files_only": bool(cfg_health["local_files_only"]),
            "cache_stats": base.get("embedder_cache"),
        },
        "curator_recovery": rec_block,
        "ambiguity_resolver": base.get("ambiguity_resolver") or empty_ambiguity_telemetry(),
        "followup_lifecycle": followup_lifecycle,
        "native_memory_integration": {
            "mirror_enabled": bool(cfg_health["native_memory_mirror_enabled"]),
            "sdk_hook_supported": True,
            "counters": native_stats["counters"],
            "scope_versions": native_stats["scope_versions"],
            "builtin_files_present": {
                "memory_md": (mem_md_path is not None) if mem_md_path is not None or mem_md_missing else None,
                "user_md": (user_md_path is not None) if user_md_path is not None or user_md_missing else None,
            },
        },
        "compatibility": {
            "memory_schema_version": mem_schema,
            "expected_memory_schema": EXPECTED_MEMORY_SCHEMA,
            "bridge": bridge_info,
            "explorer": {
                "expected_memory_schema": EXPECTED_MEMORY_SCHEMA,
                "expected_bridge_schema": EXPECTED_BRIDGE_SCHEMA,
                "memory_compatible": mem_schema_ok,
                "bridge_compatible": bridge_compat,
            },
        },
        "configuration_health": cfg_health,
    }
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only unified diagnostics for the Astakos ecosystem.")
    default_home = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
    parser.add_argument("--hermes-home", default=default_home, help="Target Hermes home directory.")
    parser.add_argument("--explorer-dir", default=None, help="Optional path to astakos-memory-explorer repo.")
    args = parser.parse_args(argv)

    home = Path(args.hermes_home).expanduser()
    cfg_path, _ = _safe_profile_file_status(home, "astakos_memory", "config.json")
    cfg: Dict[str, Any] = {}
    if cfg_path is not None:
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg = loaded
        except Exception:
            cfg = {}
    exp_dir = Path(args.explorer_dir).expanduser() if args.explorer_dir else None
    report = collect_unified_diagnostics(
        hermes_home=home,
        provider_config=cfg,
        explorer_dir=exp_dir,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 2 if report["ecosystem"]["overall_status"] == "incompatible" else 0


if __name__ == "__main__":
    raise SystemExit(main())
