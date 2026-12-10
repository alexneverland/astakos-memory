"""Portable, read-only selective migration tool for Hermes Markdown & optional legacy SQLite sources."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional, Set, Tuple

from .authz import AccessContext, canonical_profile_id
from .embedder import DEFAULT_MODEL, FastEmbedMultilingualEmbedder
from .store import AstakosStore
from .text_norm import contains_secret, extract_comparison_signals, fold_greek

_RAW_CHAT_PREFIX_RE = re.compile(r"^\s*\[(?:USER|ASSISTANT|SYSTEM)\]", re.I)
_PREF_RE = re.compile(r"\b(?:προτιμ\w*|μου\s+αρεσ\w*|δεν\s+θελω|prefer|favorite|like|dislike)\b", re.I)
_DECISION_RE = re.compile(r"\b(?:αποφασ\w*|συμφων\w*|επιλεχθ\w*|decided|chosen|agreed|rule)\b", re.I)
_EVENT_RE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b|\b(?:συνεβη|πηγε|ταξιδ\w*|συναντησ\w*|visited|happened|went)\b", re.I)
_COMPOUND_CUE_RE = re.compile(r"(?:\.|;|,\s*(?:και|and|επισησ|επίσης|also)\b)", re.I)


@dataclass
class SourceRecord:
    source_kind: str
    provenance_ref: str
    content: str
    category: str = ""
    entity: str = ""
    date: str = ""
    importance: float = 0.75
    confidence: float = 0.85
    verification_state: str = ""
    relation_type: str = ""
    visibility: str = "global"
    is_historical: bool = False


@dataclass
class MigrationReport:
    source_records: int = 0
    accepted_candidates: int = 0
    inserted_count: int = 0
    rejected_secret: int = 0
    rejected_noise_or_transcript: int = 0
    excluded_session_or_reflection: int = 0
    duplicate: int = 0
    historical: int = 0
    conflicting: int = 0
    requires_manual_review: int = 0
    compound_candidates: int = 0
    by_source: Dict[str, Dict[str, int]] = field(default_factory=dict)
    batch_id: str = ""
    target_profile_id: str = ""
    dry_run: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "dry_run": self.dry_run,
            "target_profile_id": self.target_profile_id,
            "source_records": self.source_records,
            "accepted_candidates": self.accepted_candidates,
            "inserted_count": self.inserted_count,
            "rejected_secret": self.rejected_secret,
            "rejected_noise_or_transcript": self.rejected_noise_or_transcript,
            "excluded_session_or_reflection": self.excluded_session_or_reflection,
            "duplicate": self.duplicate,
            "historical": self.historical,
            "conflicting": self.conflicting,
            "requires_manual_review": self.requires_manual_review,
            "compound_candidates": self.compound_candidates,
            "by_source": self.by_source,
        }


def classify_memory_type(text: str, *, relation_type: str = "", category: str = "") -> str:
    rel = (relation_type or "").strip().lower()
    cat = (category or "").strip().lower()
    if rel in {"temporary_state", "follow_up"} or _EVENT_RE.search(text):
        return "event"
    if _PREF_RE.search(text):
        return "preference"
    if _DECISION_RE.search(text) or cat == "lesson":
        return "decision"
    return "fact"


def is_raw_conversation_noise(text: str) -> bool:
    s = " ".join((text or "").split())
    if len(s) < 12:
        return True
    return bool(_RAW_CHAT_PREFIX_RE.match(s))


def looks_compound_record(text: str) -> bool:
    """Detect multi-clause facts that should be considered for atomic normalization."""
    clean = " ".join((text or "").split())
    if len(clean) >= 180:
        return True
    parts = [p for p in _COMPOUND_CUE_RE.split(clean) if len(p.strip()) >= 12]
    return len(parts) >= 2


def extract_profile_facts_ro(db_path: Path) -> List[SourceRecord]:
    """Read profile_facts read-only from an Astakos v2 profile SQLite database."""
    if not db_path.exists():
        return []
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT id, category, fact, date, metadata_json FROM profile_facts ORDER BY id ASC"
        ).fetchall()
        out: List[SourceRecord] = []
        for r in rows:
            meta: Dict[str, Any] = {}
            try:
                meta = json.loads(r["metadata_json"] or "{}")
            except Exception:
                meta = {}
            cat = str(r["category"] or "")
            rel = str(meta.get("relation_type") or "")
            status = str(meta.get("status") or "").lower()
            hist = status in {"superseded", "archived", "past", "old"} or rel == "historical"
            conf = float(meta.get("confidence", 0.85))
            vstate = str(meta.get("verification_state") or "uncertain").lower()
            vis = str(meta.get("visibility") or "global").lower()
            if vis not in {"global", "session", "user_private"}:
                vis = "global"
            out.append(
                SourceRecord(
                    source_kind="legacy_profile_facts",
                    provenance_ref=f"profile_facts:{r['id']}",
                    content=str(r["fact"] or ""),
                    category=cat,
                    entity=str(meta.get("entity") or ""),
                    date=str(r["date"] or ""),
                    importance=float(meta.get("importance", 0.85 if cat in {"family", "projects", "work"} else 0.7)),
                    confidence=conf,
                    verification_state=vstate,
                    relation_type=rel,
                    visibility=vis,
                    is_historical=hist,
                )
            )
        return out
    finally:
        conn.close()


def extract_chroma_long_term_ro(
    db_path: Path,
    *,
    collection_name: str = "astakos_long_term",
    exclude_categories: Tuple[str, ...] = ("session", "reflection"),
) -> Tuple[List[SourceRecord], int]:
    """Read a legacy Chroma SQLite store directly via mode=ro (no chromadb required)."""
    if not db_path.exists():
        return [], 0
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        col_row = conn.execute("SELECT id FROM collections WHERE name = ?", (collection_name,)).fetchone()
        if not col_row:
            return [], 0
        seg_rows = conn.execute("SELECT id FROM segments WHERE collection = ?", (col_row["id"],)).fetchall()
        seg_ids = [r["id"] for r in seg_rows]
        if not seg_ids:
            return [], 0
        ph = ",".join("?" for _ in seg_ids)
        emb_rows = conn.execute(
            f"SELECT id, embedding_id FROM embeddings WHERE segment_id IN ({ph}) ORDER BY id ASC",
            tuple(seg_ids),
        ).fetchall()
        id_map = {r["id"]: str(r["embedding_id"]) for r in emb_rows}
        if not id_map:
            return [], 0

        meta_rows = conn.execute(
            "SELECT id, key, string_value, int_value, float_value, bool_value FROM embedding_metadata ORDER BY id ASC"
        ).fetchall()
        meta_by_id: Dict[int, Dict[str, Any]] = {}
        for m in meta_rows:
            mid = m["id"]
            if mid not in id_map:
                continue
            val = (
                m["string_value"]
                if m["string_value"] is not None
                else (m["float_value"] if m["float_value"] is not None else (m["int_value"] if m["int_value"] is not None else m["bool_value"]))
            )
            meta_by_id.setdefault(mid, {})[str(m["key"])] = val

        out: List[SourceRecord] = []
        excluded_count = 0
        excl_set = {c.lower() for c in exclude_categories}
        for mid, emb_id in id_map.items():
            meta = meta_by_id.get(mid, {})
            doc = str(meta.get("chroma:document") or "").strip()
            cat = str(meta.get("category") or "").strip().lower()
            if cat in excl_set:
                excluded_count += 1
                continue
            rel = str(meta.get("relation_type") or "").strip().lower()
            tscope = str(meta.get("time_scope") or "").strip().lower()
            st = str(meta.get("status") or "").strip().lower()
            is_hist = st in {"superseded", "archived", "done"} or tscope == "past"
            raw_imp = meta.get("importance")
            imp = float(raw_imp) if isinstance(raw_imp, (int, float)) else 0.75
            raw_conf = meta.get("confidence")
            conf = float(raw_conf) if isinstance(raw_conf, (int, float)) else 0.75
            vstate = "uncertain"
            entities = str(meta.get("entities") or "").strip()
            out.append(
                SourceRecord(
                    source_kind="legacy_chroma_long_term",
                    provenance_ref=f"chroma:{collection_name}:{emb_id}",
                    content=doc,
                    category=cat,
                    entity=entities.split(",")[0].strip() if entities else "",
                    date=str(meta.get("date") or ""),
                    importance=max(0.1, min(1.0, imp)),
                    confidence=max(0.1, min(1.0, conf)),
                    verification_state=vstate,
                    relation_type=rel,
                    visibility="global",
                    is_historical=is_hist,
                )
            )
        return out, excluded_count
    finally:
        conn.close()


def extract_markdown_memory_ro(md_path: Path, *, source_label: str) -> List[SourceRecord]:
    """Read MEMORY.md / USER.md lines read-only without copying headers or secrets."""
    if not md_path.exists():
        return []
    text = md_path.read_text(encoding="utf-8", errors="ignore")
    out: List[SourceRecord] = []
    chunks = text.split("§") if "§" in text else text.splitlines()
    for idx, chunk in enumerate(chunks, start=1):
        clean = " ".join(line.strip().lstrip("-*# ").strip() for line in chunk.splitlines() if line.strip())
        if len(clean) < 12 or clean.startswith("<!--"):
            continue
        digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:12]
        out.append(
            SourceRecord(
                source_kind=source_label,
                provenance_ref=f"{source_label}:{idx}:{digest}",
                content=clean,
                category="hermes_curated_md",
                importance=0.9,
                confidence=0.9,
                verification_state="uncertain",
                visibility="global",
            )
        )
    return out


def _assert_not_live_hermes_target(target_db: Path, *, protected_hermes_home: Optional[Path] = None) -> None:
    if protected_hermes_home is None:
        return
    resolved = target_db.resolve()
    prot = protected_hermes_home.resolve()
    try:
        if resolved.is_relative_to(prot):
            raise PermissionError(f"Refusing to write inside protected Hermes directory: {resolved}")
    except AttributeError:
        if str(resolved).lower().startswith(str(prot).lower()):
            raise PermissionError(f"Refusing to write inside protected Hermes directory: {resolved}")


def run_migration(
    sources: List[SourceRecord],
    *,
    excluded_prefilter: int = 0,
    target_store: Optional[AstakosStore] = None,
    ctx: Optional[AccessContext] = None,
    dry_run: bool = True,
    preserve_historical: bool = True,
) -> MigrationReport:
    """Evaluate dedup, conflicts, secrets, confidence, and compound candidates; optionally insert."""
    batch_id = f"mig_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    report = MigrationReport(
        batch_id=batch_id,
        dry_run=dry_run,
        target_profile_id=ctx.profile_id if ctx else "",
        excluded_session_or_reflection=excluded_prefilter,
    )

    seen_folded: Dict[str, SourceRecord] = {}
    seen_provenance: Set[str] = set()
    slot_signatures: Dict[Tuple[str, str], Set[frozenset[str]]] = {}

    if target_store is not None and ctx is not None:
        # Check ALL authorized active + historical rows for true idempotency across batches
        existing_rows = target_store.history(ctx=ctx, limit=50000, restrict_channel=False)
        for ex in existing_rows:
            seen_folded[ex["content_folded"]] = SourceRecord(
                source_kind="existing_target",
                provenance_ref=ex.get("provenance_ref") or "",
                content=ex["content"],
            )
            if ex.get("provenance_ref"):
                seen_provenance.add(str(ex["provenance_ref"]))

    accepted_items: List[Tuple[SourceRecord, str, str, Tuple[str, str], frozenset[str]]] = []
    deferred_signatures: Dict[Tuple[str, str], Set[frozenset[str]]] = {}

    for rec in sources:
        report.source_records += 1
        bucket = report.by_source.setdefault(
            rec.source_kind,
            {
                "total": 0, "accepted_candidates": 0, "inserted": 0, "duplicate": 0,
                "historical": 0, "conflicting": 0, "rejected": 0, "manual_review": 0, "compound": 0,
            },
        )
        bucket["total"] += 1

        clean = " ".join((rec.content or "").split())
        if contains_secret(clean):
            report.rejected_secret += 1
            bucket["rejected"] += 1
            continue
        if is_raw_conversation_noise(clean):
            report.rejected_noise_or_transcript += 1
            bucket["rejected"] += 1
            continue
        if rec.provenance_ref in seen_provenance:
            report.duplicate += 1
            bucket["duplicate"] += 1
            continue

        folded = fold_greek(clean)
        if folded in seen_folded:
            report.duplicate += 1
            bucket["duplicate"] += 1
            continue

        if rec.confidence < 0.65:
            report.requires_manual_review += 1
            bucket["manual_review"] += 1
            continue

        if rec.is_historical:
            report.historical += 1
            bucket["historical"] += 1
            if not preserve_historical:
                continue

        # Conflict check on identical entity+category numeric/weekday/negation signals
        sigs = extract_comparison_signals(clean)
        sig_key = (fold_greek(rec.entity), rec.category)
        sig_val = frozenset(sigs["numbers"] | sigs["weekdays"] | ({f"neg:{sigs['negated']}"}))
        seen_folded[folded] = rec
        seen_provenance.add(rec.provenance_ref)
        if looks_compound_record(clean):
            report.compound_candidates += 1
            report.requires_manual_review += 1
            bucket["compound"] += 1
            bucket["manual_review"] += 1
            if rec.entity:
                deferred_signatures.setdefault(sig_key, set()).add(sig_val)
            continue
        if rec.entity and sig_key in slot_signatures and sig_val not in slot_signatures[sig_key]:
            report.conflicting += 1
            report.requires_manual_review += 1
            bucket["conflicting"] += 1
            bucket["manual_review"] += 1
            continue
        slot_signatures.setdefault(sig_key, set()).add(sig_val)
        mtype = classify_memory_type(clean, relation_type=rec.relation_type, category=rec.category)
        accepted_items.append((rec, clean, mtype, sig_key, sig_val))

    # Deferred compound rows can still hold conflicting evidence. Resolve this after
    # collecting both sources so the result does not depend on their input order.
    insertable = []
    for rec, clean, mtype, sig_key, sig_val in accepted_items:
        bucket = report.by_source[rec.source_kind]
        if deferred_signatures.get(sig_key, set()) - {sig_val}:
            report.conflicting += 1
            report.requires_manual_review += 1
            bucket["conflicting"] += 1
            bucket["manual_review"] += 1
            continue
        insertable.append((rec, clean, mtype))
        report.accepted_candidates += 1
        bucket["accepted_candidates"] += 1

    if not dry_run and target_store is not None and ctx is not None:
        now_past = datetime.now(timezone.utc) - timedelta(seconds=5)
        for rec, clean, mtype in insertable:
            vstate = (
                rec.verification_state
                if rec.verification_state in {"user_confirmed", "assistant_inferred"}
                else "uncertain"
            )
            res = target_store.add_fact(
                clean,
                ctx=ctx,
                entity=rec.entity,
                domain=rec.category,
                structured_value={
                    "migration_batch_id": batch_id,
                    "source_date": rec.date,
                },
                memory_type=mtype,
                visibility="global" if rec.visibility == "global" else "session",
                importance=rec.importance,
                confidence=rec.confidence,
                verification_state=vstate,
                provenance_source=rec.source_kind,
                # Keep original stable source ID strictly separate from batch_id!
                provenance_ref=rec.provenance_ref,
                valid_until=now_past.isoformat() if rec.is_historical else None,
                relation_type=rec.relation_type,
                source="migration",
            )
            if res.get("status") == "added":
                report.inserted_count += 1
                report.by_source[rec.source_kind]["inserted"] += 1

    return report


def rollback_migration_batch(store: AstakosStore, batch_id: str, *, ctx: AccessContext) -> int:
    """Forget/retire all facts imported in a specific migration batch_id without affecting prior memories."""
    rows = store.history(ctx=ctx, limit=50000, restrict_channel=False)
    removed = 0
    for r in rows:
        if r.get("status") != "active":
            continue
        sv = r.get("structured_value") or {}
        if sv.get("migration_batch_id") == batch_id:
            if store.forget_fact(r["id"], ctx=ctx, reason=f"rollback:{batch_id}", source="migration_rollback"):
                removed += 1
    return removed


def main() -> int:
    default_home = Path(os.environ["HERMES_HOME"]) if os.environ.get("HERMES_HOME") else (Path.home() / ".hermes")
    parser = argparse.ArgumentParser(description="Portable, read-only selective migration tool for astakos-memory.")
    parser.add_argument("--apply", action="store_true", help="Apply migration to target_db (default is dry-run).")
    parser.add_argument("--target-db", type=Path, help="Destination SQLite DB path (required with --apply).")
    parser.add_argument("--target-hermes-home", type=Path, help="Canonical Hermes home path for profile_id binding.")
    parser.add_argument("--allow-live-target", action="store_true", help="Explicit override required to write inside HERMES_HOME.")
    parser.add_argument("--profile-db", type=Path, help="Optional legacy astakos_profile.db path.")
    parser.add_argument("--chroma-db", type=Path, help="Optional legacy chroma.sqlite3 path.")
    parser.add_argument("--memory-md", type=Path, default=default_home / "memories" / "MEMORY.md")
    parser.add_argument("--user-md", type=Path, default=default_home / "memories" / "USER.md")
    parser.add_argument("--cache-dir", type=Path, default=default_home / "cache" / "fastembed")
    parser.add_argument("--report-out", type=Path)
    args = parser.parse_args()

    prof_records = extract_profile_facts_ro(args.profile_db) if args.profile_db else []
    chroma_records, excluded_cnt = extract_chroma_long_term_ro(args.chroma_db) if args.chroma_db else ([], 0)
    md_records = extract_markdown_memory_ro(args.memory_md, source_label="hermes_MEMORY_md") if args.memory_md else []
    md_records += extract_markdown_memory_ro(args.user_md, source_label="hermes_USER_md") if args.user_md else []
    all_records = md_records + prof_records + chroma_records

    store: Optional[AstakosStore] = None
    ctx: Optional[AccessContext] = None
    try:
        target_home = args.target_hermes_home or (args.target_db.parent.parent if args.target_db else default_home)
        prof_id = canonical_profile_id(target_home)
        ctx = AccessContext(profile_id=prof_id)
        if args.apply:
            if not args.target_db:
                raise SystemExit("--target-db is required when --apply is set")
            if not args.allow_live_target:
                _assert_not_live_hermes_target(args.target_db, protected_hermes_home=default_home)
            embedder = FastEmbedMultilingualEmbedder(
                model_name=DEFAULT_MODEL,
                cache_dir=args.cache_dir,
                cache_db_path=args.target_db.parent / "embeddings_cache.db",
                local_files_only=True,
            )
            store = AstakosStore(args.target_db, embedder, profile_id=prof_id)
        report = run_migration(
            all_records,
            excluded_prefilter=excluded_cnt,
            target_store=store,
            ctx=ctx,
            dry_run=not args.apply,
        )
        payload = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
        if args.report_out:
            args.report_out.parent.mkdir(parents=True, exist_ok=True)
            args.report_out.write_text(payload, encoding="utf-8")
        print(payload)
        return 0
    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    raise SystemExit(main())
