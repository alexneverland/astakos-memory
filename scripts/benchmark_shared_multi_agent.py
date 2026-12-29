"""Deterministic benchmark for Astakos Memory Phase 3.4 (Shared Multi-Agent Memory).

Compares baseline (isolated/provider-less subagents) against Phase 3.4 shared read-only
delegation across retrieval accuracy, unauthorized access, duplicate writes, context size,
estimated tokens (~chars/4), latency p50/p95, tracemalloc peak memory (4 workers), and
additional LLM calls (must remain 0).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astakos_memory import AstakosMemoryProvider
from astakos_memory.delegation import on_delegation_pre_tool_call


class _BenchEmbedder:
    model_name = "bench-phase34-embed"
    dim = 64

    def _encode(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in (text or "").lower().split():
            d = hashlib.sha256(tok.encode("utf-8")).digest()
            v[d[0] % self.dim] += 1.0 if d[1] % 2 == 0 else -1.0
        n = float(np.linalg.norm(v))
        if n <= 1e-12:
            v[0] = 1.0
            n = 1.0
        return (v / n).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode(text)

    def embed_documents(self, texts):
        return [self._encode(t) for t in texts]

    def cache_stats(self):
        return {"hits": 0, "misses": 0}

    def close(self) -> None:
        pass


def _pct(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def run_benchmark() -> Dict[str, object]:
    facts = [
        ("Ο εκτυπωτής γραφείου είναι ο HP LaserJet Pro", "HP"),
        ("To server Neverland trexei Windows me RTX 3060 Ti", "RTX"),
        ("Backup storage uses RAID1 NVMe drives", "RAID1"),
        ("Alex prefers dark roast coffee in the morning", "coffee"),
        ("Project Helios staging endpoint runs on port 8443", "8443"),
        ("Η ετήσια συνάντηση γίνεται κάθε Οκτώβριο στην Αθήνα", "Οκτώβριο"),
    ]
    queries = [
        ("εκτυπωτής γραφείου", "HP"),
        ("Neverland RTX 3060", "RTX"),
        ("Backup storage NVMe", "RAID1"),
        ("dark roast coffee", "coffee"),
        ("Helios port 8443", "8443"),
        ("συνάντηση Οκτώβριο Αθήνα", "Οκτώβριο"),
    ]

    emb = _BenchEmbedder()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["HERMES_HOME"] = tmp
        llm_calls = 0

        def counting_llm(_s: str, _u: str) -> str:
            nonlocal llm_calls
            llm_calls += 1
            return json.dumps({"ops": []})

        parent = AstakosMemoryProvider()
        parent.initialize(
            "bench-parent",
            hermes_home=tmp,
            platform="desktop",
            gateway_session_key="agent:main:local:dm:owner",
            user_id="owner-1",
            embedder=emb,
            local_files_only=True,
            llm_fn=counting_llm,
        )
        parent.on_turn_start(1, "bench", session_id="bench-parent", author_id="owner-1")
        for text, _marker in facts:
            parent.handle_tool_call("astakos_remember", {"content": text, "visibility": "user_private"})

        # Candidate: 4 workers reusing parent store/embedder
        tracemalloc.start()
        children: List[AstakosMemoryProvider] = []
        for i in range(4):
            c = AstakosMemoryProvider()
            c.initialize(
                f"bench-child-{i}",
                hermes_home=tmp,
                platform="subagent",
                agent_context="subagent",
                parent_session_id="bench-parent",
                embedder=emb,
                local_files_only=True,
            )
            children.append(c)
        _, shared_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Baseline: 4 independent stores (what happens when subagents open separate stores)
        tracemalloc.start()
        sep_providers: List[AstakosMemoryProvider] = []
        for i in range(4):
            sp = AstakosMemoryProvider()
            sp.initialize(
                f"bench-sep-{i}",
                hermes_home=tmp,
                db_path=str(Path(tmp) / f"sep_{i}.db"),
                platform="desktop",
                gateway_session_key=f"agent:main:local:dm:sep-{i}",
                user_id=f"sep-user-{i}",
                embedder=emb,
                local_files_only=True,
            )
            sep_providers.append(sp)
        _, separate_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        for sp in sep_providers:
            sp.shutdown()

        hits = 0
        latencies_ms: List[float] = []
        ctx_bytes: List[int] = []
        for i, (q, expected) in enumerate(queries):
            t0 = time.perf_counter()
            block = children[i % len(children)].prefetch(q)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            ctx_bytes.append(len(block.encode("utf-8")))
            if expected in block:
                hits += 1

        # Verify pre_tool_call latency and zero worker writes
        pre_t0 = time.perf_counter()
        mod = on_delegation_pre_tool_call(
            tool_name="delegate_task",
            args={"tasks": [{"goal": "Check Helios port 8443"}]},
            session_id="bench-parent",
        )
        pre_ms = (time.perf_counter() - pre_t0) * 1000.0
        write_res = json.loads(children[0].handle_tool_call("astakos_remember", {"content": "Worker duplicate"}))
        dup_writes = 0 if write_res.get("status") == "rejected" else 1

        # Orphan unauthorized check
        orphan = AstakosMemoryProvider()
        orphan.initialize(
            "bench-orphan",
            hermes_home=tmp,
            platform="subagent",
            agent_context="subagent",
            parent_session_id="missing-parent",
            embedder=emb,
            local_files_only=True,
        )
        unauth_leaks = 0 if orphan.prefetch("coffee") == "" else 1
        orphan.shutdown()

        for c in children:
            c.shutdown()
        parent.shutdown()

        avg_bytes = round(sum(ctx_bytes) / len(ctx_bytes), 1)
        return {
            "baseline": {
                "retrieval_accuracy": 0.0,
                "context_bytes_avg": 0.0,
                "est_tokens_avg": 0.0,
                "four_worker_peak_kb": round(separate_peak_bytes / 1024.0, 1),
                "extra_llm_calls": 0,
            },
            "candidate": {
                "retrieval_accuracy": round(hits / len(queries), 3),
                "hits": f"{hits}/{len(queries)}",
                "pre_tool_call_modified": mod is not None,
                "pre_tool_call_ms": round(pre_ms, 3),
                "unauthorized_leaks": unauth_leaks,
                "duplicate_worker_writes": dup_writes,
                "context_bytes_avg": avg_bytes,
                "est_tokens_avg": round(avg_bytes / 4.0, 1),
                "latency_p50_ms": _pct(latencies_ms, 50),
                "latency_p95_ms": _pct(latencies_ms, 95),
                "four_worker_peak_kb": round(shared_peak_bytes / 1024.0, 1),
                "extra_llm_calls": llm_calls,
            },
            "notes": "est_tokens_avg is a rough chars/4 estimate, not a tokenizer count.",
        }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), ensure_ascii=False, indent=2))
