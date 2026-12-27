# Future roadmap

Phases 1 (reliability/security), 2 (memory intelligence and Bridge hardening), and 3.1 (natural outcome check-ins) are implemented. Phase 2.4 local reranker was evaluated and intentionally skipped. The remaining items are optional, not release blockers. Prioritize actual needs observed in everyday use.

| Phase | Deferred capability | Intent |
| --- | --- | --- |
| 3.2 | Markdown / Obsidian export | Optional, owner-authorized, read-only portable export of existing memory; no second memory store. |
| 3.3 | Unified search | Evaluate genuine gaps across memory, conversation history and follow-ups before adding an index or duplicating host functionality. |
| 3.4 | Shared multi-agent memory | Evaluate only if it helps the single-owner/single-Hermes workflow; no parallel stores or extra agents by default. |
| 3.5 | Explorer improvements | Read-only feedback, temporal validity, relationships and follow-up diagnostics as needed. |

Hermes SDK/Marketplace publication remains a separate future track once the official SDK supports the required capabilities. Keep official mechanisms, avoid core patches, new dependencies or extra LLM calls without justified benefit. No hardcoded example-specific policy. Implement only reproduced gaps using isolated branches, tests and review. Release in batches.
