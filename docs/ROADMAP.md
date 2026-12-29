# Future roadmap

Phases 1 (reliability/security), 2 (memory intelligence and Bridge hardening), 3.1 (natural outcome check-ins), 3.3 ([on-demand unified search](UNIFIED-SEARCH.md)), and 3.4 ([shared multi-agent memory](SHARED-MULTI-AGENT-MEMORY.md)) are implemented. Phase 2.4 local reranker was evaluated and intentionally skipped. The remaining items are optional. Prioritize actual needs observed in everyday use.

| Phase | Deferred capability | Intent |
| --- | --- | --- |
| 3.2 | Markdown / Obsidian export | Optional, owner-authorized, read-only portable export of existing memory; no second memory store. |
| 3.5 | Explorer improvements | Read-only feedback, temporal validity, relationships and follow-up diagnostics as needed. |

Hermes SDK/Marketplace publication remains a separate future track once the official SDK supports the required capabilities. Keep official mechanisms, avoid core patches, new dependencies or extra LLM calls without justified benefit. No hardcoded example-specific policy. Implement only reproduced gaps using isolated branches, tests and review. Release in batches.
