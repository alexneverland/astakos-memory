# Future roadmap

Phases 1 (reliability/security), 2 (memory intelligence and Bridge hardening), 3.1 (natural outcome check-ins), 3.2 ([Markdown / Obsidian export](MARKDOWN-EXPORT.md), released in `v0.2.0-rc.14`), 3.3 ([on-demand unified search](UNIFIED-SEARCH.md)), 3.4 ([shared multi-agent memory](SHARED-MULTI-AGENT-MEMORY.md), released in `v0.2.0-rc.13`), and 3.5 (Explorer improvements, released as Explorer `v1.0.0-rc.3`) are completed. Phase 2.4 local reranker was evaluated and intentionally skipped.

Hermes SDK/Marketplace publication remains a separate future track once the official SDK supports the required capabilities. Keep official mechanisms, avoid core patches, new dependencies or extra LLM calls without justified benefit. No hardcoded example-specific policy. Implement only reproduced gaps using isolated branches, tests and review. Release in batches.
