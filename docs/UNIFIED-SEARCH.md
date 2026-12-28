# Unified search

## Existing retrieval and reproduced gaps

- Memory `astakos_recall` retrieves active facts with existing FTS5, semantic and temporal signals. `astakos_history` handles historical versions and point-in-time views. Neither returns relevant current and historical facts together with the lifecycle of the linked Bridge item.
- Bridge `view` lists open items. Reading a completed item requires its ID. On the synthetic paired fixture, the topical workflow found the Memory evidence about a completed follow-up but missed its Bridge status.
- Hermes `session_search` already searches previous messages using the profile's conversation FTS and supports session discovery, scoping and transcript retrieval. Search found a synthetic conversation-only fact. It also found the original message after the corresponding Memory fact was forgotten. Memory retention does not govern Hermes transcripts, and the fact-to-session link cannot identify every message or paraphrase that should be suppressed. The two searches keep their existing retention boundaries.

## Result boundaries

The tool is on demand and read only. It interleaves relevant current and historical Memory evidence, deduplicates by fact ID and keeps distinct versions. It uses the turn's existing owner, session and verified channel filters, rejects group sessions, and checks that configured owner links are still live. The selected Memory rows are revalidated before rendering. Bridge status appears only for exact bindings matching the Memory owner, scope, revision and canonical content hashes. Titles and previews from Bridge are outside this projection. An `as_of` query shows point-in-time Memory evidence without present-day Bridge status.

Use native `session_search` when the required information is a previous message. The unified tool never queries or ingests the transcript. A topic that exists only in Bridge display text is visible through Bridge's own tools.

Document excerpts and summaries keep their validated reference and are labeled as document-reported evidence. Code relationships stay available through the existing pinned graph lookup and explicit history.

## Benchmark

Run `python scripts/benchmark_unified_search.py` with the Hermes interpreter, `PYTHONPATH` set to the Hermes workspace and `ASTAKOS_BRIDGE_REPO` set to a compatible Bridge checkout. It replays the same ten synthetic queries against the existing tool workflow and against one unified tool call. Point-in-time search uses the existing history tool as its baseline. Corpus, date, seed embeddings and access context match between arms. The existing-tool workflow includes native transcript search and open Bridge items when those sources are available.

| Metric | Existing tools | Unified search |
| --- | ---: | ---: |
| Relevant evidence recovered | 13/14 | 13/14 |
| Irrelevant results / duplicate entries | 71 / 28 | 35 / 0 |
| Forgotten transcript matches | 1 | 0 |
| Point-in-time leaks | 0 | 0 |
| Median response size (UTF-8 bytes / estimated tokens) | 5,247 / 1,312 | 1,350 / 338 |
| p50 / p95 latency | 9.66 / 13.21 ms | 3.20 / 4.20 ms |
| CPU time, 40 queries per arm | 203 ms | 125 ms |
| Query embeddings / LLM calls | 84 / 0 | 84 / 0 |

Unified search recovered the completed Bridge state missed by the existing-tool workflow. It left the conversation-only match to native search. Token counts are estimated at four UTF-8 bytes per token. This deterministic fixture uses hash embeddings and measures local retrieval. Production embedding quality and latency can differ.
