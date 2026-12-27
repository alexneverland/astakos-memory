# Reproducible Benchmarks

All benchmarks use **synthetic corpora** and run locally with cached `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768-dim) embeddings.

> **Disclaimer**: Benchmark numbers measure specific synthetic datasets on local hardware after release hardening. They do not imply universal 100% recall across unseen personal histories or languages.

## 1. Multilingual MPNet Benchmark (34 Cases, Policy-Aligned)

Script: [`scripts/benchmark_multilingual.py`](../scripts/benchmark_multilingual.py)

- **Corpus**: Fictional Greek, mixed Greeklish, English, temporal updates, partial split updates, verified channel-scoped limits (`whatsapp` / `telegram` / `desktop`), 1-hop entity relationships, private session secrets (rejected), expired rows, and linked-owner Desktop ↔ Telegram cross-channel cases (`owner-links.json`) with stranger / missing-owner denials.
- **Measured Result (`v0.2.0-beta.3`, policy-aligned `pr4_verified_channel_boundary`)**:
  - Model load & warmup: `4,356.3 ms`
  - Positive recall in top-5 prefetch: **`16 / 16`** (`positive_misses: []`)
  - Forbidden leaks (expired / session-private / cross-channel / wrong owner): **`0`**
  - Irrelevant hits in negative questions: **`0`**
  - Prefetch latency: **`p50 = 31.46 ms`**, **`p95 = 61.67 ms`**
  - Explicit history (`astakos_history`) retains superseded & archived entries (`true`).

### Policy Alignment Comparison (Historical Baseline vs. Strict Verified-Channel Boundary)

| Benchmark Version | Corpus Size | Positive Hits | Forbidden Leaks | Irrelevant in Negatives | `p50 / p95` | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Pre-PR #4 historical (`0.2.0-beta.1` docs) | 29 cases | `17 / 17` | `0` | `0` | `32.2 / 67.11 ms` | Pre-`b4fd9f5` expectations before strict SQL channel filtering |
| `0.2.0-beta.2` pre-alignment | 29 cases | `13 / 17` | `0` | `0` | `37.92 / 77.12 ms` | 4 legacy positives blocked as intended by PR #4 SQL boundary |
| Phase 1 pre-alignment (`29a7ce2`) | 29 cases | `13 / 17` | `0` | `0` | `34.38 / 72.17 ms` | Same 4 legacy cases failing policy assertion only |
| **`0.2.0-beta.3` policy-aligned** | **34 cases** | **`16 / 16`** | **`0`** | **`0`** | **`31.46 / 61.67 ms`** | 4 legacy cases aligned to PR #4 denial policy + 5 Desktop ↔ Telegram linked-owner cases (`--json-out` / `--csv-out` supported) |

> **Important**: Moving from `13/17` to `16/16` reflects aligning expectations to PR #4's verified-channel security boundary (and filtering stopwords from `gates.py` FTS stem-overlap fallback), **not** an embedding model recall improvement.

## 2. Vector Backend Comparison: NumPy vs. `sqlite-vec`

Script: [`scripts/benchmark_vectors.py`](../scripts/benchmark_vectors.py)

Measured with 768-dimensional unit-normalized vectors and `top_k=5`:

| Corpus Size | NumPy `p50` | NumPy `p95` | `sqlite-vec` `p50` | `sqlite-vec` `p95` | Top-5 Agreement |
| --- | --- | --- | --- | --- | --- |
| `200` | `0.121 ms` | `0.222 ms` | `4.020 ms` | `6.328 ms` | `1.0` |
| `1,000` | `0.653 ms` | `0.824 ms` | `8.863 ms` | `14.598 ms` | `1.0` |
| `3,000` | `1.418 ms` | `1.812 ms` | `18.376 ms` | `29.291 ms` | `1.0` |

**Everyday Retrieval Eval** (`scripts/benchmark_vectors.py` with local MPNet):
- Positive recall@5: **`8 / 8 (1.0)`**
- Negative abstention rate: **`1.0` (`0` false positives, `0` leaks)**
- Prefetch latency: **`p50 = 28.13 ms`**, **`p95 = 60.09 ms`**

## 3. Phase 2.1 Explainable & Token-Efficient Recall Benchmark (13 Cases)

Script: [`scripts/benchmark_phase2_recall.py`](../scripts/benchmark_phase2_recall.py)

Measured with identical synthetic corpora and cached offline `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768-dim) embeddings. Token counts below are **character-based estimates (`chars / 4`)**, not exact tokenizer counts.

| Metric | `v0.2.0-rc.8` Baseline | Phase 2.1 Candidate |
| --- | ---: | ---: |
| Positive cases passed | `11 / 13` | **`13 / 13`** |
| Cases fully passed | `9 / 13` | **`13 / 13`** |
| Preservation controls (ports / episodes / `followup_v1`) | `1 / 3` | **`3 / 3`** |
| Forbidden / private / cross-channel leaks | `0` | **`0`** |
| Duplicate / redundant injected facts | `2` | **`0`** |
| Irrelevant 1-hop bridge fan-out facts | `2` | **`0`** |
| Total rendered chars (all 13 cases) | `4,500` | `4,428` (`-442` on the 11 non-lost cases; `+370` restored episodes & `followup_v1`) |
| Estimated tokens (`chars / 4`, not tokenizer-exact) | `1,125.0` | `1,107.0` |
| Latency `p50` / `p95` | `33.1 / 58.91 ms` | `33.2 / 64.38 ms` |
| Rich trace explanation coverage | `0.0` | **`1.0`** |

## 4. Phase 2.2 Temporal Intelligence Benchmark (16 Cases)

Script: [`scripts/benchmark_phase2_temporal.py`](../scripts/benchmark_phase2_temporal.py)

Measured apples-to-apples using identical fixtures and insertion order with cached offline `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768-dim) embeddings, zero network egress, and zero LLM calls. Covers `as_of` supersession chains (EN, EL dotted `DD.MM.YYYY`, Greeklish), delayed-replay `observed_at`, explicitly future-starting `valid_from`, historical/past-date `prefetch()` abstention, relative day expiry (`μεθαύριο` `+2`, `προχτές` `-2`), recurring events, future-date ranking, preservation of recurring events & `followup_v1`, and owner/channel isolation.

| Metric | `6c9002f` Baseline | Phase 2.2 Candidate |
| --- | ---: | ---: |
| Cases passed | `4 / 16` | **`16 / 16`** |
| Stale / outdated leaks | `12` | **`0`** |
| Forbidden / private / cross-channel leaks | `0` | **`0`** |
| Latency `p50` / `p95` | `50.23 / 182.26 ms` | `54.39 / 155.47 ms` |

## 5. Phase 2.3 Memory Feedback Benchmark (12 Cases)

Script: [`scripts/benchmark_phase2_feedback.py`](../scripts/benchmark_phase2_feedback.py)

Measured with cached offline `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768-dim) embeddings, zero network egress, and zero LLM calls. Covers clean declarative EN/EL/Greeklish corrections (`ADD`→`UPDATE` preserving history), `user_confirmed` vs `assistant_inferred` tie-break, `helpful`/`incorrect`/`outdated`/`irrelevant` distinctions, per-fact irrelevance isolation, context-specific recall when a previously irrelevant fact is directly relevant later, silence preservation, circular `recall_count` immunity, and bot/foreign feedback rejection.

| Metric | `db7d951` Baseline (11-case) | Phase 2.3 Final (12-case) |
| --- | ---: | ---: |
| Cases passed | `3 / 11` | **`12 / 12`** |
| Latency `p50` / `p95` | `84.01 / 151.63 ms` | `60.22 / 112.61 ms` |

## 6. Phase 2.4 Local AI Reranker Evaluation (Evaluated & Intentionally Skipped)

An isolated comparative benchmark evaluated whether adding a lightweight multilingual local cross-encoder reranker (`BAAI/bge-reranker-v2-m3-int8`, INT8 ONNX via already-installed `fastembed 0.10.0`) improves retrieval beyond the existing MPNet + FTS5 + `gates.py` pipeline. **Decision: intentionally skipped** — no reranker model, no new runtime dependency, and no changes to retrieval code were added.

- **Runtime & Hardware**: Windows, NVIDIA RTX 3060 Ti (8,192 MiB), Python `3.14.9`, `fastembed 0.10.0`, `onnxruntime 1.32.0`, `numpy 2.5.5`. Installed `onnxruntime` exposes only `["AzureExecutionProvider", "CPUExecutionProvider"]` (**no CUDA EP**), so ONNX reranking runs **100% on CPU** and leaves the GPU unused.
- **24-Case Workload**: `multilingual` (4: Greek/Greeklish/English), `similar_distinct` (5), `ambiguous_entity` (4), `cross_lang_dup` (3), `multi_hop` (4), `temporal_privacy` (4).

| Arm | Top-1 Pass | Full Pass | Irrelevant | Duplicates | Leaks | Context Size (est. tok = `chars / 4`) | `p50` / `p95` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. Existing** (MPNet + FTS5 + `gates.py`) | `24 / 24` | `12 / 24` | `12` | `2` | `0` | `2,348` chars (`587.0`) | `25.81 / 47.66 ms` |
| **B. Deterministic** (A + cross-lang cosine ≥ 0.90 dedup + context/polarity guard) | `24 / 24` | **`13 / 24`** | `12` | **`1 (-50%)`** | `0` | **`2,295` chars (`573.8`)** | `1.38 / 3.50 ms`\* |
| **C1. Reranker Blended** (`BAAI/bge-reranker-v2-m3-int8` + A) | `24 / 24` | `12 / 24` | `12` | `2` | `0` | `2,348` chars (`587.0`) | `40.83 / 73.61 ms` (`ce`: `39.30 / 67.78 ms`) |
| **C2. Reranker Pure** (`BAAI/bge-reranker-v2-m3-int8` ordering) | `24 / 24` | `12 / 24` | `12` | `2` | `0` | `2,348` chars (`587.0`) | `44.23 / 83.87 ms` |

*\*Arm B ran with warm in-process query embeddings.*

- **Measured Resource Cost (`BAAI/bge-reranker-v2-m3-int8`)**:
  - Disk footprint (deduplicated ONNX + tokenizer): **`+560.6 MB`**
  - Process RAM RSS delta: **`+818.6 MB`** (`1,445.0 -> 2,263.6 MB`; baseline after MPNet `1,427.3 MB`)
  - Cold model load time (cached locally): **`+2,273.6 ms`**
  - Peak process CPU during reranking: **`1,705.5%`**
  - RTX 3060 Ti VRAM delta: **`-4 MiB`** (`2,001 -> 1,997 MiB`, GPU unused)
- **Score-Margin Diagnostic (13 hard distractor cases)**:
  - The cross-encoder improved top-1/top-2 separation on `6 / 13` cases, was overconfident/worse on `3 / 13` (`staging vs prod port`: `1.000` vs `0.990`, gap `0.009` vs MPNet `0.064`; Greek query vs English doc: gap `0.027` vs `0.123`; Mercury service vs client: gap `0.137` vs `0.241`), and collapsed the required second entity in a multi-entity comparison query down to **`0.022`**.
  - Cross-language duplicates are not solved by pairwise `(query, doc)` scoring because both facts independently score high against the query.

## Running Benchmarks Yourself

```bash
# Fast deterministic vector backend comparison (no ONNX download required):
python scripts/benchmark_vectors.py --skip-mpnet

# Full multilingual MPNet benchmark (uses local cache or downloads ~1.1 GB model once):
python scripts/benchmark_multilingual.py --allow-download

# Phase 2.1 relevance, context efficiency & explainability benchmark (offline cached MPNet):
python scripts/benchmark_phase2_recall.py

# Phase 2.2 temporal intelligence benchmark (offline cached MPNet):
python scripts/benchmark_phase2_temporal.py

# Phase 2.3 memory feedback benchmark (offline cached MPNet):
python scripts/benchmark_phase2_feedback.py
```
