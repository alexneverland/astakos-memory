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

## 4. Phase 2.2 Temporal Intelligence Benchmark (15 Cases)

Script: [`scripts/benchmark_phase2_temporal.py`](../scripts/benchmark_phase2_temporal.py)

Measured with cached offline `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768-dim) embeddings, zero network egress, and zero LLM calls. Covers `as_of` supersession chains (EN, EL dotted `DD.MM.YYYY`, Greeklish), delayed-replay `observed_at`, historical/past-date `prefetch()` abstention, relative day expiry (`μεθαύριο` `+2`, `προχτές` `-2`), recurring events, future-date ranking, preservation of recurring events & `followup_v1`, and owner/channel isolation.

| Metric | `6c9002f` Baseline | Phase 2.2 Candidate |
| --- | ---: | ---: |
| Cases passed | `4 / 15` | **`15 / 15`** |
| Stale / outdated leaks | `11` | **`0`** |
| Forbidden / private / cross-channel leaks | `0` | **`0`** |
| Latency `p50` / `p95` | `39.53 / 105.11 ms` | `34.55 / 99.91 ms` |

*(Note: after the baseline run, `future_date_rank_methavrio` event insertion order was reversed so `2026-12-17` could no longer win by tie-break order; the candidate still passed `15/15`.)*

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
```
