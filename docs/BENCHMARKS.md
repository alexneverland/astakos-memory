# Reproducible Benchmarks

All benchmarks use **synthetic corpora** and run locally with cached `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768-dim) embeddings.

> **Disclaimer**: Benchmark numbers measure specific synthetic datasets on local hardware after release hardening. They do not imply universal 100% recall across unseen personal histories or languages.

## 1. Multilingual MPNet Benchmark (29 Cases)

Script: [`scripts/benchmark_multilingual.py`](../scripts/benchmark_multilingual.py)

- **Corpus**: Fictional Greek, mixed Greeklish, English, temporal updates, partial split updates, channel-scoped limits (`whatsapp` / `telegram`), 1-hop entity relationships, private session secrets (rejected), and expired rows.
- **Measured Result (post-hardening)**:
  - Model load & warmup: `3,867.9 ms`
  - Positive recall in top-5 prefetch: **`17 / 17`** (`positive_misses: []`)
  - Forbidden leaks (expired / session-private / cross-channel / wrong owner): **`0`**
  - Irrelevant hits in negative questions: **`0`**
  - Prefetch latency: **`p50 = 32.2 ms`**, **`p95 = 67.11 ms`**
  - Explicit history (`astakos_history`) retains superseded & archived entries (`true`).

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

## Running Benchmarks Yourself

```bash
# Fast deterministic vector backend comparison (no ONNX download required):
python scripts/benchmark_vectors.py --skip-mpnet

# Full multilingual MPNet benchmark (uses local cache or downloads ~1.1 GB model once):
python scripts/benchmark_multilingual.py --allow-download
```
