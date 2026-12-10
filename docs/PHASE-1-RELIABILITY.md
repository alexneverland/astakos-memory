# Phase 1: Memory correctness and reliability

This work starts from `v0.2.0-beta.2` (`5d0d1f77c007d337e41261f8206373b9f45d10d9`). It is not a release or a Hermes Autonomous integration.

## What failed and what changed

- Exact-content deduplication and `update_fact` could hide structured-only changes; a nonempty structured update could replace all siblings. The store now validates JSON objects, applies recursive field patches, compares typed values and version-links the result atomically. Arrays replace as a unit, absent keys are preserved, and whole-object replacement is opt-in. The public `astakos_remember` tool still accepts its old arguments and adds optional structured and revision fields.
- An explicit correction could appear to request wider visibility through tool defaults, and an ID alone bypassed the verified channel check. The tool now inherits unspecified visibility/type, and the store validates the target's identity/scope before writing. A stale target does not fall back to `ADD`.
- Generic slots can hold more than one `event` or `temporary_state`. Distinct instances must not collapse, and a correction needs explicit lineage. A trusted owner reschedule can establish a fresh deadline; ordinary corrections preserve or tighten the previous deadline. `created_at` and `observed_at` record the write, and `[valid_from, valid_until)` governs current reads, not the appointment date itself. Event dates remain in the content/structured payload, while history orders stored revisions. History is not an as-of reconstruction API; forgotten payloads are not returned by the public history tool.
- The split and merge paths now validate complementary field coverage and compatibility before retiring sources. They preserve lineage and source history and roll back all changes on failure. Current SQL filters and revalidation prevent expired/forgotten sources from anchoring new recall or relationship expansion. Scoped lifecycle mutations respect the verified channel boundary.
- Greeklish transliteration uses vocabulary from authorized current facts, including entity aliases. Retrieval preserves technical IDs and attribute clues, differentiates full and partial technical identifier matches, and keeps the originally stored text. The tests cover accented and unaccented Greek, Greeklish, mixed technical vocabulary, inflected wording, alias scope and ambiguity. Unit regression coverage does not substitute for the genuine MPNet benchmark.

- **Verified Shared-Memory & Channel Policy (Option 1 + Curator Safeguard)**: `origin_channel` is recorded strictly as provenance (`desktop`, `telegram`, etc.). Ordinary personal/project facts leave `applicable_channel=None` so linked direct channels of the same owner (`$HERMES_HOME/astakos_memory/owner-links.json`, e.g., Desktop ↔ Telegram) share user-private recall cleanly. Explicit `applicable_channel` acts as a hard transport boundary enforced in `sql_retrieval_filter` (primary) and `gates.check_channel_compat` (secondary defense-in-depth). Both `_CURATOR_SYSTEM_PROMPT` and `_resolve_curated_add_channel(...)` ensure `AstakosCurator` never copies `origin_channel` into `applicable_channel` unless the user or fact explicitly scopes that transport, and mutations reject widening or narrowing across incompatible channels. Additionally, `gates.select_prefetch_facts` excludes generic Greek/English stopwords from FTS stem-overlap fallback (`overlap >= 2`) so prepositions cannot bypass `min_dense`.

## Run the checks offline

Set `HERMES_HOME` to an isolated directory and set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Do not point the suite at an in-use profile. The optional `HERMES_WORKSPACE` points at the installed Hermes source tree for loader and `MemoryManager` cross-channel integration tests; it does not point at profile data. The local MPNet benchmark uses a separate prepopulated model cache and copies no personal embeddings.

```text
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/benchmark_multilingual.py --cache-dir <isolated-local-MPNet-cache>
python scripts/install_plugin.py --dry-run --hermes-home <isolated-empty-directory>
```

`scripts/benchmark_multilingual.py` (`policy_version: "pr4_verified_channel_boundary"`) now aligns the four legacy cross-channel cases (`g_grl_nimbus_neutral`, `c_neutral_nimbus_from_tg`, `c_neutral_multi_kestrel_from_tg` restricting to the authorized 20MB Telegram fact, and `c_explicit_kestrel_wa_from_tg`) with PR #4's strict SQL channel boundary without weakening `sql_retrieval_filter`, and adds five real MPNet linked-owner Desktop ↔ Telegram cross-channel cases (34 cases total: 16 positive, 18 negative). Expectation alignment is a policy alignment, not an embedding model gain. Bench timing from a single run is not a performance guarantee.

| Isolated Windows run | Cases | Positive hits | Forbidden leaks | Results on negatives | p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical pre-PR #4 baseline (`0.2.0-beta.1` docs) | 29 | 17/17 | 0 | 0 | 32.20 / 67.11 ms |
| `0.2.0-beta.2` pre-alignment | 29 | 13/17 | 0 | 0 | 37.92 / 77.12 ms |
| Phase 1 pre-alignment (`29a7ce2`) | 29 | 13/17 | 0 | 0 | 34.38 / 72.17 ms |
| **`0.2.0-beta.3` policy-aligned** | **34** | **16/16** | **0** | **0** | **31.46 / 61.67 ms** |

The isolated Hermes-host suite (`HERMES_WORKSPACE`) runs all **108 tests** (including curator channel-provenance hardening, Greek/unaccented/Greeklish channel restrictions, `photo_media` domain specificity on `διακοπ*` roots, full cross-channel Desktop ↔ Telegram lifecycle coverage, and real `MemoryManager.sync_all` / `prefetch_all` E2E tests) with 0 failures and 0 errors. Isolated installer checks preserve synthetic pre-existing `config.json`, `owner-links.json`, and SQLite schema v3 databases (`PRAGMA quick_check = ok`).

## Schema, deployment and rollback

- Phase 1 uses the existing SQLite schema 3 and vector backends. No migration, backfill, reindex or settings edit is needed for Phase 1. Compatibility for versions older than beta.2 is unchanged by this branch and should use the existing documented migration procedure.
- Production is out of scope until separate approval. Before an approved deployment, pin and verify the source commit, export a WAL-consistent online backup with `sqlite3.Connection.backup()`, and save existing code/config separately. An installer dry-run must point at an isolated profile. No data or settings file should be replaced when staging code.
- To roll back a later beta.2 → Phase 1 deployment, revert the plugin source to the verified beta.2 snapshot, keep the current database and configs, and verify host/provider compatibility on an isolated copy first. A source rollback changes future processing only; it does not undo committed fact changes. If an operator explicitly needs a point-in-time data rollback, keep a separate backup of post-cutover data before restoring the pre-cutover SQLite backup under quiesced writers. See [Backup and rollback](BACKUP-AND-ROLLBACK.md).
