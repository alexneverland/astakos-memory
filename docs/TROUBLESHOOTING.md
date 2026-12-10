# Troubleshooting

## 1. Cold-Start Model Download Fails or Air-Gapped Host

**Symptom**: `FileNotFoundError` or HuggingFace hub timeout during `FastEmbedMultilingualEmbedder`.
**Fix**: Pre-populate `$HERMES_HOME/cache/fastembed` while online (see [Installation Guide](INSTALLATION.md)), then keep `"local_files_only": true` in `$HERMES_HOME/astakos_memory/config.json`.

## 2. Curator Returns `auth_rejected` or `provider_unavailable`

**Symptom**: `astakos_stats` reports curator failures with `outcome="auth_rejected"` or `"provider_unavailable"`.
**Fix**:
- Check `curator_provider` and `curator_model` in `$HERMES_HOME/astakos_memory/config.json` match an authenticated Hermes provider.
- Remember `"allow_fallback": false` intentionally fails closed rather than silently routing personal messages to another provider.

## 3. Windows File Lock (`PermissionError`) During Tests or Cleanup

**Symptom**: Removing a temporary test directory raises `PermissionError` on `.db-wal` or `.db-shm`.
**Fix**: Always call `store.close()` and `provider.shutdown()` in `finally` / `tearDown`.

## 4. Model Mismatch Warnings or Stale Vector Scores

**Symptom**: Dense similarity scores read `0.0` after changing `model_name`.
**Fix**: Run `store.reindex()` once on the database so existing rows regenerate normalized vectors tagged with the new `embed_model`.

## 5. Missing Memories in Ambiguous *"Here"* Questions

**Symptom**: Asking *"What limit applies here?"* returns nothing even though a WhatsApp rule exists.
**Fix**: Under `deictic_only`, *"here"* queries require verified routing context (`platform` / `gateway_session_key`) matching `applicable_channel="whatsapp"`. Mention the channel explicitly (e.g., *"in WhatsApp"*) or ensure Hermes supplies verified channel metadata.
