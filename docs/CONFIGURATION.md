# Configuration

Astakos Memory reads non-secret runtime settings from:

```text
$HERMES_HOME/astakos_memory/config.json
```

All options have safe defaults and can also be overridden programmatically via `AstakosMemoryProvider.initialize(..., **kwargs)`.

## Configuration Reference

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `curator_provider` | `string` | `"openai-codex"` | Auxiliary LLM provider ID resolved through Hermes (`openai-codex`, `openrouter`, `anthropic`, custom local endpoint, etc.). |
| `curator_model` | `string` | `"gpt-6.2-sol"` | Exact model name passed to the curator provider. |
| `allow_fallback` | `boolean` | `false` | **Recommended `false`.** When `false`, refuses `"auto"` routing and fails closed before sending personal data if the configured provider is unavailable or mismatches. |
| `model_name` | `string` | `"sentence-transformers/paraphrase-multilingual-mpnet-base-v2"` | Local `fastembed` ONNX embedding model (768 dimensions). Changing models requires reindexing embeddings (`store.reindex()`). |
| `local_files_only` | `boolean` | `true` | Prevents network downloads at runtime once the ONNX model is cached in `$HERMES_HOME/cache/fastembed`. Set `false` for initial model download. |
| `use_sqlite_vec` | `boolean` | `false` | Enables optional `sqlite-vec` table sync alongside exact cosine scoring. Keep `false` for best speed (13×–36× faster in benchmarks). |

## Example (`config.json`)

```json
{
  "curator_provider": "openai-codex",
  "curator_model": "gpt-6.2-sol",
  "allow_fallback": false,
  "local_files_only": true,
  "use_sqlite_vec": false
}
```

## Selecting Your Own Provider / Model

Because Hermes resolves auxiliary providers via `agent.auxiliary_client.resolve_provider_client(...)`, you can point `curator_provider` and `curator_model` to any provider configured and authenticated in your Hermes environment—including a local OpenAI-compatible runtime if you require zero external egress.

## Never Store Secrets in `config.json`

Store API keys and tokens only in Hermes's standard credential/env configuration, never inside `$HERMES_HOME/astakos_memory/config.json`.
