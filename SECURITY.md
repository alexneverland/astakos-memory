# Security Policy

## Reporting a Vulnerability

If you discover a security issue (such as cross-session/cross-user data leakage, secret-filter bypass, curator prompt-injection escalation, or fail-open provider routing), please **do not open a public GitHub issue** with exploit details first.

Instead:
1. Use GitHub's **Private Vulnerability Reporting** ("Security" -> "Advisories" -> "Report a vulnerability") on `alexneverland/astakos-memory`, or contact the maintainer privately via GitHub.
2. Include a minimal reproduction script using **synthetic data only** and describe which component (`authz.py`, `curator.py`, `store.py`, `gates.py`, `text_norm.py`) is affected.

## Security Model & Honest Limitations

- **Local Storage vs. Cloud Curation**: Embeddings (`paraphrase-multilingual-mpnet-base-v2`) and SQLite WAL retrieval run locally. Write-side curation sends redacted turn excerpts and shortlisted active facts to your **configured LLM provider** (which may be a cloud endpoint). If strict zero-egress is required, configure a local OpenAI-compatible/Ollama curator endpoint or disable write-side LLM curation.
- **Regex Secret Filtering Is Defense-in-Depth**: `text_norm.py` blocks common API keys, Bearer/JWT tokens, passwords/PINs, private keys, and credential URLs before persistence, logging, and LLM egress. Heuristic regex detection cannot guarantee detection of arbitrary or custom secret formats; avoid pasting sensitive secrets into conversational turns when using cloud LLM providers.
- **Fail-Closed Defaults**: Missing caller identity fails closed for owner-restricted facts; `allow_fallback` defaults to `false` so personal text is not silently routed to an unapproved fallback LLM provider on outage.
