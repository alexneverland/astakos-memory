# Contributing to Astakos Memory

Thank you for contributing to **Astakos Memory**! This is an independent community plugin for Hermes Agent.

## Development Setup

```bash
git clone https://github.com/alexneverland/astakos-memory.git
cd astakos-memory
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Running Tests

Run the offline unit and security hardening test suite:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

To run Hermes host integration checks against a local Hermes workspace (optional):

```bash
# Linux/macOS
HERMES_WORKSPACE=/path/to/hermes/workspace python -m unittest discover -s tests -p "test_*.py" -v
```

```powershell
# Windows PowerShell
$env:HERMES_WORKSPACE = "C:\path\to\hermes\workspace"
python -m unittest discover -s tests -p "test_*.py" -v
```

## Code & Security Standards

- **Never commit real user data, SQLite `.db` files, `.env` files, or API keys.**
- Use **only synthetic/fictional entities** in tests, examples, and documentation.
- Preserve relative imports inside `astakos_memory/` so Hermes Agent's plugin loader resolves modules correctly.
- Every read, write, relationship traversal, and maintenance path must pass through `AccessContext` and `authz.py`.
- Close `AstakosStore` and embedder instances in `tearDown` / `finally` blocks to keep tests clean on Windows SQLite WAL.
- Re-run the full unit & security suite after any change, and add targeted regression tests for bug fixes.

## Pull Request Process

1. Fork the repository and create a focused feature/fix branch.
2. Keep changes minimal, readable, and well-tested.
3. Verify `python -m unittest discover -s tests -p "test_*.py" -v` passes.
4. Open a pull request describing what changed, why, and how it was tested.
