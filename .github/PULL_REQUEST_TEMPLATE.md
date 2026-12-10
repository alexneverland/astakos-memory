## Summary

<!-- Briefly describe what this pull request changes and why. -->

## Type of Change

- [ ] Bug fix
- [ ] Security / authorization improvement
- [ ] Feature / enhancement
- [ ] Documentation / tests

## Verification

<!-- Paste the commands you ran and their results. -->

- [ ] `python -m unittest discover -s tests -p "test_*.py" -v`
- [ ] `PYTHONPATH=. python examples/synthetic_usage.py`
- [ ] `python scripts/benchmark_vectors.py --skip-mpnet`

## Security & Hygiene Checklist

- [ ] Uses **synthetic/fictional data only** in tests, examples, and docs.
- [ ] Does **not** include `.db`, `.sqlite*`, `.onnx`, `.env`, API keys, tokens, or private paths.
- [ ] Preserves `AccessContext` / `authz.py` checks on all read, write, relationship, and maintenance paths.
- [ ] Keeps relative imports inside `astakos_memory/`.
