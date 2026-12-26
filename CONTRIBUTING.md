# Contributing to Osiris Bench

Thank you for contributing!

## Development Setup

```bash
uv sync --extra dev
uv run pytest
uv run ruff check
```

## Boundaries & Standards

1. **No personal paths or credentials:** Keep all source code, probes, docs, and test fixtures generic and environment-agnostic. `tests/test_no_private_leakage.py` runs in CI.
2. **Honest verdicts:** Never upgrade an unverified runtime to `VERIFIED`. If server-side config cannot be confirmed from `/props`, `/slots`, or logs, return `APPLIED_UNVERIFIED` or `OBSERVED_UNVERIFIED_RUNTIME`.
3. **Probe packs:** New packs in `src/osiris_bench/packs/builtin/` must follow `osiris-probe-pack/v1` and include accurate `rubric_sha256` hashes computed via `osiris_bench.constants.canonical_sha256(probe["rubric"])`.
4. **Community receipts:** See [docs/receipt-submission.md](docs/receipt-submission.md).
