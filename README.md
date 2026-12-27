# Osiris Bench (`osiris-bench`)

[![CI](https://github.com/Rickaliq/osiris-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Rickaliq/osiris-bench/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Rickaliq/osiris-bench)](https://github.com/Rickaliq/osiris-bench/releases)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

> Fail-closed, receipt-backed LLM benchmarking for local runtimes and OpenAI-compatible APIs.

Osiris Bench treats model benchmarking like engineering verification instead of vibes:

1. **5-Tier Config Resolution with Provenance** — cascades verified local evidence → model-family priors → engine constraints → hardware envelope → explicit user overrides, tracking *why* every flag was set.
2. **6-Axis 0-GPU Preflight Gate** — catches bad context sizes, missing flags, VRAM overflows, and rubric/role coverage gaps *before* running inference (with `--mode strict` for local servers and `--mode remote` for API endpoints).
3. **4-Check Postflight Conformance** — separates `first_pass_ok` from `recovered_ok`, checks `/props` and `/slots` to confirm declared settings were *actually applied*, excludes warmups from TPS stability, and honestly emits `APPLIED_UNVERIFIED` or `OBSERVED_UNVERIFIED_RUNTIME` instead of faking `VERIFIED`.
4. **Hash-Pinned Receipt Bundles** — writes immutable per-run directories (`preflight_dossier.json`, `campaign.json`, `postflight_verdict.json`, `quality-samples/*.json`) backed by a single rebuildable `osiris.sqlite3` index.
5. **Zero-Dependency Static HTML Explorer** — compiles runs into a single interactive HTML report grouped dynamically by hardware signature (GitHub Pages ready).

## Quickstart

Requires Python **3.11+**.

```bash
# Install with uv (or pip install -e ".[dev]")
uv tool install git+https://github.com/Rickaliq/osiris-bench.git
# Or from a local clone:
uv sync --extra dev

# 1. Auto-detect local hardware and generate osiris.yaml
osiris init

# 2. List built-in engines, roles, graders, and probe packs
osiris list-registry

# 3. Run a benchmark against the OpenAI API (or any OpenAI-compatible endpoint)
export OPENAI_API_KEY="sk-..."
osiris run \
  --model gpt-4o-mini \
  --runtime openai_compat \
  --base-url https://api.openai.com/v1 \
  --api-key-env OPENAI_API_KEY \
  --role router_triage \
  --mode remote

# 4. Run against Claude Code CLI (v0.2 — preserves OAuth auth with --safe-mode isolation)
osiris run \
  --model sonnet \
  --runtime claude_cli \
  --role router_triage \
  --mode remote \
  --effort medium \
  --max-budget-usd 0.25

# Optional API-key-only CI isolation for Claude Code CLI:
#   add --bare (disables OAuth/keychain; requires ANTHROPIC_API_KEY)

# 5. Run with strict applied-config conformance against a local llama.cpp HTTP server (/props + /slots)
osiris run \
  --model qwen3-8b \
  --runtime llama_server \
  --base-url http://127.0.0.1:8080/v1 \
  --role coding_worker \
  --mode strict \
  --ctx-size 32768 \
  --cache-type-k q8_0 \
  --cache-type-v q4_0 \
  --flash-attn

# 6. Re-verify any receipt bundle offline
osiris verify runs/<run-id>

# 7. Build and open the interactive HTML explorer
osiris report --open
```

## CLI Harness Adapters (v0.2)

| Runtime ID | CLI | Status | Notes |
|---|---|---|---|
| `claude_cli` | `claude -p --output-format json` | Built-in (`v0.2.0`) | Uses `--safe-mode --strict-mcp-config --no-session-persistence --permission-prompts none --tools ""` by default (preserves OAuth). Emits `OBSERVED_UNVERIFIED_RUNTIME` with `cost_usd`, `api_duration_ms`, and `harness_meta`. |
| `agy_cli` | `agy --print --output-format json` | Built-in (`v0.2.1`) | Uses `--disable-slash-commands --no-server --sandbox` to isolate from shared server state and slash-command expansion. Detects unauthenticated OAuth prompts and emits `auth_required` remediation. |
| `codex_cli` | `codex exec --json` | Built-in (`v0.2.2`) | Uses `--ephemeral --ignore-user-config --ignore-rules --skip-git-repo-check -s read-only --color never -c approval_policy="never"`. Feeds prompts via stdin (`-`), attaches `--output-schema` for strict object schemas, and parses JSONL events into `OBSERVED_UNVERIFIED_RUNTIME` receipts. |

```bash
# Run against Google Antigravity CLI (requires `agy login`)
osiris run \
  --model gemini-2.5-pro \
  --runtime agy_cli \
  --role router_triage \
  --mode remote \
  --effort medium

# Run against OpenAI Codex CLI (requires `codex login`)
osiris run \
  --model default \
  --runtime codex_cli \
  --role router_triage \
  --mode remote \
  --effort low
```

> **Opt-in live smoke test (incurs API / subscription usage):** `osiris run --model sonnet --runtime claude_cli --role router_triage --mode remote --warmups 0 --repetitions 1 --max-budget-usd 0.25`

## Built-in Public Probe Packs

### `T0` Frozen Baseline (`*_v1`, 10 probes)

| Pack ID | Probes | Capabilities | Graders | What It Tests |
|---|---:|---|---|---|
| `core_json_v1` | 2 | `json_schema_strict`, `summarization`, `constraint_adherence` | `json_schema` | Strict JSON task triage and incident root-cause summarization. |
| `tool_calling_v1` | 1 | `tool_calling`, `constraint_adherence` | `tool_call_assertion` | Read-only dry-run vs mutating tool disambiguation with exact typed args. |
| `long_context_v1` | 1 | `long_context_needle`, `json_schema_strict` | `json_object_exact` | Embedded routing record extraction from ~1,200 filler tokens. |
| `abstention_v1` | 2 | `refusal_calibration`, `evidence_conflict_resolution` | `json_object_exact` | Abstaining (`null`) on missing facts and preferring newer conflicting timestamps. |
| `capability_cliff_v1` | 2 | `dependency_ordering`, `constraint_adherence`, `deliberation`, `diff_verification` | `json_object_exact`, `json_schema` | Lexicographical topological sort and rejecting a buggy division-by-zero diff. |
| `code_exec_v1` | 2 | `coding_edit`, `pytest_drafting` | `pytest_exec` | Implementing `calc_tps` with edge-case guards and drafting `safe_div` pytest tests. |

### `T1`–`T3` Evidence-Driven Suite (`*_v2`, 17 probes)

| Pack ID | Target Tier | Axis | Probes | Graders | What It Tests |
|---|---|---|---:|---|---|
| `structured_output_v2` | `T1` | `structured_output` | 2 | `json_schema` | Explicit `input.response_format` nested objects/arrays, enums, nullable unions, `additionalProperties: false`. |
| `long_context_8k_v2` | `T1` | `long_context_retrieval` | 1 | `json_object_exact` | Seeded 2-hop lookup across ~8k distractor tokens with stale draft override trap. |
| `tool_use_v2` | `T2` | `tool_use` | 3 | `tool_call_assertion` | Transcript-seeded dependent args, strict JSON types, near-duplicate traps, and zero-tool abstention. |
| `abstention_grounding_v2` | `T2` | `abstention_grounding` | 3 | `json_object_exact` | Equal-timestamp ambiguity, authority over recency, and false-premise sycophancy guard. |
| `long_context_32k_v2` | `T2` | `long_context_retrieval` | 1 | `json_object_exact` | Seeded 2-hop lookup across ~32k distractor tokens (`64k` via `tools/generate_long_context_packs.py`). |
| `code_verification_v2` | `T3` | `code_verification` | 4 | `pytest_mutant_exec`, `pytest_exec`, `json_object_exact` | Mutant-killed pytest drafting (3 injected bugs), non-mutating interval merge, and balanced approve/reject diffs. |
| `reasoning_constraints_v2` | `T3` | `reasoning_constraints` | 3 | `constraint_exec`, `json_object_exact` | Optimal 2-worker weighted DAG scheduling, policy exception precedence, and nested savepoint FSM rollback. |

Run curated suites with `--suite` (`smoke`, `core`, `hard`, `frontier`, `full_v2`) or `--tier` (`T0`–`T3`):

```bash
# Run the compact frontier suite against a CLI harness
osiris run --model default --runtime codex_cli --role router_triage --mode remote --suite frontier

# Inspect empirical discrimination & effort signals across all indexed runs
osiris calibrate --output calibration.json

# Compare runs sharing the exact same pack_set_hash with 95% Wilson CIs
osiris compare
```

All rubrics are pinned with SHA-256 hashes verified before scoring and during `osiris verify`. Run `osiris list-registry` for full role SLAs, suites, tiers, probe descriptions, and grader details.

## How Scoring & Ranking Work

- **Accuracy:** Each role enforces `first_pass_accuracy_min: 1.0` across its measured (non-warmup) probes. `recovered_accuracy` is tracked separately (`recovery_attempted: false` until a repair/retry pass runs).
- **Empirical Calibration (`osiris calibrate`):** Classifies probes from actual receipts (`discriminating`, `saturated`, `degenerate`, `uncalibrated`) using pass-rate spread across distinct targets plus effort tie-breakers (`thinking_tokens`, `completion_tokens`, `total_ms`), written to an optional sidecar without mutating frozen `rubric_sha256`.
- **Apples-to-Apples Comparison (`osiris compare`):** Groups runs strictly by matching `pack_set_hash` and reports pass rate `k / n` with **95% Wilson confidence intervals**, alongside orthogonal `total_ms` (wall-clock across CLIs), `decode_tps` (per `tps_basis`), `thinking_tokens`, `cost_usd`, and `schema_enforcement_mode`.
- **Throughput & Stability:** `tps_basis` distinguishes streaming/server-reported decode speed (`reported`) from `duration_api_ms` and `wall_clock_ms`. For `cli_harness` and `wall_clock_ms` timings (which include startup/TTFT/turn overhead), `avg_decode_tps < min_decode_tps` emits an advisory warning rather than hard-failing `repetition_stability`. `tps_cv_pct` reports per-probe CV% across repetitions (`null` when `repetitions=1`), separate from `cross_probe_tps_cv_pct`.
- **Hardware Grouping:** Local runtimes group by detected GPU signature. `*_cli` runtimes group under `remote-cli-harness` and hosted `api.openai.com` runs under `remote-openai-api` with empty local-engine defaults (`settings: {}`).
- **Role Matching:** `osiris match-role --role <id>` returns only `VERIFIED`, promotion-eligible runs by default, sorted by `first_pass_accuracy` → unique `probe_count` → `avg_decode_tps`. Pass `--include-observed` to inspect `OBSERVED_UNVERIFIED_RUNTIME` remote/CLI runs (never marked promotion-eligible).

## Verdict Semantics

- **`VERIFIED`** — All telemetry, grading, repetition stability, and **applied-config conformance** checks passed. Promotion-eligible.
- **`APPLIED_UNVERIFIED`** — Probes ran and passed, but runtime metadata (`/props`, `/slots`, logs) could not prove the requested server settings were applied. Not promotion-eligible.
- **`OBSERVED_UNVERIFIED_RUNTIME`** — Explicit `--mode remote` run against an opaque API endpoint (e.g., hosted or proxy API). Recorded honestly without claiming local hardware/flag conformance.
- **`FAILED`** — Telemetry invalid, grading below SLA, config mismatch detected, instability exceeded SLA, or teardown settle failed.

## Plugin Architecture

External extensions register via standard Python entry points in `pyproject.toml`:

- `osiris_bench.runtimes` — custom `RuntimeAdapter` implementations
- `osiris_bench.conformance` — engine-specific applied-config log/metadata parsers
- `osiris_bench.probe_packs` — functions returning paths to custom `osiris-probe-pack/v1` JSON packs

## Benchmarking Local Models with Thoth Gateway

Serve local models on a single port (`:18380`) with [**thoth-gateway**](https://github.com/Rickaliq/thoth-gateway) and benchmark them directly using Osiris Bench's OpenAI-compatible adapter:

```bash
# With thoth-gateway running on http://127.0.0.1:18380
osiris run \
  --model <model-id> \
  --runtime openai_compat \
  --base-url http://127.0.0.1:18380/v1 \
  --role router_triage \
  --mode remote \
  --suite smoke
```

## Ecosystem & Related Projects

- [**thoth-gateway**](https://github.com/Rickaliq/thoth-gateway) — Single-port (`:18380`) local AI model-serving gateway with manifest-based engine supervision, VRAM admission, crash-safe process leases, and OpenAI-compatible `/v1/*` + `/v1/realtime` APIs (MIT).

## Changelog & Releases

See [CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), and [GitHub Releases](https://github.com/Rickaliq/osiris-bench/releases) for versioned release notes.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
