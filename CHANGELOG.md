# Changelog

All notable changes to `osiris-bench` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.4] - 2026-12-25

### Fixed
- **Repeat CV% vs cross-probe spread (`src/osiris_bench/gates/postflight.py`, `src/osiris_bench/store/index.py`):** `tps_cv_pct` now reports the maximum *per-probe* CV% across repeated runs (`null` when `repetitions=1`), instead of mixing heterogeneous prompts together. Cross-probe variation is now exposed separately as `cross_probe_tps_cv_pct`. Rebuilding `osiris.sqlite3` cleans up legacy single-repetition receipts automatically without mutating immutable receipt JSON.
- **README accuracy (`README.md`):** Corrected stale grader labels for `core_json_v1` (`json_schema`) and `code_exec_v1` (`pytest_exec`), added probe counts/descriptions, and documented scoring, timing basis, and ranking semantics.

### Changed
- **Richer registry introspection (`src/osiris_bench/packs/registry.py`, `src/osiris_bench/cli.py`):** `list_probe_packs()` now includes actual `graders` and per-probe metadata (`probe_id`, `description`, `grader`, `covers_capabilities`). `osiris list-registry` now includes `role_details` (labels, descriptions, SLAs, required capabilities, and assigned packs).
- **Additive SQLite index & coverage-aware role matching (`src/osiris_bench/store/index.py`, `src/osiris_bench/cli.py`):** Added safe `ALTER TABLE` migrations for `pack_ids_json`, `probe_count` (unique measured probes), `recovered_accuracy`, `tps_basis`, `tps_sla_enforced`, `cost_usd`, `total_ms`, `prompt_tokens`, `completion_tokens`, and `warnings_json`. Updated `match_role()` to break accuracy ties by `probe_count` before `avg_decode_tps` and added opt-in `--include-observed` (keeps default strictly `VERIFIED` & promotion-eligible).
- **Upgraded HTML explorer (`src/osiris_bench/explorer/builder.py`, `src/osiris_bench/explorer/templates/explorer.html`):** Added verdict legend, collapsible Roles & Probe Packs reference cards, expandable per-run probe pass/fail drawers, `tps_basis` marker shapes (circle/diamond/square) with deterministic jitter for stacked ties, advisory TPS warnings, repeat CV%, token counts, and cost columns.
- **Postflight transparency (`src/osiris_bench/gates/postflight.py`):** Added `recovery_attempted` boolean in `first_pass_grading` so readers can tell when `recovered_accuracy` reflects first-pass results with no retry pass.
- **Version bump:** `0.2.3` → `0.2.4` in `pyproject.toml` and `src/osiris_bench/constants.py`.

## [0.2.3] - 2026-12-25

### Fixed
- **Wall-clock / CLI TPS SLA handling (`src/osiris_bench/gates/postflight.py`):** `_check_repetition_stability()` now records `tps_basis` and `tps_sla_enforced` honestly. When `runtime_kind == "cli_harness"` or `tps_basis == "wall_clock_ms"` (where startup, TTFT, and full-turn latency are baked into short outputs), `avg_decode_tps < min_decode_tps` emits an advisory warning instead of hard-failing `repetition_stability`. Local `llama_server` and streaming APIs keep strict `min_decode_tps` enforcement unchanged.
- **Neutral remote hardware signatures & clean settings (`src/osiris_bench/config/resolver.py`, `src/osiris_bench/gates/preflight.py`, `src/osiris_bench/pipeline.py`):** `*_cli` runtimes now resolve with `hardware_signature: "remote-cli-harness"` and hosted `api.openai.com` runs with `"remote-openai-api"`, omitting inapplicable local `llama.cpp` defaults (`cache_type_k`, `n_gpu_layers`, `flash_attn`, `batch_size`, etc.) so cloud/CLI runs are no longer grouped under the caller's local GPU card in `osiris report`. Local `openai_compat` endpoints retain local hardware signatures and family priors.
- **Shared CLI `isolation_mode()` metadata (`src/osiris_bench/adapters/cli_agent.py`, `agy_cli.py`, `codex_cli.py`):** Added `isolation_mode()` on `BaseCliAgentAdapter` so `AgyCliAdapter.observe_runtime_config()` accurately reports `"sandbox_no_server"` (matching `parse_output()`), and removed duplicate `observe_runtime_config()` in `CodexCliAdapter`.

### Changed
- **Tests & version bump:** Added regression coverage in `tests/test_agy_cli.py`, `tests/test_codex_cli.py`, and `tests/test_openai_compat.py`; bumped version `0.2.2` → `0.2.3` in `pyproject.toml` and `src/osiris_bench/constants.py`.
- **Live 6-pack verification (`codex_cli` / `gpt-6-luna`, `--effort low`):** Scored **10/10 (100%)** across all 6 built-in packs in 33.60s (`140,759` input / `81,792` cached / `326` output tokens, `OBSERVED_UNVERIFIED_RUNTIME`, `osiris verify` `ok: true`, `target_key` grouped under `remote-cli-harness` with `settings: {}`, `repetition_stability` advisory warning recorded cleanly).

## [0.2.2] - 2026-12-25

### Added
- **OpenAI Codex CLI adapter (`src/osiris_bench/adapters/codex_cli.py`):** Built-in `codex_cli` runtime adapter (`osiris_bench.runtimes` entry point) built on `BaseCliAgentAdapter`, invoking `codex exec --json -`.
  - Isolates runs with `--ephemeral --ignore-user-config --ignore-rules --skip-git-repo-check -s read-only --color never -c approval_policy="never"` so benchmarks never mutate session history, project rules, or user config.
  - Feeds formatted `[SYSTEM]` / `[PROMPT]` payloads via stdin (`-`) to avoid `ARG_MAX` limits and leading-flag ambiguities.
  - Adds `is_strict_codex_schema()` to write temporary `--output-schema` files only when schemas satisfy OpenAI strict object requirements (`properties`, `additionalProperties: false`, complete `required`), falling back to inline `[OUTPUT FORMAT]` hints for bare `{"type": "object"}` or tool-call `arguments` schemas.
  - Parses JSONL events (`thread.started`, `item.completed`, `turn.completed`, `turn.failed`, `error`), records `cached_input_tokens`, `cache_write_input_tokens`, `reasoning_output_tokens`, `item_errors`, and `used_output_schema` in receipt metadata, and fails closed on `turn.failed` or auth errors.
  - Verified live against `codex-cli 0.177.4` (`gpt-6-luna`, `--effort low`, `router_triage` smoke run): **3/3 (100%)** first-pass accuracy in 11.1s (`osiris verify` `ok: true`, `cached_input_tokens: 9088` per probe). Because `codex exec --json` does not emit separate server-side API duration, `tps_basis` is `wall_clock_ms`, honestly flagging `avg_decode_tps (11.35) < min_decode_tps (20.00)` (`repetition_stability: FAILED`) on short 28–59 token outputs.
- **Mocked unit tests (`tests/test_codex_cli.py`):** Covers plugin discovery, strict schema eligibility, argv/stdin/output-schema handling, JSONL event parsing, advisory `item.completed` error handling, `turn.failed` and `auth_required` remediation, strict-mode blocking, and end-to-end receipt verification.

### Changed
- **Conformance registration (`src/osiris_bench/gates/conformance.py`):** Mapped `codex_cli` to `unverified_conformance_adapter` (`OBSERVED_UNVERIFIED_RUNTIME` in `--mode remote`, blocked in `--mode strict`).
- **Remediation classifier (`src/osiris_bench/gates/remediation.py`):** Added `"login required"`, `"codex login"`, and `"token expired"` to `auth_required` classification.
- **README & version bump:** Updated CLI harness table and quickstart for `codex_cli`; bumped version `0.2.1` → `0.2.2` in `pyproject.toml` and `src/osiris_bench/constants.py`.

## [0.2.1] - 2026-12-25

### Added
- **Antigravity CLI adapter (`src/osiris_bench/adapters/agy_cli.py`):** Built-in `agy_cli` runtime adapter (`osiris_bench.runtimes` entry point) built on `BaseCliAgentAdapter`, invoking `agy --print <prompt> --output-format json`.
  - Isolates runs with `--disable-slash-commands --no-server --sandbox` so benchmarks never expand skills or mutate a shared local AGY server.
  - Folds `system` instructions into `[SYSTEM]` / `[PROMPT]` blocks, forwards `--model`, `--effort`, `--json-schema`, and `--print-timeout`, and records `envelope_keys` and `conversation_id` in receipt metadata.
  - Detects unauthenticated OAuth stderr output early and surfaces `agy_error: Authentication required · Please run agy login`.
  - Verified live against `agy 1.6.3` (`gemini-helium-low`): parses `duration_seconds` → `api_duration_ms`, `status` (fails closed on non-`SUCCESS`), `num_turns`, `structured_output`, `usage.thinking_tokens`, and `usage.cache_read_tokens`. Full 6-pack sweep scored **10/10 (100%)** first-pass accuracy in 50s (`OBSERVED_UNVERIFIED_RUNTIME`, `osiris verify` `ok: true`).
- **Mocked unit tests (`tests/test_agy_cli.py`):** Covers plugin discovery, argv construction, live `agy 1.6.3` envelope shape, tool-call normalization, auth-error detection, strict-mode blocking, and end-to-end receipt verification.

### Changed
- **Conformance registration (`src/osiris_bench/gates/conformance.py`):** Mapped `agy_cli` to `unverified_conformance_adapter` (`OBSERVED_UNVERIFIED_RUNTIME` in `--mode remote`, blocked in `--mode strict`).
- **Remediation classifier (`src/osiris_bench/gates/remediation.py`):** Added `"authentication required"` and `"please sign in"` to `auth_required` classification.
- **README & version bump:** Updated CLI harness table and quickstart for `agy_cli`; bumped version `0.2.0` → `0.2.1` in `pyproject.toml` and `src/osiris_bench/constants.py`.

## [0.2.0] - 2026-12-25

### Added
- **Shared CLI harness base (`src/osiris_bench/adapters/cli_agent.py`):** Introduced `BaseCliAgentAdapter` and OpenAI-payload translation helpers (`translate_openai_payload`, `build_tool_call_schema`, `normalize_tool_calls_from_json`) to run all existing probe packs against non-interactive agent CLIs without mutating frozen rubrics. Planned follow-ons: `codex_cli` (`v0.2.1`) and `agy_cli` (`v0.2.2`).
- **Claude Code CLI adapter (`src/osiris_bench/adapters/claude_cli.py`):** Built-in `claude_cli` runtime adapter (`osiris_bench.runtimes` entry point) invoking `claude -p --output-format json`.
  - Defaults to `--safe-mode --strict-mcp-config --no-session-persistence --permission-prompts none --tools ""` to strip user hooks, `CLAUDE.md`, plugins, and MCP servers while preserving OAuth/subscription auth.
  - Supports opt-in `--bare` for strict API-key-only CI isolation (disables OAuth/keychain).
  - Never passes `--fallback-model` so unavailable models fail closed honestly.
  - Translates `system` messages to `--system-prompt`, `response_format` to `--json-schema`, and `tools` to a strict JSON tool-call envelope schema with `--tools ""` (recording `translation_mode: "structured_tool_prompt"`).
  - Uses `--` before prompt text so prompts starting with `-` are never parsed as flags.
  - Captures `cost_usd`, `api_duration_ms`, `cli_duration_ms`, `cli_version`, `session_id`, `num_turns`, `model_usage_keys`, and `tps_basis`.
- **OpenAI API hardening (`src/osiris_bench/adapters/openai_compat.py`, `src/osiris_bench/gates/preflight.py`):**
  - Added `is_openai_hosted_url()` and automatic `max_tokens` → `max_completion_tokens` translation exclusively for hosted `api.openai.com` `o1`/`o3`/`o4`/`gpt-5` models (leaving `llama_server` and local/proxy servers unchanged).
  - Preflight emits a non-blocking `missing_api_key_env` warning when targeting `api.openai.com` without the configured API key environment variable set.
- **Additive harness telemetry & receipt fields (`src/osiris_bench/adapters/base.py`, `src/osiris_bench/receipts/bundle.py`):**
  - Added optional `cost_usd`, `api_duration_ms`, and `metadata` fields on `InferenceResult` and `quality-samples/*.json` (`normalized_result` / `metadata`), plus `runtime_obs_summary.harness_meta` in `campaign.json` (100% backward-compatible with `v0.1.0` receipts and `osiris verify`).
- **Extensible pipeline & CLI options (`src/osiris_bench/pipeline.py`, `src/osiris_bench/cli.py`):**
  - Added `adapter_options: dict[str, Any]` pass-through in `OsirisPipeline._build_adapter` and `run`.
  - Added `--effort`, `--max-budget-usd`, `--cli-bin`, and `--bare` flags on `osiris preflight` and `osiris run`.
  - Added `cli_runtimes` binary availability discovery to `osiris list-registry`.
- **Architecture blueprint (`docs/blueprints/2026-12-25_v0.2-cli-harnesses.md`):** Recorded approved v0.2 design decisions and roadmap.
- **Mocked CI test suites:**
  - `tests/test_cli_agent_and_claude.py`: deterministic subprocess tests for `BaseCliAgentAdapter`, `ClaudeCliAdapter`, receipt round-trip, strict-mode blocking, and remediation classification.
  - `tests/test_openai_compat.py`: local HTTP round-trip and hosted OpenAI API hardening tests.
- **README updates:** Added OpenAI API quickstart, `claude_cli` quickstart, CLI harness roadmap table, and opt-in live smoke command.

### Changed
- **Strict-mode guard (`src/osiris_bench/gates/preflight.py`, `src/osiris_bench/cli.py`, `src/osiris_bench/config/schema.py`):** Blocked `*_cli` runtimes in `--mode strict` (requiring `--mode remote` and honest `OBSERVED_UNVERIFIED_RUNTIME` verdicts) and defaulted `*_cli` runtimes to `mode: "remote"`.
- **Conformance registration (`src/osiris_bench/gates/conformance.py`):** Explicitly mapped `claude_cli` to `unverified_conformance_adapter` so it never fabricates `VERIFIED`.
- **Version bump:** `0.1.0` → `0.2.0` in `pyproject.toml` and `src/osiris_bench/constants.py`.

### Fixed
- **Remote & CLI failure classification (`src/osiris_bench/gates/remediation.py`):** Fixed a live smoke-test finding where remote `claude_cli` auth errors (`Not logged in · Please run /login`) and remote accuracy failures were misclassified as `applied_config_conformance` because `mode == "remote"` always leaves conformance `APPLIED_UNVERIFIED`. Now classifies `auth_required`, `cli_not_found`, and `accuracy_below_sla` accurately while keeping strict-mode `APPLIED_UNVERIFIED` classified as `applied_config_conformance`.

## [0.1.0] - 2026-12-25

### Added
- Initial Apache-2.0 standalone release of `osiris-bench` (`osiris` CLI):
  - Zero-private-coupling architecture with Python entry-point plugin discovery (`osiris_bench.runtimes`, `osiris_bench.conformance`, `osiris_bench.probe_packs`) and CI leakage guard (`tests/test_no_private_leakage.py`).
  - Dynamic hardware detection (NVIDIA, AMD, Apple Silicon, CPU/RAM fallback) and zero-dependency GGUF memory estimator.
  - 5-tier `EffectiveConfigResolver` with per-flag provenance, sanitized architecture priors, and capability-based role specifications (`roles.yaml`).
  - Built-in `openai_compat` HTTP adapter and `llama_server` `/props` + `/slots` conformance adapter.
  - 6-axis 0-GPU preflight gate (`--mode strict` | `--mode remote`), 4-check postflight conformance validator (+ optional teardown settle), and deterministic failure classifier / remediation proposer.
  - Immutable hash-pinned receipt bundles (`preflight_dossier.json`, `campaign.json`, `postflight_verdict.json`, `quality-samples/*.json`), offline `osiris verify`, and rebuildable single-file `osiris.sqlite3` index.
  - 9 deterministic graders and 6 sanitized public probe packs (`core_json_v1`, `tool_calling_v1`, `long_context_v1`, `abstention_v1`, `capability_cliff_v1`, `code_exec_v1`) pinned by `rubric_sha256`.
  - Zero-dependency static HTML explorer (`osiris report`), GitHub Actions CI (`ci.yml`, `verify-receipts.yml`), and `docs/` documentation.
