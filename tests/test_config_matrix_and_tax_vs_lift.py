"""Tests for osiris-matrix/v1 validation, config_profile_id non-pooling, and Tax-vs-Lift."""

from __future__ import annotations

from pathlib import Path

import pytest

from osiris_bench.config.schema import compute_config_profile_sha256, validate_matrix_spec
from osiris_bench.scoring.calibration import evaluate_stack_tax_vs_lift
from osiris_bench.store.index import IndexStore


def test_validate_matrix_spec_merges_overrides_and_pins_profile_hash() -> None:
    spec = validate_matrix_spec(
        {
            "schema_version": "osiris-matrix/v1",
            "matrix_id": "test_ofat",
            "role_id": "coding_worker",
            "model_id": "demo-model",
            "base_overrides": {"ctx_size": 16384},
            "conditions": [
                {
                    "id": "anchor_raw",
                    "stage": "A",
                    "eval_layer": "bare_model",
                    "layer_preset": "benchmark_raw",
                    "nudge_policy": "none",
                    "nudge_retries": 0,
                },
                {
                    "id": "cand_think_off",
                    "stage": "B",
                    "eval_layer": "bare_model",
                    "layer_preset": "benchmark_raw",
                    "nudge_policy": "auto_on_recoverable",
                    "nudge_retries": 2,
                    "overrides": {"temperature": 0.0},
                    "adapter_options": {"enable_thinking": False},
                },
            ],
        },
        known_roles={"coding_worker"},
    )
    assert spec["conditions"][0]["overrides"] == {"ctx_size": 16384}
    assert spec["conditions"][1]["overrides"] == {"ctx_size": 16384, "temperature": 0.0}
    assert spec["conditions"][0]["config_profile_sha256"] != spec["conditions"][1]["config_profile_sha256"]
    expected_sha = compute_config_profile_sha256(
        {
            "eval_layer": "bare_model",
            "tool_surface": None,
            "tool_protocol": None,
            "harness_id": None,
            "layer_preset": "benchmark_raw",
            "nudge_policy": "auto_on_recoverable",
            "nudge_retries_max": 2,
            "overrides": {"ctx_size": 16384, "temperature": 0.0},
            "adapter_options": {"enable_thinking": False},
        }
    )
    assert spec["conditions"][1]["config_profile_sha256"] == expected_sha


def test_validate_matrix_spec_rejects_unknown_role_and_duplicate_id() -> None:
    with pytest.raises(ValueError, match="Unknown role_id"):
        validate_matrix_spec(
            {
                "matrix_id": "bad",
                "role_id": "nonexistent",
                "conditions": [{"id": "a"}, {"id": "b"}],
            },
            known_roles={"coding_worker"},
        )
    with pytest.raises(ValueError, match="Duplicate condition id"):
        validate_matrix_spec(
            {
                "matrix_id": "dup",
                "role_id": "coding_worker",
                "conditions": [{"id": "a"}, {"id": "a"}],
            },
            known_roles={"coding_worker"},
        )


def test_evaluate_stack_tax_vs_lift_rules() -> None:
    lifted = evaluate_stack_tax_vs_lift(
        baseline_run={"ttc_ms_p50": 5000.0, "tokens_per_solved_task": 200.0},
        candidate_run={"ttc_ms_p50": 5400.0, "tokens_per_solved_task": 240.0, "nudge_lift": 0.1},
        first_pass_delta=0.0,
        resolved_delta=0.1,
        fixed_count=2,
        regressed_count=0,
        reps_seen=3,
    )
    assert lifted["stack_promotion_eligible"] is True
    assert lifted["reason"] == "lifted_resolved_accuracy"
    assert lifted["pareto_dominant"] is False

    regressed = evaluate_stack_tax_vs_lift(
        baseline_run={"ttc_ms_p50": 5000.0, "tokens_per_solved_task": 200.0},
        candidate_run={"ttc_ms_p50": 4000.0, "tokens_per_solved_task": 150.0},
        first_pass_delta=-0.1,
        resolved_delta=-0.1,
        fixed_count=0,
        regressed_count=1,
        reps_seen=3,
    )
    assert regressed["stack_promotion_eligible"] is False
    assert regressed["reason"] == "regressed_vs_anchor"

    cheaper = evaluate_stack_tax_vs_lift(
        baseline_run={"ttc_ms_p50": 5000.0, "tokens_per_solved_task": 200.0},
        candidate_run={"ttc_ms_p50": 3500.0, "tokens_per_solved_task": 150.0},
        first_pass_delta=0.0,
        resolved_delta=0.0,
        fixed_count=0,
        regressed_count=0,
        reps_seen=3,
    )
    assert cheaper["stack_promotion_eligible"] is True
    assert cheaper["pareto_dominant"] is True
    assert cheaper["reason"] == "efficiency_gain_same_accuracy"

    # Regression: tiny p50 dip must NOT qualify when tokens/solved or p90 regressed.
    noisy_nudge = evaluate_stack_tax_vs_lift(
        baseline_run={"ttc_ms_p50": 1000.0, "ttc_ms_p90": 2000.0, "tokens_per_solved_task": 200.0},
        candidate_run={"ttc_ms_p50": 951.82, "ttc_ms_p90": 5036.09, "tokens_per_solved_task": 594.44},
        first_pass_delta=0.0,
        resolved_delta=0.0,
        fixed_count=0,
        regressed_count=0,
        reps_seen=3,
    )
    assert noisy_nudge["stack_promotion_eligible"] is False
    assert noisy_nudge["pareto_dominant"] is False
    assert noisy_nudge["reason"] == "no_lift_or_efficiency_gain"

    # Regression: tiny -24ms p50 jitter on an identical config must NOT clear deadband.
    jitter_only = evaluate_stack_tax_vs_lift(
        baseline_run={"ttc_ms_p50": 1125.65, "ttc_ms_p90": 2289.30, "tokens_per_solved_task": 619.27},
        candidate_run={"ttc_ms_p50": 1101.64, "ttc_ms_p90": 2288.91, "tokens_per_solved_task": 619.27},
        first_pass_delta=0.0,
        resolved_delta=0.0,
        fixed_count=0,
        regressed_count=0,
        reps_seen=3,
    )
    assert jitter_only["stack_promotion_eligible"] is False
    assert jitter_only["pareto_dominant"] is False
    assert jitter_only["reason"] == "no_lift_or_efficiency_gain"

    # Real token efficiency gain clears the deadband even when p50 is flat.
    token_win = evaluate_stack_tax_vs_lift(
        baseline_run={"ttc_ms_p50": 1125.65, "ttc_ms_p90": 2289.30, "tokens_per_solved_task": 619.27},
        candidate_run={"ttc_ms_p50": 1125.65, "ttc_ms_p90": 2289.30, "tokens_per_solved_task": 598.0},
        first_pass_delta=0.0,
        resolved_delta=0.0,
        fixed_count=0,
        regressed_count=0,
        reps_seen=3,
    )
    assert token_win["stack_promotion_eligible"] is True
    assert token_win["pareto_dominant"] is True
    assert token_win["reason"] == "efficiency_gain_same_accuracy"

    # Symmetric deadband: tier2_pre_turn_only -27.2 tok win with +35ms (~3%) jitter passes.
    sym_win = evaluate_stack_tax_vs_lift(
        baseline_run={"ttc_ms_p50": 1100.0, "ttc_ms_p90": 2200.0, "tokens_per_solved_task": 600.0},
        candidate_run={"ttc_ms_p50": 1135.0, "ttc_ms_p90": 2250.0, "tokens_per_solved_task": 572.8},
        first_pass_delta=0.0,
        resolved_delta=0.0,
        fixed_count=0,
        regressed_count=0,
        reps_seen=3,
    )
    assert sym_win["p50_deadband_ms"] == 55.0
    assert sym_win["p90_deadband_ms"] == 110.0
    assert sym_win["stack_promotion_eligible"] is True
    assert sym_win["pareto_dominant"] is True
    assert sym_win["reason"] == "efficiency_gain_same_accuracy"

    # Symmetric deadband still blocks a genuine >5% p50 slowdown.
    real_slowdown = evaluate_stack_tax_vs_lift(
        baseline_run={"ttc_ms_p50": 1100.0, "ttc_ms_p90": 2200.0, "tokens_per_solved_task": 600.0},
        candidate_run={"ttc_ms_p50": 1180.0, "ttc_ms_p90": 2200.0, "tokens_per_solved_task": 572.8},
        first_pass_delta=0.0,
        resolved_delta=0.0,
        fixed_count=0,
        regressed_count=0,
        reps_seen=3,
    )
    assert real_slowdown["stack_promotion_eligible"] is False
    assert real_slowdown["reason"] == "no_lift_or_efficiency_gain"


def test_paired_ablation_excludes_infra_and_unrunnable_samples() -> None:
    from osiris_bench.scoring.calibration import compute_paired_ablation

    base_run = {
        "run_id": "base",
        "ttc_ms_p50": 1000.0,
        "ttc_ms_p90": 2000.0,
        "tokens_per_solved_task": 200.0,
        "samples": [
            {
                "pack_id": "p",
                "probe_id": "cold_one",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": False, "outcome": "cold_load_timeout", "detail": "cold_load_timeout"},
                "normalized_result": {"prompt_tokens": 100, "completion_tokens": 0, "total_ms": 60000.0},
            },
            {
                "pack_id": "p",
                "probe_id": "too_big",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": False, "detail": "exceed_context_size_error"},
                "normalized_result": {"prompt_tokens": 40000, "completion_tokens": 0, "total_ms": 50.0},
            },
            {
                "pack_id": "p",
                "probe_id": "real_probe",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": True},
                "normalized_result": {"prompt_tokens": 100, "completion_tokens": 50, "total_ms": 500.0},
            },
        ],
    }
    cand_run = {
        "run_id": "cand",
        "ttc_ms_p50": 1000.0,
        "ttc_ms_p90": 2000.0,
        "tokens_per_solved_task": 200.0,
        "samples": [
            {
                "pack_id": "p",
                "probe_id": "cold_one",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": True},
                "normalized_result": {"prompt_tokens": 100, "completion_tokens": 50, "total_ms": 500.0},
            },
            {
                "pack_id": "p",
                "probe_id": "too_big",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": False, "detail": "wrong answer"},
                "normalized_result": {"prompt_tokens": 40000, "completion_tokens": 50, "total_ms": 500.0},
            },
            {
                "pack_id": "p",
                "probe_id": "real_probe",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": True},
                "normalized_result": {"prompt_tokens": 100, "completion_tokens": 50, "total_ms": 500.0},
            },
        ],
    }
    res = compute_paired_ablation(base_run, cand_run)
    assert res["shared_samples"] == 1
    assert res["excluded_infra_count"] == 2
    assert res["excluded_infra_keys"] == ["p/cold_one#r1", "p/too_big#r1"]
    assert res["fixed"] == []
    assert res["recovered_delta"] == 0.0
    assert res["tax_vs_lift"]["resolved_delta"] == 0.0
    assert res["stack_promotion_eligible"] is False
    assert res["tax_vs_lift"]["excluded_infra_count"] == 2


def test_runtime_contract_parity_preflight_blocks_and_skews() -> None:
    from osiris_bench.gates.preflight import PreflightRequest, run_preflight

    contract = {"ctx_per_slot": 32768, "parallel": 1, "temperature": 0.0, "warmups": 1}

    # qwen4 effective 16k/slot (32768 / 2) vs 32k contract -> BLOCK
    blocked = run_preflight(
        PreflightRequest(
            model_id="qwen4",
            runtime_id="openai_compat",
            role_id="coding_worker",
            mode="remote",
            settings={"ctx_size": 32768, "parallel": 2, "temperature": 0.0},
            warmups=1,
            runtime_contract=contract,
        )
    )
    assert blocked["status"] == "BLOCK"
    codes = {b["code"] for b in blocked["blockers"]}
    assert "runtime_contract_ctx_per_slot_mismatch" in codes
    assert "runtime_contract_parallel_mismatch" in codes
    assert blocked["axes"]["parameters"]["ctx_per_slot"] == 16384

    # Cold run with warmups=0 under runtime_contract -> BLOCK
    no_warmup = run_preflight(
        PreflightRequest(
            model_id="qwen3-8",
            runtime_id="openai_compat",
            role_id="coding_worker",
            mode="remote",
            settings={"ctx_size": 32768, "parallel": 1, "temperature": 0.0},
            warmups=0,
            runtime_contract=contract,
        )
    )
    assert no_warmup["status"] == "BLOCK"
    assert any(b["code"] == "insufficient_warmups" for b in no_warmup["blockers"])

    # Declared model limitation records limitation_skew and out_of_envelope instead of blocking
    skewed = run_preflight(
        PreflightRequest(
            model_id="small-model",
            runtime_id="openai_compat",
            role_id="coding_worker",
            mode="remote",
            settings={"ctx_size": 16384, "parallel": 1, "temperature": 0.0},
            warmups=1,
            runtime_contract=contract,
            model_limitations={
                "small-model": {"max_ctx_per_slot": 16384, "limitation_reason": "8 GiB VRAM ceiling"}
            },
        )
    )
    assert skewed["status"] == "PASS"
    assert skewed["out_of_envelope"] is True
    assert skewed["limitation_skew"][0]["field"] == "ctx_per_slot"
    assert skewed["limitation_skew"][0]["limitation_reason"] == "8 GiB VRAM ceiling"

    # Matching contract passes cleanly
    clean = run_preflight(
        PreflightRequest(
            model_id="qwen3-8",
            runtime_id="openai_compat",
            role_id="coding_worker",
            mode="remote",
            settings={"ctx_size": 32768, "parallel": 1, "temperature": 0.0},
            warmups=1,
            runtime_contract=contract,
        )
    )
    assert clean["status"] == "PASS"
    assert "limitation_skew" not in clean
    assert "setting_skew" not in clean


def test_validate_matrix_spec_accepts_runtime_contract_and_limitations() -> None:
    spec = validate_matrix_spec(
        {
            "schema_version": "osiris-matrix/v1",
            "matrix_id": "parity_v3",
            "role_id": "coding_worker",
            "runtime_contract": {
                "ctx_per_slot": 32768,
                "parallel": 1,
                "temperature": 0.0,
                "warmups": 1,
                "max_turn_wall_s": 120.0,
            },
            "model_limitations": {"tiny": {"max_ctx_per_slot": 16384, "limitation_reason": "VRAM"}},
            "conditions": [{"id": "base"}, {"id": "cand", "nudge_policy": "auto_on_recoverable", "nudge_retries": 2}],
        },
        known_roles={"coding_worker"},
    )
    assert spec["runtime_contract"]["ctx_per_slot"] == 32768
    assert spec["runtime_contract"]["max_turn_wall_s"] == 120.0
    assert spec["warmups"] == 1
    assert spec["model_limitations"]["tiny"]["max_ctx_per_slot"] == 16384
    with pytest.raises(ValueError, match="runtime_contract.ctx_per_slot"):
        validate_matrix_spec(
            {
                "matrix_id": "bad_contract",
                "role_id": "coding_worker",
                "runtime_contract": {"ctx_per_slot": 0},
                "conditions": [{"id": "base"}, {"id": "cand", "nudge_policy": "auto_on_recoverable", "nudge_retries": 2}],
            },
            known_roles={"coding_worker"},
        )


def test_validate_matrix_spec_rejects_duplicates_conflicts_and_bad_enums() -> None:
    with pytest.raises(ValueError, match="Duplicate config_profile_sha256"):
        validate_matrix_spec(
            {
                "matrix_id": "dup_sha",
                "role_id": "coding_worker",
                "conditions": [{"id": "base"}, {"id": "cand"}],
            },
            known_roles={"coding_worker"},
        )
    with pytest.raises(ValueError, match="Conflicting warmups"):
        validate_matrix_spec(
            {
                "matrix_id": "bad_warm",
                "role_id": "coding_worker",
                "warmups": 0,
                "runtime_contract": {"warmups": 1},
                "conditions": [{"id": "base"}, {"id": "cand", "nudge_policy": "auto_on_recoverable", "nudge_retries": 2}],
            },
            known_roles={"coding_worker"},
        )
    with pytest.raises(ValueError, match="Contradictory nudge config"):
        validate_matrix_spec(
            {
                "matrix_id": "bad_nudge",
                "role_id": "coding_worker",
                "conditions": [{"id": "base", "nudge_policy": "none", "nudge_retries": 2}, {"id": "cand"}],
            },
            known_roles={"coding_worker"},
        )
    with pytest.raises(ValueError, match="min_max_tokens must be > 0"):
        validate_matrix_spec(
            {
                "matrix_id": "bad_mmt",
                "role_id": "coding_worker",
                "min_max_tokens": 0,
                "conditions": [{"id": "base"}, {"id": "cand", "nudge_policy": "auto_on_recoverable", "nudge_retries": 2}],
            },
            known_roles={"coding_worker"},
        )


def test_turn1_variance_unattributed_and_excluded_outcome_metadata() -> None:
    from osiris_bench.gates.postflight import is_excluded_outcome
    from osiris_bench.scoring.calibration import compute_paired_ablation

    # Real receipt shape puts outcome_class / stop_reason under sample["metadata"].
    assert is_excluded_outcome({"metadata": {"outcome_class": "failed_infra", "stop_reason": "prompt_exceeds_ctx"}}) is True
    assert is_excluded_outcome({"metadata": {"outcome_class": "failed_turn_timeout", "timed_out": True}}) is False
    assert is_excluded_outcome({"metadata": {"outcome_class": "passed"}}) is False

    # Turn 1 stochastic variance without causal recovery must NOT earn stack_promotion_eligible.
    tv = evaluate_stack_tax_vs_lift(
        baseline_run={"verdict": "VERIFIED", "ttc_ms_p50": 1000.0, "tokens_per_solved_task": 200.0},
        candidate_run={
            "verdict": "VERIFIED",
            "ttc_ms_p50": 1000.0,
            "tokens_per_solved_task": 200.0,
            "nudge_triggered_count": 0,
            "nudge_recovered_count": 0,
            "tool_loop_recovered_count": 0,
        },
        first_pass_delta=0.1,
        resolved_delta=0.1,
        fixed_count=1,
        regressed_count=0,
        reps_seen=3,
    )
    assert tv["stack_promotion_eligible"] is False
    assert tv["reason"] == "turn1_variance_unattributed"

    # Low repeat power and excluded infra also fail closed.
    lp = evaluate_stack_tax_vs_lift(
        baseline_run={"verdict": "VERIFIED"},
        candidate_run={"verdict": "VERIFIED", "nudge_recovered_count": 1},
        first_pass_delta=0.0,
        resolved_delta=0.1,
        fixed_count=1,
        regressed_count=0,
        reps_seen=1,
    )
    assert lp["stack_promotion_eligible"] is False
    assert lp["reason"] == "low_repeat_power"

    # Paired ablation detects shared_turn1_fingerprint across samples.
    base_run = {
        "run_id": "b",
        "verdict": "VERIFIED",
        "samples": [
            {
                "pack_id": "p",
                "probe_id": "x",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": False, "recovered_ok": False},
                "normalized_result": {"prompt_tokens": 10, "completion_tokens": 10, "total_ms": 10.0},
                "metadata": {"turn1_fingerprint": "fp-abc"},
            }
        ],
    }
    cand_run = {
        "run_id": "c",
        "verdict": "VERIFIED",
        "nudge_recovered_count": 1,
        "samples": [
            {
                "pack_id": "p",
                "probe_id": "x",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": False, "recovered_ok": True},
                "normalized_result": {"prompt_tokens": 20, "completion_tokens": 20, "total_ms": 20.0},
                "metadata": {"turn1_fingerprint": "fp-abc"},
            }
        ],
    }
    pa = compute_paired_ablation(base_run, cand_run)
    assert pa["shared_turn1_fingerprint"] is True


def test_ablate_reuses_turn1_across_nudge_conditions(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from osiris_bench.constants import canonical_sha256
    from osiris_bench.pipeline import OsirisPipeline

    rubric = {"expected": {"ok": True}}
    pack_path = tmp_path / "p_dedup.json"
    pack_path.write_text(
        __import__("json").dumps(
            {
                "schema_version": "osiris-probe-pack/v1",
                "pack_id": "tmp_dedup_pack",
                "modality": "text",
                "covers_capabilities": ["json_schema_strict", "tool_calling"],
                "probes": [
                    {
                        "probe_id": "p1",
                        "grader": "json_object_exact",
                        "input": {"messages": [{"role": "user", "content": "hi"}]},
                        "rubric": rubric,
                        "rubric_sha256": canonical_sha256(rubric),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class _CountingAdapter:
        runtime_kind = "openai_compat"
        supports_applied_config_probe = False

        def __init__(self) -> None:
            self.calls = 0

        def observe_runtime_config(self) -> dict:
            return {}

        def execute_request(self, payload: dict):
            self.calls += 1
            # Turn 1 fails grading; Turn 2 (nudge retry) passes.
            content = "not json" if self.calls == 1 else '{"ok": true}'
            return SimpleNamespace(
                content=content,
                tool_calls=[],
                finish_reason="stop",
                prompt_tokens=10,
                completion_tokens=10,
                ttft_ms=5.0,
                total_ms=20.0,
                prefill_tps=100.0,
                decode_tps=50.0,
                cost_usd=None,
                api_duration_ms=None,
                metadata={},
                error=None,
            )

    adapter = _CountingAdapter()
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "idx.sqlite3")
    abl = pipe.ablate(
        model_id="demo",
        role_id="router_triage",
        mode="remote",
        probe_pack_ids=[str(pack_path)],
        warmups=0,
        repetitions=1,
        adapter_factory=lambda _c: adapter,
        conditions=[
            {"label": "raw_none", "eval_layer": "bare_model", "nudge_policy": "none", "nudge_retries": 0},
            {
                "label": "raw_nudge2",
                "eval_layer": "bare_model",
                "nudge_policy": "auto_on_recoverable",
                "nudge_retries": 2,
            },
        ],
    )
    # Only 2 upstream calls total (Turn 1 once + Turn 2 nudge retry once), NOT 3!
    assert adapter.calls == 2
    assert abl["conditions"][0]["turn1_reused"] is False
    assert abl["conditions"][1]["turn1_reused"] is True
    assert abl["conditions"][0]["turn1_fingerprint"] == abl["conditions"][1]["turn1_fingerprint"]
    assert abl["comparisons"][0]["shared_turn1_fingerprint"] is True


def test_find_cached_run_respects_full_stratum(tmp_path: Path) -> None:
    store = IndexStore(tmp_path / "osiris.sqlite3")
    with store._connect() as con:
        con.execute(
            """
            INSERT INTO indexed_runs (
                run_id, run_dir, recorded_at, model_id, runtime_id, hardware_signature,
                role_id, mode, settings_hash, settings_json, verdict, promotion_eligible,
                pack_set_hash, probe_count, eval_layer, tool_surface, tool_protocol,
                harness_id, harness_version, nudge_policy, nudge_retries_max,
                config_profile_id, config_profile_sha256, dossier_sha256, samples_json
            ) VALUES ('r1', ?, '2026-12-30T00:00:00Z', 'm', 'rt', 'hw', 'r', 'strict', 'sh', '{}',
                      'VERIFIED', 1, 'psh1', 1, 'bare_model', 'none', 'none', 'none', 'v1', 'none', 0,
                      'p1', 'csha1', 'dsha', '[]')
            """,
            (str(tmp_path / "r1"),),
        )
    assert (
        store.find_cached_run("m", "rt", "hw", "r", "sh", eval_layer="bare_model", nudge_policy="none", nudge_retries_max=0, pack_set_hash="psh1")
        is not None
    )
    assert (
        store.find_cached_run("m", "rt", "hw", "r", "sh", eval_layer="hooked_runtime", nudge_policy="none", nudge_retries_max=0, pack_set_hash="psh1")
        is None
    )
    assert (
        store.find_cached_run("m", "rt", "hw", "r", "sh", eval_layer="bare_model", nudge_policy="auto_on_recoverable", nudge_retries_max=2, pack_set_hash="psh1")
        is None
    )
    assert (
        store.find_cached_run("m", "rt", "hw", "r", "sh", eval_layer="bare_model", nudge_policy="none", nudge_retries_max=0, pack_set_hash="psh_other")
        is None
    )


def test_runtime_contract_fails_closed_on_unobserved_fields() -> None:
    from osiris_bench.gates.preflight import PreflightRequest, run_preflight

    unobs = run_preflight(
        PreflightRequest(
            model_id="qwen3-8",
            runtime_id="openai_compat",
            role_id="coding_worker",
            mode="remote",
            settings={},
            warmups=1,
            runtime_contract={"ctx_per_slot": 32768, "parallel": 1, "temperature": 0.0, "warmups": 1},
        )
    )
    assert unobs["status"] == "BLOCK"
    codes = {b["code"] for b in unobs["blockers"]}
    assert "runtime_contract_ctx_per_slot_unobserved" in codes
    assert "runtime_contract_parallel_unobserved" in codes
    assert "runtime_contract_param_unobserved" in codes


def test_compare_runs_stratifies_by_config_profile_id(tmp_path: Path) -> None:
    store = IndexStore(tmp_path / "osiris.sqlite3")
    with store._connect() as con:
        for rid, pid in (("r1", "profile_a"), ("r2", "profile_b")):
            con.execute(
                """
                INSERT INTO indexed_runs (
                    run_id, run_dir, recorded_at, model_id, runtime_id, hardware_signature,
                    role_id, mode, settings_hash, settings_json, verdict, promotion_eligible,
                    pack_set_hash, probe_count, eval_layer, tool_surface, tool_protocol,
                    harness_id, harness_version, nudge_policy, nudge_retries_max,
                    config_profile_id, dossier_sha256, samples_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '{}', 'VERIFIED', 1, 'psh1', 1,
                          'bare_model', 'none', 'none', 'none', 'v1', 'none', 0, ?, 'dsha', '[]')
                """,
                (rid, str(tmp_path / rid), "2026-12-28T00:00:00Z", "m", "rt", "hw", "r", "strict", "sh", pid),
            )
    cmp_res = store.compare_runs()
    assert cmp_res["group_count"] == 2
    assert {g["config_profile_id"] for g in cmp_res["groups"]} == {"profile_a", "profile_b"}
    filtered = store.compare_runs(config_profile_id="profile_a")
    assert filtered["group_count"] == 1
    assert filtered["groups"][0]["config_profile_id"] == "profile_a"


def test_shared_turn1_fingerprint_does_not_mask_first_pass_drift() -> None:
    from osiris_bench.scoring.calibration import evaluate_stack_tax_vs_lift

    res = evaluate_stack_tax_vs_lift(
        baseline_run={"run_id": "b", "verdict": "VERIFIED"},
        candidate_run={
            "run_id": "c",
            "verdict": "VERIFIED",
            "nudge_triggered_count": 0,
            "nudge_recovered_count": 0,
            "tool_loop_recovered_count": 0,
        },
        first_pass_delta=0.25,
        resolved_delta=0.25,
        fixed_count=1,
        regressed_count=0,
        reps_seen=3,
        shared_turn1_fingerprint=True,
    )
    assert res["stack_promotion_eligible"] is False
    assert res["reason"] == "turn1_variance_unattributed"
