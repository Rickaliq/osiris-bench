"""Regression tests for pytest_exec exit-code-5, token floor, and truncation grading guards."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from osiris_bench.constants import canonical_sha256
from osiris_bench.gates.postflight import _check_first_pass_grading
from osiris_bench.packs.registry import validate_probe_pack
from osiris_bench.pipeline import OsirisPipeline
from osiris_bench.scoring.grader_modules.code_graders import grade_pytest_exec


def test_grade_pytest_exec_rejects_bare_assert_exit_5() -> None:
    ok, detail = grade_pytest_exec(
        rubric={"test_harness": "assert add(1, 2) == 3\n"},
        content="```python\ndef add(a, b):\n    return a + b\n```",
    )
    assert ok is False
    assert detail == "invalid_rubric:pytest_no_tests_collected"


def test_validate_probe_pack_rejects_bare_assert_pytest_harness() -> None:
    rubric = {"test_harness": "assert add(1, 2) == 3\n"}
    pack = {
        "schema_version": "osiris-probe-pack/v1",
        "pack_id": "test_bad_pytest",
        "modality": "text",
        "covers_capabilities": ["coding_edit"],
        "probes": [
            {
                "probe_id": "p1",
                "grader": "pytest_exec",
                "input": {"messages": [{"role": "user", "content": "fix"}], "max_tokens": 256},
                "rubric": rubric,
                "rubric_sha256": canonical_sha256(rubric),
            }
        ],
    }
    errors = validate_probe_pack(pack)
    assert any("pytest_exec test_harness" in e for e in errors)


def test_grade_measured_probes_emits_mean_and_nudge_efficiency_metrics() -> None:
    role_spec = {"slas": {"first_pass_accuracy_min": 0.5}}
    results = [
        {
            "phase": "warm",
            "first_pass_ok": True,
            "recovered_ok": True,
            "finish_reason": "stop",
            "prompt_tokens": 50,
            "completion_tokens": 50,
            "total_ms": 100.0,
            "metadata": {"nudge_policy": "auto_on_recoverable", "nudge_attempts": 0, "ttc_ms": 100.0},
        },
        {
            "phase": "warm",
            "first_pass_ok": False,
            "recovered_ok": True,
            "finish_reason": "stop",
            "prompt_tokens": 100,
            "completion_tokens": 200,
            "total_ms": 500.0,
            "metadata": {
                "nudge_policy": "auto_on_recoverable",
                "nudge_attempts": 1,
                "nudge_prompt_tokens": 60,
                "nudge_completion_tokens": 140,
                "nudge_ms": 300.0,
                "ttc_ms": 500.0,
                "turns_to_pass": 2,
            },
        },
    ]
    c3, fpa, rca = _check_first_pass_grading(
        role_spec, results, eval_ctx={"nudge_policy": "auto_on_recoverable", "nudge_retries_max": 2}
    )
    assert fpa == 0.5
    assert rca == 1.0
    assert c3["mean_tokens_all_tasks"] == 200.0
    assert c3["tokens_per_solved_task"] == 200.0
    assert c3["nudge_tokens_per_recovered"] == 200.0


class _FakeAdapter:
    runtime_kind = "openai_compat"
    supports_applied_config_probe = False

    def __init__(self, responses: list[dict]) -> None:
        self.responses = list(responses)
        self.seen_payloads: list[dict] = []

    def observe_runtime_config(self) -> dict:
        return {}

    def execute_request(self, payload: dict):
        self.seen_payloads.append(dict(payload))
        r = self.responses.pop(0)
        return SimpleNamespace(
            content=r.get("content", ""),
            tool_calls=r.get("tool_calls", []),
            finish_reason=r.get("finish_reason", "stop"),
            prompt_tokens=r.get("prompt_tokens", 10),
            completion_tokens=r.get("completion_tokens", 10),
            ttft_ms=5.0,
            total_ms=20.0,
            prefill_tps=100.0,
            decode_tps=50.0,
            cost_usd=None,
            api_duration_ms=None,
            metadata={},
            error=None,
        )


def test_pipeline_floors_max_tokens_and_rejects_truncated_retry(tmp_path: Path) -> None:
    import json

    rubric = {"expected": {"ok": True}}
    pack_path = tmp_path / "p.json"
    pack_path.write_text(
        json.dumps(
            {
                "schema_version": "osiris-probe-pack/v1",
                "pack_id": "tmp_floor_pack",
                "modality": "text",
                "covers_capabilities": ["json_schema_strict", "tool_calling"],
                "probes": [
                    {
                        "probe_id": "p_floor",
                        "grader": "json_object_exact",
                        "input": {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 192},
                        "rubric": rubric,
                        "rubric_sha256": canonical_sha256(rubric),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    adapter = _FakeAdapter(
        [
            {"content": "not json", "finish_reason": "stop"},
            {"content": '{"ok": true}', "finish_reason": "length"},
        ]
    )
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "idx.sqlite3")
    res = pipe.run(
        model_id="test-model",
        role_id="router_triage",
        mode="remote",
        probe_pack_ids=[str(pack_path)],
        warmups=0,
        repetitions=1,
        adapter=adapter,
        overrides={"min_max_tokens": 1024},
        nudge_policy="auto_on_recoverable",
        nudge_retries=2,
    )
    assert adapter.seen_payloads[0]["max_tokens"] == 1024
    assert adapter.seen_payloads[1]["max_tokens"] == 1024
    assert res["verdict"]["resolved_accuracy"] == 0.0
    assert res["verdict"]["nudge_skipped_count"] == 1


def test_tool_loop_recovery_does_not_inflate_nudge_lift() -> None:
    role_spec = {"slas": {"first_pass_accuracy_min": 0.5}}
    results = [
        {
            "phase": "warm",
            "first_pass_ok": True,
            "recovered_ok": True,
            "finish_reason": "stop",
            "prompt_tokens": 50,
            "completion_tokens": 50,
            "total_ms": 100.0,
            "metadata": {"nudge_policy": "none", "nudge_attempts": 0, "outcome": "pass_at_1", "tool_loop_turns": 1},
        },
        {
            "phase": "warm",
            "first_pass_ok": False,
            "recovered_ok": True,
            "finish_reason": "stop",
            "prompt_tokens": 100,
            "completion_tokens": 100,
            "total_ms": 300.0,
            "metadata": {"nudge_policy": "none", "nudge_attempts": 0, "outcome": "pass_tool_loop", "tool_loop_turns": 2},
        },
    ]
    c3, fpa, rca = _check_first_pass_grading(
        role_spec, results, eval_ctx={"nudge_policy": "none", "nudge_retries_max": 0}
    )
    assert fpa == 0.5
    assert rca == 1.0
    assert c3["nudge_lift"] == 0.0
    assert c3["tool_loop_recovered_count"] == 1
    assert c3["tool_loop_lift"] == 0.5


def test_index_store_roundtrips_mean_and_nudge_tokens_for_tax_vs_lift(tmp_path: Path) -> None:
    import json

    from osiris_bench.scoring.calibration import evaluate_stack_tax_vs_lift
    from osiris_bench.store.index import IndexStore

    store = IndexStore(tmp_path / "osiris.sqlite3")
    base_dir = tmp_path / "r_base"
    cand_dir = tmp_path / "r_cand"
    for rdir, rid, mean_tok, tps, n_rec in (
        (base_dir, "r_base", 500.0, 500.0, None),
        (cand_dir, "r_cand", 650.0, 550.0, 1200.0),
    ):
        rdir.mkdir()
        dossier = {
            "schema_version": "osiris-dossier/v1",
            "run_id": rid,
            "recorded_at": "2026-12-30T00:00:00Z",
            "dossier_sha256": "a" * 64,
            "target": {
                "model_id": "m1",
                "runtime_id": "thoth_gateway",
                "hardware_signature": "gpu0",
                "role_id": "long_context",
                "mode": "remote",
                "settings": {},
                "settings_hash": "h1",
                "eval_context": {
                    "eval_layer": "bare_model",
                    "tool_surface": "none",
                    "tool_protocol": "none",
                    "nudge_policy": "none" if n_rec is None else "auto_on_recoverable",
                    "nudge_retries_max": 0 if n_rec is None else 2,
                },
            },
            "probes": {"pack_ids": ["p1"], "pack_set_hash": "ps1", "probe_count": 1},
            "metrics": {},
        }
        verdict = {
            "schema_version": "osiris-postflight-verdict/v1",
            "verdict": "VERIFIED",
            "promotion_eligible": n_rec is None,
            "first_pass_accuracy": 0.5,
            "recovered_accuracy": 0.5 if n_rec is None else 1.0,
            "resolved_accuracy": 0.5 if n_rec is None else 1.0,
            "nudge_lift": 0.0 if n_rec is None else 0.5,
            "tool_loop_recovered_count": 0,
            "tool_loop_lift": 0.0,
            "tokens_per_solved_task": tps,
            "mean_tokens_all_tasks": mean_tok,
            "nudge_tokens_per_recovered": n_rec,
            "checks": {"repetition_stability": {}},
        }
        (rdir / "preflight_dossier.json").write_text(json.dumps(dossier), encoding="utf-8")
        (rdir / "postflight_verdict.json").write_text(json.dumps(verdict), encoding="utf-8")
        (rdir / "campaign.json").write_text(json.dumps({"samples": []}), encoding="utf-8")
        store.index_run_dir(rdir)

    runs = {r["run_id"]: r for r in store.list_runs()}
    tvl = evaluate_stack_tax_vs_lift(
        baseline_run=runs["r_base"],
        candidate_run=runs["r_cand"],
        first_pass_delta=0.0,
        resolved_delta=0.5,
        fixed_count=1,
        regressed_count=0,
        reps_seen=3,
    )
    assert tvl["mean_tokens_all_tasks_delta"] == 150.0
    assert tvl["nudge_tokens_per_recovered"] == 1200.0
    assert tvl["tool_loop_lift"] == 0.0
