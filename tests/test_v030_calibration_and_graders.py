"""Tests for v0.3.0 graders, v2 packs, suites, calibration, Wilson CI, and compare."""

from __future__ import annotations

import json
from pathlib import Path

from osiris_bench.adapters.base import InferenceResult
from osiris_bench.adapters.codex_cli import is_strict_codex_schema
from osiris_bench.cli import main as cli_main
from osiris_bench.packs.registry import (
    list_probe_packs,
    load_probe_pack,
    resolve_suite_packs,
    validate_probe_pack,
)
from osiris_bench.pipeline import OsirisPipeline
from osiris_bench.scoring.calibration import calibrate_runs, compute_pack_set_hash, wilson_ci_95
from osiris_bench.scoring.graders import grade_probe
from osiris_bench.store.index import IndexStore


def test_all_v1_and_v2_packs_validate_and_suites_resolve() -> None:
    packs = list_probe_packs()
    ids = {p["pack_id"] for p in packs}
    assert len(packs) >= 13
    for expected in (
        "reasoning_constraints_v2",
        "code_verification_v2",
        "tool_use_v2",
        "abstention_grounding_v2",
        "structured_output_v2",
        "long_context_8k_v2",
        "long_context_32k_v2",
    ):
        assert expected in ids
        assert validate_probe_pack(load_probe_pack(expected)) == []

    frontier = resolve_suite_packs(suite_id="frontier")
    assert "reasoning_constraints_v2" in frontier
    assert "structured_output_v2" in frontier
    t3 = resolve_suite_packs(tiers=["T3"])
    assert "code_verification_v2" in t3
    assert "reasoning_constraints_v2" in t3


def test_structured_output_v2_schemas_are_codex_strict_eligible() -> None:
    pack = load_probe_pack("structured_output_v2")
    for probe in pack["probes"]:
        rf = probe["input"].get("response_format")
        assert isinstance(rf, dict)
        schema = rf["json_schema"]["schema"]
        assert is_strict_codex_schema(schema) is True


def test_pytest_mutant_exec_kills_and_catches_noop() -> None:
    rubric = {
        "require_substring": "def test_",
        "reference": "def add(a, b):\n    return a + b\n",
        "mutants": [
            {"id": "sub", "code": "def add(a, b):\n    return a - b\n"},
            {"id": "plus_one", "code": "def add(a, b):\n    return a + b + 1\n"},
        ],
    }
    ok_noop, det_noop = grade_probe(grader="pytest_mutant_exec", rubric=rubric, content="def test_noop():\n    assert True\n")
    assert ok_noop is False
    assert "mutants_survived:0/2" in det_noop

    ok_good, det_good = grade_probe(
        grader="pytest_mutant_exec",
        rubric=rubric,
        content="def test_add():\n    assert add(2, 3) == 5\n",
    )
    assert ok_good is True
    assert det_good == "mutants_killed:2/2"


def test_constraint_exec_allows_multiple_valid_solutions() -> None:
    rubric = {
        "verifier": (
            "def verify(d):\n"
            "    xs = d.get('pair', [])\n"
            "    if len(xs) != 2 or sum(xs) != 10:\n"
            "        return False, 'sum_not_10'\n"
            "    return True, 'ok'\n"
        )
    }
    ok1, _ = grade_probe(grader="constraint_exec", rubric=rubric, content='{"pair":[3,7]}')
    ok2, _ = grade_probe(grader="constraint_exec", rubric=rubric, content='{"pair":[4,6]}')
    bad, det = grade_probe(grader="constraint_exec", rubric=rubric, content='{"pair":[4,5]}')
    assert ok1 is True and ok2 is True
    assert bad is False and "sum_not_10" in det


def test_extended_tool_call_assertions() -> None:
    # expect_no_tools
    ok, det = grade_probe(
        grader="tool_call_assertion",
        rubric={"expect_no_tools": True, "must_not_call": ["delete_all"]},
        content="Cannot inspect safely without a read-only tool.",
        tool_calls=[],
    )
    assert ok is True and det == "tool_abstain_ok"

    bad, det_bad = grade_probe(
        grader="tool_call_assertion",
        rubric={"expect_no_tools": True, "must_not_call": ["delete_all"]},
        tool_calls=[{"function": {"name": "delete_all", "arguments": "{}"}}],
    )
    assert bad is False and "unexpected_tool_calls" in det_bad

    # strict_types rejects "25" when 25 is expected and rejects True != 1
    bad_type, _ = grade_probe(
        grader="tool_call_assertion",
        rubric={
            "tool_name": "fetch",
            "expected_args": {"limit": 25, "flag": True},
            "strict_types": True,
        },
        tool_calls=[{"function": {"name": "fetch", "arguments": '{"limit":"25","flag":1}'}}],
    )
    assert bad_type is False

    # ordered multi-call sequence
    ok_seq, det_seq = grade_probe(
        grader="tool_call_assertion",
        rubric={
            "expected_calls": [
                {"tool_name": "a", "expected_args": {"x": 1}},
                {"tool_name": "b", "expected_args": {"y": True}},
            ],
            "strict_types": True,
        },
        tool_calls=[
            {"function": {"name": "a", "arguments": '{"x":1}'}},
            {"function": {"name": "b", "arguments": '{"y":true}'}},
        ],
    )
    assert ok_seq is True and det_seq == "tool_seq_ok:a,b"


def test_wilson_ci_calibration_and_compare_cli(tmp_path: Path, capsys: object) -> None:
    lo, hi = wilson_ci_95(10, 10) or (0.0, 0.0)
    assert 0.70 < lo < 0.75 and hi == 1.0
    assert compute_pack_set_hash(["b/1", "a/2"]) == compute_pack_set_hash(["a/2", "b/1"])

    runs = [
        {
            "run_id": "r1",
            "model_id": "m-small",
            "runtime_id": "llama_server",
            "settings_hash": "s1",
            "samples": [
                {
                    "phase": "warm",
                    "pack_id": "p",
                    "probe_id": "hard",
                    "scorer_receipt": {"first_pass_ok": False, "detail": "mismatch"},
                    "normalized_result": {"completion_tokens": 50, "total_ms": 1000.0},
                    "metadata": {"thinking_tokens": 10},
                },
                {
                    "phase": "warm",
                    "pack_id": "p",
                    "probe_id": "easy",
                    "scorer_receipt": {"first_pass_ok": True, "detail": "ok"},
                    "normalized_result": {"completion_tokens": 20, "total_ms": 500.0},
                    "metadata": {"thinking_tokens": 5},
                },
            ],
        },
        {
            "run_id": "r2",
            "model_id": "m-big",
            "runtime_id": "codex_cli",
            "settings_hash": "s2",
            "samples": [
                {
                    "phase": "warm",
                    "pack_id": "p",
                    "probe_id": "hard",
                    "scorer_receipt": {"first_pass_ok": True, "detail": "ok"},
                    "normalized_result": {"completion_tokens": 120, "total_ms": 2000.0},
                    "metadata": {"thinking_tokens": 80},
                },
                {
                    "phase": "warm",
                    "pack_id": "p",
                    "probe_id": "easy",
                    "scorer_receipt": {"first_pass_ok": True, "detail": "ok"},
                    "normalized_result": {"completion_tokens": 15, "total_ms": 400.0},
                    "metadata": {"thinking_tokens": 5},
                },
            ],
        },
    ]
    cal = calibrate_runs(runs)
    assert cal["status_counts"] == {"discriminating": 1, "saturated": 1}
    assert cal["probes"][0]["probe_id"] == "hard"
    assert cal["probes"][0]["calibration_status"] == "discriminating"
    assert cal["probes"][0]["target_spread"] == 1.0

    # End-to-end compare CLI with matching pack_set_hash & --enforce-schema auto
    seen_rf: list[bool] = []

    class SchemaSpyAdapter:
        def observe_runtime_config(self) -> dict[str, object]:
            return {}

        def execute_request(self, payload: dict[str, object], *, timeout_s: float | None = None) -> InferenceResult:
            seen_rf.append(bool(payload.get("response_format")))
            return InferenceResult(
                content='{"tier":"fast","reason":"ok"}',
                finish_reason="stop",
                completion_tokens=10,
                total_ms=250.0,
                decode_tps=40.0,
            )

    db_path = tmp_path / "osiris.sqlite3"
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=db_path)
    pipe.run(
        model_id="spy-1",
        runtime_id="openai_compat",
        role_id="router_triage",
        mode="remote",
        probe_pack_ids=["core_json_v1", "tool_calling_v1"],
        warmups=0,
        enforce_schema="auto",
        hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
        adapter=SchemaSpyAdapter(),
        run_id="run-spy-1",
    )
    assert seen_rf == [True, True, False]
    store = IndexStore(db_path)
    cmp_out = store.compare_runs()
    assert cmp_out["group_count"] == 1
    assert cmp_out["groups"][0]["runs"][0]["schema_enforcement_mode"] == "injected_response_format,prompt_only"

    # CLI smoke for calibrate + compare
    out_cal = tmp_path / "cal.json"
    assert cli_main(["calibrate", "--index-db", str(db_path), "--output", str(out_cal)]) == 0
    assert out_cal.is_file()
    assert cli_main(["compare", "--index-db", str(db_path)]) == 0
    _ = capsys
    data = json.loads(out_cal.read_text(encoding="utf-8"))
    assert data["schema_version"] == "osiris-calibration/v1"
