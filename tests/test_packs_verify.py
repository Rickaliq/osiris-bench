"""Tests for 0-GPU `osiris packs verify` and hardened grader/rubric contracts."""

from __future__ import annotations

import json
from pathlib import Path

from osiris_bench.cli import main as cli_main
from osiris_bench.constants import canonical_sha256
from osiris_bench.packs.registry import validate_probe_pack, verify_probe_pack, verify_probe_packs
from osiris_bench.scoring.graders import grade_probe


def test_all_builtin_packs_pass_verify_with_self_tests() -> None:
    res = verify_probe_packs(require_self_test=True, strict_max_tokens=True)
    assert res["ok"] is True, json.dumps([p for p in res["packs"] if not p["ok"]], indent=2)
    assert res["pack_count"] >= 18
    assert res["self_tested_count"] == res["probe_count"]


def test_verify_catches_bare_assert_pytest_harness() -> None:
    rubric = {"test_harness": "assert True\n"}
    pack = {
        "schema_version": "osiris-probe-pack/v1",
        "pack_id": "broken_pytest_v1",
        "modality": "text",
        "covers_capabilities": ["coding_edit"],
        "probes": [
            {
                "probe_id": "p_bare",
                "grader": "pytest_exec",
                "input": {"messages": [{"role": "user", "content": "fix"}]},
                "rubric": rubric,
                "rubric_sha256": canonical_sha256(rubric),
                "self_test": {
                    "gold": "```python\nx = 1\n```",
                    "wrong": "```python\nx = 2\n```",
                },
            }
        ],
    }
    res = verify_probe_pack(pack, require_self_test=True)
    assert res["ok"] is False
    errs = "\n".join(res["errors"])
    assert "pytest_exec test_harness" in errs
    assert "self_test_gold_failed:invalid_rubric:pytest_no_tests_collected" in errs


def test_verify_rejects_non_budget_max_tokens_and_allows_budget_constrained() -> None:
    rubric = {"expected": "ok"}
    pack_bad = {
        "schema_version": "osiris-probe-pack/v1",
        "pack_id": "hardcoded_cap_v1",
        "modality": "text",
        "covers_capabilities": ["instruction_following"],
        "probes": [
            {
                "probe_id": "p1",
                "grader": "exact_text",
                "input": {"messages": [{"role": "user", "content": "say ok"}], "max_tokens": 512},
                "rubric": rubric,
                "rubric_sha256": canonical_sha256(rubric),
                "self_test": {"gold": "ok", "wrong": "nope"},
            }
        ],
    }
    res_bad = verify_probe_pack(pack_bad, require_self_test=True, strict_max_tokens=True)
    assert res_bad["ok"] is False
    assert any("non_budget_hardcoded_max_tokens:512" in e for e in res_bad["errors"])

    pack_bad["probes"][0]["budget_constrained"] = True
    res_ok = verify_probe_pack(pack_bad, require_self_test=True, strict_max_tokens=True)
    assert res_ok["ok"] is True


def test_regex_match_and_schema_and_tool_name_fail_closed() -> None:
    # Empty regex_match fails closed
    ok, detail = grade_probe(grader="regex_match", rubric={}, content="anything")
    assert ok is False and detail == "invalid_rubric:regex_empty_constraints"

    # must_match / must_not_match work deterministically
    r_multi = {"must_match": [r"git\s+add\s+src/app\.py"], "must_not_match": [r"git\s+add\s+-A\b"]}
    assert grade_probe(grader="regex_match", rubric=r_multi, content="git add src/app.py")[0] is True
    assert grade_probe(grader="regex_match", rubric=r_multi, content="git add -A && git add src/app.py")[0] is False

    # Missing json_schema rubric.schema fails closed
    ok_s, det_s = grade_probe(grader="json_schema", rubric={"json_schema": {"type": "object"}}, content="{}")
    assert ok_s is False and det_s == "invalid_rubric:missing_schema"

    # validate_probe_pack flags all three silent-noop rubric mistakes
    bad_pack = {
        "schema_version": "osiris-probe-pack/v1",
        "pack_id": "silent_noop_v1",
        "modality": "text",
        "covers_capabilities": ["tool_calling"],
        "probes": [
            {
                "probe_id": "r1",
                "grader": "regex_match",
                "rubric": {},
                "rubric_sha256": canonical_sha256({}),
            },
            {
                "probe_id": "t1",
                "grader": "tool_call_assertion",
                "rubric": {"expected_tool": "read_file"},
                "rubric_sha256": canonical_sha256({"expected_tool": "read_file"}),
            },
            {
                "probe_id": "s1",
                "grader": "json_schema",
                "rubric": {"json_schema": {"type": "object"}},
                "rubric_sha256": canonical_sha256({"json_schema": {"type": "object"}}),
            },
        ],
    }
    errs = "\n".join(validate_probe_pack(bad_pack))
    assert "regex_match requires" in errs
    assert "expected_tool" in errs
    assert "json_schema requires" in errs


def test_cli_packs_verify_exit_codes(tmp_path: Path, capsys) -> None:
    rubric = {"expected": {"a": 1}}
    good = tmp_path / "good.json"
    good.write_text(
        json.dumps(
            {
                "schema_version": "osiris-probe-pack/v1",
                "pack_id": "cli_good_v1",
                "modality": "text",
                "covers_capabilities": ["json_schema_strict"],
                "probes": [
                    {
                        "probe_id": "p1",
                        "grader": "json_object_exact",
                        "input": {"messages": [{"role": "user", "content": "hi"}]},
                        "rubric": rubric,
                        "rubric_sha256": canonical_sha256(rubric),
                        "self_test": {"gold": '{"a": 1}', "wrong": '{"a": 2}'},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["packs", "verify", "--require-self-test", str(good)]) == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["ok"] is True

    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {
                "schema_version": "osiris-probe-pack/v1",
                "pack_id": "cli_bad_v1",
                "modality": "text",
                "covers_capabilities": ["json_schema_strict"],
                "probes": [
                    {
                        "probe_id": "p1",
                        "grader": "json_object_exact",
                        "input": {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 256},
                        "rubric": rubric,
                        "rubric_sha256": canonical_sha256(rubric),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["packs", "verify", "--require-self-test", str(bad)]) == 1
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["ok"] is False
