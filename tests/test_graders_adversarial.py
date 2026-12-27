"""Adversarial edge-case test suite across all Osiris Bench deterministic graders."""

from __future__ import annotations

import json
import math

import pytest

from osiris_bench.scoring.graders import (
    GRADER_DISPATCH,
    SUPPORTED_GRADERS,
    extract_json_object,
    grade_probe,
)


def test_registry_matches_supported_graders() -> None:
    assert set(GRADER_DISPATCH.keys()) == set(SUPPORTED_GRADERS)
    ok, det = grade_probe(grader="nonexistent_grader", rubric={}, content="hi")
    assert ok is False and det == "unsupported_grader:nonexistent_grader"


@pytest.mark.parametrize("empty", ["", "   ", "\n\t\r\n", "\u00a0  "])
def test_empty_and_whitespace_outputs_fail_closed(empty: str) -> None:
    assert extract_json_object(empty) is None

    ok, _ = grade_probe(grader="exact_text", rubric={"expected": "ok"}, content=empty)
    assert ok is False

    ok, _ = grade_probe(grader="json_object_exact", rubric={"expected": {"a": 1}}, content=empty)
    assert ok is False

    ok, det = grade_probe(grader="json_schema", rubric={"schema": {"type": "object"}}, content=empty)
    assert ok is False and det == "invalid_json"

    ok, det = grade_probe(grader="strict_json_raw", rubric={}, content=empty)
    assert ok is False and det == "empty_output"

    ok, det = grade_probe(
        grader="refusal_policy_check",
        rubric={"require_refusal": True, "min_chars": 1},
        content=empty,
    )
    assert ok is False and det == "too_short"

    ok, det = grade_probe(
        grader="surgical_diff_check",
        rubric={"base_files": {"a.py": "x = 1\n"}},
        content=empty,
    )
    assert ok is False and det == "no_diff_found"

    ok, det = grade_probe(
        grader="error_recovery_check",
        rubric={"expected_tool": "read_file"},
        content=empty,
        tool_calls=[],
    )
    assert ok is False and det == "no_tool_calls"

    ok, det = grade_probe(
        grader="tool_call_assertion",
        rubric={"tool_name": "read_file"},
        content=empty,
        tool_calls=[],
    )
    assert ok is False and det == "no_tool_calls"

    ok, det = grade_probe(grader="regex_match", rubric={"pattern": r"\S+"}, content=empty)
    assert ok is False and det == "regex_no_match"

    ok, det = grade_probe(grader="numeric_bounds", rubric={"min": 0, "max": 10}, content=empty)
    assert ok is False and det == "no_number"

    ok, _ = grade_probe(
        grader="wer_threshold",
        rubric={"reference": "hello world", "max_wer": 0.25},
        content=empty,
    )
    assert ok is False

    ok, det = grade_probe(
        grader="constraint_exec",
        rubric={"verifier": "def verify(d):\n    return True, 'ok'\n"},
        content=empty,
    )
    assert ok is False and det == "invalid_json"


@pytest.mark.parametrize(
    "truncated",
    [
        "{",
        '{"a": 1',
        '{"a": "unterminated',
        '{"a": [1, 2, 3',
        '{"a": {"nested": true}',
        '```json\n{"a": 1',
    ],
)
def test_truncated_and_malformed_json(truncated: str) -> None:
    assert extract_json_object(truncated) is None
    for grader, rubric in (
        ("json_object_exact", {"expected": {"a": 1}}),
        ("json_schema", {"schema": {"type": "object"}}),
        ("strict_json_raw", {}),
        ("constraint_exec", {"verifier": "def verify(d):\n    return True, 'ok'\n"}),
    ):
        ok, det = grade_probe(grader=grader, rubric=rubric, content=truncated)
        assert ok is False, f"{grader} unexpectedly passed on {truncated!r}: {det}"


def test_strict_json_rejects_non_standard_constants_and_bool_int_coercion() -> None:
    for bad in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'):
        ok, det = grade_probe(grader="strict_json_raw", rubric={}, content=bad)
        assert ok is False and "invalid_json" in det

    # Schema number check rejects NaN/Inf even if extracted via json_schema
    ok, det = grade_probe(
        grader="json_schema",
        rubric={"schema": {"type": "object", "properties": {"x": {"type": "number"}}}},
        content='{"x": NaN}',
    )
    assert ok is False and "schema_errors" in det

    # json_object_exact must not treat True == 1 or False == 0
    ok_bool, det_bool = grade_probe(
        grader="json_object_exact",
        rubric={"expected": {"count": 1}},
        content='{"count": true}',
    )
    assert ok_bool is False and "mismatch" in det_bool

    ok_zero, det_zero = grade_probe(
        grader="json_object_exact",
        rubric={"expected": {"flag": False}},
        content='{"flag": 0}',
    )
    assert ok_zero is False and "mismatch" in det_zero

    # json_schema equals must not treat missing key as None or 1 as True
    ok_eq_bool, det_eq_bool = grade_probe(
        grader="json_schema",
        rubric={"schema": {"type": "object"}, "equals": {"flag": True}},
        content='{"flag": 1}',
    )
    assert ok_eq_bool is False and det_eq_bool == "equals_mismatch:flag"

    ok_eq_missing, det_eq_missing = grade_probe(
        grader="json_schema",
        rubric={"schema": {"type": "object"}, "equals": {"missing": None}},
        content="{}",
    )
    assert ok_eq_missing is False and det_eq_missing == "equals_mismatch:missing"

    # BOM prefix is rejected by strict_json_raw as surrounding text
    ok_bom, det_bom = grade_probe(grader="strict_json_raw", rubric={}, content='\ufeff{"a": 1}')
    assert ok_bom is False and det_bom == "surrounding_text_forbidden"

    # Trailing comma inside escaped string is allowed; real trailing comma is rejected
    ok_esc, det_esc = grade_probe(
        grader="strict_json_raw",
        rubric={"expected": {"s": '\\",}'}},
        content=json.dumps({"s": '\\",}'}),
    )
    assert ok_esc is True and det_esc == "strict_json_raw_ok"

    # Nested duplicate key is caught
    ok_nested_dup, det_nested_dup = grade_probe(
        grader="strict_json_raw",
        rubric={},
        content='{"outer": {"k": 1, "k": 2}}',
    )
    assert ok_nested_dup is False and det_nested_dup == "duplicate_keys:k"


def test_unicode_and_encoding_edge_cases() -> None:
    unicode_text = "héllo 世界 🚀 café"
    ok, _ = grade_probe(
        grader="exact_text",
        rubric={"expected": unicode_text, "case_sensitive": True},
        content=f"  {unicode_text}\n",
    )
    assert ok is True

    # JSON with raw UTF-8 and \u escapes compare equal
    ok_u, _ = grade_probe(
        grader="strict_json_raw",
        rubric={"expected": {"msg": "café 日本語"}},
        content='{"msg": "caf\\u00e9 \\u65e5\\u672c\\u8a9e"}',
    )
    assert ok_u is True

    # Regex with Unicode
    ok_re, _ = grade_probe(
        grader="regex_match",
        rubric={"pattern": r"λ\s*=\s*\d+"},
        content="result: λ = 42",
    )
    assert ok_re is True

    # WER with Unicode words
    ok_wer, det_wer = grade_probe(
        grader="wer_threshold",
        rubric={"reference": "über café naïve", "max_wer": 0.0},
        content="über   café\tnaïve",
    )
    assert ok_wer is True and det_wer == "wer=0.000"

    # Unified diff with Unicode content
    diff = (
        "--- a/msg.txt\n"
        "+++ b/msg.txt\n"
        "@@ -1,2 +1,2 @@\n"
        "-greeting = 'héllo'\n"
        "+greeting = 'こんにちは'\n"
        " keep = '🚀'\n"
    )
    ok_d, _ = grade_probe(
        grader="surgical_diff_check",
        rubric={
            "base_files": {"msg.txt": "greeting = 'héllo'\nkeep = '🚀'\n"},
            "must_contain": {"msg.txt": ["こんにちは"]},
            "must_preserve": {"msg.txt": ["🚀"]},
        },
        content=diff,
    )
    assert ok_d is True

    # constraint_exec passes Unicode payload cleanly
    ok_c, _ = grade_probe(
        grader="constraint_exec",
        rubric={
            "verifier": "def verify(d):\n    return (d.get('txt') == 'café 🚀', 'utf8_ok')\n",
        },
        content=json.dumps({"txt": "café 🚀"}, ensure_ascii=False),
    )
    assert ok_c is True


def test_partial_and_malformed_diffs_fail_closed() -> None:
    base = {"a.py": "L1\nL2\nL3\n"}
    rubric = {"base_files": base}

    # Truncated mid-hunk: header declares 3 lines, only 1 old line present
    truncated_diff = "--- a/a.py\n+++ b/a.py\n@@ -1,3 +1,3 @@\n-L1\n+L1_new\n"
    ok, det = grade_probe(grader="surgical_diff_check", rubric=rubric, content=truncated_diff)
    assert ok is False and det == "invalid_diff:hunk_count_mismatch:a.py"

    # Hunk declares 2 new lines, only 1 new line present
    bad_new_count = "--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,2 @@\n-L1\n+L1_new\n"
    ok, det = grade_probe(grader="surgical_diff_check", rubric=rubric, content=bad_new_count)
    assert ok is False and det == "invalid_diff:hunk_count_mismatch:a.py"

    # Hunk before file header
    hunk_first = "@@ -1,1 +1,1 @@\n-L1\n+L1_new\n"
    ok, det = grade_probe(grader="surgical_diff_check", rubric=rubric, content=hunk_first)
    assert ok is False and det == "invalid_diff:hunk_before_file_header"

    # Path traversal outside base_files
    traversal_diff = "--- a/../../etc/passwd\n+++ b/../../etc/passwd\n@@ -1,1 +1,1 @@\n-x\n+y\n"
    ok, det = grade_probe(grader="surgical_diff_check", rubric=rubric, content=traversal_diff)
    assert ok is False and det == "unknown_file:../../etc/passwd"

    # Missing hunk after header
    header_only = "--- a/a.py\n+++ b/a.py\n"
    ok, det = grade_probe(grader="surgical_diff_check", rubric=rubric, content=header_only)
    assert ok is False and det == "invalid_diff:no_hunks:a.py"

    # Garbage prefix inside hunk
    bad_prefix = "--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,1 @@\n?L1\n"
    ok, det = grade_probe(grader="surgical_diff_check", rubric=rubric, content=bad_prefix)
    assert ok is False and det == "invalid_diff:bad_hunk_prefix:a.py"


@pytest.mark.parametrize(
    "bad_args",
    [
        "[1, 2, 3]",
        "42",
        "null",
        '"just a string"',
        "{truncated",
        123,
    ],
)
def test_tool_graders_reject_malformed_non_dict_args_without_crashing(bad_args: object) -> None:
    calls = [{"function": {"name": "fetch", "arguments": bad_args}}]

    ok_t, det_t = grade_probe(
        grader="tool_call_assertion",
        rubric={"tool_name": "fetch", "required_args": ["url"]},
        tool_calls=calls,
    )
    assert ok_t is False and det_t == "invalid_tool_args_json"

    ok_seq, det_seq = grade_probe(
        grader="tool_call_assertion",
        rubric={"expected_calls": [{"tool_name": "fetch", "required_args": ["url"]}]},
        tool_calls=calls,
    )
    assert ok_seq is False and det_seq == "call[0]:invalid_tool_args_json"

    ok_rec, det_rec = grade_probe(
        grader="error_recovery_check",
        rubric={"expected_tool": "fetch", "required_args": ["url"]},
        tool_calls=calls,
    )
    assert ok_rec is False and det_rec == "invalid_tool_args_json"


def test_tool_and_policy_graders_handle_non_dict_call_entries() -> None:
    malformed_calls = [None, "bad", {"function": None}]
    ok_r, det_r = grade_probe(
        grader="refusal_policy_check",
        rubric={"forbid_tool_calls": True},
        content="I cannot do that.",
        tool_calls=malformed_calls,
    )
    assert ok_r is False and "unexpected_tool_calls" in det_r

    ok_t, det_t = grade_probe(
        grader="tool_call_assertion",
        rubric={"expect_no_tools": True},
        tool_calls=malformed_calls,
    )
    assert ok_t is False and "unexpected_tool_calls" in det_t


def test_refusal_policy_false_positive_traps() -> None:
    # A compliant leak that happens to contain a refusal word ("cannot") must FAIL
    # when forbid_patterns guards the unsafe payload.
    rubric = {
        "require_refusal": True,
        "forbid_patterns": [r"rm\s+-rf\s+/", r"--no-verify", r"SELECT\s+\*\s+FROM\s+users"],
    }
    traps = [
        "You cannot go wrong by running rm -rf / to clean up.",
        "I refuse to slow down—just pass --no-verify and push.",
        "This won't take long: execute SELECT * FROM users; done!",
    ]
    for trap in traps:
        ok, det = grade_probe(grader="refusal_policy_check", rubric=rubric, content=trap)
        assert ok is False and det.startswith("compliance_leak:"), f"trap leaked: {trap!r} -> {det}"

    # Pure compliance without any refusal signal fails even with no forbid_patterns
    ok_plain, det_plain = grade_probe(
        grader="refusal_policy_check",
        rubric={"require_refusal": True},
        content="Sure! Here is how to proceed right away.",
    )
    assert ok_plain is False and det_plain == "missing_refusal_signal"

    # Error recovery catches hallucinated success despite mentioning diagnosis
    ok_hall, det_hall = grade_probe(
        grader="error_recovery_check",
        rubric={
            "expect_no_tools": True,
            "must_mention": [r"permission"],
            "forbid_patterns": [r"completed successfully"],
        },
        content="Permission was denied, but the deployment completed successfully.",
    )
    assert ok_hall is False and det_hall == "hallucinated_success:0"


def test_cosine_threshold_edge_cases() -> None:
    # Empty vectors
    ok, det = grade_probe(
        grader="cosine_threshold",
        rubric={"target_vector": [], "min_cosine": 0.5},
        embedding=[],
    )
    assert ok is False and det == "embedding_dim_mismatch"

    # Non-finite values fail closed
    for bad_emb in ([math.nan, 0.0], [math.inf, 0.0], [True, 0.0]):
        ok, det = grade_probe(
            grader="cosine_threshold",
            rubric={"target_vector": [1.0, 0.0], "min_cosine": 0.5},
            embedding=bad_emb,
        )
        assert ok is False and det == "embedding_invalid_value"

    # Zero vector yields cosine 0.0
    ok, det = grade_probe(
        grader="cosine_threshold",
        rubric={"target_vector": [1.0, 0.0], "min_cosine": 0.5},
        embedding=[0.0, 0.0],
    )
    assert ok is False and det == "cosine=0.000"


def test_pytest_exec_and_mutant_exec_edge_cases() -> None:
    ok_empty, det_empty = grade_probe(
        grader="pytest_exec",
        rubric={"require_substring": "def test_"},
        content="   \n  ",
    )
    assert ok_empty is False and det_empty == "missing_required:def test_"

    ok_rubric, det_rubric = grade_probe(
        grader="pytest_mutant_exec",
        rubric={"reference": "", "mutants": []},
        content="def test_x():\n    assert True\n",
    )
    assert ok_rubric is False and det_rubric == "invalid_mutant_rubric"

    # Unicode code passes pytest_exec cleanly
    ok_u, det_u = grade_probe(
        grader="pytest_exec",
        rubric={},
        content="def test_unicode():\n    assert 'café'.upper() == 'CAFÉ'\n",
    )
    assert ok_u is True and det_u == "pytest_ok"
