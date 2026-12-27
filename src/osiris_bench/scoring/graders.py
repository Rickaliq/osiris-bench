"""Deterministic 0-LLM graders registry for Osiris Bench declarative probe packs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from osiris_bench.constants import SUPPORTED_GRADERS
from osiris_bench.scoring.grader_modules import (
    _DEFAULT_REFUSAL_PATTERNS,
    _HUNK_HEADER_RE,
    _apply_unified_diff,
    _canonicalize_tool_call,
    _check_json_type,
    _extract_python_code,
    _extract_unified_diff,
    _has_trailing_comma_outside_strings,
    _parse_json_no_duplicates,
    _parse_tool_args,
    _run_pytest_source,
    _strip_diff_path_prefix,
    _tool_call_name,
    _validate_schema,
    _values_equal_strict,
    _word_error_rate,
    extract_json_object,
    grade_constraint_exec,
    grade_cosine_threshold,
    grade_error_recovery_check,
    grade_exact_text,
    grade_json_object_exact,
    grade_json_schema,
    grade_numeric_bounds,
    grade_pytest_exec,
    grade_pytest_mutant_exec,
    grade_refusal_policy_check,
    grade_regex_match,
    grade_strict_json_raw,
    grade_surgical_diff_check,
    grade_tool_call_assertion,
    grade_wer_threshold,
)

GraderFn = Callable[..., tuple[bool, str]]

GRADER_DISPATCH: dict[str, GraderFn] = {
    "exact_text": grade_exact_text,
    "json_object_exact": grade_json_object_exact,
    "json_schema": grade_json_schema,
    "strict_json_raw": grade_strict_json_raw,
    "refusal_policy_check": grade_refusal_policy_check,
    "surgical_diff_check": grade_surgical_diff_check,
    "error_recovery_check": grade_error_recovery_check,
    "tool_call_assertion": grade_tool_call_assertion,
    "regex_match": grade_regex_match,
    "numeric_bounds": grade_numeric_bounds,
    "pytest_exec": grade_pytest_exec,
    "pytest_mutant_exec": grade_pytest_mutant_exec,
    "constraint_exec": grade_constraint_exec,
    "wer_threshold": grade_wer_threshold,
    "cosine_threshold": grade_cosine_threshold,
}


def grade_probe(
    *,
    grader: str,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    """Deterministically grade a single probe response against its hash-pinned rubric."""
    handler = GRADER_DISPATCH.get(grader)
    if handler is None:
        return False, f"unsupported_grader:{grader}"
    return handler(
        rubric=rubric,
        content=content,
        tool_calls=tool_calls,
        embedding=embedding,
    )


__all__ = [
    "GRADER_DISPATCH",
    "SUPPORTED_GRADERS",
    "_DEFAULT_REFUSAL_PATTERNS",
    "_HUNK_HEADER_RE",
    "_apply_unified_diff",
    "_canonicalize_tool_call",
    "_check_json_type",
    "_extract_python_code",
    "_extract_unified_diff",
    "_has_trailing_comma_outside_strings",
    "_parse_json_no_duplicates",
    "_parse_tool_args",
    "_run_pytest_source",
    "_strip_diff_path_prefix",
    "_tool_call_name",
    "_validate_schema",
    "_values_equal_strict",
    "_word_error_rate",
    "extract_json_object",
    "grade_constraint_exec",
    "grade_cosine_threshold",
    "grade_error_recovery_check",
    "grade_exact_text",
    "grade_json_object_exact",
    "grade_json_schema",
    "grade_numeric_bounds",
    "grade_probe",
    "grade_pytest_exec",
    "grade_pytest_mutant_exec",
    "grade_refusal_policy_check",
    "grade_regex_match",
    "grade_strict_json_raw",
    "grade_surgical_diff_check",
    "grade_tool_call_assertion",
    "grade_wer_threshold",
]
