"""Text, regex, numeric, WER, and embedding cosine graders."""

from __future__ import annotations

import math
import re
from typing import Any


def _word_error_rate(ref: str, hyp: str) -> float:
    r = ref.lower().split()
    h = hyp.lower().split()
    if not r:
        return 0.0 if not h else 1.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)] / len(r)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def grade_exact_text(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    expected = str(rubric.get("expected") or "").strip()
    case_sensitive = bool(rubric.get("case_sensitive", False))
    got = str(content or "").strip()
    ok = (got == expected) if case_sensitive else (got.lower() == expected.lower())
    return ok, "exact_match" if ok else f"mismatch:got={got[:80]!r}"


def grade_regex_match(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    raw_pattern = rubric.get("pattern")
    pattern = str(raw_pattern) if raw_pattern is not None else ""
    must_match = [str(p) for p in (rubric.get("must_match") or []) if str(p)]
    must_not_match = [str(p) for p in (rubric.get("must_not_match") or []) if str(p)]
    if not pattern and not must_match and not must_not_match:
        return False, "invalid_rubric:regex_empty_constraints"
    flags = (re.IGNORECASE if rubric.get("ignore_case", False) else 0) | re.DOTALL
    text = str(content or "")
    try:
        if pattern and not re.search(pattern, text, flags=flags):
            return False, "regex_no_match"
        for idx, pat in enumerate(must_match):
            if not re.search(pat, text, flags=flags):
                return False, f"regex_must_match_failed:{idx}"
        for idx, pat in enumerate(must_not_match):
            if re.search(pat, text, flags=flags):
                return False, f"regex_must_not_match_hit:{idx}"
    except re.error as exc:
        return False, f"invalid_rubric:regex_error:{exc}"
    return True, "regex_ok"


def grade_numeric_bounds(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    m = re.search(r"-?\d+(?:\.\d+)?", str(content or ""))
    if not m:
        return False, "no_number"
    val = float(m.group(0))
    lo = rubric.get("min")
    hi = rubric.get("max")
    if lo is not None and val < float(lo):
        return False, f"below_min:{val}"
    if hi is not None and val > float(hi):
        return False, f"above_max:{val}"
    return True, f"numeric_ok:{val}"


def grade_wer_threshold(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    ref = str(rubric.get("reference") or "")
    max_wer = float(rubric.get("max_wer", 0.25))
    wer = _word_error_rate(ref, content)
    return wer <= max_wer, f"wer={wer:.3f}"


def grade_cosine_threshold(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    target_vec = rubric.get("target_vector") or []
    if not embedding or len(embedding) != len(target_vec):
        return False, "embedding_dim_mismatch"
    if not all(_is_finite_number(x) for x in embedding) or not all(_is_finite_number(x) for x in target_vec):
        return False, "embedding_invalid_value"
    dot = sum(a * b for a, b in zip(embedding, target_vec, strict=True))
    na = math.sqrt(sum(a * a for a in embedding))
    nb = math.sqrt(sum(b * b for b in target_vec))
    sim = dot / (na * nb) if na > 0 and nb > 0 else 0.0
    min_sim = float(rubric.get("min_cosine", 0.8))
    return sim >= min_sim, f"cosine={sim:.3f}"
