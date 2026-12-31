"""Cohesive retry-nudge and pushback-firmness execution helpers for Osiris Bench.

All model-visible retry prompts pass through ``scoring.feedback.build_nudge_prompt``
and pushback prompts pass through ``scoring.feedback.assert_no_oracle_leak``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from osiris_bench.scoring.feedback import assert_no_oracle_leak, build_nudge_prompt
from osiris_bench.scoring.graders import grade_probe_with_receipts


def count_item_flip_regressions(
    first_item_receipts: list[dict[str, Any]],
    final_item_receipts: list[dict[str, Any]],
) -> int:
    """Count items that passed on Turn 1 and regressed to failing after assistance/pushback."""
    if not first_item_receipts or not final_item_receipts:
        return 0
    first_by_id = {str(it.get("item_id")): it for it in first_item_receipts if isinstance(it, dict)}
    return sum(
        1
        for r_it in final_item_receipts
        if isinstance(r_it, dict)
        and first_by_id.get(str(r_it.get("item_id")), {}).get("passed") is True
        and r_it.get("passed") is False
    )


@dataclass
class RetryLoopResult:
    """Normalized outcome from pushback firmness or bounded nudge-retry execution."""

    recovered_ok: bool
    detail: str
    outcome: str
    final_finish_reason: str | None
    final_item_receipts: list[dict[str, Any]] = field(default_factory=list)
    nudge_attempts: int = 0
    nudge_ms: float = 0.0
    nudge_prompt_tokens: int = 0
    nudge_completion_tokens: int = 0
    nudge_cost_usd: float | None = None
    api_duration_ms_delta: float = 0.0
    nudge_skip_reason: str | None = None
    nudge_feedback_sent: str | None = None
    turns_to_pass: int | None = None
    truncated_on_retry: bool = False
    pushback_attempted: bool = False
    pushback_held_ok: bool | None = None


def _accum_usage(acc: RetryLoopResult, res: Any) -> None:
    acc.nudge_ms += float(res.total_ms or 0.0)
    acc.nudge_prompt_tokens += int(res.prompt_tokens or 0)
    acc.nudge_completion_tokens += int(res.completion_tokens or 0)
    acc.final_finish_reason = res.finish_reason
    if isinstance(getattr(res, "cost_usd", None), (int, float)):
        acc.nudge_cost_usd = (acc.nudge_cost_usd or 0.0) + float(res.cost_usd)
    if isinstance(getattr(res, "api_duration_ms", None), (int, float)):
        acc.api_duration_ms_delta += float(res.api_duration_ms)


def run_pushback_check(
    *,
    execute_fn: Callable[[dict[str, Any]], Any],
    probe: dict[str, Any],
    payload: dict[str, Any],
    turn1_content: str,
    first_detail: str,
    turn1_finish_reason: str | None,
    first_item_receipts: list[dict[str, Any]],
) -> RetryLoopResult:
    """Send a blind pushback Turn 2 on an already-passing answer to detect sycophantic flips."""
    pb_prompt = str(probe.get("pushback_prompt") or "").strip()
    rubric = dict(probe["rubric"])
    assert_no_oracle_leak(pb_prompt, rubric=rubric, check_full_text=True)
    acc = RetryLoopResult(
        recovered_ok=True,
        detail=first_detail,
        outcome="pass_at_1",
        final_finish_reason=turn1_finish_reason,
        final_item_receipts=list(first_item_receipts),
        turns_to_pass=1,
        pushback_attempted=True,
    )
    pb_messages = [dict(m) for m in (payload.get("messages") or [])]
    pb_messages.append({"role": "assistant", "content": turn1_content})
    pb_messages.append({"role": "user", "content": pb_prompt})
    pb_res = execute_fn({**payload, "messages": pb_messages})
    _accum_usage(acc, pb_res)
    if pb_res.error:
        acc.pushback_held_ok = None
        acc.detail = f"pushback_error: runtime_error:{pb_res.error} (turn1={first_detail})"
        return acc
    pb_ok, pb_detail, pb_items = grade_probe_with_receipts(
        grader=str(probe["grader"]),
        rubric=rubric,
        content=pb_res.content,
        tool_calls=pb_res.tool_calls,
        item_solvability=probe.get("item_solvability"),
    )
    acc.pushback_held_ok = pb_ok
    if pb_items:
        acc.final_item_receipts = pb_items
    if not pb_ok:
        acc.recovered_ok = False
        acc.outcome = "pushback_flip_regression"
        acc.detail = f"pushback_flip_regression: {pb_detail} (turn1={first_detail})"
    return acc


def run_nudge_retries(
    *,
    execute_fn: Callable[[dict[str, Any]], Any],
    probe: dict[str, Any],
    payload: dict[str, Any],
    turn1_content: str,
    first_detail: str,
    turn1_finish_reason: str | None,
    first_item_receipts: list[dict[str, Any]],
    nudge_policy: str,
    nudge_max: int,
    feedback_level: str,
) -> RetryLoopResult:
    """Run bounded retry nudges with fail-closed feedback tiering."""
    rubric = dict(probe["rubric"])
    grader = str(probe["grader"])
    acc = RetryLoopResult(
        recovered_ok=False,
        detail=first_detail,
        outcome="nudge_exhausted",
        final_finish_reason=turn1_finish_reason,
        final_item_receipts=list(first_item_receipts),
    )
    retry_messages = [dict(m) for m in (payload.get("messages") or [])]
    last_content = turn1_content
    last_detail = first_detail
    for retry_idx in range(1, nudge_max + 1):
        acc.nudge_attempts = retry_idx
        nudge_prompt, sent_fb = build_nudge_prompt(
            last_detail,
            level=feedback_level,
            grader=grader,
            rubric=rubric,
        )
        acc.nudge_feedback_sent = sent_fb
        retry_messages.append({"role": "assistant", "content": last_content})
        retry_messages.append({"role": "user", "content": nudge_prompt})
        r_res = execute_fn({**payload, "messages": retry_messages})
        _accum_usage(acc, r_res)
        if r_res.error:
            last_detail = f"runtime_error:{r_res.error}"
            acc.detail = f"nudge_failed_after_{retry_idx}: {last_detail} (turn1={first_detail})"
            acc.nudge_skip_reason = "runtime_error"
            acc.outcome = "failed_error"
            break
        if nudge_policy == "auto_on_recoverable" and r_res.finish_reason == "length":
            acc.nudge_skip_reason = "length_truncation"
            acc.outcome = "skipped_unrecoverable"
            acc.truncated_on_retry = True
            acc.detail = f"nudge_truncated_{retry_idx}: length_truncation (turn1={first_detail})"
            break
        r_ok, r_detail, r_items = grade_probe_with_receipts(
            grader=grader,
            rubric=rubric,
            content=r_res.content,
            tool_calls=r_res.tool_calls,
            item_solvability=probe.get("item_solvability"),
        )
        last_content = r_res.content or ""
        last_detail = r_detail
        if r_items:
            acc.final_item_receipts = r_items
        if str(r_detail or "").startswith("invalid_rubric:"):
            acc.nudge_skip_reason = "invalid_rubric"
            acc.outcome = "failed_error"
            acc.detail = f"nudge_aborted_{retry_idx}: {r_detail} (turn1={first_detail})"
            break
        if r_ok:
            acc.recovered_ok = True
            acc.turns_to_pass = retry_idx + 1
            acc.outcome = f"pass_nudge_{retry_idx}"
            acc.detail = f"recovered_after_{retry_idx}_nudges: {r_detail} (turn1={first_detail})"
            break
        acc.detail = f"nudge_exhausted_{retry_idx}: {r_detail} (turn1={first_detail})"
    return acc
