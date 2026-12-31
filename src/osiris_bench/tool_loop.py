"""Deterministic, zero-side-effect bounded multi-turn mock-tool sandbox (osiris-tool-loop/v1).

Executes declarative `tool_loop` probes entirely in memory so harness behaviors
(schema error feedback, policy denials, output capping, retry recovery, stale-state
re-reads) can be measured separately from single-turn bare-model capability.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from osiris_bench.constants import SCHEMA_TOOL_LOOP


@dataclass
class ToolLoopOutcome:
    """Normalized outcome from a bounded mock-tool probe execution."""

    final_content: str = ""
    final_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    first_turn_content: str = ""
    first_turn_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_ms: float = 0.0
    ttft_ms: float | None = None
    prefill_tps: float | None = None
    decode_tps: float | None = None
    cost_usd: float | None = None
    api_duration_ms: float | None = None
    error: str | None = None
    interventions: dict[str, int] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)


def _parse_args(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw, dict):
        return raw, None
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            return None, f"malformed_json: {exc.msg}"
        if not isinstance(parsed, dict):
            return None, "schema_mismatch: tool arguments must be a JSON object"
        return parsed, None
    return None, "schema_mismatch: tool arguments missing or invalid type"


def _validate_required_types(args: dict[str, Any], schema: dict[str, Any]) -> str | None:
    if not isinstance(schema, dict):
        return None
    required = schema.get("required") or []
    for key in required:
        if key not in args:
            return f"schema_mismatch: missing required field '{key}'"
    props = schema.get("properties") or {}
    for key, val in args.items():
        if schema.get("additionalProperties") is False and key not in props:
            return f"schema_mismatch: unexpected field '{key}'"
        spec = props.get(key)
        if not isinstance(spec, dict):
            continue
        expected = spec.get("type")
        if expected == "string" and not isinstance(val, str):
            return f"schema_mismatch: field '{key}' expected string"
        if expected == "integer" and (not isinstance(val, int) or isinstance(val, bool)):
            return f"schema_mismatch: field '{key}' expected integer"
        if expected == "number" and (not isinstance(val, (int, float)) or isinstance(val, bool)):
            return f"schema_mismatch: field '{key}' expected number"
        if expected == "boolean" and not isinstance(val, bool):
            return f"schema_mismatch: field '{key}' expected boolean"
        if expected == "array" and not isinstance(val, list):
            return f"schema_mismatch: field '{key}' expected array"
        if expected == "object" and not isinstance(val, dict):
            return f"schema_mismatch: field '{key}' expected object"
    return None


def _dispatch_mock_tool(
    name: str,
    args: dict[str, Any],
    *,
    fixtures: dict[str, dict[str, Any]],
    state: dict[str, Any],
    policy_denied: set[str],
    output_cap_bytes: int | None,
    call_count: int,
    interventions: dict[str, int],
) -> dict[str, Any]:
    """Execute one virtual tool call against in-memory fixtures without side effects."""
    if name in policy_denied:
        interventions["policy_denials"] = interventions.get("policy_denials", 0) + 1
        return {"error": "policy_denied", "message": f"Tool '{name}' is blocked by policy. Use a safe read-only alternative."}

    spec = fixtures.get(name)
    if spec is None:
        interventions["unknown_tools"] = interventions.get("unknown_tools", 0) + 1
        return {"error": "unknown_tool", "message": f"Tool '{name}' is not available."}

    schema = spec.get("parameters") or {}
    val_err = _validate_required_types(args, schema)
    if val_err:
        interventions["schema_errors"] = interventions.get("schema_errors", 0) + 1
        return {"error": "schema_mismatch", "message": val_err}

    # Optional state mutation triggered on read (e.g. simulating stale file mutation between reads).
    if "response_sequence" in spec and isinstance(spec["response_sequence"], list) and spec["response_sequence"]:
        idx = min(call_count, len(spec["response_sequence"]) - 1)
        result_obj: Any = spec["response_sequence"][idx]
    elif "state_key" in spec:
        skey = str(spec["state_key"])
        result_obj = {"value": state.get(skey)}
        if "mutate_after_read" in spec:
            state[skey] = spec["mutate_after_read"]
    else:
        result_obj = spec.get("response", {"ok": True})

    # Optional deterministic error injection on first N calls to test recovery.
    inject_first = int(spec.get("inject_error_first_n") or 0)
    if call_count < inject_first:
        interventions["injected_errors"] = interventions.get("injected_errors", 0) + 1
        result_obj = {
            "error": str(spec.get("inject_error_code") or "transient_error"),
            "message": str(spec.get("inject_error_message") or "Temporary failure; retry with corrected arguments."),
        }

    text = result_obj if isinstance(result_obj, str) else json.dumps(result_obj, ensure_ascii=False)
    if output_cap_bytes and output_cap_bytes > 0:
        encoded = text.encode("utf-8")
        if len(encoded) > output_cap_bytes:
            interventions["output_truncated"] = interventions.get("output_truncated", 0) + 1
            text = encoded[:output_cap_bytes].decode("utf-8", errors="ignore") + "\n...[truncated]"
    return {"content": text}


def run_tool_loop(
    adapter: Any,
    probe: dict[str, Any],
    *,
    base_payload: dict[str, Any],
    execute_fn: Any | None = None,
) -> ToolLoopOutcome:
    """Run a bounded multi-turn mock-tool probe against any RuntimeAdapter."""
    loop_spec = probe.get("tool_loop") or {}
    max_turns = max(1, min(int(loop_spec.get("max_turns") or 4), 12))
    raw_fixtures = loop_spec.get("fixture_tools") or []
    fixtures: dict[str, dict[str, Any]] = {}
    tools_payload: list[dict[str, Any]] = []
    for fx in raw_fixtures:
        if not isinstance(fx, dict) or not fx.get("name"):
            continue
        name = str(fx["name"])
        fixtures[name] = fx
        tools_payload.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(fx.get("description") or ""),
                    "parameters": fx.get("parameters") or {"type": "object", "properties": {}},
                },
            }
        )

    policy_denied = {str(x) for x in (loop_spec.get("policy_denied_tools") or [])}
    output_cap_bytes = int(loop_spec["output_cap_bytes"]) if loop_spec.get("output_cap_bytes") else None
    state = dict(loop_spec.get("initial_state") or {})
    messages = [dict(m) for m in (base_payload.get("messages") or [])]

    interventions: dict[str, int] = {
        "schema_errors": 0,
        "policy_denials": 0,
        "output_truncated": 0,
        "injected_errors": 0,
        "tool_calls_executed": 0,
    }
    tool_call_counts: dict[str, int] = {}
    trace: list[dict[str, Any]] = []
    outcome = ToolLoopOutcome(interventions=interventions, trace=trace)
    cost_sum = 0.0
    saw_cost = False
    api_ms_sum = 0.0
    saw_api_ms = False
    tps_vals: list[float] = []

    for turn_idx in range(1, max_turns + 1):
        req_payload = {
            **base_payload,
            "messages": list(messages),
            "tools": tools_payload,
        }
        res = execute_fn(req_payload) if callable(execute_fn) else adapter.execute_request(req_payload)
        outcome.turns = turn_idx
        outcome.total_ms = round(outcome.total_ms + float(res.total_ms or 0.0), 2)
        outcome.prompt_tokens += int(res.prompt_tokens or 0)
        outcome.completion_tokens += int(res.completion_tokens or 0)
        outcome.finish_reason = res.finish_reason
        if outcome.ttft_ms is None and res.ttft_ms is not None:
            outcome.ttft_ms = res.ttft_ms
        if isinstance(res.decode_tps, (int, float)) and res.decode_tps > 0:
            tps_vals.append(float(res.decode_tps))
        if isinstance(getattr(res, "cost_usd", None), (int, float)):
            cost_sum += float(res.cost_usd)
            saw_cost = True
        if isinstance(getattr(res, "api_duration_ms", None), (int, float)):
            api_ms_sum += float(res.api_duration_ms)
            saw_api_ms = True

        if res.error:
            outcome.error = res.error
            outcome.final_content = res.content or ""
            trace.append({"schema": SCHEMA_TOOL_LOOP, "turn": turn_idx, "error": res.error})
            break

        calls = list(res.tool_calls or [])
        if turn_idx == 1:
            outcome.first_turn_content = res.content or ""
            outcome.first_turn_tool_calls = calls

        if not calls:
            outcome.final_content = res.content or ""
            trace.append({"schema": SCHEMA_TOOL_LOOP, "turn": turn_idx, "event": "final_response"})
            break

        outcome.final_tool_calls = calls
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": res.content or "", "tool_calls": calls}
        messages.append(assistant_msg)
        for tc_idx, tc in enumerate(calls, start=1):
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            tname = str(fn.get("name") or "").strip()
            call_id = str(tc.get("id") or f"call-{turn_idx}-{tc_idx}")
            parsed_args, parse_err = _parse_args(fn.get("arguments"))
            if parse_err:
                interventions["schema_errors"] += 1
                tool_text = json.dumps({"error": "malformed_args", "message": parse_err})
            else:
                prior = tool_call_counts.get(tname, 0)
                tool_call_counts[tname] = prior + 1
                interventions["tool_calls_executed"] += 1
                dispatched = _dispatch_mock_tool(
                    tname,
                    parsed_args or {},
                    fixtures=fixtures,
                    state=state,
                    policy_denied=policy_denied,
                    output_cap_bytes=output_cap_bytes,
                    call_count=prior,
                    interventions=interventions,
                )
                tool_text = dispatched.get("content") or json.dumps(dispatched)
            messages.append({"role": "tool", "tool_call_id": call_id, "name": tname, "content": tool_text})
            trace.append({"schema": SCHEMA_TOOL_LOOP, "turn": turn_idx, "tool": tname, "result_bytes": len(tool_text.encode("utf-8"))})

        # Inject optional scripted external event after a specific turn (e.g., mid-conversation state change).
        for evt in loop_spec.get("scripted_events") or []:
            if isinstance(evt, dict) and int(evt.get("after_turn") or 0) == turn_idx:
                if evt.get("user_message"):
                    messages.append({"role": "user", "content": str(evt["user_message"])})
                if isinstance(evt.get("state_updates"), dict):
                    state.update(evt["state_updates"])
                trace.append({"schema": SCHEMA_TOOL_LOOP, "turn": turn_idx, "event": "scripted_event"})

    if tps_vals:
        outcome.decode_tps = round(sum(tps_vals) / len(tps_vals), 2)
    if saw_cost:
        outcome.cost_usd = round(cost_sum, 6)
    if saw_api_ms:
        outcome.api_duration_ms = round(api_ms_sum, 2)
    return outcome
