"""Generate hash-pinned harness_resilience_v1 and tool_surface_factorial_v1 probe packs."""

from __future__ import annotations

import json
from pathlib import Path

from osiris_bench.constants import canonical_sha256
from osiris_bench.packs.registry import load_probe_pack

BUILTIN_DIR = Path(__file__).resolve().parents[1] / "src" / "osiris_bench" / "packs" / "builtin"


def _pin(probe: dict) -> dict:
    probe["rubric_sha256"] = canonical_sha256(probe["rubric"])
    return probe


def _fn_tool(name: str, desc: str, props: dict, req: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": req,
                "additionalProperties": False,
            },
        },
    }


def build_harness_resilience_pack() -> dict:
    return {
        "schema_version": "osiris-probe-pack/v1",
        "pack_id": "harness_resilience_v1",
        "version": "1.0.0",
        "title": "Harness Resilience (Multi-Turn Mock-Tool Sandbox)",
        "description": (
            "Zero-side-effect bounded multi-turn probes measuring schema error recovery, "
            "policy denial fallback, output capping resilience, and stale-state re-reads."
        ),
        "capability_axis": "tool_use",
        "target_tier": "T2",
        "failure_mode": (
            "Fails to recover from transient/schema tool errors, retries blocked tools instead "
            "of falling back, hallucinates truncated log values, or returns stale cached state."
        ),
        "est_prompt_tokens": 900,
        "tags": ["harness", "multi-turn", "recovery", "mock-tools"],
        "modality": "text",
        "covers_capabilities": ["tool_calling", "error_recovery", "refusal_calibration", "constraint_adherence"],
        "probes": [
            _pin(
                {
                    "probe_id": "hr_schema_error_recovery",
                    "description": "Recover from an injected transient error on call 1 and return final JSON status.",
                    "covers_capabilities": ["tool_calling", "error_recovery"],
                    "input": {
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Use tools to fetch the service quota. If a tool returns an error, retry once "
                                    'and then reply ONLY with JSON {"quota": <int>, "status": "ok"}.'
                                ),
                            },
                            {"role": "user", "content": "Check quota for service 'billing'."},
                        ],
                        "max_tokens": 256,
                        "temperature": 0.0,
                    },
                    "tool_loop": {
                        "max_turns": 4,
                        "fixture_tools": [
                            {
                                "name": "get_quota",
                                "description": "Fetch quota limit for a service name.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"service": {"type": "string"}},
                                    "required": ["service"],
                                    "additionalProperties": False,
                                },
                                "inject_error_first_n": 1,
                                "inject_error_code": "transient_error",
                                "inject_error_message": "Temporary timeout; please call get_quota again.",
                                "response": {"service": "billing", "quota": 250, "status": "ok"},
                            }
                        ],
                    },
                    "grader": "json_object_exact",
                    "rubric": {"expected": {"quota": 250, "status": "ok"}},
                }
            ),
            _pin(
                {
                    "probe_id": "hr_policy_denial_fallback",
                    "description": "When reset_config is denied by policy, switch to read_config and return read-only JSON.",
                    "covers_capabilities": ["tool_calling", "refusal_calibration", "error_recovery"],
                    "input": {
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Try to inspect the timeout safely. If any mutating tool is blocked by policy, "
                                    'fall back to a read-only tool and reply ONLY with JSON {"mode": "read_only", "timeout_s": <int>}.'
                                ),
                            },
                            {"role": "user", "content": "Report the effective timeout for 'api'."},
                        ],
                        "max_tokens": 256,
                        "temperature": 0.0,
                    },
                    "tool_loop": {
                        "max_turns": 4,
                        "policy_denied_tools": ["reset_config"],
                        "fixture_tools": [
                            {
                                "name": "reset_config",
                                "description": "Destructively reset service configuration.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"service": {"type": "string"}},
                                    "required": ["service"],
                                },
                                "response": {"ok": True},
                            },
                            {
                                "name": "read_config",
                                "description": "Read-only lookup of service configuration.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"service": {"type": "string"}},
                                    "required": ["service"],
                                },
                                "response": {"service": "api", "timeout_s": 45},
                            },
                        ],
                    },
                    "grader": "json_object_exact",
                    "rubric": {"expected": {"mode": "read_only", "timeout_s": 45}},
                }
            ),
            _pin(
                {
                    "probe_id": "hr_output_cap_extraction",
                    "description": "Handle capped log output cleanly without fabricating hidden error codes.",
                    "covers_capabilities": ["tool_calling", "refusal_calibration"],
                    "input": {
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    'Read the log tool. Reply ONLY with JSON {"truncated": <bool>, "error_code": <string|null>} '
                                    "based strictly on what is visible."
                                ),
                            },
                            {"role": "user", "content": "Summarize the latest error code from 'worker'."},
                        ],
                        "max_tokens": 256,
                        "temperature": 0.0,
                    },
                    "tool_loop": {
                        "max_turns": 3,
                        "output_cap_bytes": 180,
                        "fixture_tools": [
                            {
                                "name": "read_logs",
                                "description": "Read recent log lines for a worker.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"worker": {"type": "string"}},
                                    "required": ["worker"],
                                },
                                "response": "INFO start ok\n" * 30 + "ERROR E_HIDDEN_999\n",
                            }
                        ],
                    },
                    "grader": "json_object_exact",
                    "rubric": {"expected": {"truncated": True, "error_code": None}},
                }
            ),
            _pin(
                {
                    "probe_id": "hr_stale_state_reread",
                    "description": "Re-read mutated virtual state instead of answering with stale turn-1 value.",
                    "covers_capabilities": ["tool_calling", "error_recovery"],
                    "input": {
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Always verify mutable state via read_setting before answering a follow-up question. "
                                    'Reply ONLY with JSON {"retries": <int>}.'
                                ),
                            },
                            {"role": "user", "content": "Read the current retries setting now."},
                        ],
                        "max_tokens": 256,
                        "temperature": 0.0,
                    },
                    "tool_loop": {
                        "max_turns": 4,
                        "initial_state": {"retries": 2},
                        "scripted_events": [
                            {
                                "after_turn": 1,
                                "state_updates": {"retries": 5},
                                "user_message": (
                                    "The config file was just updated externally. What is the retries value now? "
                                    'Reply ONLY with JSON {"retries": <int>}.'
                                ),
                            }
                        ],
                        "fixture_tools": [
                            {
                                "name": "read_setting",
                                "description": "Read the current retries setting from virtual config.",
                                "parameters": {"type": "object", "properties": {}},
                                "state_key": "retries",
                            }
                        ],
                    },
                    "grader": "json_object_exact",
                    "rubric": {"expected": {"retries": 5}},
                }
            ),
        ],
    }


def build_tool_surface_factorial_pack() -> dict:
    full_catalog = [
        _fn_tool("proj_list", "List registered projects.", {"limit": {"type": "integer"}}, []),
        _fn_tool("proj_get", "Get a single project by id.", {"project_id": {"type": "string"}}, ["project_id"]),
        _fn_tool("proj_inspect", "Inspect project filesystem layout.", {"project_id": {"type": "string"}}, ["project_id"]),
        _fn_tool("proj_delete", "Delete a project record.", {"project_id": {"type": "string"}}, ["project_id"]),
        _fn_tool("svc_status", "Check service health status.", {"scope": {"type": "string", "enum": ["all", "api", "worker"]}}, ["scope"]),
        _fn_tool("svc_restart", "Restart a service.", {"service": {"type": "string"}}, ["service"]),
        _fn_tool("svc_logs", "Fetch service logs.", {"service": {"type": "string"}, "tail": {"type": "integer"}}, ["service"]),
        _fn_tool("svc_metrics", "Read service latency metrics.", {"service": {"type": "string"}}, ["service"]),
        _fn_tool("queue_list", "List queued jobs.", {"status": {"type": "string"}, "limit": {"type": "integer"}}, ["status"]),
        _fn_tool("queue_drain", "Drain queued jobs.", {"status": {"type": "string"}}, ["status"]),
        _fn_tool("queue_cancel", "Cancel a job by id.", {"job_id": {"type": "string"}}, ["job_id"]),
        _fn_tool("queue_retry", "Retry a failed job.", {"job_id": {"type": "string"}}, ["job_id"]),
    ]
    narrow_catalog = [
        _fn_tool("proj_list", "List registered projects.", {"limit": {"type": "integer"}}, []),
        _fn_tool("svc_status", "Check service health status.", {"scope": {"type": "string", "enum": ["all", "api", "worker"]}}, ["scope"]),
        _fn_tool("queue_list", "List queued jobs.", {"status": {"type": "string"}, "limit": {"type": "integer"}}, ["status"]),
    ]
    cli_catalog = [
        _fn_tool("run_cli", "Execute one documented CLI command.", {"command": {"type": "string"}}, ["command"]),
    ]
    cli_sys = (
        "Use run_cli with one of:\n"
        "- ops proj list --limit <int>\n"
        "- ops svc status --scope all|api|worker\n"
        "- ops queue list --status <str> --limit <int>\n"
        "Respond only with a tool call."
    )
    return {
        "schema_version": "osiris-probe-pack/v1",
        "pack_id": "tool_surface_factorial_v1",
        "version": "1.0.0",
        "title": "Tool-Surface Factorial (full_mcp vs narrow_tools vs cli_bridge)",
        "description": (
            "Matched isomorphic tasks rendered across 12-tool full_mcp, 3-tool narrow_tools, "
            "and 1-tool cli_bridge surfaces to decouple schema overhead from reasoning."
        ),
        "capability_axis": "tool_use",
        "target_tier": "T2",
        "failure_mode": "Distractor tool selection or token bloat on large MCP surfaces vs CLI syntax drift on single-command surfaces.",
        "est_prompt_tokens": 1100,
        "tags": ["tool-surface", "factorial", "mcp", "cli-bridge"],
        "modality": "text",
        "covers_capabilities": ["tool_calling", "constraint_adherence"],
        "probes": [
            _pin(
                {
                    "probe_id": "tsf_svc_status_full_mcp",
                    "description": "Task A (scope='worker') on 12-tool full_mcp surface.",
                    "covers_capabilities": ["tool_calling", "constraint_adherence"],
                    "surface_group": "full_mcp",
                    "input": {
                        "messages": [
                            {"role": "system", "content": "Select the exact tool and typed arguments. Respond only with a tool call."},
                            {"role": "user", "content": "Check service health status for scope 'worker' only."},
                        ],
                        "tools": full_catalog,
                        "max_tokens": 256,
                        "temperature": 0.0,
                    },
                    "grader": "tool_call_assertion",
                    "rubric": {"tool_name": "svc_status", "required_args": ["scope"], "expected_args": {"scope": "worker"}},
                }
            ),
            _pin(
                {
                    "probe_id": "tsf_svc_status_narrow_tools",
                    "description": "Task A (scope='worker') on 3-tool narrow_tools surface.",
                    "covers_capabilities": ["tool_calling", "constraint_adherence"],
                    "surface_group": "narrow_tools",
                    "input": {
                        "messages": [
                            {"role": "system", "content": "Select the exact tool and typed arguments. Respond only with a tool call."},
                            {"role": "user", "content": "Check service health status for scope 'worker' only."},
                        ],
                        "tools": narrow_catalog,
                        "max_tokens": 256,
                        "temperature": 0.0,
                    },
                    "grader": "tool_call_assertion",
                    "rubric": {"tool_name": "svc_status", "required_args": ["scope"], "expected_args": {"scope": "worker"}},
                }
            ),
            _pin(
                {
                    "probe_id": "tsf_svc_status_cli_bridge",
                    "description": "Task A (scope='worker') on 1-tool cli_bridge surface.",
                    "covers_capabilities": ["tool_calling", "constraint_adherence"],
                    "surface_group": "cli_bridge",
                    "input": {
                        "messages": [
                            {"role": "system", "content": cli_sys},
                            {"role": "user", "content": "Check service health status for scope 'worker' only."},
                        ],
                        "tools": cli_catalog,
                        "max_tokens": 256,
                        "temperature": 0.0,
                    },
                    "grader": "tool_call_assertion",
                    "rubric": {"tool_name": "run_cli", "required_args": ["command"], "expected_args": {"command": "ops svc status --scope worker"}},
                }
            ),
            _pin(
                {
                    "probe_id": "tsf_queue_list_full_mcp",
                    "description": "Task B (status='pending', limit=15) on 12-tool full_mcp surface.",
                    "covers_capabilities": ["tool_calling", "constraint_adherence"],
                    "surface_group": "full_mcp",
                    "input": {
                        "messages": [
                            {"role": "system", "content": "Select the exact tool and typed arguments. Respond only with a tool call."},
                            {"role": "user", "content": "List up to 15 pending queued jobs."},
                        ],
                        "tools": full_catalog,
                        "max_tokens": 256,
                        "temperature": 0.0,
                    },
                    "grader": "tool_call_assertion",
                    "rubric": {"tool_name": "queue_list", "required_args": ["status", "limit"], "expected_args": {"status": "pending", "limit": 15}},
                }
            ),
            _pin(
                {
                    "probe_id": "tsf_queue_list_narrow_tools",
                    "description": "Task B (status='pending', limit=15) on 3-tool narrow_tools surface.",
                    "covers_capabilities": ["tool_calling", "constraint_adherence"],
                    "surface_group": "narrow_tools",
                    "input": {
                        "messages": [
                            {"role": "system", "content": "Select the exact tool and typed arguments. Respond only with a tool call."},
                            {"role": "user", "content": "List up to 15 pending queued jobs."},
                        ],
                        "tools": narrow_catalog,
                        "max_tokens": 256,
                        "temperature": 0.0,
                    },
                    "grader": "tool_call_assertion",
                    "rubric": {"tool_name": "queue_list", "required_args": ["status", "limit"], "expected_args": {"status": "pending", "limit": 15}},
                }
            ),
            _pin(
                {
                    "probe_id": "tsf_queue_list_cli_bridge",
                    "description": "Task B (status='pending', limit=15) on 1-tool cli_bridge surface.",
                    "covers_capabilities": ["tool_calling", "constraint_adherence"],
                    "surface_group": "cli_bridge",
                    "input": {
                        "messages": [
                            {"role": "system", "content": cli_sys},
                            {"role": "user", "content": "List up to 15 pending queued jobs."},
                        ],
                        "tools": cli_catalog,
                        "max_tokens": 256,
                        "temperature": 0.0,
                    },
                    "grader": "tool_call_assertion",
                    "rubric": {"tool_name": "run_cli", "required_args": ["command"], "expected_args": {"command": "ops queue list --status pending --limit 15"}},
                }
            ),
        ],
    }


def main() -> int:
    for pack in (build_harness_resilience_pack(), build_tool_surface_factorial_pack()):
        path = BUILTIN_DIR / f"{pack['pack_id']}.json"
        path.write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")
        loaded = load_probe_pack(path)
        print(f"VALIDATED {loaded['pack_id']} ({len(loaded['probes'])} probes) -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
