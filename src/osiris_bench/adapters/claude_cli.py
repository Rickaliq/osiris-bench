"""CLI RuntimeAdapter for Claude Code (`claude -p --output-format json`)."""

from __future__ import annotations

import json
from typing import Any

from osiris_bench.adapters.base import InferenceResult
from osiris_bench.adapters.cli_agent import (
    BaseCliAgentAdapter,
    TranslatedPrompt,
    normalize_tool_calls_from_json,
)
from osiris_bench.scoring.graders import extract_json_object


def _as_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


class ClaudeCliAdapter(BaseCliAgentAdapter):
    """Non-interactive Claude Code CLI adapter preserving OAuth auth by default."""

    adapter_id = "claude_cli"
    default_bin = "claude"
    supports_applied_config_probe = False
    default_eval_layer = "prompt_wrapped"
    default_harness_id = "claude_cli"

    def isolation_flags(self) -> list[str]:
        mode_flag = "--bare" if self.bare else "--safe-mode"
        return [
            mode_flag,
            "--strict-mcp-config",
            "--no-session-persistence",
            "--permission-prompts",
            "none",
            "--tools",
            "",
        ]

    def build_command(self, binary: str, translated: TranslatedPrompt) -> list[str]:
        # Never pass --fallback-model so unavailable models fail closed honestly.
        cmd = [binary, "-p", "--output-format", "json", *self.isolation_flags()]
        if self.model:
            cmd.extend(["--model", self.model])
        if self.effort:
            cmd.extend(["--effort", self.effort])
        if self.max_budget_usd is not None:
            cmd.extend(["--max-budget-usd", str(self.max_budget_usd)])
        if translated.system_prompt:
            cmd.extend(["--system-prompt", translated.system_prompt])
        if translated.json_schema is not None:
            cmd.extend(["--json-schema", json.dumps(translated.json_schema, separators=(",", ":"))])
        cmd.extend(["--", translated.prompt])
        return cmd

    def parse_output(
        self,
        *,
        stdout: str,
        stderr: str,
        returncode: int,
        elapsed_ms: float,
        translated: TranslatedPrompt,
    ) -> InferenceResult:
        raw_text = (stdout or "").strip()
        data: dict[str, Any] | None = None
        if raw_text:
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    data = parsed
            except json.JSONDecodeError:
                data = extract_json_object(raw_text)

        if data is None:
            detail = (stderr or stdout or "empty output").strip()[:500]
            prefix = f"cli_exit_{returncode}" if returncode != 0 else "invalid_cli_json"
            return InferenceResult(
                error=f"{prefix}: {detail}",
                total_ms=round(elapsed_ms, 2),
                metadata={"translation_mode": translated.translation_mode},
            )

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = (
            int(usage.get("input_tokens") or 0)
            + int(usage.get("cache_read_input_tokens") or 0)
            + int(usage.get("cache_creation_input_tokens") or 0)
        )
        completion_tokens = int(usage.get("output_tokens") or 0)
        cost_usd = _as_float(data.get("total_cost_usd"))
        api_duration_ms = _as_float(data.get("duration_api_ms"))
        cli_duration_ms = _as_float(data.get("duration_ms"))
        model_usage = data.get("modelUsage") if isinstance(data.get("modelUsage"), dict) else {}

        metadata: dict[str, Any] = {
            "runtime_kind": self.runtime_kind,
            "translation_mode": translated.translation_mode,
            "isolation_mode": "bare" if self.bare else "safe_mode",
            "session_id": data.get("session_id"),
            "num_turns": data.get("num_turns"),
            "cli_duration_ms": round(cli_duration_ms, 2) if cli_duration_ms is not None else None,
            "model_usage_keys": sorted(str(k) for k in model_usage.keys()),
            "cli_version": self.get_version(),
        }

        if returncode != 0 or data.get("is_error") is True:
            err_msg = str(data.get("result") or stderr or data.get("subtype") or f"exit {returncode}").strip()
            return InferenceResult(
                error=f"claude_error: {err_msg[:500]}",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_ms=round(elapsed_ms, 2),
                raw_usage=dict(usage),
                cost_usd=cost_usd,
                api_duration_ms=round(api_duration_ms, 2) if api_duration_ms is not None else None,
                metadata=metadata,
            )

        structured = data.get("structured_output")
        result_text = data.get("result")
        tool_calls: list[dict[str, Any]] = []
        if translated.is_tool_call:
            candidate_obj = structured if isinstance(structured, dict) else extract_json_object(str(result_text or ""))
            tool_calls = normalize_tool_calls_from_json(candidate_obj)
            content = json.dumps(structured) if structured is not None else str(result_text or "")
            finish_reason = "tool_calls" if tool_calls else str(data.get("stop_reason") or "stop")
        else:
            content = json.dumps(structured) if structured is not None else str(result_text or "")
            subtype = str(data.get("subtype") or "")
            finish_reason = str(data.get("stop_reason") or ("length" if subtype == "error_max_turns" else "stop"))

        tps_denom_ms = api_duration_ms if (api_duration_ms is not None and api_duration_ms > 0) else elapsed_ms
        metadata["tps_basis"] = "duration_api_ms" if (api_duration_ms is not None and api_duration_ms > 0) else "wall_clock_ms"
        decode_tps = round(completion_tokens / (tps_denom_ms / 1000.0), 2) if (completion_tokens > 0 and tps_denom_ms > 0) else None

        return InferenceResult(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_ms=round(elapsed_ms, 2),
            decode_tps=decode_tps,
            raw_usage=dict(usage),
            cost_usd=cost_usd,
            api_duration_ms=round(api_duration_ms, 2) if api_duration_ms is not None else None,
            metadata=metadata,
        )
