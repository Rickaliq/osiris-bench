"""CLI RuntimeAdapter for Google Antigravity CLI (`agy --print --output-format json`)."""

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


def _is_auth_error(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in ("authentication required", "please sign in", "not logged in"))


class AgyCliAdapter(BaseCliAgentAdapter):
    """Non-interactive Antigravity CLI adapter isolated from shared server state."""

    adapter_id = "agy_cli"
    default_bin = "agy"
    supports_applied_config_probe = False
    default_eval_layer = "prompt_wrapped"
    default_harness_id = "agy_cli"

    def isolation_mode(self) -> str:
        return "sandbox_no_server"

    def isolation_flags(self) -> list[str]:
        return [
            "--disable-slash-commands",
            "--no-server",
            "--sandbox",
        ]

    def build_command(self, binary: str, translated: TranslatedPrompt) -> list[str]:
        full_prompt = translated.prompt
        if translated.system_prompt:
            full_prompt = f"[SYSTEM]\n{translated.system_prompt}\n\n[PROMPT]\n{translated.prompt}"

        cmd = [binary, "--print", full_prompt, "--output-format", "json", *self.isolation_flags()]
        if self.model:
            cmd.extend(["--model", self.model])
        if self.effort:
            cmd.extend(["--effort", self.effort])
        if translated.json_schema is not None:
            cmd.extend(["--json-schema", json.dumps(translated.json_schema, separators=(",", ":"))])
        if self.timeout_s > 0:
            cmd.extend(["--print-timeout", f"{max(1, int(self.timeout_s))}s"])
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
        combined_err = f"{stderr or ''}\n{stdout or ''}".strip()
        if _is_auth_error(stderr or "") or (returncode != 0 and _is_auth_error(combined_err)):
            return InferenceResult(
                error="agy_error: Authentication required · Please run `agy login`",
                total_ms=round(elapsed_ms, 2),
                metadata={
                    "runtime_kind": self.runtime_kind,
                    "translation_mode": translated.translation_mode,
                    "isolation_mode": "sandbox_no_server",
                    "cli_version": self.get_version(),
                },
            )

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
        details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
        thinking_tokens: int | None = None
        thinking_tokens_source: str | None = None
        for src_name, cand in (
            ("usage", usage.get("thinking_tokens")),
            ("usage_details", details.get("reasoning_tokens")),
            ("usage_details", details.get("thinking_tokens")),
            ("usage", usage.get("reasoning_tokens")),
            ("usage", usage.get("reasoning_output_tokens")),
        ):
            if isinstance(cand, int) and not isinstance(cand, bool) and cand >= 0:
                thinking_tokens = cand
                thinking_tokens_source = src_name
                break
        prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        cost_usd = _as_float(data.get("total_cost_usd") if "total_cost_usd" in data else data.get("cost_usd"))
        api_duration_ms = _as_float(
            data.get("duration_api_ms") if "duration_api_ms" in data else data.get("duration_ms")
        )
        if api_duration_ms is None:
            dur_s = _as_float(data.get("duration_seconds"))
            if dur_s is not None:
                api_duration_ms = dur_s * 1000.0

        metadata: dict[str, Any] = {
            "runtime_kind": self.runtime_kind,
            "translation_mode": translated.translation_mode,
            "isolation_mode": "sandbox_no_server",
            "conversation_id": data.get("conversation_id") or data.get("session_id"),
            "status": data.get("status"),
            "num_turns": data.get("num_turns"),
            "thinking_tokens": thinking_tokens,
            "cache_read_tokens": usage.get("cache_read_tokens"),
            "envelope_keys": sorted(str(k) for k in data.keys()),
            "cli_version": self.get_version(),
        }
        if thinking_tokens_source:
            metadata["thinking_tokens_source"] = thinking_tokens_source
        if self.max_budget_usd is not None:
            metadata["max_budget_usd_ignored"] = True

        status_val = str(data.get("status") or "").strip().upper()
        status_failed = bool(status_val) and status_val not in {"SUCCESS", "OK", "COMPLETED"}
        if returncode != 0 or data.get("is_error") is True or data.get("error") or status_failed:
            err_msg = str(
                data.get("error")
                or data.get("result")
                or data.get("response")
                or stderr
                or (f"status={status_val}" if status_failed else f"exit {returncode}")
            ).strip()
            return InferenceResult(
                error=f"agy_error: {err_msg[:500]}",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_ms=round(elapsed_ms, 2),
                raw_usage=dict(usage),
                cost_usd=cost_usd,
                api_duration_ms=round(api_duration_ms, 2) if api_duration_ms is not None else None,
                metadata=metadata,
            )

        structured = data.get("structured_output")
        payload_text = next(
            (data[k] for k in ("result", "response", "output", "text", "content") if isinstance(data.get(k), str)),
            "",
        )

        tool_calls: list[dict[str, Any]] = []
        if translated.is_tool_call:
            candidate_obj: dict[str, Any] | None
            if isinstance(structured, dict):
                candidate_obj = structured
            elif isinstance(data.get("tool_calls"), list):
                candidate_obj = data
            else:
                candidate_obj = extract_json_object(payload_text)
            tool_calls = normalize_tool_calls_from_json(candidate_obj)
            content = (
                json.dumps(structured)
                if structured is not None
                else (json.dumps(data) if isinstance(data.get("tool_calls"), list) else payload_text)
            )
            finish_reason = "tool_calls" if tool_calls else str(data.get("stop_reason") or "stop")
        else:
            if structured is not None:
                content = json.dumps(structured)
            elif payload_text:
                content = payload_text
            else:
                # Some CLI modes emit the schema-validated JSON object directly at top level.
                envelope_only = {"usage", "conversation_id", "session_id", "duration_ms", "duration_api_ms", "total_cost_usd", "cost_usd"}
                content = json.dumps(data) if (set(data.keys()) - envelope_only) else ""
            finish_reason = str(data.get("stop_reason") or "stop")

        tps_denom_ms = api_duration_ms if (api_duration_ms is not None and api_duration_ms > 0) else elapsed_ms
        metadata["tps_basis"] = "duration_api_ms" if (api_duration_ms is not None and api_duration_ms > 0) else "wall_clock_ms"
        decode_tps = (
            round(completion_tokens / (tps_denom_ms / 1000.0), 2)
            if (completion_tokens > 0 and tps_denom_ms > 0)
            else None
        )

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
