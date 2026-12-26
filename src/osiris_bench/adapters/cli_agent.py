"""Shared base adapter and payload translation helpers for non-interactive CLI agents."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from osiris_bench.adapters.base import BaseRuntimeAdapter, InferenceResult

SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]


@dataclass
class TranslatedPrompt:
    """Normalized CLI prompt derived from an OpenAI-style chat completions payload."""

    system_prompt: str
    prompt: str
    json_schema: dict[str, Any] | None = None
    translation_mode: str = "plain_prompt"
    is_tool_call: bool = False
    tool_names: tuple[str, ...] = ()


def build_tool_call_schema(tools: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str], str]:
    """Build a strict JSON Schema and tool catalog prompt from OpenAI tool definitions."""
    tool_names: list[str] = []
    catalog_lines: list[str] = []
    for entry in tools:
        if not isinstance(entry, dict):
            continue
        fn = entry.get("function") if isinstance(entry.get("function"), dict) else entry
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        tool_names.append(name)
        desc = str(fn.get("description") or "").strip()
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        catalog_lines.append(f"- {name}: {desc} | parameters={json.dumps(params, separators=(',', ':'))}")

    name_schema: dict[str, Any] = {"type": "string"}
    if tool_names:
        name_schema["enum"] = tool_names

    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "tool_calls": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": name_schema,
                        "arguments": {"type": "object"},
                    },
                    "required": ["name", "arguments"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["tool_calls"],
        "additionalProperties": False,
    }
    instructions = (
        "Select the appropriate tool call(s) and return ONLY JSON matching the required schema "
        "with key 'tool_calls'. Do not execute any tools directly.\nAvailable tools:\n"
        + "\n".join(catalog_lines)
    )
    return schema, tool_names, instructions


def translate_openai_payload(payload: dict[str, Any]) -> TranslatedPrompt:
    """Translate an OpenAI chat completions payload into system/prompt/schema fields for CLI execution."""
    messages = list(payload.get("messages") or [])
    system_parts: list[str] = []
    dialogue: list[tuple[str, str]] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        content = msg.get("content")
        text = content if isinstance(content, str) else json.dumps(content or "")
        if role == "system":
            if text.strip():
                system_parts.append(text.strip())
        else:
            dialogue.append((role, text))

    if not dialogue:
        prompt = ""
    elif len(dialogue) == 1 and dialogue[0][0] == "user":
        prompt = dialogue[0][1]
    else:
        prompt = "\n\n".join(f"[{role.upper()}]\n{text}" for role, text in dialogue)

    json_schema: dict[str, Any] | None = None
    translation_mode = "plain_prompt"
    is_tool_call = False
    tool_names: tuple[str, ...] = ()

    tools = payload.get("tools")
    response_format = payload.get("response_format")
    if isinstance(tools, list) and tools:
        json_schema, names, tool_instructions = build_tool_call_schema(tools)
        tool_names = tuple(names)
        system_parts.append(tool_instructions)
        translation_mode = "structured_tool_prompt"
        is_tool_call = True
    elif isinstance(response_format, dict):
        rf_type = str(response_format.get("type") or "")
        if rf_type == "json_schema":
            rf_spec = response_format.get("json_schema") or {}
            if isinstance(rf_spec, dict) and isinstance(rf_spec.get("schema"), dict):
                json_schema = rf_spec["schema"]
                translation_mode = "json_schema_prompt"
        elif rf_type == "json_object":
            json_schema = {"type": "object"}
            translation_mode = "json_object_prompt"

    return TranslatedPrompt(
        system_prompt="\n\n".join(system_parts),
        prompt=prompt,
        json_schema=json_schema,
        translation_mode=translation_mode,
        is_tool_call=is_tool_call,
        tool_names=tool_names,
    )


def normalize_tool_calls_from_json(raw_obj: Any) -> list[dict[str, Any]]:
    """Normalize structured tool-call JSON into OpenAI-style tool_calls entries."""
    if not isinstance(raw_obj, dict):
        return []
    entries = raw_obj.get("tool_calls")
    if not isinstance(entries, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        args = item.get("arguments")
        if isinstance(args, str):
            args_json = args
        else:
            args_json = json.dumps(args if isinstance(args, dict) else {})
        normalized.append({"type": "function", "function": {"name": name, "arguments": args_json}})
    return normalized


class BaseCliAgentAdapter(BaseRuntimeAdapter):
    """Reusable subprocess adapter for non-interactive CLI agent harnesses."""

    adapter_id: str = "cli_agent"
    runtime_kind: str = "cli_harness"
    default_bin: str = ""
    supports_applied_config_probe: bool = False
    default_eval_layer: str = "prompt_wrapped"
    default_tool_protocol: str = "prompt_emulated_tool_call"
    default_harness_id: str = "cli_agent"

    def __init__(
        self,
        *,
        base_url: str = "",
        model: str = "",
        api_key: str | None = None,
        api_key_env: str = "",
        timeout_s: float = 180.0,
        cli_bin: str | None = None,
        effort: str | None = None,
        max_budget_usd: float | None = None,
        bare: bool = False,
        runner: SubprocessRunner | None = None,
        **_extra: Any,
    ) -> None:
        super().__init__(base_url=base_url, model=model, api_key=api_key, timeout_s=timeout_s)
        self.api_key_env = api_key_env
        self.cli_bin = str(cli_bin or self.default_bin).strip()
        self.effort = str(effort).strip() if effort else None
        self.max_budget_usd = float(max_budget_usd) if max_budget_usd is not None else None
        self.bare = bool(bare)
        self._runner: SubprocessRunner = runner or subprocess.run
        self._cached_version: str | None = None
        self._version_checked = False

    def resolve_binary(self) -> str | None:
        if not self.cli_bin:
            return None
        candidate = Path(self.cli_bin)
        if candidate.is_file():
            return str(candidate)
        return shutil.which(self.cli_bin)

    def get_version(self) -> str | None:
        if self._version_checked:
            return self._cached_version
        self._version_checked = True
        binary = self.resolve_binary()
        if not binary:
            return None
        try:
            proc = self._runner(
                [binary, "--version"],
                capture_output=True,
                text=True,
                timeout=5.0,
                stdin=subprocess.DEVNULL,
                check=False,
            )
            if proc.returncode == 0:
                self._cached_version = (proc.stdout or proc.stderr or "").strip().splitlines()[0][:120] or None
        except Exception:
            self._cached_version = None
        return self._cached_version

    def isolation_mode(self) -> str:
        return "bare" if self.bare else "safe_mode"

    def isolation_flags(self) -> list[str]:
        return []

    def build_command(self, binary: str, translated: TranslatedPrompt) -> list[str]:
        raise NotImplementedError

    def parse_output(
        self,
        *,
        stdout: str,
        stderr: str,
        returncode: int,
        elapsed_ms: float,
        translated: TranslatedPrompt,
    ) -> InferenceResult:
        raise NotImplementedError

    def probe_health(self) -> dict[str, Any]:
        binary = self.resolve_binary()
        if not binary:
            return {"ok": False, "cli_bin": self.cli_bin, "error": f"CLI binary {self.cli_bin!r} not found"}
        return {
            "ok": True,
            "cli_bin": binary,
            "cli_version": self.get_version(),
            "runtime_kind": self.runtime_kind,
        }

    def observe_runtime_config(self) -> dict[str, Any]:
        return {
            "harness_meta": {
                "runtime_kind": self.runtime_kind,
                "adapter_id": self.adapter_id,
                "harness_id": self.adapter_id,
                "eval_layer": self.default_eval_layer,
                "tool_protocol": self.default_tool_protocol,
                "cli_bin": self.resolve_binary() or self.cli_bin,
                "cli_version": self.get_version(),
                "requested_model": self.model,
                "effort": self.effort,
                "max_budget_usd": self.max_budget_usd,
                "isolation_mode": self.isolation_mode(),
                "isolation_flags": self.isolation_flags(),
            }
        }

    def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
        binary = self.resolve_binary()
        if not binary:
            return InferenceResult(error=f"cli_not_found: {self.cli_bin!r}")

        translated = translate_openai_payload(payload)
        cmd = self.build_command(binary, translated)
        effective_timeout = float(timeout_s if timeout_s is not None else self.timeout_s)
        t0 = time.perf_counter()
        try:
            proc = self._runner(
                cmd,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                stdin=subprocess.DEVNULL,
                check=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except subprocess.TimeoutExpired:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return InferenceResult(
                error=f"cli_timeout:{effective_timeout:.1f}s",
                total_ms=round(elapsed_ms, 2),
                metadata={"translation_mode": translated.translation_mode},
            )
        except OSError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return InferenceResult(
                error=f"cli_os_error:{exc}",
                total_ms=round(elapsed_ms, 2),
                metadata={"translation_mode": translated.translation_mode},
            )

        return self.parse_output(
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            returncode=proc.returncode,
            elapsed_ms=elapsed_ms,
            translated=translated,
        )
