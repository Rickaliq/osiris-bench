"""CLI RuntimeAdapter for OpenAI Codex CLI (`codex exec --json`)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from osiris_bench.adapters.base import InferenceResult
from osiris_bench.adapters.cli_agent import (
    BaseCliAgentAdapter,
    TranslatedPrompt,
    normalize_tool_calls_from_json,
    translate_openai_payload,
)
from osiris_bench.scoring.graders import extract_json_object


def _is_auth_error(text: str) -> bool:
    low = text.lower()
    return any(
        tok in low
        for tok in (
            "authentication required",
            "please sign in",
            "not logged in",
            "login required",
            "codex login",
            "token expired",
            "unauthorized",
            "invalid api key",
        )
    )


def is_strict_codex_schema(schema: dict[str, Any] | None) -> bool:
    """Return True when schema satisfies OpenAI/Codex strict --output-schema constraints.

    Codex rejects bare ``{"type": "object"}`` schemas without ``properties``, as well as
    object nodes missing ``additionalProperties: false`` or incomplete ``required`` keys.
    """
    if not isinstance(schema, dict) or not schema:
        return False

    def _check(node: Any) -> bool:
        if not isinstance(node, dict):
            return False
        node_type = node.get("type")
        if node_type == "object":
            props = node.get("properties")
            if not isinstance(props, dict) or not props:
                return False
            if node.get("additionalProperties") is not False:
                return False
            required = node.get("required")
            if not isinstance(required, list) or not set(props.keys()).issubset(required):
                return False
            return all(_check(v) for v in props.values())
        if node_type == "array":
            items = node.get("items")
            return _check(items) if isinstance(items, dict) else False
        for comb in ("anyOf", "oneOf", "allOf"):
            branches = node.get(comb)
            if isinstance(branches, list):
                return bool(branches) and all(_check(b) for b in branches)
        if isinstance(node_type, list):
            allowed = {"string", "integer", "number", "boolean", "null"}
            return bool(node_type) and all(isinstance(t, str) and t in allowed for t in node_type)
        return isinstance(node_type, str)

    return schema.get("type") == "object" and _check(schema)


class CodexCliAdapter(BaseCliAgentAdapter):
    """Non-interactive OpenAI Codex CLI adapter isolated in ephemeral read-only mode."""

    adapter_id = "codex_cli"
    default_bin = "codex"
    supports_applied_config_probe = False
    default_eval_layer = "prompt_wrapped"
    default_harness_id = "codex_cli"

    def isolation_mode(self) -> str:
        return "read_only_ephemeral"

    def isolation_flags(self) -> list[str]:
        return [
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "--color",
            "never",
            "-c",
            'approval_policy="never"',
        ]

    def _format_prompt(self, translated: TranslatedPrompt, *, include_schema_hint: bool) -> str:
        prompt = translated.prompt
        if translated.system_prompt:
            prompt = f"[SYSTEM]\n{translated.system_prompt}\n\n[PROMPT]\n{prompt}"
        if include_schema_hint and translated.json_schema is not None:
            schema_txt = json.dumps(translated.json_schema, separators=(",", ":"))
            prompt = (
                f"{prompt}\n\n[OUTPUT FORMAT]\n"
                f"Return ONLY a valid JSON object matching this schema (no markdown fences):\n{schema_txt}"
            )
        return prompt

    def build_command(
        self,
        binary: str,
        translated: TranslatedPrompt,
        *,
        schema_path: Path | None = None,
    ) -> list[str]:
        cmd = [binary, "exec", *self.isolation_flags(), "--json"]
        if self.model:
            cmd.extend(["-m", self.model])
        if self.effort:
            cmd.extend(["-c", f"model_reasoning_effort={json.dumps(self.effort)}"])
        if schema_path is not None:
            cmd.extend(["--output-schema", str(schema_path)])
        # Read prompt from stdin via "-" so long contexts never hit ARG_MAX and leading "-" is safe.
        cmd.append("-")
        return cmd

    def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
        binary = self.resolve_binary()
        if not binary:
            return InferenceResult(error=f"cli_not_found: {self.cli_bin!r}")

        translated = translate_openai_payload(payload)
        use_output_schema = is_strict_codex_schema(translated.json_schema)
        full_prompt = self._format_prompt(translated, include_schema_hint=not use_output_schema)
        effective_timeout = float(timeout_s if timeout_s is not None else self.timeout_s)

        t0 = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory(prefix="osiris-codex-") as tmpdir:
                schema_path: Path | None = None
                if use_output_schema and translated.json_schema is not None:
                    schema_path = Path(tmpdir) / "schema.json"
                    schema_path.write_text(
                        json.dumps(translated.json_schema, separators=(",", ":")),
                        encoding="utf-8",
                    )
                cmd = self.build_command(binary, translated, schema_path=schema_path)
                proc = self._runner(
                    cmd,
                    input=full_prompt,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    check=False,
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except subprocess.TimeoutExpired:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return InferenceResult(
                error=f"cli_timeout:{effective_timeout:.1f}s",
                total_ms=round(elapsed_ms, 2),
                metadata={
                    "translation_mode": translated.translation_mode,
                    "isolation_mode": "read_only_ephemeral",
                    "used_output_schema": use_output_schema,
                },
            )
        except OSError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return InferenceResult(
                error=f"cli_os_error:{exc}",
                total_ms=round(elapsed_ms, 2),
                metadata={
                    "translation_mode": translated.translation_mode,
                    "isolation_mode": "read_only_ephemeral",
                    "used_output_schema": use_output_schema,
                },
            )

        res = self.parse_output(
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            returncode=proc.returncode,
            elapsed_ms=elapsed_ms,
            translated=translated,
        )
        res.metadata["used_output_schema"] = use_output_schema
        return res

    def parse_output(
        self,
        *,
        stdout: str,
        stderr: str,
        returncode: int,
        elapsed_ms: float,
        translated: TranslatedPrompt,
    ) -> InferenceResult:
        raw_stdout = (stdout or "").strip()
        raw_stderr = (stderr or "").strip()

        events: list[dict[str, Any]] = []
        for line in raw_stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                events.append(parsed)

        if not events:
            combined = f"{raw_stderr}\n{raw_stdout}".strip()
            if _is_auth_error(combined):
                return InferenceResult(
                    error="codex_error: Authentication required · Please run `codex login`",
                    total_ms=round(elapsed_ms, 2),
                    metadata={
                        "runtime_kind": self.runtime_kind,
                        "translation_mode": translated.translation_mode,
                        "isolation_mode": "read_only_ephemeral",
                        "cli_version": self.get_version(),
                    },
                )
            detail = (raw_stderr or raw_stdout or "empty output").strip()[:500]
            prefix = f"cli_exit_{returncode}" if returncode != 0 else "invalid_cli_json"
            return InferenceResult(
                error=f"{prefix}: {detail}",
                total_ms=round(elapsed_ms, 2),
                metadata={
                    "runtime_kind": self.runtime_kind,
                    "translation_mode": translated.translation_mode,
                    "isolation_mode": "read_only_ephemeral",
                    "cli_version": self.get_version(),
                },
            )

        thread_id: str | None = None
        event_types: list[str] = []
        agent_messages: list[str] = []
        final_messages: list[str] = []
        item_errors: list[str] = []
        top_errors: list[str] = []
        turn_failed_msg: str | None = None
        turn_completed = False
        usage: dict[str, Any] = {}

        for ev in events:
            ev_type = str(ev.get("type") or "")
            if ev_type:
                event_types.append(ev_type)
            if ev_type == "thread.started":
                tid = ev.get("thread_id")
                if isinstance(tid, str) and tid:
                    thread_id = tid
            elif ev_type == "item.completed":
                item = ev.get("item")
                if not isinstance(item, dict):
                    continue
                item_type = str(item.get("type") or "")
                if item_type == "agent_message":
                    text = item.get("text")
                    if isinstance(text, str):
                        agent_messages.append(text)
                        if item.get("phase") == "final_answer":
                            final_messages.append(text)
                elif item_type == "error":
                    msg = str(item.get("message") or "").strip()
                    if msg:
                        item_errors.append(msg)
            elif ev_type == "turn.completed":
                turn_completed = True
                if isinstance(ev.get("usage"), dict):
                    usage = dict(ev["usage"])
            elif ev_type == "turn.failed":
                err = ev.get("error")
                if isinstance(err, dict):
                    turn_failed_msg = str(err.get("message") or err).strip()
                elif err is not None:
                    turn_failed_msg = str(err).strip()
            elif ev_type == "error":
                msg = str(ev.get("message") or "").strip()
                if msg:
                    top_errors.append(msg)

        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)

        metadata: dict[str, Any] = {
            "runtime_kind": self.runtime_kind,
            "translation_mode": translated.translation_mode,
            "isolation_mode": "read_only_ephemeral",
            "thread_id": thread_id,
            "event_types": event_types,
            "cached_input_tokens": usage.get("cached_input_tokens"),
            "cache_write_input_tokens": usage.get("cache_write_input_tokens"),
            "reasoning_output_tokens": usage.get("reasoning_output_tokens"),
            "cli_version": self.get_version(),
            "tps_basis": "wall_clock_ms",
        }
        if item_errors:
            metadata["item_errors"] = item_errors
        if self.max_budget_usd is not None:
            metadata["max_budget_usd_ignored"] = True

        failed = returncode != 0 or turn_failed_msg is not None or (bool(top_errors) and not turn_completed)
        if failed:
            err_msg = turn_failed_msg or (top_errors[-1] if top_errors else "") or raw_stderr or f"exit {returncode}"
            if _is_auth_error(f"{err_msg}\n{raw_stderr}"):
                err_out = "codex_error: Authentication required · Please run `codex login`"
            else:
                err_out = f"codex_error: {err_msg[:500]}"
            return InferenceResult(
                error=err_out,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_ms=round(elapsed_ms, 2),
                raw_usage=usage,
                metadata=metadata,
            )

        content = final_messages[-1] if final_messages else (agent_messages[-1] if agent_messages else "")
        tool_calls: list[dict[str, Any]] = []
        if translated.is_tool_call:
            candidate_obj = extract_json_object(content)
            tool_calls = normalize_tool_calls_from_json(candidate_obj)
            finish_reason = "tool_calls" if tool_calls else "stop"
        else:
            finish_reason = "stop"

        decode_tps = (
            round(completion_tokens / (elapsed_ms / 1000.0), 2)
            if (completion_tokens > 0 and elapsed_ms > 0)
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
            raw_usage=usage,
            metadata=metadata,
        )
