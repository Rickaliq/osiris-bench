"""HTTP RuntimeAdapter for OpenAI-compatible chat completions APIs."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from osiris_bench.adapters.base import BaseRuntimeAdapter, InferenceResult

_OPENAI_MAX_COMPLETION_TOKEN_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def is_openai_hosted_url(base_url: str) -> bool:
    """Return True when base_url targets the hosted OpenAI API."""
    host = (urllib.parse.urlparse(base_url).hostname or "").lower()
    return host == "api.openai.com" or host.endswith(".api.openai.com")


def _needs_max_completion_tokens(base_url: str, model: str) -> bool:
    if not is_openai_hosted_url(base_url):
        return False
    m = str(model or "").strip().lower()
    return any(m == prefix or m.startswith(f"{prefix}-") for prefix in _OPENAI_MAX_COMPLETION_TOKEN_PREFIXES)


class OpenAICompatAdapter(BaseRuntimeAdapter):
    """Zero-dependency HTTP adapter for OpenAI-compatible /v1/chat/completions endpoints."""

    adapter_id = "openai_compat"
    runtime_kind = "api"
    supports_applied_config_probe = False

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 120.0,
    ) -> None:
        resolved_key = api_key if api_key is not None else (os.environ.get(api_key_env) or None)
        super().__init__(base_url=base_url, model=model, api_key=resolved_key, timeout_s=timeout_s)
        self.api_key_env = api_key_env

    def _root_url(self) -> str:
        """Return server origin/base URL without a trailing /v1 segment."""
        url = self.base_url.rstrip("/")
        if url.endswith("/v1"):
            return url[:-3].rstrip("/")
        return url

    def _api_url(self, path: str) -> str:
        """Build a full /v1/... URL regardless of whether base_url ends with /v1."""
        suffix = path if path.startswith("/") else f"/{path}"
        return f"{self._root_url()}/v1{suffix}"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _get_json(self, url: str, *, timeout_s: float = 10.0) -> Any:
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)

    def _post_json(
        self,
        url: str,
        body: dict[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> tuple[Any, float]:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=self._headers(), method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return json.loads(raw), elapsed_ms

    def probe_health(self) -> dict[str, Any]:
        """Check endpoint reachability via /models (with /health fallback)."""
        try:
            payload = self._get_json(self._api_url("/models"), timeout_s=5.0)
            models: list[str] = []
            if isinstance(payload, dict) and isinstance(payload.get("data"), list):
                models = [str(item.get("id")) for item in payload["data"] if isinstance(item, dict) and item.get("id")]
            return {"ok": True, "endpoint": self._api_url("/models"), "models": models}
        except Exception as models_exc:
            try:
                health = self._get_json(f"{self._root_url()}/health", timeout_s=5.0)
                return {"ok": True, "endpoint": f"{self._root_url()}/health", "health": health}
            except Exception as health_exc:
                return {
                    "ok": False,
                    "error": f"models:{models_exc}; health:{health_exc}",
                }

    def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
        """Execute a single non-streaming chat completion request and normalize telemetry."""
        req_body = dict(payload)
        req_body.setdefault("model", self.model)
        req_body["stream"] = False
        if (
            "max_tokens" in req_body
            and "max_completion_tokens" not in req_body
            and _needs_max_completion_tokens(self.base_url, str(req_body.get("model") or self.model))
        ):
            req_body["max_completion_tokens"] = req_body.pop("max_tokens")
        url = self._api_url("/chat/completions")
        t0 = time.perf_counter()
        try:
            data, elapsed_ms = self._post_json(url, req_body, timeout_s=timeout_s or self.timeout_s)
        except urllib.error.HTTPError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            return InferenceResult(error=f"http_{exc.code}: {detail or exc.reason}", total_ms=round(elapsed_ms, 2))
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return InferenceResult(error=str(exc), total_ms=round(elapsed_ms, 2))

        if not isinstance(data, dict):
            return InferenceResult(error="invalid_response_json_type", total_ms=round(elapsed_ms, 2))

        choices = data.get("choices") or []
        content = ""
        tool_calls: list[dict[str, Any]] = []
        finish_reason: str | None = None
        reasoning_content = ""
        if choices and isinstance(choices[0], dict):
            first = choices[0]
            finish_reason = first.get("finish_reason")
            msg = first.get("message") if isinstance(first.get("message"), dict) else {}
            raw_content = msg.get("content")
            if isinstance(raw_content, str):
                content = raw_content
            raw_reasoning = msg.get("reasoning_content")
            if isinstance(raw_reasoning, str):
                reasoning_content = raw_reasoning
            raw_tool_calls = msg.get("tool_calls")
            if isinstance(raw_tool_calls, list):
                tool_calls = [tc for tc in raw_tool_calls if isinstance(tc, dict)]

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
        thinking_tokens: int | None = None
        thinking_tokens_source: str | None = None
        for src_name, cand in (
            ("usage_details", details.get("reasoning_tokens")),
            ("usage_details", details.get("thinking_tokens")),
            ("usage", usage.get("reasoning_tokens")),
            ("usage", usage.get("thinking_tokens")),
            ("usage", usage.get("reasoning_output_tokens")),
        ):
            if isinstance(cand, int) and not isinstance(cand, bool) and cand >= 0:
                thinking_tokens = cand
                thinking_tokens_source = src_name
                break

        timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
        prefill_tps = _as_float(timings.get("prompt_per_second"))
        decode_tps = _as_float(timings.get("predicted_per_second"))
        ttft_ms = _as_float(timings.get("prompt_ms"))

        if decode_tps is None and completion_tokens > 0 and elapsed_ms > 0:
            decode_tps = round(completion_tokens / (elapsed_ms / 1000.0), 2)

        metadata: dict[str, Any] = {}
        if thinking_tokens is not None:
            metadata["thinking_tokens"] = thinking_tokens
            if thinking_tokens_source:
                metadata["thinking_tokens_source"] = thinking_tokens_source
        elif reasoning_content:
            metadata["thinking_tokens_source"] = "reasoning_content_present_unreported"
        if reasoning_content:
            metadata["reasoning_content_chars"] = len(reasoning_content)

        return InferenceResult(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
            total_ms=round(elapsed_ms, 2),
            prefill_tps=round(prefill_tps, 2) if prefill_tps is not None else None,
            decode_tps=round(decode_tps, 2) if decode_tps is not None else None,
            raw_usage=dict(usage),
            metadata=metadata,
        )


def _as_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None
