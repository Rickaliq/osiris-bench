"""Runtime adapter base types and normalized inference result structure."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class InferenceResult:
    """Normalized response returned by every RuntimeAdapter."""

    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float | None = None
    total_ms: float = 0.0
    prefill_tps: float | None = None
    decode_tps: float | None = None
    error: str | None = None
    raw_usage: dict[str, Any] = field(default_factory=dict)
    cost_usd: float | None = None
    api_duration_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "tool_calls": self.tool_calls,
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "ttft_ms": self.ttft_ms,
            "total_ms": self.total_ms,
            "prefill_tps": self.prefill_tps,
            "decode_tps": self.decode_tps,
            "error": self.error,
            "raw_usage": self.raw_usage,
            "cost_usd": self.cost_usd,
            "api_duration_ms": self.api_duration_ms,
            "metadata": self.metadata,
        }


class BaseRuntimeAdapter:
    """Abstract base for HTTP and plugin runtime adapters."""

    adapter_id: str = "base"
    runtime_kind: str = "runtime"
    supports_applied_config_probe: bool = False
    default_eval_layer: str = "bare_model"
    default_tool_protocol: str = "none"
    default_harness_id: str = "none"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s

    def probe_health(self) -> dict[str, Any]:
        raise NotImplementedError

    def observe_runtime_config(self) -> dict[str, Any]:
        return {}

    def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
        raise NotImplementedError
