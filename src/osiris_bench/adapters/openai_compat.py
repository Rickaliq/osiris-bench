"""HTTP RuntimeAdapter for OpenAI-compatible chat completions APIs (SSE + JSON)."""

from __future__ import annotations

import http.client
import json
import math
import os
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from osiris_bench.adapters.base import BaseRuntimeAdapter, InferenceResult

_OPENAI_MAX_COMPLETION_TOKEN_PREFIXES = ("o1", "o3", "o4", "gpt-5")
_DEFAULT_LOOP_TAIL_CHARS = 512


class _LoopFlagDetector:
    """Advisory-only repetition detector for client-side fallback telemetry.

    Never aborts generation; only flags ``suspected_loop`` with a bounded tail
    for optional post-hoc review.
    """

    def __init__(self, *, window_chars: int = 2048, min_repeat_len: int = 40, min_repeats: int = 4) -> None:
        self._window_chars = window_chars
        self._min_repeat_len = min_repeat_len
        self._min_repeats = min_repeats
        self._buf = ""
        self._tool_sig_counts: dict[str, int] = {}
        self.suspected_loop = False
        self.reason: str | None = None
        self.tail: str | None = None

    def observe(self, *, text: str = "", tool_calls: list[dict[str, Any]] | None = None) -> None:
        if text:
            self._buf = (self._buf + text)[-self._window_chars :]
            if not self.suspected_loop:
                self._check_text()
        if tool_calls and not self.suspected_loop:
            for tc in tool_calls:
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = str(fn.get("name") or "")
                args = str(fn.get("arguments") or "")
                if not name:
                    continue
                sig = f"{name}:{args}"
                cnt = self._tool_sig_counts.get(sig, 0) + 1
                self._tool_sig_counts[sig] = cnt
                if cnt >= self._min_repeats:
                    self.suspected_loop = True
                    self.reason = "repeated_tool_call"
                    self.tail = sig[-_DEFAULT_LOOP_TAIL_CHARS:]
                    return

    def _check_text(self) -> None:
        buf = self._buf
        # Check repeated consecutive lines first (cheap, high signal).
        lines = [ln.strip() for ln in buf.splitlines() if len(ln.strip()) >= 16]
        if len(lines) >= self._min_repeats:
            last = lines[-1]
            streak = 0
            for ln in reversed(lines):
                if ln == last:
                    streak += 1
                else:
                    break
            if streak >= self._min_repeats:
                self.suspected_loop = True
                self.reason = "repeated_line"
                self.tail = buf[-_DEFAULT_LOOP_TAIL_CHARS:]
                return
        # Check periodic tail substring repetition.
        if len(buf) >= self._min_repeat_len * self._min_repeats:
            max_period = min(256, len(buf) // self._min_repeats)
            for period in range(self._min_repeat_len, max_period + 1):
                unit = buf[-period:]
                if unit.isspace():
                    continue
                matches = 1
                pos = len(buf) - period
                while pos - period >= 0 and buf[pos - period : pos] == unit:
                    matches += 1
                    pos -= period
                    if matches >= self._min_repeats:
                        self.suspected_loop = True
                        self.reason = "repeated_ngram"
                        self.tail = buf[-_DEFAULT_LOOP_TAIL_CHARS:]
                        return

    def to_metadata(self) -> dict[str, Any]:
        if not self.suspected_loop:
            return {}
        return {
            "suspected_loop": True,
            "suspected_loop_reason": self.reason or "repetition_detected",
            "suspected_loop_tail": self.tail or "",
        }


def is_openai_hosted_url(base_url: str) -> bool:
    """Return True when base_url targets the hosted OpenAI API."""
    host = (urllib.parse.urlparse(base_url).hostname or "").lower()
    return host == "api.openai.com" or host.endswith(".api.openai.com")


def _needs_max_completion_tokens(base_url: str, model: str) -> bool:
    if not is_openai_hosted_url(base_url):
        return False
    m = str(model or "").strip().lower()
    return any(m == prefix or m.startswith(f"{prefix}-") for prefix in _OPENAI_MAX_COMPLETION_TOKEN_PREFIXES)


def _extract_thinking_meta(usage: dict[str, Any], reasoning_content: str) -> dict[str, Any]:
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
    meta: dict[str, Any] = {}
    if thinking_tokens is not None:
        meta["thinking_tokens"] = thinking_tokens
        if thinking_tokens_source:
            meta["thinking_tokens_source"] = thinking_tokens_source
    elif reasoning_content:
        meta["thinking_tokens_source"] = "reasoning_content_present_unreported"
    if reasoning_content:
        meta["reasoning_content_chars"] = len(reasoning_content)
    return meta


def _merge_gateway_meta(meta: dict[str, Any], gw_meta: Any) -> None:
    if not isinstance(gw_meta, dict):
        return
    for key in (
        "stop_reason",
        "suspected_loop",
        "suspected_loop_reason",
        "suspected_loop_tail",
        "ctx_size",
        "parallel",
        "ctx_per_slot",
    ):
        if key in gw_meta and gw_meta[key] is not None:
            meta[key] = gw_meta[key]


def _set_response_socket_timeout(resp: http.client.HTTPResponse, timeout_s: float) -> None:
    timeout_val = max(0.05, float(timeout_s))
    try:
        fp = getattr(resp, "fp", None)
        raw = getattr(fp, "raw", None)
        sock = getattr(raw, "_sock", None)
        if sock is not None:
            sock.settimeout(timeout_val)
    except Exception:
        return


def _is_timeout_exc(exc: BaseException) -> bool:
    return isinstance(exc, (TimeoutError, socket.timeout)) or "timed out" in str(exc).lower()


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
        cold_load_timeout_s: float | None = None,
        turn_wall_timeout_s: float | None = None,
        stream_idle_timeout_s: float = 30.0,
        stream: bool = True,
        loop_flag_enabled: bool = True,
    ) -> None:
        resolved_key = api_key if api_key is not None else (os.environ.get(api_key_env) or None)
        super().__init__(base_url=base_url, model=model, api_key=resolved_key, timeout_s=timeout_s)
        self.api_key_env = api_key_env
        self.cold_load_timeout_s = float(cold_load_timeout_s) if cold_load_timeout_s is not None else max(float(timeout_s), 180.0)
        self.turn_wall_timeout_s = float(turn_wall_timeout_s) if turn_wall_timeout_s is not None else float(timeout_s)
        self.stream_idle_timeout_s = max(0.05, float(stream_idle_timeout_s))
        self.stream = bool(stream)
        self.loop_flag_enabled = bool(loop_flag_enabled)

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

    def _open_post_connection(
        self,
        url: str,
        body: dict[str, Any],
        *,
        cold_load_timeout_s: float,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        parsed = urllib.parse.urlparse(url)
        scheme = parsed.scheme.lower()
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        if scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                host, port, timeout=cold_load_timeout_s, context=ssl.create_default_context()
            )
        else:
            conn = http.client.HTTPConnection(host, port, timeout=cold_load_timeout_s)
        data = json.dumps(body).encode("utf-8")
        headers = {**self._headers(), "Accept": "text/event-stream, application/json"}
        conn.request("POST", path, body=data, headers=headers)
        resp = conn.getresponse()
        return conn, resp

    def _normalize_json_response(self, data: dict[str, Any], elapsed_ms: float) -> InferenceResult:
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
        timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
        prefill_tps = _as_float(timings.get("prompt_per_second"))
        decode_tps = _as_float(timings.get("predicted_per_second"))
        ttft_ms = _as_float(timings.get("prompt_ms"))

        if decode_tps is None and completion_tokens > 0 and elapsed_ms > 0:
            decode_tps = round(completion_tokens / (elapsed_ms / 1000.0), 2)

        metadata = _extract_thinking_meta(usage, reasoning_content)
        metadata["usage_basis"] = "reported" if usage else "missing"
        _merge_gateway_meta(metadata, data.get("thoth_meta"))
        if self.loop_flag_enabled and not metadata.get("suspected_loop"):
            detector = _LoopFlagDetector()
            detector.observe(text=f"{reasoning_content}{content}", tool_calls=tool_calls)
            metadata.update(detector.to_metadata())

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

    def _error_from_http(
        self,
        status: int,
        reason: str,
        raw_body: str,
        elapsed_ms: float,
    ) -> InferenceResult:
        metadata: dict[str, Any] = {"http_status": status}
        detail = raw_body[:500]
        try:
            parsed = json.loads(raw_body)
        except Exception:
            parsed = None
        if isinstance(parsed, dict):
            _merge_gateway_meta(metadata, parsed.get("thoth_meta"))
            gw_stop = str(metadata.get("stop_reason") or "").strip().lower()
            if gw_stop in {"turn_timeout", "stream_stall"}:
                metadata["timed_out"] = True
                return InferenceResult(
                    error=gw_stop,
                    finish_reason=gw_stop,
                    total_ms=round(elapsed_ms, 2),
                    metadata=metadata,
                )
            err_obj = parsed.get("error")
            if isinstance(err_obj, dict) and err_obj.get("message"):
                detail = str(err_obj["message"])[:500]
        if status >= 500 or status in {408, 429}:
            metadata["infra_error"] = True
        metadata.setdefault("stop_reason", "http_error")
        return InferenceResult(
            error=f"http_{status}: {detail or reason}",
            total_ms=round(elapsed_ms, 2),
            metadata=metadata,
        )

    def _execute_sse(
        self,
        url: str,
        req_body: dict[str, Any],
        *,
        cold_load_timeout_s: float,
        turn_wall_timeout_s: float,
        stream_idle_timeout_s: float,
        _retried_no_stream_opts: bool = False,
    ) -> InferenceResult:
        t0 = time.perf_counter()
        conn: http.client.HTTPConnection | None = None
        try:
            conn, resp = self._open_post_connection(url, req_body, cold_load_timeout_s=cold_load_timeout_s)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if conn is not None:
                conn.close()
            if _is_timeout_exc(exc):
                return InferenceResult(
                    error="cold_load_timeout",
                    total_ms=round(elapsed_ms, 2),
                    metadata={"stop_reason": "cold_load_timeout", "infra_error": True},
                )
            return InferenceResult(
                error=str(exc),
                total_ms=round(elapsed_ms, 2),
                metadata={"stop_reason": "connection_error", "infra_error": True},
            )

        try:
            content_type = str(resp.getheader("Content-Type") or "").lower()
            if resp.status >= 400:
                raw_err = resp.read().decode("utf-8", errors="replace")
                if (
                    resp.status == 400
                    and not _retried_no_stream_opts
                    and "stream_options" in req_body
                    and "stream_options" in raw_err.lower()
                ):
                    conn.close()
                    fallback_body = {k: v for k, v in req_body.items() if k != "stream_options"}
                    return self._execute_sse(
                        url,
                        fallback_body,
                        cold_load_timeout_s=cold_load_timeout_s,
                        turn_wall_timeout_s=turn_wall_timeout_s,
                        stream_idle_timeout_s=stream_idle_timeout_s,
                        _retried_no_stream_opts=True,
                    )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return self._error_from_http(resp.status, resp.reason, raw_err, elapsed_ms)

            # Graceful fallback if backend returns plain JSON despite stream=True.
            if "text/event-stream" not in content_type:
                raw = resp.read().decode("utf-8", errors="replace")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                try:
                    data = json.loads(raw)
                except Exception as exc:
                    return InferenceResult(
                        error=f"invalid_response_json: {exc}",
                        total_ms=round(elapsed_ms, 2),
                        metadata={"stop_reason": "invalid_json", "infra_error": True},
                    )
                if not isinstance(data, dict):
                    return InferenceResult(
                        error="invalid_response_json_type",
                        total_ms=round(elapsed_ms, 2),
                        metadata={"stop_reason": "invalid_json", "infra_error": True},
                    )
                return self._normalize_json_response(data, elapsed_ms)

            turn_start = time.perf_counter()
            first_token_t: float | None = None
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls_by_idx: dict[int, dict[str, Any]] = {}
            finish_reason: str | None = None
            usage: dict[str, Any] = {}
            timings: dict[str, Any] = {}
            metadata: dict[str, Any] = {}
            detector = _LoopFlagDetector() if self.loop_flag_enabled else None
            saw_data_line = False
            terminal_error: str | None = None

            while True:
                now = time.perf_counter()
                remaining_wall = turn_wall_timeout_s - (now - turn_start)
                if remaining_wall <= 0:
                    metadata["stop_reason"] = "turn_timeout"
                    metadata["timed_out"] = True
                    terminal_error = "turn_timeout"
                    break
                wait_timeout = (
                    min(stream_idle_timeout_s, remaining_wall)
                    if saw_data_line
                    else min(cold_load_timeout_s, remaining_wall)
                )
                _set_response_socket_timeout(resp, wait_timeout)
                try:
                    raw_line = resp.readline()
                except Exception as exc:
                    if _is_timeout_exc(exc):
                        now_err = time.perf_counter()
                        if now_err - turn_start >= turn_wall_timeout_s - 0.01:
                            stop = "turn_timeout"
                            metadata["timed_out"] = True
                        elif not saw_data_line:
                            stop = "cold_load_timeout"
                            metadata["infra_error"] = True
                        else:
                            stop = "stream_stall"
                            metadata["timed_out"] = True
                        metadata["stop_reason"] = stop
                        terminal_error = stop
                        break
                    metadata["stop_reason"] = "stream_error"
                    metadata["infra_error"] = True
                    terminal_error = str(exc)
                    break

                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    break
                saw_data_line = True
                try:
                    chunk = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue

                _merge_gateway_meta(metadata, chunk.get("thoth_meta"))
                gw_stop = str(metadata.get("stop_reason") or "").strip().lower()
                if gw_stop in {"turn_timeout", "stream_stall"}:
                    metadata["timed_out"] = True
                    terminal_error = gw_stop
                    break
                if isinstance(chunk.get("error"), dict):
                    err_msg = str(chunk["error"].get("message") or chunk["error"].get("code") or "stream_error")
                    if gw_stop in {"turn_timeout", "stream_stall"}:
                        terminal_error = gw_stop
                        metadata["timed_out"] = True
                    else:
                        terminal_error = err_msg
                        metadata.setdefault("stop_reason", "stream_error")
                        metadata["infra_error"] = True
                    break

                if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                    usage = dict(chunk["usage"])
                if isinstance(chunk.get("timings"), dict) and chunk["timings"]:
                    timings = dict(chunk["timings"])

                choices = chunk.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    first = choices[0]
                    if first.get("finish_reason") is not None:
                        finish_reason = str(first["finish_reason"])
                    delta = first.get("delta") if isinstance(first.get("delta"), dict) else {}
                    d_content = delta.get("content")
                    if isinstance(d_content, str) and d_content:
                        if first_token_t is None:
                            first_token_t = time.perf_counter()
                        content_parts.append(d_content)
                        if detector is not None:
                            detector.observe(text=d_content)
                    d_reason = delta.get("reasoning_content")
                    if isinstance(d_reason, str) and d_reason:
                        if first_token_t is None:
                            first_token_t = time.perf_counter()
                        reasoning_parts.append(d_reason)
                        if detector is not None:
                            detector.observe(text=d_reason)
                    d_tools = delta.get("tool_calls")
                    if isinstance(d_tools, list) and d_tools:
                        if first_token_t is None:
                            first_token_t = time.perf_counter()
                        for tc in d_tools:
                            if not isinstance(tc, dict):
                                continue
                            idx = int(tc.get("index") or 0)
                            slot = tool_calls_by_idx.setdefault(
                                idx,
                                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                            )
                            if tc.get("id"):
                                slot["id"] = str(tc["id"])
                            if tc.get("type"):
                                slot["type"] = str(tc["type"])
                            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                            if fn.get("name"):
                                slot["function"]["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                slot["function"]["arguments"] += str(fn["arguments"])
                        if detector is not None:
                            detector.observe(tool_calls=list(tool_calls_by_idx.values()))

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            content = "".join(content_parts)
            reasoning_content = "".join(reasoning_parts)
            tool_calls = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]

            if detector is not None and not metadata.get("suspected_loop"):
                metadata.update(detector.to_metadata())

            metadata.update(_extract_thinking_meta(usage, reasoning_content))
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                metadata["usage_basis"] = "reported"
            elif content or reasoning_content:
                prompt_tokens = 0
                completion_tokens = max(1, int(math.ceil((len(content) + len(reasoning_content)) / 4.0)))
                metadata["usage_basis"] = "estimated"
            else:
                prompt_tokens = 0
                completion_tokens = 0
                metadata["usage_basis"] = "missing"

            prefill_tps = _as_float(timings.get("prompt_per_second"))
            decode_tps = _as_float(timings.get("predicted_per_second"))
            ttft_ms = _as_float(timings.get("prompt_ms"))
            if ttft_ms is None and first_token_t is not None:
                ttft_ms = (first_token_t - t0) * 1000.0
            if decode_tps is None and completion_tokens > 0:
                gen_s = (time.perf_counter() - first_token_t) if first_token_t is not None else (elapsed_ms / 1000.0)
                if gen_s > 0:
                    decode_tps = round(completion_tokens / gen_s, 2)

            if terminal_error is not None:
                return InferenceResult(
                    content=content,
                    tool_calls=tool_calls,
                    finish_reason=finish_reason or str(metadata.get("stop_reason") or "error"),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
                    total_ms=round(elapsed_ms, 2),
                    prefill_tps=round(prefill_tps, 2) if prefill_tps is not None else None,
                    decode_tps=round(decode_tps, 2) if decode_tps is not None else None,
                    error=terminal_error,
                    raw_usage=dict(usage),
                    metadata=metadata,
                )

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
        finally:
            conn.close()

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

    def execute_request(
        self,
        payload: dict[str, Any],
        *,
        timeout_s: float | None = None,
        cold_load_timeout_s: float | None = None,
        turn_wall_timeout_s: float | None = None,
        stream_idle_timeout_s: float | None = None,
    ) -> InferenceResult:
        """Execute a chat completion request using SSE streaming by default (or JSON when stream=False)."""
        req_body = dict(payload)
        req_body.setdefault("model", self.model)
        use_stream = bool(req_body["stream"]) if "stream" in req_body else self.stream
        req_body["stream"] = use_stream
        if (
            "max_tokens" in req_body
            and "max_completion_tokens" not in req_body
            and _needs_max_completion_tokens(self.base_url, str(req_body.get("model") or self.model))
        ):
            req_body["max_completion_tokens"] = req_body.pop("max_tokens")
        url = self._api_url("/chat/completions")

        eff_turn_wall = (
            float(turn_wall_timeout_s)
            if turn_wall_timeout_s is not None
            else (float(timeout_s) if timeout_s is not None else self.turn_wall_timeout_s)
        )
        eff_cold = (
            float(cold_load_timeout_s)
            if cold_load_timeout_s is not None
            else self.cold_load_timeout_s
        )
        eff_idle = (
            float(stream_idle_timeout_s)
            if stream_idle_timeout_s is not None
            else self.stream_idle_timeout_s
        )

        if use_stream:
            req_body.setdefault("stream_options", {"include_usage": True})
            return self._execute_sse(
                url,
                req_body,
                cold_load_timeout_s=eff_cold,
                turn_wall_timeout_s=eff_turn_wall,
                stream_idle_timeout_s=eff_idle,
            )

        t0 = time.perf_counter()
        try:
            data, elapsed_ms = self._post_json(url, req_body, timeout_s=eff_turn_wall)
        except urllib.error.HTTPError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            detail = exc.read().decode("utf-8", errors="replace")
            return self._error_from_http(exc.code, exc.reason, detail, elapsed_ms)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            is_to = _is_timeout_exc(exc)
            return InferenceResult(
                error="turn_timeout" if is_to else str(exc),
                total_ms=round(elapsed_ms, 2),
                metadata={
                    "stop_reason": "turn_timeout" if is_to else "connection_error",
                    **({"timed_out": True} if is_to else {"infra_error": True}),
                },
            )

        if not isinstance(data, dict):
            return InferenceResult(
                error="invalid_response_json_type",
                total_ms=round(elapsed_ms, 2),
                metadata={"stop_reason": "invalid_json", "infra_error": True},
            )
        return self._normalize_json_response(data, elapsed_ms)


def _as_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None
