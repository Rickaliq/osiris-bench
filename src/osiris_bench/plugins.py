"""Plugin discovery via Python entry points for private overlays and third-party extensions."""

from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

RUNTIME_GROUP = "osiris_bench.runtimes"
CONFORMANCE_GROUP = "osiris_bench.conformance"
PROBE_PACK_GROUP = "osiris_bench.probe_packs"

ConformanceFn = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
ProbePackProviderFn = Callable[[], list[Path]]


@runtime_checkable
class RuntimeAdapterProtocol(Protocol):
    """Minimal protocol implemented by built-in and plugin runtime adapters."""

    adapter_id: str
    supports_applied_config_probe: bool

    def probe_health(self) -> dict[str, Any]: ...

    def observe_runtime_config(self) -> dict[str, Any]: ...

    def execute_request(self, payload: dict[str, Any], *, timeout_s: float = 120.0) -> dict[str, Any]: ...


def _load_group(group: str) -> dict[str, Any]:
    import logging

    log = logging.getLogger(__name__)
    loaded: dict[str, Any] = {}
    for ep in entry_points(group=group):
        try:
            loaded[ep.name] = ep.load()
        except Exception as exc:
            # Broken external plugin should not prevent core CLI from loading,
            # but never drop it silently.
            log.warning("Failed to load Osiris plugin %s:%s: %s", group, ep.name, exc)
            continue
    return loaded


def discover_runtime_adapters() -> dict[str, type[Any]]:
    """Discover built-in and entry-point RuntimeAdapter classes."""
    from osiris_bench.adapters.agy_cli import AgyCliAdapter
    from osiris_bench.adapters.claude_cli import ClaudeCliAdapter
    from osiris_bench.adapters.codex_cli import CodexCliAdapter
    from osiris_bench.adapters.llama_server import LlamaServerAdapter
    from osiris_bench.adapters.openai_compat import OpenAICompatAdapter

    adapters: dict[str, type[Any]] = {
        "openai_compat": OpenAICompatAdapter,
        "llama_server": LlamaServerAdapter,
        "claude_cli": ClaudeCliAdapter,
        "agy_cli": AgyCliAdapter,
        "codex_cli": CodexCliAdapter,
    }
    for name, obj in _load_group(RUNTIME_GROUP).items():
        if name not in adapters:
            adapters[name] = obj
    return adapters


def discover_conformance_adapters() -> dict[str, ConformanceFn]:
    """Discover external applied-config conformance parser functions."""
    return {name: fn for name, fn in _load_group(CONFORMANCE_GROUP).items() if callable(fn)}


def discover_plugin_probe_packs() -> list[Path]:
    """Return additional probe-pack JSON paths exposed by installed plugins."""
    paths: list[Path] = []
    for fn in _load_group(PROBE_PACK_GROUP).values():
        if not callable(fn):
            continue
        try:
            for item in fn() or []:
                p = Path(item)
                if p.is_file():
                    paths.append(p)
        except Exception:
            continue
    return paths
