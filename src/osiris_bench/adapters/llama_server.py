"""HTTP RuntimeAdapter for llama.cpp-compatible servers exposing /props and /slots."""

from __future__ import annotations

from typing import Any

from osiris_bench.adapters.openai_compat import OpenAICompatAdapter


class LlamaServerAdapter(OpenAICompatAdapter):
    """Extends OpenAICompatAdapter with read-only /props and /slots conformance inspection."""

    adapter_id = "llama_server"
    supports_applied_config_probe = True

    def observe_runtime_config(self) -> dict[str, Any]:
        """Collect /props and /slots metadata to prove declared settings were applied."""
        obs: dict[str, Any] = {}
        root = self._root_url()
        try:
            props = self._get_json(f"{root}/props", timeout_s=5.0)
            if isinstance(props, dict):
                obs["server_props"] = props
        except Exception as exc:
            obs["props_error"] = str(exc)
        try:
            slots = self._get_json(f"{root}/slots", timeout_s=5.0)
            if isinstance(slots, list):
                obs["server_slots"] = slots
        except Exception as exc:
            obs["slots_error"] = str(exc)
        return obs
