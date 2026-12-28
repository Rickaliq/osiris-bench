"""User-facing osiris.yaml configuration loader and generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from osiris_bench.constants import SCHEMA_CONFIG
from osiris_bench.hardware.probe import detect_hardware
from osiris_bench.store.index import default_index_db, default_runs_dir

DEFAULT_CONFIG_PATH = Path("osiris.yaml")


def build_default_config(
    *,
    hardware: dict[str, Any] | None = None,
    base_url: str = "http://127.0.0.1:8080/v1",
    runtime: str = "openai_compat",
    runs_dir: str | None = None,
    index_db: str | None = None,
) -> dict[str, Any]:
    """Build a portable starter osiris.yaml config from auto-detected hardware."""
    hw = hardware or detect_hardware()
    resolved_runs_dir = runs_dir if runs_dir is not None else str(default_runs_dir())
    resolved_index_db = index_db if index_db is not None else str(default_index_db())
    return {
        "schema_version": SCHEMA_CONFIG,
        "defaults": {
            "runtime": runtime,
            "base_url": base_url,
            "api_key_env": "OPENAI_API_KEY",
            "mode": "remote" if (runtime == "openai_compat" or runtime.endswith("_cli")) else "strict",
            "runs_dir": resolved_runs_dir,
            "index_db": resolved_index_db,
        },
        "hardware": {
            "detected_signature": hw.get("hardware_signature"),
            "os_family": hw.get("os_family"),
            "arch": hw.get("arch"),
            "cpu_threads": hw.get("cpu_threads"),
            "ram_total_gib": hw.get("ram_total_gib"),
            "primary_vram_gib": hw.get("primary_vram_gib"),
            "gpus": hw.get("gpus") or [],
            "custom_lanes": {},
        },
        "overrides": {},
    }


def write_config(config: dict[str, Any], path: Path = DEFAULT_CONFIG_PATH) -> Path:
    """Write osiris.yaml cleanly and return its resolved path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path.resolve()


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load osiris.yaml if present, else return an empty dict."""
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid config YAML in {path}: expected mapping")
    return raw
