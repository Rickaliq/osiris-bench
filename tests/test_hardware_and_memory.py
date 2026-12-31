"""Tests for portable hardware probing and GGUF memory estimation."""

from __future__ import annotations

from pathlib import Path

from osiris_bench.hardware.memory import estimate_compute_scratch_gib, estimate_kv_gib
from osiris_bench.hardware.probe import (
    detect_hardware,
    estimate_vram_fit,
    probe_amd_drm_gpus,
    reconcile_hardware_signature,
    reconcile_hardware_target,
)


def test_amd_drm_probe_with_fake_sysfs(tmp_path: Path) -> None:
    dev = tmp_path / "card0" / "device"
    dev.mkdir(parents=True)
    (dev / "vendor").write_text("0x1002\n", encoding="utf-8")
    (dev / "device").write_text("0x73bf\n", encoding="utf-8")
    (dev / "mem_info_vram_total").write_text(str(16 * 1024**3) + "\n", encoding="utf-8")
    (dev / "mem_info_vram_used").write_text(str(2 * 1024**3) + "\n", encoding="utf-8")

    gpus = probe_amd_drm_gpus(drm_root=tmp_path)
    assert len(gpus) == 1
    assert gpus[0]["id"] == "amd-0x73bf-16gb"
    assert gpus[0]["vendor"] == "amd"
    assert gpus[0]["vram_total_gib"] == 16.0
    assert gpus[0]["vram_free_gib"] == 14.0


def test_reconcile_hardware_signature_from_live_device() -> None:
    dual_hw = {
        "hardware_signature": "nvidia-gtx-1070-8gb-cuda+amd-0x73bf-16gb",
        "gpus": [
            {"id": "nvidia-gtx-1070-8gb-cuda", "vendor": "nvidia"},
            {"id": "amd-0x73bf-16gb", "vendor": "amd"},
        ],
    }
    assert reconcile_hardware_signature(dual_hw, {"source": "live", "device": "ROCm0"}) == "amd-0x73bf-16gb-rocm"
    assert reconcile_hardware_signature(dual_hw, {"source": "live", "device": "CUDA0"}) == "nvidia-gtx-1070-8gb-cuda"
    # Multi-GPU Vulkan stays ambiguous without ICD card mapping.
    assert reconcile_hardware_signature(dual_hw, {"source": "live", "device": "Vulkan0"}) == dual_hw["hardware_signature"]
    # Synthetic runtime obs never mutates hardware signature.
    assert reconcile_hardware_signature(dual_hw, {"source": "synthetic", "device": "ROCm0"}) == dual_hw["hardware_signature"]

    single_amd = {
        "hardware_signature": "amd-0x73bf-16gb",
        "gpus": [{"id": "amd-0x73bf-16gb", "vendor": "amd"}],
    }
    assert reconcile_hardware_signature(single_amd, {"source": "live", "device": "Vulkan1"}) == "amd-0x73bf-16gb-vulkan"


def test_reconcile_hardware_target_narrows_vram_gib() -> None:
    dual_hw = {
        "hardware_signature": "nvidia-gtx-1070-8gb-cuda+amd-0x73bf-16gb",
        "primary_vram_gib": 16.0,
        "gpus": [
            {"id": "nvidia-gtx-1070-8gb-cuda", "vendor": "nvidia", "vram_total_gib": 8.0},
            {"id": "amd-0x73bf-16gb", "vendor": "amd", "vram_total_gib": 16.0},
        ],
    }
    assert reconcile_hardware_target(dual_hw, {"source": "live", "device": "CUDA0"}) == (
        "nvidia-gtx-1070-8gb-cuda",
        8.0,
    )
    assert reconcile_hardware_target(dual_hw, {"source": "live", "device": "ROCm0"}) == (
        "amd-0x73bf-16gb-rocm",
        16.0,
    )
    assert reconcile_hardware_target(dual_hw, {"source": "live", "device": "Vulkan0"}) == (
        dual_hw["hardware_signature"],
        16.0,
    )
    assert reconcile_hardware_target(dual_hw, {"source": "synthetic", "device": "CUDA0"}) == (
        dual_hw["hardware_signature"],
        16.0,
    )


def test_detect_hardware_cpu_fallback(tmp_path: Path) -> None:
    hw = detect_hardware(drm_root=tmp_path, include_nvidia=False, include_apple=False)
    assert hw["hardware_signature"].startswith("cpu-")
    assert hw["primary_vram_gib"] == 0.0
    assert hw["cpu_threads"] >= 1


def test_kv_and_vram_fit_estimation() -> None:
    kv = estimate_kv_gib(ctx_size=32768, params_b=8.0, attention_family="gqa", cache_type_k="q8_0", cache_type_v="q4_0")
    kv_mla = estimate_kv_gib(ctx_size=32768, params_b=8.0, attention_family="mla", cache_type_k="q8_0", cache_type_v="q4_0")
    assert kv > kv_mla > 0
    scratch = estimate_compute_scratch_gib(batch_size=512, ctx_size=32768)
    assert scratch > 0
    fit = estimate_vram_fit(weight_gib=5.0, kv_gib=kv, scratch_gib=scratch, available_vram_gib=16.0)
    assert fit["fits"] is True
    tight = estimate_vram_fit(weight_gib=14.0, kv_gib=3.0, scratch_gib=1.0, available_vram_gib=16.0)
    assert tight["fits"] is False
