"""Portable cross-platform host hardware detection (NVIDIA, AMD DRM, Apple Silicon, CPU/RAM)."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def get_platform_meta() -> dict[str, str]:
    """Return normalized OS family ('linux' | 'windows' | 'darwin') and CPU arch."""
    plat = sys.platform.lower()
    if plat.startswith("win"):
        os_family = "windows"
    elif plat == "darwin":
        os_family = "darwin"
    else:
        os_family = "linux"
    raw_arch = (platform.machine() or "").lower()
    if raw_arch in {"amd64", "x86_64", "x64"}:
        arch = "x86_64"
    elif raw_arch in {"arm64", "aarch64"}:
        arch = "arm64"
    else:
        arch = raw_arch or "unknown"
    return {"os_family": os_family, "arch": arch}


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")
    return cleaned[:48] or "device"


def probe_system_ram_gib() -> float | None:
    """Return total system RAM in GiB using stdlib/OS primitives."""
    if sys.platform.startswith("linux"):
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            try:
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024.0 * 1024.0), 1)
            except (OSError, ValueError, IndexError):
                pass
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().isdigit():
                return round(int(proc.stdout.strip()) / (1024.0**3), 1)
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024.0**3), 1)
    except (AttributeError, ValueError, OSError):
        pass
    return None


def probe_nvidia_gpus() -> list[dict[str, Any]]:
    """Query nvidia-smi for NVIDIA GPUs and VRAM in GiB."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        idx, name, total_mib = parts[0], parts[1], parts[2]
        used_mib = parts[3] if len(parts) >= 4 else None
        try:
            total_gib = round(float(total_mib) / 1024.0, 1)
        except ValueError:
            continue
        try:
            used_gib = round(float(used_mib) / 1024.0, 1) if used_mib is not None else 0.0
        except ValueError:
            used_gib = 0.0
        vram_tag = f"{int(round(total_gib))}gb"
        gpus.append(
            {
                "id": f"nvidia-{_slug(name)}-{vram_tag}-cuda",
                "name": name,
                "vendor": "nvidia",
                "device_index": idx,
                "vram_total_gib": total_gib,
                "vram_used_gib": used_gib,
                "vram_free_gib": round(max(0.0, total_gib - used_gib), 1),
                "backends": ["cuda", "vulkan"],
            }
        )
    return gpus


def probe_amd_drm_gpus(drm_root: Path = Path("/sys/class/drm")) -> list[dict[str, Any]]:
    """Inspect /sys/class/drm for AMD GPUs and VRAM without requiring rocm-smi."""
    if not drm_root.is_dir():
        return []
    gpus: list[dict[str, Any]] = []
    seen_pci: set[str] = set()
    for card in sorted(drm_root.iterdir(), key=lambda p: p.name):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        dev = card / "device"
        vendor_file = dev / "vendor"
        vram_total_file = dev / "mem_info_vram_total"
        if not vendor_file.is_file() or not vram_total_file.is_file():
            continue
        try:
            vendor = vendor_file.read_text(encoding="utf-8").strip().lower()
            if vendor != "0x1002":
                continue
            pci_real = str(dev.resolve())
            if pci_real in seen_pci:
                continue
            seen_pci.add(pci_real)
            total_gib = round(int(vram_total_file.read_text(encoding="utf-8").strip()) / (1024**3), 1)
        except (OSError, ValueError):
            continue
        used_gib = 0.0
        vram_used_file = dev / "mem_info_vram_used"
        if vram_used_file.is_file():
            try:
                used_gib = round(int(vram_used_file.read_text(encoding="utf-8").strip()) / (1024**3), 1)
            except (OSError, ValueError):
                used_gib = 0.0
        device_id = ""
        try:
            device_id = (dev / "device").read_text(encoding="utf-8").strip().lower()
        except OSError:
            pass
        name = f"AMD GPU ({device_id})" if device_id else f"AMD GPU ({card.name})"
        vram_tag = f"{int(round(total_gib))}gb"
        gpus.append(
            {
                "id": f"amd-{_slug(device_id or card.name)}-{vram_tag}",
                "name": name,
                "vendor": "amd",
                "device_index": card.name,
                "vram_total_gib": total_gib,
                "vram_used_gib": used_gib,
                "vram_free_gib": round(max(0.0, total_gib - used_gib), 1),
                "backends": ["vulkan", "rocm"],
            }
        )
    return gpus


def probe_apple_silicon() -> list[dict[str, Any]]:
    """Detect Apple Silicon unified memory accelerator on macOS arm64."""
    meta = get_platform_meta()
    if meta["os_family"] != "darwin" or meta["arch"] != "arm64":
        return []
    ram = probe_system_ram_gib() or 0.0
    if ram <= 0:
        return []
    brand = "Apple Silicon"
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            brand = proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    # Conservative ~75% default unified-memory budget usable by Metal.
    usable = round(ram * 0.75, 1)
    return [
        {
            "id": f"apple-{_slug(brand)}-{int(round(usable))}gb-metal",
            "name": brand,
            "vendor": "apple",
            "device_index": "0",
            "vram_total_gib": usable,
            "vram_used_gib": 0.0,
            "vram_free_gib": usable,
            "backends": ["metal", "cpu"],
        }
    ]


def detect_hardware(
    *,
    drm_root: Path | None = None,
    include_nvidia: bool = True,
    include_amd: bool = True,
    include_apple: bool = True,
) -> dict[str, Any]:
    """Return a portable host hardware snapshot with auto-generated signature."""
    meta = get_platform_meta()
    gpus: list[dict[str, Any]] = []
    if include_nvidia:
        gpus.extend(probe_nvidia_gpus())
    if include_amd:
        gpus.extend(probe_amd_drm_gpus(drm_root or Path("/sys/class/drm")))
    if include_apple:
        gpus.extend(probe_apple_silicon())
    ram_gib = probe_system_ram_gib()
    cpu_threads = os.cpu_count() or 1
    if gpus:
        sig = "+".join(g["id"] for g in gpus)
        primary_vram = max(float(g["vram_total_gib"]) for g in gpus)
    else:
        sig = f"cpu-{meta['os_family']}-{meta['arch']}-{int(round(ram_gib or 0))}gb"
        primary_vram = 0.0
    return {
        "hardware_signature": sig,
        "os_family": meta["os_family"],
        "arch": meta["arch"],
        "cpu_threads": cpu_threads,
        "ram_total_gib": ram_gib,
        "primary_vram_gib": primary_vram,
        "gpus": gpus,
    }


def _backend_from_device_name(device: str) -> str | None:
    low = str(device or "").strip().lower()
    if not low:
        return None
    if low.startswith(("rocm", "hip")):
        return "rocm"
    if low.startswith("cuda"):
        return "cuda"
    if low.startswith(("vulkan", "vk")):
        return "vulkan"
    if low.startswith("metal"):
        return "metal"
    if low == "cpu":
        return "cpu"
    return None


def _strip_backend_suffix(gpu_id: str) -> str:
    return re.sub(r"-(?:vulkan|rocm|hip|cuda|metal)$", "", str(gpu_id or "").strip())


def reconcile_hardware_target(
    hardware: dict[str, Any],
    runtime_obs: dict[str, Any] | None = None,
) -> tuple[str, float]:
    """Reconcile host hardware_signature and matched GPU VRAM GiB with live runtime device."""
    base_sig = str(hardware.get("hardware_signature") or "unknown")
    base_vram = float(hardware.get("primary_vram_gib") or 0.0)
    if not isinstance(runtime_obs, dict) or not runtime_obs:
        return base_sig, base_vram
    props = runtime_obs.get("server_props") if isinstance(runtime_obs.get("server_props"), dict) else {}
    source = str(
        runtime_obs.get("source")
        or runtime_obs.get("resolution_source")
        or props.get("source")
        or ""
    ).strip().lower()
    if source == "synthetic" or props.get("synthetic") is True:
        return base_sig, base_vram
    backend = _backend_from_device_name(str(runtime_obs.get("device") or ""))
    if not backend:
        return base_sig, base_vram
    gpus = [g for g in (hardware.get("gpus") or []) if isinstance(g, dict) and g.get("id")]
    if not gpus:
        if backend in {"rocm", "cuda", "vulkan"} and "+" not in base_sig and not base_sig.startswith("cpu-"):
            return f"{_strip_backend_suffix(base_sig)}-{backend}", base_vram
        return base_sig, base_vram
    if backend == "rocm":
        matched = [g for g in gpus if str(g.get("vendor") or "").lower() == "amd"]
    elif backend == "cuda":
        matched = [g for g in gpus if str(g.get("vendor") or "").lower() == "nvidia"]
    elif backend == "metal":
        matched = [g for g in gpus if str(g.get("vendor") or "").lower() == "apple"]
    elif backend == "vulkan":
        matched = gpus if len(gpus) == 1 else []
    else:
        return base_sig, base_vram
    if len(matched) == 1:
        matched_vram = matched[0].get("vram_total_gib")
        vram_gib = float(matched_vram) if matched_vram is not None else base_vram
        return f"{_strip_backend_suffix(str(matched[0]['id']))}-{backend}", vram_gib
    return base_sig, base_vram


def reconcile_hardware_signature(
    hardware: dict[str, Any],
    runtime_obs: dict[str, Any] | None = None,
) -> str:
    """Reconcile host hardware_signature with a live, non-synthetic runtime device string."""
    sig, _ = reconcile_hardware_target(hardware, runtime_obs)
    return sig


def estimate_vram_fit(
    *,
    weight_gib: float,
    kv_gib: float,
    scratch_gib: float = 0.75,
    available_vram_gib: float,
    safety_margin_gib: float = 0.75,
) -> dict[str, Any]:
    """Evaluate whether a model + KV cache + compute scratch fits in target VRAM."""
    required = round(max(0.0, weight_gib) + max(0.0, kv_gib) + max(0.0, scratch_gib), 2)
    usable = round(max(0.0, available_vram_gib - max(0.0, safety_margin_gib)), 2)
    headroom = round(usable - required, 2)
    return {
        "weight_gib": round(max(0.0, weight_gib), 2),
        "kv_gib": round(max(0.0, kv_gib), 2),
        "scratch_gib": round(max(0.0, scratch_gib), 2),
        "required_gib": required,
        "usable_vram_gib": usable,
        "headroom_gib": headroom,
        "fits": available_vram_gib <= 0 or required <= usable,
    }
