"""Zero-dependency GGUF header metadata reader and attention-aware KV/VRAM estimator."""

from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Any

ATTENTION_KV_MULTIPLIERS: dict[str, float] = {
    "mha": 2.5,
    "gqa": 1.0,
    "mqa": 0.35,
    "mla": 0.25,
    "hybrid_linear": 0.30,
}

KV_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q5_1": 0.75,
    "q5_0": 0.6875,
    "q4_1": 0.625,
    "q4_0": 0.5625,
    "iq4_nl": 0.5625,
}

_GGUF_MAGIC = b"GGUF"
_NON_VRAM_TABLE_RE = re.compile(
    r"(?:per_layer_token_embd|per_layer_embd|ngram_table|engram_table|(?:^|\.)(?:ngram|engram)(?:\.|$))",
    re.I,
)

# GGUF value type IDs
_T_UINT8, _T_INT8, _T_UINT16, _T_INT16 = 0, 1, 2, 3
_T_UINT32, _T_INT32, _T_FLOAT32, _T_BOOL = 4, 5, 6, 7
_T_STRING, _T_ARRAY = 8, 9
_T_UINT64, _T_INT64, _T_FLOAT64 = 10, 11, 12

_SCALAR_STRUCT: dict[int, tuple[str, int]] = {
    _T_UINT8: ("<B", 1),
    _T_INT8: ("<b", 1),
    _T_UINT16: ("<H", 2),
    _T_INT16: ("<h", 2),
    _T_UINT32: ("<I", 4),
    _T_INT32: ("<i", 4),
    _T_FLOAT32: ("<f", 4),
    _T_BOOL: ("<?", 1),
    _T_UINT64: ("<Q", 8),
    _T_INT64: ("<q", 8),
    _T_FLOAT64: ("<d", 8),
}


def _read_string(fh: Any) -> str:
    (length,) = struct.unpack("<Q", fh.read(8))
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    return fh.read(length).decode("utf-8", errors="replace")


def _skip_or_read_value(fh: Any, vtype: int, *, read_arrays: bool = False) -> Any:
    if vtype in _SCALAR_STRUCT:
        fmt, size = _SCALAR_STRUCT[vtype]
        return struct.unpack(fmt, fh.read(size))[0]
    if vtype == _T_STRING:
        return _read_string(fh)
    if vtype == _T_ARRAY:
        elem_type, count = struct.unpack("<IQ", fh.read(12))
        if not read_arrays or count > 128:
            # Skip large arrays (e.g., tokenizer vocab) cheaply.
            if elem_type in _SCALAR_STRUCT:
                _, size = _SCALAR_STRUCT[elem_type]
                fh.seek(size * count, 1)
            elif elem_type == _T_STRING:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", fh.read(8))
                    fh.seek(slen, 1)
            else:
                for _ in range(count):
                    _skip_or_read_value(fh, elem_type, read_arrays=False)
            return None
        return [_skip_or_read_value(fh, elem_type, read_arrays=False) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def read_gguf_header(path: Path | str) -> dict[str, Any]:
    """Read GGUF header metadata (key/value pairs + tensor count) without loading weights."""
    file_path = Path(path)
    metadata: dict[str, Any] = {}
    non_vram_tensors: list[str] = []
    with file_path.open("rb") as fh:
        magic = fh.read(4)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (bad magic): {file_path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", fh.read(20))
        for _ in range(kv_count):
            key = _read_string(fh)
            (vtype,) = struct.unpack("<I", fh.read(4))
            val = _skip_or_read_value(fh, vtype, read_arrays=key.endswith(".sliding_window_pattern"))
            if val is not None:
                metadata[key] = val
        # Scan tensor infos lightly to spot RAM-resident lookup tables.
        for _ in range(min(tensor_count, 50_000)):
            try:
                tname = _read_string(fh)
                (n_dims,) = struct.unpack("<I", fh.read(4))
                fh.seek(8 * n_dims + 4 + 8, 1)
                if _NON_VRAM_TABLE_RE.search(tname):
                    non_vram_tensors.append(tname)
            except (struct.error, ValueError):
                break
    return {
        "path": str(file_path),
        "file_size_bytes": file_path.stat().st_size,
        "gguf_version": version,
        "tensor_count": tensor_count,
        "architecture": metadata.get("general.architecture"),
        "name": metadata.get("general.name"),
        "size_label": metadata.get("general.size_label"),
        "metadata": metadata,
        "non_vram_table_tensors": non_vram_tensors,
    }


def estimate_kv_gib(
    *,
    ctx_size: int,
    params_b: float | None = None,
    attention_family: str = "gqa",
    cache_type_k: str = "q8_0",
    cache_type_v: str = "q8_0",
    n_layers: int | None = None,
    n_kv_heads: int | None = None,
    head_dim: int | None = None,
    sliding_window: int | None = None,
    n_swa_layers: int | None = None,
    n_full_layers: int | None = None,
) -> float:
    """Estimate KV-cache VRAM in GiB using exact layer/SWA metadata when available or family priors."""
    ctx = max(0, int(ctx_size))
    kb = KV_BYTES_PER_ELEM.get(str(cache_type_k or "f16").lower(), 1.0625)
    vb = KV_BYTES_PER_ELEM.get(str(cache_type_v or "f16").lower(), 1.0625)
    if n_layers and n_kv_heads and head_dim:
        if sliding_window and sliding_window > 0 and n_swa_layers is not None:
            swa_layers = max(0, int(n_swa_layers))
            full_layers = max(0, int(n_full_layers)) if n_full_layers is not None else max(0, int(n_layers) - swa_layers)
            swa_ctx = min(ctx, int(sliding_window))
            layer_tokens = full_layers * ctx + swa_layers * swa_ctx
        else:
            layer_tokens = int(n_layers) * ctx
        total_bytes = layer_tokens * int(n_kv_heads) * int(head_dim) * (kb + vb)
        return round(total_bytes / (1024**3), 3)
    # Fallback heuristic scaled by model parameter count and attention multiplier.
    pb = max(0.5, float(params_b or 8.0))
    mult = ATTENTION_KV_MULTIPLIERS.get(str(attention_family or "gqa").lower(), 1.0)
    # Approx bytes/token at f16/f16 (~4 bytes per elem) for an 8B GQA model is ~131 KiB.
    base_bpt_f16 = 131_072.0 * (pb / 8.0) ** 0.72 * mult
    scale = (kb + vb) / 4.0
    return round((base_bpt_f16 * scale * ctx) / (1024**3), 3)


def estimate_compute_scratch_gib(*, batch_size: int = 512, ctx_size: int = 16384) -> float:
    """Estimate conservative compute buffer overhead in GiB."""
    base = 0.45
    batch_term = min(1.2, max(0, batch_size) / 2048.0 * 0.6)
    ctx_term = min(0.8, max(0, ctx_size) / 131072.0 * 0.4)
    return round(base + batch_term + ctx_term, 2)
