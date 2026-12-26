# Architecture Overview

## Core Principle

Every benchmark run is a deterministic, auditable pipeline producing an immutable receipt bundle:

1. **Hardware Probe (`hardware/probe.py`)** detects NVIDIA (`nvidia-smi`), AMD (`/sys/class/drm`), and CPU/RAM fallback into a portable hardware signature.
2. **GGUF Memory Estimator (`hardware/memory.py`)** parses GGUF headers locally (zero extra deps) to estimate weights, attention-aware KV cache, and RAM-resident lookup tables.
3. **5-Tier `EffectiveConfigResolver` (`config/resolver.py`)** merges:
   - Tier 1: Verified local evidence (`osiris.sqlite3` working configs)
   - Tier 2: Model-family priors (`config/architecture_priors.yaml`)
   - Tier 3: Engine constraints
   - Tier 4: Hardware envelope (VRAM headroom & safe context)
   - Tier 5: Explicit user overrides (with non-blocking policy advisories)
4. **6-Axis Preflight Gate (`gates/preflight.py`)** verifies launch selection, identity, parameter completeness, engine compatibility, VRAM fit, role-to-probe coverage, and existing cache hits (`verified_v2`).
5. **Runtime Adapters (`adapters/`)** execute warmups and measured repetitions, returning normalized token counts, TTFT, decode TPS, and runtime observation metadata.
6. **4-Check Postflight Validator (`gates/postflight.py`)** evaluates telemetry integrity, applied-config conformance (`gates/conformance.py`), first-pass vs recovered grading, repetition stability (CV%), and optional teardown settle.
7. **Receipts & Index (`receipts/`, `store/index.py`)** write immutable JSON receipt directories under `runs/` and index them into a single rebuildable `osiris.sqlite3`.
8. **Static HTML Explorer (`explorer/`)** compiles `runs/` or `osiris.sqlite3` into a zero-dependency interactive HTML report.
