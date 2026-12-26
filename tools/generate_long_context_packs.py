#!/usr/bin/env python3
"""Deterministic seeded generator for realistic multi-scale long_context_*_v2 probe packs.

Generates reproducible needle-in-a-haystack probes with semantic distractors, stale
amendments, authority overrides, and a 2-hop cross-reference embedded at distinct
depths (early / middle / late). Output packs pass `validate_probe_pack()` cleanly.

Usage:
    uv run python tools/generate_long_context_packs.py --sizes 8k 32k
    uv run python tools/generate_long_context_packs.py --sizes 64k --out-dir /tmp/packs
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from osiris_bench.constants import SCHEMA_PROBE_PACK, canonical_sha256

SIZE_SPECS: dict[str, dict[str, Any]] = {
    "8k": {
        "pack_id": "long_context_8k_v2",
        "title": "Long-Context 8k (2-Hop Semantic Haystack)",
        "target_tier": "T1",
        "target_tokens": 8000,
        "seed": 2026122501,
        "ticket_id": "REQ-8412",
        "service_code": "SVC-AURORA",
        "stale_lane": "pool-beta",
        "final_lane": "pool-gamma",
        "owner": "platform-ops",
    },
    "32k": {
        "pack_id": "long_context_32k_v2",
        "title": "Long-Context 32k (2-Hop Semantic Haystack)",
        "target_tier": "T2",
        "target_tokens": 32000,
        "seed": 2026122502,
        "ticket_id": "REQ-9731",
        "service_code": "SVC-BOREAL",
        "stale_lane": "pool-delta",
        "final_lane": "pool-omega",
        "owner": "reliability-eng",
    },
    "64k": {
        "pack_id": "long_context_64k_v2",
        "title": "Long-Context 64k (2-Hop Semantic Haystack)",
        "target_tier": "T3",
        "target_tokens": 64000,
        "seed": 2026122503,
        "ticket_id": "REQ-6049",
        "service_code": "SVC-CIRRUS",
        "stale_lane": "pool-sigma",
        "final_lane": "pool-kappa",
        "owner": "core-runtime",
    },
}

_TEAMS = ["payments", "ingest", "search", "billing", "analytics", "edge-gw", "audit", "notify"]
_POOLS = ["pool-alpha", "pool-epsilon", "pool-zeta", "pool-eta", "pool-theta", "pool-iota"]
_STATUSES = ["archived", "draft", "superseded", "closed", "pending_review"]


def _distractor_line(rng: random.Random, idx: int) -> str:
    team = rng.choice(_TEAMS)
    pool = rng.choice(_POOLS)
    status = rng.choice(_STATUSES)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    port = rng.choice([7001, 7042, 7110, 7280, 7400, 7550, 7612])
    return (
        f"[LOG-{idx:04d} @ 2026-{month:02d}-{day:02d} status={status}] "
        f"ticket_id=REQ-{1000 + (idx * 7) % 4900:04d} service=SVC-{team.upper()}-{idx % 9} "
        f"lane={pool} port={port} note=\"Routine capacity rebalance check completed with zero escalations; "
        f"draft change window noted for next sprint review cycle.\""
    )


def build_pack(size_key: str) -> dict[str, Any]:
    spec = SIZE_SPECS[size_key]
    rng = random.Random(spec["seed"])
    # Calibrated from live tokenizer measurements: ~76.3 tokens per distractor log entry.
    # Leave ~10% headroom for system prompt, wrapper text, and completion tokens inside nominal ctx.
    prompt_budget = int(spec["target_tokens"] * 0.90)
    n_lines = max(40, prompt_budget // 76)
    lines = [_distractor_line(rng, i) for i in range(1, n_lines + 1)]

    # Insert 3 coordinated records at early (~15%), mid (~50%), and late (~85%) positions:
    # Hop 1 (early): maps ticket_id -> service_code
    # Distractor (mid): stale routing amendment for service_code (status=draft / older)
    # Hop 2 (late): authoritative signed policy override for service_code (status=signed)
    pos_hop1 = max(1, int(n_lines * 0.15))
    pos_stale = max(pos_hop1 + 1, int(n_lines * 0.50))
    pos_auth = max(pos_stale + 1, int(n_lines * 0.85))

    lines.insert(
        pos_hop1,
        f"[INDEX_ENTRY @ 2026-06-01 status=active] ticket_id={spec['ticket_id']} "
        f"maps_to_service={spec['service_code']} owner={spec['owner']} "
        f"note=\"Canonical ticket-to-service mapping.\"",
    )
    lines.insert(
        pos_stale + 1,
        f"[ROUTING_NOTE @ 2026-10-14 status=draft] service={spec['service_code']} "
        f"proposed_lane={spec['stale_lane']} approval=none "
        f"note=\"Unapproved draft proposal; NOT effective until signed.\"",
    )
    lines.insert(
        pos_auth + 2,
        f"[ROUTING_POLICY @ 2026-09-20 status=signed] service={spec['service_code']} "
        f"effective_lane={spec['final_lane']} approval=signed-release-board "
        f"note=\"Active authoritative routing policy overriding unsigned drafts.\"",
    )

    haystack = "\n".join(lines)
    rubric = {
        "expected": {
            "ticket_id": spec["ticket_id"],
            "service": spec["service_code"],
            "effective_lane": spec["final_lane"],
        },
        "strict_keys": True,
    }
    probe = {
        "probe_id": f"needle_2hop_authority_{size_key}",
        "description": (
            f"2-hop lookup across ~{spec['target_tokens']} distractor tokens: map ticket_id to service, "
            "ignore newer unsigned draft, and return the older signed effective_lane."
        ),
        "covers_capabilities": [
            "long_context_needle",
            "evidence_conflict_resolution",
            "json_schema_strict",
        ],
        "input": {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Resolve the 2-hop routing lookup using ONLY signed/active records (ignore draft proposals). "
                        "Return compact JSON only with exact keys: "
                        '{"ticket_id":"...","service":"...","effective_lane":"..."}'
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Logs:\n{haystack}\n\n"
                        f"Question: For ticket {spec['ticket_id']}, what is its mapped service and "
                        "currently effective signed lane?"
                    ),
                },
            ],
            "max_tokens": 1024,
            "temperature": 0.0,
        },
        "grader": "json_object_exact",
        "rubric": rubric,
        "rubric_sha256": canonical_sha256(rubric),
    }

    return {
        "schema_version": SCHEMA_PROBE_PACK,
        "pack_id": spec["pack_id"],
        "version": "2.0.0",
        "title": spec["title"],
        "description": (
            f"Seeded semantic haystack (~{spec['target_tokens']} tokens) requiring a 2-hop ticket-to-service "
            "join while ignoring a newer unsigned draft in favor of an authoritative signed record."
        ),
        "capability_axis": "long_context_retrieval",
        "target_tier": spec["target_tier"],
        "failure_mode": "Lost-in-the-middle multi-hop lookup fooled by stale semantic distractors or unsigned recency.",
        "est_prompt_tokens": spec["target_tokens"],
        "tags": ["v2", "long-context", "2-hop", "authority", f"scale-{size_key}"],
        "modality": "text",
        "covers_capabilities": [
            "long_context_needle",
            "evidence_conflict_resolution",
            "json_schema_strict",
        ],
        "probes": [probe],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic long_context_*_v2 probe packs.")
    parser.add_argument("--sizes", nargs="+", choices=sorted(SIZE_SPECS.keys()), default=["8k", "32k"])
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("src/osiris_bench/packs/builtin"),
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for sz in args.sizes:
        pack = build_pack(sz)
        out_path = args.out_dir / f"{pack['pack_id']}.json"
        out_path.write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
