"""Command-line interface for Osiris Bench (`osiris`)."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path
from typing import Any

from osiris_bench.config.schema import DEFAULT_CONFIG_PATH, build_default_config, load_config, write_config
from osiris_bench.constants import SUPPORTED_GRADERS, SUPPORTED_MODALITIES, __version__
from osiris_bench.explorer.builder import DEFAULT_HTML_OUT, render_explorer_html
from osiris_bench.packs.registry import list_probe_packs, load_roles
from osiris_bench.pipeline import OsirisPipeline
from osiris_bench.plugins import discover_runtime_adapters
from osiris_bench.receipts.verify import verify_receipt_bundle
from osiris_bench.store.index import DEFAULT_INDEX_DB, IndexStore


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2))


def _build_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for attr in ("ctx_size", "batch_size", "ubatch_size", "cache_type_k", "cache_type_v", "parallel", "n_gpu_layers"):
        val = getattr(args, attr, None)
        if val is not None:
            overrides[attr] = val
    if getattr(args, "flash_attn", None) is not None:
        overrides["flash_attn"] = bool(args.flash_attn)
    return overrides


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="osiris",
        description="Fail-closed, receipt-backed LLM benchmarking suite.",
    )
    parser.add_argument("--version", action="version", version=f"osiris-bench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Auto-detect local hardware and write osiris.yaml.")
    p_init.add_argument("--output", type=Path, default=DEFAULT_CONFIG_PATH)
    p_init.add_argument("--runtime", default="openai_compat")
    p_init.add_argument("--base-url", default="http://127.0.0.1:8080/v1")

    sub.add_parser("list-registry", help="List built-in runtimes, roles, graders, and probe packs.")

    for name, help_text in (
        ("preflight", "Run 0-GPU 6-axis preflight review without sending inference prompts."),
        ("run", "Run preflight, probes, deterministic grading, postflight, receipt emission, and indexing."),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--model", required=True)
        sp.add_argument("--runtime", default=None)
        sp.add_argument("--base-url", default=None)
        sp.add_argument("--api-key-env", default="OPENAI_API_KEY")
        sp.add_argument("--effort", default=None, help="Reasoning effort level for CLI harness adapters (e.g. low, medium, high).")
        sp.add_argument("--max-budget-usd", type=float, default=None, help="Optional per-request spend ceiling for CLI adapters supporting it.")
        sp.add_argument("--cli-bin", default=None, help="Override CLI binary path/name for CLI harness adapters.")
        sp.add_argument("--bare", action="store_true", default=False, help="Use --bare API-key-only isolation mode on CLI adapters (disables OAuth).")
        sp.add_argument("--role", default="router_triage")
        sp.add_argument("--mode", choices=["strict", "remote"], default=None)
        sp.add_argument("--pack", action="append", dest="packs", default=None)
        sp.add_argument("--warmups", type=int, default=1)
        sp.add_argument("--repetitions", type=int, default=1)
        sp.add_argument("--ctx-size", type=int, default=None)
        sp.add_argument("--batch-size", type=int, default=None)
        sp.add_argument("--ubatch-size", type=int, default=None)
        sp.add_argument("--cache-type-k", default=None)
        sp.add_argument("--cache-type-v", default=None)
        sp.add_argument("--parallel", type=int, default=None)
        sp.add_argument("--n-gpu-layers", type=int, default=None)
        sp.add_argument("--flash-attn", action="store_true", default=None)
        sp.add_argument("--runs-dir", type=Path, default=None)
        sp.add_argument("--index-db", type=Path, default=None)
        sp.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
        if name == "run":
            sp.add_argument("--run-id", default=None)
            sp.add_argument("--output-dir", type=Path, default=None)

    p_verify = sub.add_parser("verify", help="Verify an existing receipt bundle directory offline.")
    p_verify.add_argument("run_dir", type=Path)

    p_match = sub.add_parser("match-role", help="Find highest-ranked VERIFIED run matching a role.")
    p_match.add_argument("--role", required=True)
    p_match.add_argument("--hardware-signature", default=None)
    p_match.add_argument(
        "--include-observed",
        action="store_true",
        default=False,
        help="Also include OBSERVED_UNVERIFIED_RUNTIME (remote/CLI) runs in ranking (never marked promotion-eligible).",
    )
    p_match.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_DB)

    p_index = sub.add_parser("index", help="Manage the rebuildable osiris.sqlite3 index.")
    idx_sub = p_index.add_subparsers(dest="index_cmd", required=True)
    p_reb = idx_sub.add_parser("rebuild", help="Rebuild index DB from immutable receipt directories.")
    p_reb.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p_reb.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_DB)

    p_rep = sub.add_parser("report", help="Build the static interactive HTML explorer.")
    p_rep.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_DB)
    p_rep.add_argument("--output", type=Path, default=DEFAULT_HTML_OUT)
    p_rep.add_argument("--open", action="store_true", dest="open_browser")

    args = parser.parse_args(argv)

    if args.command == "init":
        cfg = build_default_config(base_url=args.base_url, runtime=args.runtime)
        path = write_config(cfg, args.output)
        _print_json({"ok": True, "config_path": str(path), "hardware": cfg["hardware"]})
        return 0

    if args.command == "list-registry":
        adapters = discover_runtime_adapters()
        cli_runtimes: dict[str, Any] = {}
        for name, cls in sorted(adapters.items()):
            if getattr(cls, "runtime_kind", None) == "cli_harness":
                try:
                    inst = cls()
                    cli_runtimes[name] = {
                        "cli_bin": getattr(inst, "cli_bin", ""),
                        "available": bool(inst.resolve_binary()),
                    }
                except Exception as exc:
                    cli_runtimes[name] = {"available": False, "error": str(exc)}
        roles = load_roles()
        role_details = {
            rid: {
                "label": str(raw.get("label") or rid),
                "description": str(raw.get("description") or ""),
                "modality": str(raw.get("modality") or "text"),
                "required_capabilities": list(raw.get("required_capabilities") or []),
                "min_vram_gib": float(raw.get("min_vram_gib") or 0.0),
                "slas": dict(raw.get("slas") or {}),
                "probe_packs": list(raw.get("probe_packs") or []),
            }
            for rid, raw in sorted(roles.items())
        }
        _print_json(
            {
                "runtimes": sorted(adapters.keys()),
                "cli_runtimes": cli_runtimes,
                "modalities": sorted(SUPPORTED_MODALITIES),
                "graders": sorted(SUPPORTED_GRADERS),
                "roles": sorted(roles.keys()),
                "role_details": role_details,
                "probe_packs": list_probe_packs(),
            }
        )
        return 0

    if args.command in {"preflight", "run"}:
        cfg = load_config(args.config)
        defaults = cfg.get("defaults") or {}
        runtime_id = args.runtime or str(defaults.get("runtime") or "openai_compat")
        base_url = args.base_url or str(defaults.get("base_url") or "http://127.0.0.1:8080/v1")
        default_mode = "remote" if (runtime_id == "openai_compat" or runtime_id.endswith("_cli")) else "strict"
        mode = args.mode or str(defaults.get("mode") or default_mode)
        runs_dir = args.runs_dir or Path(str(defaults.get("runs_dir") or "runs"))
        index_db = args.index_db or Path(str(defaults.get("index_db") or DEFAULT_INDEX_DB))
        overrides = {**(cfg.get("overrides") or {}), **_build_overrides(args)}
        adapter_options = {
            "effort": args.effort,
            "max_budget_usd": args.max_budget_usd,
            "cli_bin": args.cli_bin,
            "bare": True if args.bare else None,
        }

        pipe = OsirisPipeline(runs_dir=runs_dir, index_db_path=index_db)
        if args.command == "preflight":
            dossier = pipe.preflight(
                model_id=args.model,
                runtime_id=runtime_id,
                role_id=args.role,
                mode=mode,
                base_url=base_url,
                overrides=overrides,
                probe_pack_ids=args.packs,
                warmups=args.warmups,
                repetitions=args.repetitions,
                api_key_env=args.api_key_env,
            )
            _print_json(dossier)
            return 0 if dossier.get("status") == "PASS" else 2

        result = pipe.run(
            model_id=args.model,
            runtime_id=runtime_id,
            role_id=args.role,
            mode=mode,
            base_url=base_url,
            api_key_env=args.api_key_env,
            overrides=overrides,
            probe_pack_ids=args.packs,
            warmups=args.warmups,
            repetitions=args.repetitions,
            adapter_options=adapter_options,
            run_id=args.run_id,
            output_dir=args.output_dir,
        )
        _print_json(result)
        return 0 if result.get("ok") else 1

    if args.command == "verify":
        res = verify_receipt_bundle(args.run_dir)
        _print_json(res)
        return 0 if res.get("ok") else 1

    if args.command == "match-role":
        store = IndexStore(args.index_db)
        res = store.match_role(
            args.role,
            hardware_signature=args.hardware_signature,
            include_observed=bool(args.include_observed),
        )
        _print_json(res)
        return 0 if res.get("status") in {"MATCHED", "MATCHED_OBSERVED"} else 1

    if args.command == "index" and args.index_cmd == "rebuild":
        store = IndexStore(args.index_db)
        count = store.rebuild_from_runs_dir(args.runs_dir)
        _print_json({"ok": True, "indexed_runs": count, "index_db": str(args.index_db)})
        return 0

    if args.command == "report":
        out = render_explorer_html(index_db_path=args.index_db, output_path=args.output)
        if args.open_browser:
            webbrowser.open(out.as_uri())
        _print_json({"ok": True, "report_path": str(out)})
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
