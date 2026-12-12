"""Command-line interface for vllm-lab experiments, calibration, and reporting."""

from __future__ import annotations

import argparse
from pathlib import Path

from lab.runners.offline import run_offline_experiment
from lab.spec import expand_sweep, load_spec
from lab.store import RunStore


def build_parser() -> argparse.ArgumentParser:
    """Create the root CLI argument parser."""
    parser = argparse.ArgumentParser(prog="vllm-lab", description="vLLM V1 empirical performance lab")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate YAML experiment spec and print sweep count")
    p_val.add_argument("spec", type=Path)

    p_run = sub.add_parser("run", help="Run an offline experiment spec")
    p_run.add_argument("spec", type=Path)
    p_run.add_argument("--results-dir", type=Path, default=Path("results"))
    p_run.add_argument("--no-resume", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate":
        spec = load_spec(args.spec)
        points = expand_sweep(spec)
        print(f"OK: {spec.id} ({spec.mode}) -> {len(points)} sweep point(s)")
        return 0

    if args.command == "run":
        store = RunStore(args.results_dir)
        statuses = run_offline_experiment(args.spec, store, resume=not args.no_resume)
        ok_cnt = sum(1 for s in statuses if s.valid)
        print(f"Completed {len(statuses)} sweep point(s): {ok_cnt} valid")
        return 0 if ok_cnt > 0 or all(s.status == "oom" for s in statuses) else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
