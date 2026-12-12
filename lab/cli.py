"""Command-line interface for vllm-lab experiments, calibration, and reporting."""

from __future__ import annotations

import argparse
from pathlib import Path

from lab.calibration import probe_capabilities, run_hardware_calibration
from lab.report import generate_experiment_report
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

    p_cal = sub.add_parser("calibrate", help="Run sustained GPU roofline calibration (Exp 0.1)")
    p_cal.add_argument("--out", type=Path, default=Path("results/0.1/calibration.json"))
    p_cal.add_argument("--sustained-seconds", type=float, default=3.0)

    p_probe = sub.add_parser("probe", help="Probe Vast.ai profiler and NVML permissions (Exp 0.2)")
    p_probe.add_argument("--out", type=Path, default=Path("results/0.2/capabilities.json"))

    p_rep = sub.add_parser("report", help="Generate Predict-vs-Measured Markdown report")
    p_rep.add_argument("spec", type=Path)
    p_rep.add_argument("--results-dir", type=Path, default=Path("results"))
    p_rep.add_argument("--calibration", type=Path, default=Path("results/0.1/calibration.json"))
    p_rep.add_argument("--out", type=Path, required=True)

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
        err_cnt = sum(1 for s in statuses if s.status == "error")
        print(f"Completed {len(statuses)} sweep point(s): {ok_cnt} valid, {err_cnt} error")
        if err_cnt > 0:
            return 1
        return 0 if ok_cnt > 0 or all(s.status == "oom" for s in statuses) else 1

    if args.command == "calibrate":
        cal = run_hardware_calibration(args.out, sustained_seconds=args.sustained_seconds)
        print(
            f"Calibrated: BW={cal.vram_bw_gbs:.1f} GB/s, "
            f"FP32acc={cal.fp16_fp32acc_tflops:.1f} TFLOPS, "
            f"Ridge={cal.ridge_point_flops_per_byte:.1f} F/B"
        )
        return 0

    if args.command == "probe":
        rep = probe_capabilities(args.out)
        print(f"Probe saved to {args.out}: nsys={rep.nsys_available}, ncu_ok={rep.ncu_counters_permitted}")
        return 0

    if args.command == "report":
        out = generate_experiment_report(args.spec, args.results_dir, args.calibration, args.out)
        print(f"Report written to {out}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
