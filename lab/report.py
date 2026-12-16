"""Predict-vs-Measured Markdown report and chart generator."""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
from typing import Any

from lab.prediction import (
    PRESET_MODELS,
    HardwareCalibration,
    predict_decode_step_ms,
)
from lab.spec import expand_sweep, load_spec
from lab.store import RunStore


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _render_chart(rows: list[dict[str, Any]], chart_path: Path, exp_id: str) -> bool:
    valid_rows = [r for r in rows if r["status"] == "ok" and r["pred_tpot_ms"] is not None]
    if not valid_rows:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    labels = [f"{r['model'].split('/')[-1]}\nL={r['prompt_len']}" for r in valid_rows]
    preds = [r["pred_tpot_ms"] for r in valid_rows]
    meas = [r["meas_tpot_median_ms"] for r in valid_rows]

    x = list(range(len(labels)))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.3), 4.2))
    ax.bar([i - width / 2 for i in x], preds, width, label="Predicted TPOT (ms)")
    ax.bar([i + width / 2 for i in x], meas, width, label="Measured TPOT Median (ms)")
    ax.set_ylabel("TPOT (ms/token)")
    ax.set_title(f"{exp_id}: Predicted vs Measured Decode TPOT")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def generate_experiment_report(
    spec_path: Path,
    results_dir: Path,
    calibration_path: Path,
    output_md: Path,
) -> Path:
    """Generate a 7-section Predict-vs-Measured Markdown report from Parquet run artifacts."""
    spec = load_spec(spec_path)
    cal = HardwareCalibration.from_json(calibration_path)
    store = RunStore(results_dir)
    points = expand_sweep(spec)

    rows: list[dict[str, Any]] = []
    env_summary: dict[str, Any] = {}

    for point in points:
        rdir = store.run_dir(spec.id, point.run_id)
        if not (rdir / "status.json").exists():
            continue

        status = store.read_status(rdir)
        if not env_summary and (rdir / "env.json").exists():
            env_summary = json.loads((rdir / "env.json").read_text(encoding="utf-8"))

        arch = PRESET_MODELS.get(point.model)
        mid_ctx = point.merged_workload.prompt_len + max(1, point.merged_workload.output_len // 2)
        pred = predict_decode_step_ms(arch, cal, [mid_ctx]) if arch is not None else None

        meas_median = None
        meas_p95 = None
        ttft_median = None
        bw_pct = None
        mean_clk = None
        mean_pwr = None
        max_temp_c = None
        peak_vram_gib = None
        active_window: tuple[int, int] | None = None

        if (rdir / "requests.parquet").exists():
            req_tbl = store.read_requests_table(rdir)
            if req_tbl.num_rows > 0:
                starts = [int(x) for x in req_tbl.column("start_mono_ns").to_pylist()]
                ends = [int(x) for x in req_tbl.column("end_mono_ns").to_pylist()]
                active_window = (min(starts), max(ends))
                if status.status == "ok":
                    tpots = [float(x) for x in req_tbl.column("tpot_ms").to_pylist()]
                    ttfts = [float(x) for x in req_tbl.column("ttft_ms").to_pylist()]
                    if tpots:
                        meas_median = statistics.median(tpots)
                        meas_p95 = _percentile(tpots, 95.0)
                        ttft_median = statistics.median(ttfts)
                        if pred is not None and meas_median > 0:
                            achieved_bw = (pred.bytes_moved / (meas_median / 1000.0)) / 1e9
                            bw_pct = (achieved_bw / cal.vram_bw_gbs) * 100.0

        if (rdir / "gpu.parquet").exists():
            gpu_tbl = store.read_gpu_table(rdir)
            if gpu_tbl.num_rows > 0:
                monos = [int(x) for x in gpu_tbl.column("mono_ns").to_pylist()]
                clks = [float(x) for x in gpu_tbl.column("sm_clock_mhz").to_pylist()]
                pwrs = [float(x) for x in gpu_tbl.column("power_w").to_pylist()]
                temps = [int(x) for x in gpu_tbl.column("temp_c").to_pylist()]
                vrams = [float(x) for x in gpu_tbl.column("vram_used_bytes").to_pylist()]

                if active_window is not None:
                    t_lo, t_hi = active_window
                    idx = [i for i, t in enumerate(monos) if t_lo <= t <= t_hi]
                else:
                    idx = []
                sel = idx if idx else list(range(len(monos)))

                mean_clk = statistics.mean(clks[i] for i in sel)
                mean_pwr = statistics.mean(pwrs[i] for i in sel)
                max_temp_c = max(temps[i] for i in sel)
                peak_vram_gib = max(vrams) / (1024**3)

        err_pct = None
        within_20 = None
        if pred is not None and meas_median is not None and pred.step_time_ms > 0:
            err_pct = ((meas_median - pred.step_time_ms) / pred.step_time_ms) * 100.0
            within_20 = abs(err_pct) <= 20.0

        rows.append(
            {
                "run_id": point.run_id,
                "model": point.model,
                "prompt_len": point.merged_workload.prompt_len,
                "output_len": point.merged_workload.output_len,
                "status": status.status,
                "pred_tpot_ms": pred.step_time_ms if pred else None,
                "meas_tpot_median_ms": meas_median,
                "meas_tpot_p95_ms": meas_p95,
                "ttft_median_ms": ttft_median,
                "err_pct": err_pct,
                "within_20": within_20,
                "bw_pct": bw_pct,
                "mean_clk": mean_clk,
                "mean_pwr": mean_pwr,
                "max_temp_c": max_temp_c,
                "peak_vram_gib": peak_vram_gib,
            }
        )

    out_path = Path(output_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chart_rel = Path("figures") / f"{spec.id}_predict_vs_measured.png"
    chart_saved = _render_chart(rows, out_path.parent / chart_rel, spec.id)

    lines: list[str] = [
        f"# Báo cáo Thí nghiệm {spec.id}",
        "",
        "## 1. Câu hỏi",
        spec.question,
        "",
        "## 2. Giả thuyết",
        spec.hypothesis,
        "",
        "## 3. Dự đoán (công thức + số hiệu chuẩn 0.1)",
        f"- **VRAM BW đo được:** `{cal.vram_bw_gbs:.1f} GB/s`",
        f"- **FP16 Tensor Core (FP32-acc):** `{cal.fp16_fp32acc_tflops:.1f} TFLOPS` (FP16-acc: `{cal.fp16_fp16acc_tflops:.1f} TFLOPS`)",
        f"- **Ridge Point (FP32-acc):** `{cal.ridge_point_flops_per_byte:.1f} FLOPs/byte`",
        "- **Công thức:** `TPOT ≈ (weight_bytes + mid_context_len * kv_bytes_per_token) / BW_đo`",
        "- **Tiêu chí khớp:** sai số trong ngưỡng `±20%` hoặc giải thích được phần chênh lệch từ bằng chứng GPU/step.",
        "",
        "## 4. Thiết lập & Fingerprint",
        f"- **Mode:** `{spec.mode}` | **Repeats:** `{spec.repeats}` | **Warmup:** `{spec.warmup}`",
        f"- **GPU:** `{env_summary.get('gpu_name', 'unknown')}` | **Driver:** `{env_summary.get('driver_version', 'unknown')}` | **CUDA:** `{env_summary.get('cuda_version', 'unknown')}`",
        f"- **vLLM:** `{env_summary.get('vllm_version', 'unknown')}` | **PyTorch:** `{env_summary.get('torch_version', 'unknown')}`",
        "",
        "## 5. Kết quả Đo vs. Dự đoán",
        "",
        "| Run | Model | Prompt | Status | Pred TPOT (ms) | Meas Median (ms) | Meas P95 (ms) | Sai số | ±20% | % BW Roofline |",
        "|---|---|---:|---|---:|---:|---:|---:|:---:|---:|",
    ]

    for r in rows:
        pred_s = f"{r['pred_tpot_ms']:.2f}" if r["pred_tpot_ms"] is not None else "—"
        med_s = f"{r['meas_tpot_median_ms']:.2f}" if r["meas_tpot_median_ms"] is not None else "—"
        p95_s = f"{r['meas_tpot_p95_ms']:.2f}" if r["meas_tpot_p95_ms"] is not None else "—"
        err_s = f"{r['err_pct']:+.1f}%" if r["err_pct"] is not None else "—"
        ok_s = "✅" if r["within_20"] is True else ("⚠️" if r["within_20"] is False else "—")
        bw_s = f"{r['bw_pct']:.1f}%" if r["bw_pct"] is not None else "—"
        lines.append(
            f"| `{r['run_id']}` | `{r['model']}` | {r['prompt_len']} | `{r['status']}` | {pred_s} | {med_s} | {p95_s} | {err_s} | {ok_s} | {bw_s} |"
        )

    if chart_saved:
        lines.extend(["", f"![Predict vs Measured]({chart_rel.as_posix()})"])

    lines.extend(
        [
            "",
            "## 6. Chênh lệch & Giải thích",
            "",
            "### Bằng chứng GPU (NVML Summary)",
        ]
    )
    for r in rows:
        if r["mean_clk"] is not None:
            temp_s = f", Nhiệt độ đỉnh `{r['max_temp_c']} °C`" if r["max_temp_c"] is not None else ""
            lines.append(
                f"- `{r['run_id']}`: SM clock TB `{r['mean_clk']:.0f} MHz`, Power TB `{r['mean_pwr']:.1f} W`{temp_s}, VRAM đỉnh `{r['peak_vram_gib']:.2f} GiB`"
            )
    lines.extend(
        [
            "",
            "<!-- HUMAN ANALYSIS: điền giải thích chênh lệch giữa dự đoán và đo thực tế tại đây -->",
            "",
            "## 7. Kết luận / Khuyến nghị cấu hình",
            "",
            "- Cập nhật nhận xét sau khi rà soát số đo thực tế trên RTX 3090.",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
