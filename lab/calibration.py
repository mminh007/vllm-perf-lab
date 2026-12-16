"""Sustained hardware roofline calibration (Exp 0.1) and capability probe (Exp 0.2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from lab.env_fingerprint import collect_env_fingerprint
from lab.prediction import HardwareCalibration


_NVIDIA_PARAMS_PATH = Path("/proc/driver/nvidia/params")


class GpuUnavailableError(RuntimeError):
    """Raised when CUDA calibration is invoked without an active GPU runtime."""


@dataclass(frozen=True)
class CapabilityReport:
    """Host and container permission probe results for Experiment 0.2."""

    nsys_available: bool
    ncu_available: bool
    ncu_counters_permitted: bool
    dcgmi_profiling_permitted: bool
    nvml_power_limit_writable: bool
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize capability report to JSON-compatible dict."""
        return asdict(self)


def compute_gemm_tflops(m: int, n: int, k: int, elapsed_s: float) -> float:
    """Compute achieved GEMM throughput in TFLOPS (1e12 FLOPs/s) for `[m, k] @ [k, n]`."""
    if elapsed_s <= 0:
        raise ValueError("elapsed_s must be positive")
    flops = 2.0 * float(m) * float(n) * float(k)
    return (flops / elapsed_s) / 1e12


def compute_transfer_gbs(total_bytes: int, elapsed_s: float) -> float:
    """Compute achieved memory/PCIe transfer bandwidth in decimal GB/s (1e9 B/s)."""
    if elapsed_s <= 0:
        raise ValueError("elapsed_s must be positive")
    return (float(total_bytes) / elapsed_s) / 1e9


def _run_cmd(cmd: list[str], timeout_s: float = 15.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        return proc.returncode, f"{proc.stdout}\n{proc.stderr}".strip()
    except Exception as exc:
        return 1, str(exc)


def probe_capabilities(output_path: Path | None = None) -> CapabilityReport:
    """Probe profiler binaries, hardware counter permissions, and NVML power-limit writability."""
    notes: list[str] = []
    nsys_bin = shutil.which("nsys")
    ncu_bin = shutil.which("ncu")
    dcgmi_bin = shutil.which("dcgmi")

    nsys_available = nsys_bin is not None
    ncu_available = ncu_bin is not None
    ncu_permitted = False
    dcgmi_permitted = False
    power_writable = False

    if nsys_available:
        rc, out = _run_cmd([str(nsys_bin), "--version"])
        notes.append(f"nsys: {out.splitlines()[0] if out else rc}")
    else:
        notes.append("nsys binary not found in PATH")

    if ncu_available:
        # Check kernel profiling parameter directly and test live counter collection if Python+CUDA exist.
        rm_admin_only = None
        params_path = _NVIDIA_PARAMS_PATH
        if params_path.exists():
            for line in params_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "RmProfilingAdminOnly" in line:
                    rm_admin_only = line.strip()
                    notes.append(f"nvidia driver param: {rm_admin_only}")
        if rm_admin_only and rm_admin_only.endswith(": 1"):
            ncu_permitted = False
            notes.append("ncu counters blocked (RmProfilingAdminOnly: 1)")
        else:
            rc, out = _run_cmd(
                [
                    str(ncu_bin),
                    "--metrics",
                    "sm__cycles_elapsed.sum",
                    "--launch-count",
                    "1",
                    sys.executable,
                    "-c",
                    "import torch; a=torch.ones(64,64,device='cuda'); torch.matmul(a,a)",
                ]
            )
            if rc == 0 and "ERR_NVGPUCTRPERM" not in out and "sm__cycles_elapsed.sum" in out:
                ncu_permitted = True
                notes.append("ncu live kernel counter probe succeeded")
            else:
                notes.append(f"ncu counter probe returned rc={rc}: {out[:160]}")
    else:
        notes.append("ncu binary not found in PATH")

    if dcgmi_bin is not None:
        rc, out = _run_cmd([str(dcgmi_bin), "dmon", "-e", "1001", "-c", "1"])
        dcgmi_permitted = rc == 0 and "permission" not in out.lower() and "error" not in out.lower()
        notes.append(f"dcgmi dmon -e 1001 rc={rc}: {out.splitlines()[0] if out else ''}")
    else:
        notes.append("dcgmi binary not found in PATH")

    try:
        import pynvml  # type: ignore[import-untyped]

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            cur_limit = pynvml.nvmlDeviceGetPowerManagementLimit(handle)
            try:
                pynvml.nvmlDeviceSetPowerManagementLimit(handle, cur_limit)
                power_writable = True
                notes.append("NVML power management limit is writable")
            except Exception as exc:
                notes.append(f"NVML power limit read-only: {exc}")
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:
        notes.append(f"NVML unavailable during capability probe: {exc}")

    report = CapabilityReport(
        nsys_available=nsys_available,
        ncu_available=ncu_available,
        ncu_counters_permitted=ncu_permitted,
        dcgmi_profiling_permitted=dcgmi_permitted,
        nvml_power_limit_writable=power_writable,
        notes=notes,
    )
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report


def _measure_sustained_loop(
    fn: Any,
    warmup_s: float,
    sustained_s: float,
) -> tuple[int, float]:
    """Run `fn()` for `warmup_s` then measure total elapsed GPU seconds over `sustained_s`."""
    import torch  # type: ignore[import-not-found]

    t_warm_end = time.monotonic() + warmup_s
    while time.monotonic() < t_warm_end:
        fn()
    torch.cuda.synchronize()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    iters = 0
    start_ev.record()
    t_measure_end = time.monotonic() + sustained_s
    while time.monotonic() < t_measure_end or iters < 3:
        fn()
        iters += 1
    end_ev.record()
    torch.cuda.synchronize()
    elapsed_s = start_ev.elapsed_time(end_ev) / 1000.0
    return iters, elapsed_s


def run_hardware_calibration(
    output_path: Path,
    sustained_seconds: float = 3.0,
    matmul_sizes: tuple[int, ...] = (2048, 4096, 8192),
) -> HardwareCalibration:
    """Measure sustained VRAM BW, FP16 GEMM (FP32-acc & FP16-acc), and PCIe BW (Exp 0.1)."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise GpuUnavailableError("PyTorch with CUDA is required for hardware calibration") from exc

    if not torch.cuda.is_available():
        raise GpuUnavailableError("No CUDA device available for hardware calibration")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    vram_total_bytes = int(props.total_memory)
    warmup_s = min(1.5, max(0.2, sustained_seconds * 0.5))

    # 1. Sustained VRAM bandwidth (device-to-device copy on 512 MiB tensor -> read + write = 1 GiB)
    buf_bytes = 512 * 1024 * 1024
    num_elems = buf_bytes // 4
    src_gpu = torch.empty(num_elems, dtype=torch.float32, device=device)
    dst_gpu = torch.empty(num_elems, dtype=torch.float32, device=device)
    bw_iters, bw_elapsed = _measure_sustained_loop(
        lambda: dst_gpu.copy_(src_gpu),
        warmup_s=warmup_s,
        sustained_s=sustained_seconds,
    )
    vram_bw_gbs = compute_transfer_gbs(2 * buf_bytes * bw_iters, bw_elapsed)
    del src_gpu, dst_gpu
    torch.cuda.empty_cache()

    # 2. Sustained FP16 GEMM TFLOPS under FP32 accumulate (and FP16 accumulate when supported)
    gemm_curve: list[dict[str, Any]] = []
    best_fp32_acc = 0.0
    best_fp16_acc = 0.0
    fp16_acc_supported = hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")
    acc_modes = (False, True) if fp16_acc_supported else (False,)

    for allow_fp16_acc in acc_modes:
        prev_flag = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
        try:
            if fp16_acc_supported:
                torch.backends.cuda.matmul.allow_fp16_accumulation = allow_fp16_acc
            for size in matmul_sizes:
                a = torch.randn((size, size), dtype=torch.float16, device=device)
                b = torch.randn((size, size), dtype=torch.float16, device=device)
                c = torch.empty((size, size), dtype=torch.float16, device=device)
                iters, elapsed = _measure_sustained_loop(
                    lambda: torch.matmul(a, b, out=c),
                    warmup_s=warmup_s,
                    sustained_s=sustained_seconds,
                )
                tflops = compute_gemm_tflops(size, size, size, elapsed / iters)
                gemm_curve.append(
                    {
                        "size": size,
                        "allow_fp16_accumulation": allow_fp16_acc,
                        "tflops": round(tflops, 2),
                        "iters": iters,
                    }
                )
                if allow_fp16_acc:
                    best_fp16_acc = max(best_fp16_acc, tflops)
                else:
                    best_fp32_acc = max(best_fp32_acc, tflops)
                del a, b, c
                torch.cuda.empty_cache()
        finally:
            if fp16_acc_supported:
                torch.backends.cuda.matmul.allow_fp16_accumulation = prev_flag

    # 3. PCIe H2D/D2H bandwidth (256 MiB pinned vs pageable)
    pcie_bytes = 256 * 1024 * 1024
    pcie_elems = pcie_bytes // 4
    cpu_pinned = torch.empty(pcie_elems, dtype=torch.float32, pin_memory=True)
    cpu_pageable = torch.empty(pcie_elems, dtype=torch.float32)
    gpu_buf = torch.empty(pcie_elems, dtype=torch.float32, device=device)

    h2d_pin_iters, h2d_pin_s = _measure_sustained_loop(
        lambda: gpu_buf.copy_(cpu_pinned, non_blocking=False),
        warmup_s=0.3,
        sustained_s=min(2.0, sustained_seconds),
    )
    d2h_pin_iters, d2h_pin_s = _measure_sustained_loop(
        lambda: cpu_pinned.copy_(gpu_buf, non_blocking=False),
        warmup_s=0.3,
        sustained_s=min(2.0, sustained_seconds),
    )
    h2d_page_iters, h2d_page_s = _measure_sustained_loop(
        lambda: gpu_buf.copy_(cpu_pageable, non_blocking=False),
        warmup_s=0.3,
        sustained_s=min(2.0, sustained_seconds),
    )

    cal = HardwareCalibration(
        vram_total_bytes=vram_total_bytes,
        vram_bw_gbs=round(vram_bw_gbs, 2),
        fp16_fp32acc_tflops=round(best_fp32_acc, 2),
        fp16_fp16acc_tflops=round(best_fp16_acc, 2),
        pcie_h2d_pinned_gbs=round(compute_transfer_gbs(pcie_bytes * h2d_pin_iters, h2d_pin_s), 2),
        pcie_d2h_pinned_gbs=round(compute_transfer_gbs(pcie_bytes * d2h_pin_iters, d2h_pin_s), 2),
        pcie_h2d_pageable_gbs=round(compute_transfer_gbs(pcie_bytes * h2d_page_iters, h2d_page_s), 2),
    )
    env = collect_env_fingerprint(allow_missing_gpu=True)
    cal.to_json(output_path)
    details_path = Path(output_path).with_name("calibration_details.json")
    details_path.write_text(
        json.dumps(
            {
                "device": props.name,
                "fp16_accumulation_supported": fp16_acc_supported,
                "env": env.to_dict(),
                "gemm_curve": gemm_curve,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return cal
