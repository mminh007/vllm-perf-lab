from pathlib import Path
from lab.calibration import (
    compute_gemm_tflops,
    compute_transfer_gbs,
    probe_capabilities,
)
from lab.prediction import HardwareCalibration


def test_gemm_tflops_and_bandwidth_math() -> None:
    # 4096x4096x4096 GEMM = 2 * 4096^3 = 137,438,953,472 FLOPs; at 2.114 ms -> ~65.0 TFLOPS
    tflops = compute_gemm_tflops(m=4096, n=4096, k=4096, elapsed_s=0.002114445)
    assert round(tflops, 1) == 65.0
    # 2 GiB transferred in 2.5 ms -> ~859.0 GB/s
    gbs = compute_transfer_gbs(total_bytes=2 * 1024**3, elapsed_s=0.0025)
    assert round(gbs, 1) == 859.0


def test_hardware_calibration_json_roundtrip(tmp_path: Path) -> None:
    cal = HardwareCalibration(
        vram_total_bytes=24 * 1024**3,
        vram_bw_gbs=858.4,
        fp16_fp32acc_tflops=64.8,
        fp16_fp16acc_tflops=127.2,
        pcie_h2d_pinned_gbs=12.4,
        pcie_d2h_pinned_gbs=11.9,
        pcie_h2d_pageable_gbs=5.8,
    )
    out = tmp_path / "calibration.json"
    cal.to_json(out)
    loaded = HardwareCalibration.from_json(out)
    assert loaded == cal


def test_capability_probe_runs_safely_without_nvidia_tools(tmp_path: Path) -> None:
    out = tmp_path / "cap.json"
    rep = probe_capabilities(output_path=out)
    assert out.exists()
    assert isinstance(rep.nsys_available, bool)
    assert isinstance(rep.ncu_counters_permitted, bool)


def test_m0_spike_uses_enginecore_step_hook_and_zero_sync_ring_buffer() -> None:
    import ast

    spike_src = Path("scripts/m0_enginecore_spike.py").read_text(encoding="utf-8")
    assert "EngineCore.step" in spike_src
    assert "atexit.register" in spike_src
    assert "signal.SIGTERM" in spike_src
    assert "_drain_ready()" in spike_src
    assert "subprocess.run" in spike_src
    tree = ast.parse(spike_src)
    ring_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CudaEventRingBuffer")
    attrs = [n.attr for n in ast.walk(ring_cls) if isinstance(n, ast.Attribute)]
    assert "synchronize" not in attrs


def test_capability_probe_uses_sys_executable_for_ncu_probe(tmp_path: Path, monkeypatch) -> None:
    import sys
    import lab.calibration as cal_mod

    seen_cmds: list[list[str]] = []

    monkeypatch.setattr(cal_mod, "_NVIDIA_PARAMS_PATH", tmp_path / "missing_nvidia_params")
    monkeypatch.setattr(cal_mod.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "ncu" else None)

    def fake_run_cmd(cmd: list[str], timeout_s: float = 15.0) -> tuple[int, str]:
        seen_cmds.append(list(cmd))
        return 0, "sm__cycles_elapsed.sum 12345"

    monkeypatch.setattr(cal_mod, "_run_cmd", fake_run_cmd)
    rep = probe_capabilities(output_path=None)
    assert rep.ncu_available is True
    assert rep.ncu_counters_permitted is True
    assert any(sys.executable in cmd for cmd in seen_cmds)
