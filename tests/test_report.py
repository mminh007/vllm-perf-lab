from pathlib import Path
from lab.env_fingerprint import collect_env_fingerprint
from lab.prediction import HardwareCalibration
from lab.report import generate_experiment_report
from lab.spec import expand_sweep, load_spec
from lab.store import RequestRecord, RunStatus, RunStore


def test_sprint01_experiment_specs_are_valid_and_fp16_is_vram_safe() -> None:
    b1 = load_spec(Path("experiments/B1_single_stream_decode.yaml"))
    assert b1.id == "B1"
    assert b1.mode == "offline"
    assert b1.engine_args["max_model_len"] <= 4096
    assert b1.engine_args["max_num_seqs"] <= 32
    assert b1.engine_args.get("enable_prefix_caching") is False
    assert len(expand_sweep(b1)) >= 6


def test_report_renders_all_seven_sections_with_predicted_vs_measured_table(tmp_path: Path) -> None:
    spec_path = Path("experiments/B1_single_stream_decode.yaml")
    spec = load_spec(spec_path)
    point = expand_sweep(spec)[0]

    store = RunStore(tmp_path / "results")
    store.write_run(
        spec_path.read_text(encoding="utf-8"),
        spec.id,
        point,
        collect_env_fingerprint(allow_missing_gpu=True),
        [
            RequestRecord("r0", 0, point.merged_workload.prompt_len, 128, 10, 30, 800, ttft_ms=14.0, tpot_ms=19.2, e2e_ms=2452.4),
            RequestRecord("r1", 1, point.merged_workload.prompt_len, 128, 10, 30, 800, ttft_ms=13.8, tpot_ms=19.0, e2e_ms=2426.8),
        ],
        [],
        RunStatus(run_id=point.run_id, status="ok", valid=True, throttled=False, error_message=None, repeats_completed=2),
    )

    cal_path = tmp_path / "calibration.json"
    HardwareCalibration(24 * 1024**3, 860.0, 65.0, 128.0, 12.5, 12.0, 6.0).to_json(cal_path)

    out_md = tmp_path / "reports" / "B1.md"
    generate_experiment_report(spec_path, tmp_path / "results", cal_path, out_md)
    text = out_md.read_text(encoding="utf-8")
    for heading in ["Câu hỏi", "Giả thuyết", "Dự đoán", "Thiết lập", "Kết quả", "Chênh lệch", "Kết luận"]:
        assert heading in text
    assert "±20%" in text or "%" in text


def test_report_slices_nvml_summary_to_active_request_window(tmp_path: Path) -> None:
    from lab.collectors.gpu_nvml import NvmlSample

    spec_path = Path("experiments/B1_single_stream_decode.yaml")
    spec = load_spec(spec_path)
    point = expand_sweep(spec)[0]

    store = RunStore(tmp_path / "results")
    gpu_samples = [
        # Pre-measurement idle/load sample (must be excluded from active mean)
        NvmlSample(100, 0, 0, 2 * 1024**3, 210, 405, 30.0, 45, 1, False, 0, 0, 1, 16),
        # Active decode samples
        NvmlSample(1500, 95, 90, 21 * 1024**3, 1700, 9751, 299.0, 67, 4, False, 0, 0, 4, 16),
        NvmlSample(1800, 95, 90, 21 * 1024**3, 1700, 9751, 299.0, 68, 4, False, 0, 0, 4, 16),
    ]
    store.write_run(
        spec_path.read_text(encoding="utf-8"),
        spec.id,
        point,
        collect_env_fingerprint(allow_missing_gpu=True),
        [RequestRecord("r0", 0, point.merged_workload.prompt_len, 128, 1000, 1100, 2000, 14.0, 19.2, 2452.4)],
        gpu_samples,
        RunStatus(run_id=point.run_id, status="ok", valid=True, throttled=False, error_message=None, repeats_completed=1),
    )

    cal_path = tmp_path / "calibration.json"
    HardwareCalibration(24 * 1024**3, 843.31, 64.27, 105.95, 20.77, 19.46, 9.72).to_json(cal_path)

    out_md = tmp_path / "reports" / "B1.md"
    generate_experiment_report(spec_path, tmp_path / "results", cal_path, out_md)
    text = out_md.read_text(encoding="utf-8")
    assert "SM clock TB `1700 MHz`" in text
    assert "Power TB `299.0 W`" in text
    assert "Nhiệt độ đỉnh `68 °C`" in text
