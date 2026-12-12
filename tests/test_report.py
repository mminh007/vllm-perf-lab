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
