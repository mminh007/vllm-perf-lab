from pathlib import Path
from lab.env_fingerprint import THROTTLE_GPU_IDLE, THROTTLE_HW_THERMAL
from lab.runners.offline import OutOfMemoryRunError, run_offline_experiment
from lab.store import RequestRecord, RunStore
from tests.test_gpu_nvml import FakeNvmlBackend


def _write_two_point_spec(tmp_path: Path) -> Path:
    p = tmp_path / "exp.yaml"
    p.write_text(
        """
id: B1_test
question: q
hypothesis: h
mode: offline
model: Qwen/Qwen2.5-7B-Instruct
sweep:
  engine_args.max_model_len: [2048, 16384]
workload:
  prompt_len: 128
  output_len: 64
  num_requests: 2
  concurrency: 1
repeats: 2
warmup: 1
""",
        encoding="utf-8",
    )
    return p


def test_oom_on_one_point_records_oom_and_continues_remaining_points(tmp_path: Path) -> None:
    spec_path = _write_two_point_spec(tmp_path)
    store = RunStore(tmp_path / "results")
    calls: list[int] = []

    def fake_worker(point, warmup: int, repeats: int) -> list[RequestRecord]:
        max_len = point.merged_engine_args["max_model_len"]
        calls.append(max_len)
        if max_len > 4096:
            raise OutOfMemoryRunError("CUDA out of memory while capturing graph")
        return [
            RequestRecord("r0", r, 128, 64, 10, 20, 80, ttft_ms=8.0, tpot_ms=5.2, e2e_ms=335.6)
            for r in range(repeats)
        ]

    statuses = run_offline_experiment(
        spec_path,
        store,
        nvml_backend=FakeNvmlBackend([THROTTLE_GPU_IDLE]),
        worker_fn=fake_worker,
    )
    assert [s.status for s in statuses] == ["ok", "oom"]
    assert statuses[0].valid is True
    assert statuses[1].valid is False

    # Re-running with resume=True skips both the valid "ok" point and terminal "oom" point
    calls.clear()
    run_offline_experiment(
        spec_path,
        store,
        resume=True,
        nvml_backend=FakeNvmlBackend([THROTTLE_GPU_IDLE]),
        worker_fn=fake_worker,
    )
    assert calls == []


def test_throttled_gpu_marks_run_invalid(tmp_path: Path) -> None:
    spec_path = _write_two_point_spec(tmp_path)
    store = RunStore(tmp_path / "results")

    def ok_worker(point, warmup: int, repeats: int) -> list[RequestRecord]:
        return [RequestRecord("r0", 0, 128, 64, 10, 20, 80, 8.0, 5.2, 335.6)]

    statuses = run_offline_experiment(
        spec_path,
        store,
        nvml_backend=FakeNvmlBackend([THROTTLE_HW_THERMAL]),
        worker_fn=ok_worker,
    )
    assert all(s.status == "throttled" and not s.valid for s in statuses)
