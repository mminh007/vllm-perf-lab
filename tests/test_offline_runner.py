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


def test_vllm_v1_kv_cache_oom_strings_are_classified_as_oom() -> None:
    from lab.runners.offline import is_oom_error

    assert is_oom_error("ValueError: No available memory for the cache blocks")
    assert is_oom_error("Requested KV cache size is larger than the available KV cache memory")
    assert is_oom_error("RuntimeError: CUDA error: out of memory")


def test_execute_vllm_in_process_uses_distinct_prompts_for_ttft_and_full_decode(monkeypatch) -> None:
    import sys
    import types
    from lab.runners.offline import _execute_vllm_in_process

    seen_prompts: list[list[int]] = []

    class FakeLLM:
        def __init__(self, model: str, **kwargs) -> None:
            pass

        def generate(self, prompts, sampling_params, use_tqdm: bool = False):
            seen_prompts.append(list(prompts[0]["prompt_token_ids"]))
            return []

    class FakeSamplingParams:
        def __init__(self, **kwargs) -> None:
            pass

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = FakeLLM
    fake_vllm.SamplingParams = FakeSamplingParams
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    records = _execute_vllm_in_process(
        {
            "model": "dummy",
            "engine_args": {},
            "workload": {"prompt_len": 16, "output_len": 8, "num_requests": 1},
            "warmup": 0,
            "repeats": 1,
        }
    )
    assert len(seen_prompts) == 2
    assert seen_prompts[0] != seen_prompts[1]
    assert len(records) == 1


def test_cli_run_returns_nonzero_when_any_point_errors(tmp_path: Path, monkeypatch) -> None:
    from lab.cli import main
    from lab.store import RunStatus

    spec_path = _write_two_point_spec(tmp_path)

    def fake_run(sp, store, resume=True, **kwargs):
        return [
            RunStatus("p00", "ok", True, False, None, 1),
            RunStatus("p01", "error", False, False, "boom", 0),
        ]

    monkeypatch.setattr("lab.cli.run_offline_experiment", fake_run)
    rc = main(["run", str(spec_path), "--results-dir", str(tmp_path / "results")])
    assert rc == 1


def test_warmup_only_throttle_does_not_invalidate_clean_active_window(tmp_path: Path) -> None:
    import time

    spec_path = tmp_path / "single.yaml"
    spec_path.write_text(
        """
id: B1_active_window
question: q
hypothesis: h
mode: offline
model: Qwen/Qwen2.5-7B-Instruct
workload:
  prompt_len: 128
  output_len: 64
  num_requests: 1
  concurrency: 1
repeats: 1
warmup: 1
""",
        encoding="utf-8",
    )
    store = RunStore(tmp_path / "results")
    # 1st call (env fingerprint) + 2nd call (poller during warmup) see thermal throttle;
    # subsequent poller samples during active window are clean (idle/normal).
    backend = FakeNvmlBackend([THROTTLE_HW_THERMAL, THROTTLE_HW_THERMAL, THROTTLE_GPU_IDLE, THROTTLE_GPU_IDLE])

    def timed_worker(point, warmup: int, repeats: int) -> list[RequestRecord]:
        time.sleep(0.15)  # Warmup period where poller sees THROTTLE_HW_THERMAL
        t_start = time.monotonic_ns()
        time.sleep(0.25)  # Active measurement period where poller sees THROTTLE_GPU_IDLE
        t_end = time.monotonic_ns()
        return [RequestRecord("r0", 0, 128, 64, t_start, t_start + 1_000_000, t_end, 1.0, 5.2, 250.0)]

    statuses = run_offline_experiment(spec_path, store, nvml_backend=backend, worker_fn=timed_worker)
    assert len(statuses) == 1
    assert statuses[0].status == "ok"
    assert statuses[0].valid is True
    assert statuses[0].throttled is False

