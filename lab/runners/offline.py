"""Subprocess-isolated offline vLLM experiment runner."""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

from lab import ClockAnchor
from lab.collectors.gpu_nvml import NvmlPoller, NvmlSample
from lab.env_fingerprint import NvmlBackend, collect_env_fingerprint
from lab.spec import SweepPoint, expand_sweep, load_spec
from lab.store import RequestRecord, RunStatus, RunStore

OfflinePointWorker = Callable[[SweepPoint, int, int], list[RequestRecord]]

_OOM_SIGNATURES = (
    "cuda out of memory",
    "cuda error: out of memory",
    "outofmemoryerror",
    "cublas_status_alloc_failed",
    "failed to allocate memory for kv cache",
    "no available memory for the cache blocks",
    "available kv cache memory",
)


class OutOfMemoryRunError(RuntimeError):
    """Raised when a sweep point exhausts GPU VRAM during model load or execution."""


def is_oom_error(message: str) -> bool:
    """Return True if an error message or subprocess stderr indicates GPU OOM."""
    lower = message.lower()
    return any(sig in lower for sig in _OOM_SIGNATURES)


def _execute_vllm_in_process(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Run offline vLLM `LLM.generate` inside an isolated child process."""
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

    model: str = payload["model"]
    engine_args: dict[str, Any] = dict(payload["engine_args"])
    workload: dict[str, Any] = dict(payload["workload"])
    warmup: int = int(payload["warmup"])
    repeats: int = int(payload["repeats"])

    prompt_len = int(workload["prompt_len"])
    output_len = int(workload["output_len"])
    num_requests = int(workload["num_requests"])

    try:
        llm = LLM(model=model, **engine_args)
    except Exception as exc:
        if is_oom_error(str(exc)):
            raise OutOfMemoryRunError(str(exc)) from exc
        raise

    rng = random.Random(42)

    def _make_prompts() -> list[dict[str, list[int]]]:
        # Distinct high-range token IDs prevent accidental prefix-cache hits across calls.
        return [
            {"prompt_token_ids": [rng.randint(1000, 100_000) for _ in range(prompt_len)]}
            for _ in range(num_requests)
        ]

    ttft_params = SamplingParams(ignore_eos=True, max_tokens=1, temperature=0.0)
    full_params = SamplingParams(ignore_eos=True, max_tokens=output_len, temperature=0.0)

    try:
        for _ in range(warmup):
            llm.generate(_make_prompts(), full_params, use_tqdm=False)

        records: list[dict[str, Any]] = []
        for r_idx in range(repeats):
            prompts_ttft = _make_prompts()
            prompts_full = _make_prompts()

            t0 = time.monotonic_ns()
            llm.generate(prompts_ttft, ttft_params, use_tqdm=False)
            t_first = time.monotonic_ns()

            t_gen_start = time.monotonic_ns()
            llm.generate(prompts_full, full_params, use_tqdm=False)
            t_end = time.monotonic_ns()

            ttft_ms = (t_first - t0) / 1_000_000.0
            e2e_ms = (t_end - t_gen_start) / 1_000_000.0
            tpot_ms = max(0.0, e2e_ms - ttft_ms) / max(1, output_len - 1)
            first_tok_ns = min(t_end, t_gen_start + (t_first - t0))

            for req_idx in range(num_requests):
                records.append(
                    asdict(
                        RequestRecord(
                            request_id=f"r{r_idx}_{req_idx}",
                            repeat_idx=r_idx,
                            prompt_tokens=prompt_len,
                            output_tokens=output_len,
                            start_mono_ns=t_gen_start,
                            first_token_mono_ns=first_tok_ns,
                            end_mono_ns=t_end,
                            ttft_ms=ttft_ms,
                            tpot_ms=tpot_ms,
                            e2e_ms=e2e_ms,
                        )
                    )
                )
        return records
    except Exception as exc:
        if is_oom_error(str(exc)):
            raise OutOfMemoryRunError(str(exc)) from exc
        raise


def _subprocess_vllm_worker(
    point: SweepPoint,
    warmup: int,
    repeats: int,
) -> list[RequestRecord]:
    """Execute one sweep point in a fresh subprocess so CUDA contexts never leak."""
    payload = {
        "model": point.model,
        "engine_args": point.merged_engine_args,
        "workload": point.merged_workload.model_dump(),
        "warmup": warmup,
        "repeats": repeats,
    }
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        in_file = tmp_dir / "payload.json"
        out_file = tmp_dir / "out.json"
        in_file.write_text(json.dumps(payload), encoding="utf-8")

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "lab.runners.offline",
                "--worker-payload",
                str(in_file),
                "--worker-out",
                str(out_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            combined = f"{proc.stdout}\n{proc.stderr}".strip()
            if proc.returncode == 42 or is_oom_error(combined):
                raise OutOfMemoryRunError(combined or "Subprocess failed with CUDA OOM")
            raise RuntimeError(f"Offline worker failed (code {proc.returncode}): {combined}")

        raw_records = json.loads(out_file.read_text(encoding="utf-8"))
        return [RequestRecord(**item) for item in raw_records]


def run_offline_experiment(
    spec_path: Path,
    store: RunStore,
    resume: bool = True,
    nvml_backend: NvmlBackend | None = None,
    worker_fn: OfflinePointWorker | None = None,
) -> list[RunStatus]:
    """Execute all sweep points of an offline experiment with OOM and throttle isolation."""
    spec_file = Path(spec_path)
    spec_yaml_text = spec_file.read_text(encoding="utf-8")
    spec = load_spec(spec_file)
    if spec.mode != "offline":
        raise ValueError(f"Expected mode='offline', got '{spec.mode}'")
    if spec.id in {"0.1", "0.2"} or spec.model in {"calibration-microbench", "capability-probe"}:
        raise ValueError(
            f"Experiment '{spec.id}' is a hardware calibration/probe spec; run `vllm-lab calibrate` or `vllm-lab probe` instead."
        )

    points = expand_sweep(spec)
    worker = worker_fn or _subprocess_vllm_worker
    statuses: list[RunStatus] = []

    total_points = len(points)
    for idx, point in enumerate(points, start=1):
        if resume and store.should_skip_on_resume(spec.id, point.run_id):
            cached = store.read_status(store.run_dir(spec.id, point.run_id))
            print(
                f"[{idx}/{total_points}] {point.run_id} ({point.model}, L={point.merged_workload.prompt_len}) -> skipped ({cached.status})",
                flush=True,
            )
            statuses.append(cached)
            continue

        print(
            f"[{idx}/{total_points}] {point.run_id} ({point.model}, L={point.merged_workload.prompt_len}) running...",
            flush=True,
        )

        anchor = ClockAnchor.capture()
        env = collect_env_fingerprint(backend=nvml_backend, allow_missing_gpu=True, anchor=anchor)
        poller = (
            NvmlPoller(backend=nvml_backend, allow_missing_gpu=True)
            if spec.collectors.gpu_nvml
            else None
        )
        ctx = poller if poller is not None else contextlib.nullcontext()

        requests: list[RequestRecord] = []
        status_kind: str = "ok"
        valid = True
        error_msg: str | None = None

        with ctx:
            try:
                requests = worker(point, spec.warmup, spec.repeats)
            except OutOfMemoryRunError as exc:
                status_kind = "oom"
                valid = False
                error_msg = str(exc)
            except Exception as exc:
                if is_oom_error(str(exc)):
                    status_kind = "oom"
                    valid = False
                    error_msg = str(exc)
                else:
                    status_kind = "error"
                    valid = False
                    error_msg = str(exc)

        samples: list[NvmlSample] = poller.samples if poller is not None else []
        if requests and samples:
            t_start = min(r.start_mono_ns for r in requests)
            t_end = max(r.end_mono_ns for r in requests)
            active_samples = [s for s in samples if t_start <= s.mono_ns <= t_end]
            if active_samples:
                throttled = any(s.hardware_throttled for s in active_samples)
            else:
                throttled = env.throttle.hardware_throttled or any(
                    s.hardware_throttled for s in samples
                )
        else:
            throttled = env.throttle.hardware_throttled or (
                poller.had_hardware_throttle if poller is not None else False
            )
        if status_kind == "ok" and throttled:
            status_kind = "throttled"
            valid = False
            error_msg = "Hardware thermal or power throttling detected during run"

        repeats_completed = len({r.repeat_idx for r in requests}) if requests else 0
        run_status = RunStatus(
            run_id=point.run_id,
            status=status_kind,  # type: ignore[arg-type]
            valid=valid,
            throttled=throttled,
            error_message=error_msg,
            repeats_completed=repeats_completed,
        )
        store.write_run(
            spec_yaml_text=spec_yaml_text,
            exp_id=spec.id,
            point=point,
            env=env,
            requests=requests,
            gpu_samples=samples,
            status=run_status,
        )
        print(
            f"[{idx}/{total_points}] {point.run_id} -> {run_status.status} (valid={run_status.valid}, repeats={run_status.repeats_completed})",
            flush=True,
        )
        statuses.append(run_status)

    return statuses


def _worker_cli() -> int:
    parser = argparse.ArgumentParser(description="Isolated offline vLLM worker")
    parser.add_argument("--worker-payload", type=Path, required=True)
    parser.add_argument("--worker-out", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.worker_payload.read_text(encoding="utf-8"))
    try:
        records = _execute_vllm_in_process(payload)
    except OutOfMemoryRunError as exc:
        print(str(exc), file=sys.stderr)
        return 42
    args.worker_out.write_text(json.dumps(records), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_worker_cli())
