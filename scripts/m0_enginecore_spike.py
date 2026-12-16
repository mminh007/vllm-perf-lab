#!/usr/bin/env python3
"""Milestone M0 Spike: verify vLLM V1 EngineCore plugin hooks and non-blocking CUDA Event timing."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


@dataclass
class PendingStepEvents:
    """Pair of CUDA events queued in a ring buffer for zero-sync lazy querying."""

    step_id: int
    start_ev: Any
    end_ev: Any


class CudaEventRingBuffer:
    """Non-blocking CUDA event ring buffer that never calls torch.cuda.synchronize()."""

    def __init__(self, capacity: int = 128) -> None:
        self.capacity = capacity
        self._pending: deque[PendingStepEvents] = deque()
        self.completed_ms: dict[int, float] = {}

    def record_pair(self, step_id: int, fn: Any) -> Any:
        """Record start/end CUDA events on the current stream around `fn()` without blocking."""
        import torch  # type: ignore[import-not-found]

        stream = torch.cuda.current_stream()
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record(stream)
        out = fn()
        end_ev.record(stream)
        self._pending.append(PendingStepEvents(step_id=step_id, start_ev=start_ev, end_ev=end_ev))
        self.drain_ready()
        return out

    def drain_ready(self) -> int:
        """Collect elapsed times for already-finished GPU events without stalling the pipeline."""
        drained = 0
        while self._pending and self._pending[0].end_ev.query():
            item = self._pending.popleft()
            self.completed_ms[item.step_id] = float(item.start_ev.elapsed_time(item.end_ev))
            drained += 1
        while len(self._pending) > self.capacity:
            self._pending.popleft()
        return drained


_PLUGIN_INIT_CODE = '''
import atexit
from collections import deque
import json
import os
import signal
import time
from pathlib import Path

def register_m0_spike_plugin():
    trace_file = os.environ.get("VLLM_LAB_M0_TRACE_OUT")
    if not trace_file:
        return
    try:
        from vllm.v1.engine.core import EngineCore
    except Exception as exc:
        Path(trace_file).write_text(json.dumps({"plugin_loaded": True, "hooked": False, "error": str(exc)}))
        return

    if getattr(EngineCore, "_m0_spike_patched", False):
        return

    buffered = []
    pending_events = deque()
    max_pending = 128

    def _drain_ready():
        while pending_events and pending_events[0][2].query():
            sid, sev, eev = pending_events.popleft()
            buffered.append({"gpu_step": sid, "gpu_forward_ms": round(float(sev.elapsed_time(eev)), 4)})
        while len(pending_events) > max_pending:
            pending_events.popleft()

    def _flush():
        _drain_ready()
        if buffered:
            with open(trace_file, "a", encoding="utf-8") as fh:
                for row in buffered:
                    fh.write(json.dumps(row) + "\\n")
            buffered.clear()

    atexit.register(_flush)

    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_sigterm(signum, frame):
        try:
            _flush()
        finally:
            if callable(prev_sigterm):
                prev_sigterm(signum, frame)
            else:
                raise SystemExit(0)

    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
    except Exception:
        pass

    def _ensure_instance_wrapped(core):
        scheduler = getattr(core, "scheduler", None)
        if scheduler is not None and not getattr(scheduler, "_m0_wrapped", False):
            orig_schedule = scheduler.schedule
            step_counter = {"n": 0}

            def wrapped_schedule(*s_args, **s_kwargs):
                t0 = time.perf_counter_ns()
                res = orig_schedule(*s_args, **s_kwargs)
                dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                step_counter["n"] += 1
                buffered.append({"step": step_counter["n"], "schedule_cpu_ms": round(dt_ms, 4)})
                if len(buffered) >= 16:
                    _flush()
                return res

            scheduler.schedule = wrapped_schedule
            scheduler._m0_wrapped = True

        executor = getattr(core, "model_executor", None)
        driver_worker = getattr(executor, "driver_worker", None) if executor else None
        model_runner = getattr(driver_worker, "model_runner", None) if driver_worker else None
        if model_runner is not None and not getattr(model_runner, "_m0_runner_wrapped", False):
            import torch
            orig_exec = model_runner.execute_model
            runner_step = {"n": 0}

            def wrapped_execute(*e_args, **e_kwargs):
                stream = torch.cuda.current_stream()
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record(stream)
                out = orig_exec(*e_args, **e_kwargs)
                e_ev.record(stream)
                runner_step["n"] += 1
                pending_events.append((runner_step["n"], s_ev, e_ev))
                _drain_ready()
                if len(buffered) >= 16:
                    _flush()
                return out

            model_runner.execute_model = wrapped_execute
            model_runner._m0_runner_wrapped = True

    orig_step = EngineCore.step

    def wrapped_step(self, *args, **kwargs):
        _ensure_instance_wrapped(self)
        return orig_step(self, *args, **kwargs)

    EngineCore.step = wrapped_step

    if hasattr(EngineCore, "step_with_batch_queue"):
        orig_sbq = EngineCore.step_with_batch_queue

        def wrapped_sbq(self, *args, **kwargs):
            _ensure_instance_wrapped(self)
            return orig_sbq(self, *args, **kwargs)

        EngineCore.step_with_batch_queue = wrapped_sbq

    EngineCore._m0_spike_patched = True
'''


def _run_ring_buffer_subprocess() -> bool:
    """Validate CudaEventRingBuffer in an isolated child process so parent holds no CUDA ctx."""
    repo_root = Path(__file__).resolve().parent.parent
    code = (
        "import torch\n"
        "from scripts.m0_enginecore_spike import CudaEventRingBuffer\n"
        "ring = CudaEventRingBuffer(capacity=32)\n"
        "a = torch.randn((1024, 1024), dtype=torch.float16, device='cuda:0')\n"
        "for i in range(16):\n"
        "    ring.record_pair(i, lambda: torch.matmul(a, a))\n"
        "torch.cuda.synchronize()\n"
        "ring.drain_ready()\n"
        "assert len(ring.completed_ms) == 16\n"
        "print('RING_OK=1')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and "RING_OK=1" in proc.stdout


def _run_spike_probe(model: str, out_path: Path) -> dict[str, Any]:
    """Execute M0 EngineCore V1 plugin and overhead check across isolated GPU subprocesses."""
    import torch  # type: ignore[import-not-found]
    import vllm  # type: ignore[import-not-found]

    report: dict[str, Any] = {
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "model": model,
        "general_plugins_loaded": False,
        "scheduler_instance_wrapped": False,
        "model_runner_cuda_events_recorded": False,
        "steps_recorded": 0,
        "cuda_event_ring_buffer_ok": False,
        "async_scheduling_supported": False,
        "scheduler_cls_supported": False,
        "baseline_s": None,
        "traced_s": None,
        "overhead_pct": None,
    }

    # Check EngineArgs capabilities without touching CUDA in parent
    try:
        from vllm.engine.arg_utils import EngineArgs  # type: ignore[import-not-found]

        fields = getattr(EngineArgs, "__dataclass_fields__", {})
        report["async_scheduling_supported"] = "async_scheduling" in fields
        report["scheduler_cls_supported"] = "scheduler_cls" in fields
    except Exception:
        pass

    # 1. Subprocess ring-buffer check
    report["cuda_event_ring_buffer_ok"] = _run_ring_buffer_subprocess()

    # 2. Isolated baseline throughput measurement (child process releases all VRAM on exit)
    base_code = (
        "import time; from vllm import LLM, SamplingParams\n"
        f"llm = LLM(model={model!r}, max_model_len=512)\n"
        "params = SamplingParams(ignore_eos=True, max_tokens=32, temperature=0.0)\n"
        "prompts = ['Explain roofline model in one short sentence.'] * 4\n"
        "llm.generate(prompts, params, use_tqdm=False)\n"
        "t0 = time.perf_counter()\n"
        "llm.generate(prompts, params, use_tqdm=False)\n"
        "print('BASE_S=' + str(round(time.perf_counter() - t0, 4)))\n"
    )
    base_proc = subprocess.run([sys.executable, "-c", base_code], capture_output=True, text=True, check=False)
    baseline_s: float | None = None
    for line in base_proc.stdout.splitlines():
        if line.startswith("BASE_S="):
            baseline_s = float(line.split("=", 1)[1])
            report["baseline_s"] = baseline_s

    # 3. Traced child process with temporary vllm.general_plugins distribution
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        pkg_dir = tmp_dir / "m0_spike_plugin"
        dist_info = tmp_dir / "m0_spike_plugin-0.1.dist-info"
        pkg_dir.mkdir()
        dist_info.mkdir()
        (pkg_dir / "__init__.py").write_text(_PLUGIN_INIT_CODE, encoding="utf-8")
        (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: m0-spike-plugin\nVersion: 0.1\n", encoding="utf-8")
        (dist_info / "entry_points.txt").write_text(
            "[vllm.general_plugins]\nm0_spike = m0_spike_plugin:register_m0_spike_plugin\n",
            encoding="utf-8",
        )
        trace_out = tmp_dir / "steps.jsonl"
        traced_code = (
            "import time; from vllm import LLM, SamplingParams\n"
            f"llm = LLM(model={model!r}, max_model_len=512)\n"
            "params = SamplingParams(ignore_eos=True, max_tokens=32, temperature=0.0)\n"
            "prompts = ['Explain roofline model in one short sentence.'] * 4\n"
            "llm.generate(prompts, params, use_tqdm=False)\n"
            "t0 = time.perf_counter()\n"
            "llm.generate(prompts, params, use_tqdm=False)\n"
            "print('TRACED_S=' + str(round(time.perf_counter() - t0, 4)))\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{tmp_dir}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
        env["VLLM_LAB_M0_TRACE_OUT"] = str(trace_out)

        proc = subprocess.run([sys.executable, "-c", traced_code], env=env, capture_output=True, text=True, check=False)
        if trace_out.exists():
            lines = [ln for ln in trace_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            report["general_plugins_loaded"] = True
            report["scheduler_instance_wrapped"] = any("schedule_cpu_ms" in ln for ln in lines)
            report["model_runner_cuda_events_recorded"] = any("gpu_forward_ms" in ln for ln in lines)
            report["steps_recorded"] = sum(1 for ln in lines if "schedule_cpu_ms" in ln)
        for line in proc.stdout.splitlines():
            if line.startswith("TRACED_S="):
                traced_s = float(line.split("=", 1)[1])
                report["traced_s"] = traced_s
                if baseline_s and baseline_s > 0:
                    report["overhead_pct"] = round(((traced_s - baseline_s) / baseline_s) * 100.0, 2)
        if proc.returncode != 0:
            report["child_stderr"] = proc.stderr[-500:]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Milestone M0 EngineCore V1 spike")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--out", type=Path, default=Path("results/M0/spike_report.json"))
    args = parser.parse_args()

    rep = _run_spike_probe(args.model, args.out)
    print(json.dumps(rep, indent=2))
    return 0 if rep["scheduler_instance_wrapped"] and rep["cuda_event_ring_buffer_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
