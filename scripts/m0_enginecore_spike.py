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
import time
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
            # Drop oldest unqueried entry instead of calling synchronize().
            self._pending.popleft()
        return drained


_PLUGIN_INIT_CODE = '''
import json
import os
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

    orig_init = EngineCore.__init__

    def wrapped_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        scheduler = getattr(self, "scheduler", None)
        if scheduler is not None and not getattr(scheduler, "_m0_wrapped", False):
            orig_schedule = scheduler.schedule
            step_counter = {"n": 0}
            def wrapped_schedule(*s_args, **s_kwargs):
                t0 = time.perf_counter_ns()
                res = orig_schedule(*s_args, **s_kwargs)
                dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                step_counter["n"] += 1
                with open(trace_file, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step": step_counter["n"], "schedule_cpu_ms": round(dt_ms, 4)}) + "\\n")
                return res
            scheduler.schedule = wrapped_schedule
            scheduler._m0_wrapped = True

    EngineCore.__init__ = wrapped_init
    EngineCore._m0_spike_patched = True
'''


def _run_spike_probe(model: str, out_path: Path) -> dict[str, Any]:
    """Execute M0 EngineCore V1 plugin and overhead check on a live GPU."""
    import torch  # type: ignore[import-not-found]
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

    report: dict[str, Any] = {
        "vllm_version": __import__("vllm").__version__,
        "torch_version": torch.__version__,
        "model": model,
        "general_plugins_loaded": False,
        "scheduler_instance_wrapped": False,
        "steps_recorded": 0,
        "cuda_event_ring_buffer_ok": False,
        "baseline_s": None,
        "traced_s": None,
        "overhead_pct": None,
    }

    # 1. Verify CudaEventRingBuffer works without torch.cuda.synchronize inside step loop
    ring = CudaEventRingBuffer(capacity=32)
    a = torch.randn((1024, 1024), dtype=torch.float16, device="cuda:0")
    for step_idx in range(16):
        ring.record_pair(step_idx, lambda: torch.matmul(a, a))
    torch.cuda.synchronize()
    ring.drain_ready()
    report["cuda_event_ring_buffer_ok"] = len(ring.completed_ms) == 16

    # 2. Measure baseline throughput without plugin trace
    prompts = ["Explain roofline model in one short sentence."] * 4
    params = SamplingParams(ignore_eos=True, max_tokens=32, temperature=0.0)

    t0 = time.perf_counter()
    llm_base = LLM(model=model, max_model_len=512, enforce_eager=False)
    llm_base.generate(prompts, params, use_tqdm=False)
    t_base_start = time.perf_counter()
    llm_base.generate(prompts, params, use_tqdm=False)
    baseline_s = time.perf_counter() - t_base_start
    report["baseline_s"] = round(baseline_s, 4)
    del llm_base
    torch.cuda.empty_cache()

    # 3. Install temporary entry-point distribution and launch child process to test EngineCore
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
        child_code = (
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

        proc = subprocess.run([sys.executable, "-c", child_code], env=env, capture_output=True, text=True, check=False)
        if trace_out.exists():
            lines = [ln for ln in trace_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            report["general_plugins_loaded"] = True
            report["scheduler_instance_wrapped"] = any("schedule_cpu_ms" in ln for ln in lines)
            report["steps_recorded"] = len(lines)
        for line in proc.stdout.splitlines():
            if line.startswith("TRACED_S="):
                traced_s = float(line.split("=", 1)[1])
                report["traced_s"] = traced_s
                if baseline_s > 0:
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
