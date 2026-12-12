from pathlib import Path
import pytest
from pydantic import ValidationError
from lab import ClockAnchor
from lab.spec import expand_sweep, load_spec


def test_load_and_expand_cartesian_sweep(tmp_path: Path) -> None:
    yaml_file = tmp_path / "b1.yaml"
    yaml_file.write_text(
        """
id: B1
question: "Single-stream decode ceiling?"
hypothesis: "TPOT scales with weights + KV bytes over measured VRAM BW"
mode: offline
model: Qwen/Qwen2.5-7B-Instruct
engine_args:
  max_model_len: 2048
  max_num_seqs: 16
  gpu_memory_utilization: 0.9
sweep:
  model:
    - Qwen/Qwen2.5-7B-Instruct
    - Qwen/Qwen2.5-7B-Instruct-AWQ
  workload.prompt_len:
    - 128
    - 1024
workload:
  dataset: synthetic
  prompt_len: 128
  output_len: 128
  num_requests: 4
  concurrency: 1
repeats: 3
warmup: 1
collectors:
  gpu_nvml: true
  step_trace: false
prediction:
  fn: predict_decode_step_ms
  params: {}
""",
        encoding="utf-8",
    )
    spec = load_spec(yaml_file)
    points = expand_sweep(spec)
    assert len(points) == 4
    assert points[0].model == "Qwen/Qwen2.5-7B-Instruct"
    assert points[0].merged_workload.prompt_len == 128
    assert points[3].model == "Qwen/Qwen2.5-7B-Instruct-AWQ"
    assert points[3].merged_workload.prompt_len == 1024
    assert len({p.run_id for p in points}) == 4


def test_rejects_unknown_mode_and_empty_repeats(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "id: X\nquestion: q\nhypothesis: h\nmode: cluster\nmodel: m\nrepeats: 0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_spec(bad)


def test_clock_anchor_captures_positive_nanoseconds() -> None:
    anchor = ClockAnchor.capture()
    assert anchor.mono_origin_ns > 0
    assert anchor.wall_origin_unix_ns > 1_700_000_000_000_000_000


def test_unswept_engine_args_change_produces_distinct_run_id(tmp_path: Path) -> None:
    base_yaml = """
id: B1
question: q
hypothesis: h
mode: offline
model: Qwen/Qwen2.5-7B-Instruct
engine_args:
  max_model_len: {max_len}
workload:
  prompt_len: 128
  output_len: 128
"""
    p1 = tmp_path / "a.yaml"
    p2 = tmp_path / "b.yaml"
    p1.write_text(base_yaml.format(max_len=2048), encoding="utf-8")
    p2.write_text(base_yaml.format(max_len=4096), encoding="utf-8")
    id1 = expand_sweep(load_spec(p1))[0].run_id
    id2 = expand_sweep(load_spec(p2))[0].run_id
    assert id1 != id2
