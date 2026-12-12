"""Parquet and JSON run artifact storage with crash/OOM-safe resume validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq

from lab.collectors.gpu_nvml import NvmlSample
from lab.env_fingerprint import EnvFingerprint
from lab.spec import SweepPoint

REQUESTS_SCHEMA = pa.schema(
    [
        pa.field("request_id", pa.string()),
        pa.field("repeat_idx", pa.int64()),
        pa.field("prompt_tokens", pa.int64()),
        pa.field("output_tokens", pa.int64()),
        pa.field("start_mono_ns", pa.int64()),
        pa.field("first_token_mono_ns", pa.int64()),
        pa.field("end_mono_ns", pa.int64()),
        pa.field("ttft_ms", pa.float64()),
        pa.field("tpot_ms", pa.float64()),
        pa.field("e2e_ms", pa.float64()),
    ]
)

GPU_SCHEMA = pa.schema(
    [
        pa.field("mono_ns", pa.int64()),
        pa.field("sm_util_pct", pa.int64()),
        pa.field("mem_util_pct", pa.int64()),
        pa.field("vram_used_bytes", pa.int64()),
        pa.field("sm_clock_mhz", pa.int64()),
        pa.field("mem_clock_mhz", pa.int64()),
        pa.field("power_w", pa.float64()),
        pa.field("temp_c", pa.int64()),
        pa.field("throttle_bitmask", pa.int64()),
        pa.field("hardware_throttled", pa.bool_()),
        pa.field("pcie_tx_kbs", pa.int64()),
        pa.field("pcie_rx_kbs", pa.int64()),
        pa.field("pcie_gen_current", pa.int64()),
        pa.field("pcie_width_current", pa.int64()),
    ]
)


@dataclass(frozen=True)
class RequestRecord:
    """Per-request client timing measurement aligned with the shared monotonic clock."""

    request_id: str
    repeat_idx: int
    prompt_tokens: int
    output_tokens: int
    start_mono_ns: int
    first_token_mono_ns: int
    end_mono_ns: int
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float


@dataclass(frozen=True)
class RunStatus:
    """Validity and terminal outcome metadata for one sweep point execution."""

    run_id: str
    status: Literal["ok", "oom", "throttled", "error"]
    valid: bool
    throttled: bool
    error_message: str | None
    repeats_completed: int


def _table_from_dataclasses(rows: list[object], schema: pa.Schema) -> pa.Table:
    if not rows:
        columns = {field.name: pa.array([], type=field.type) for field in schema}
        return pa.table(columns, schema=schema)
    dicts = [asdict(r) for r in rows]  # type: ignore[arg-type]
    return pa.Table.from_pylist(dicts, schema=schema)


class RunStore:
    """Manages `results/<exp_id>/<run_id>/` directories and Parquet/JSON artifacts."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)

    def run_dir(self, exp_id: str, run_id: str) -> Path:
        """Return target directory path for a specific experiment sweep point."""
        return self.base_dir / exp_id / run_id

    def read_status(self, run_dir: Path) -> RunStatus:
        """Parse `status.json` from a run directory."""
        data = json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))
        return RunStatus(**data)

    def read_requests_table(self, run_dir: Path) -> pa.Table:
        """Read `requests.parquet` from a run directory."""
        return pq.read_table(Path(run_dir) / "requests.parquet")

    def read_gpu_table(self, run_dir: Path) -> pa.Table:
        """Read `gpu.parquet` from a run directory."""
        return pq.read_table(Path(run_dir) / "gpu.parquet")

    def should_skip_on_resume(self, exp_id: str, run_id: str) -> bool:
        """Skip only complete valid `'ok'` runs or terminal `'oom'` boundary points."""
        target = self.run_dir(exp_id, run_id)
        status_file = target / "status.json"
        if not status_file.exists():
            return False
        try:
            status = self.read_status(target)
        except Exception:
            return False

        if status.status == "oom":
            return True
        if status.status == "ok" and status.valid and not status.throttled:
            return (target / "requests.parquet").exists() and (target / "gpu.parquet").exists()
        return False

    def write_run(
        self,
        spec_yaml_text: str,
        exp_id: str,
        point: SweepPoint,
        env: EnvFingerprint,
        requests: list[RequestRecord],
        gpu_samples: list[NvmlSample],
        status: RunStatus,
    ) -> Path:
        """Write spec copy, env fingerprint, point metadata, Parquet tables, and `status.json`."""
        target = self.run_dir(exp_id, point.run_id)
        target.mkdir(parents=True, exist_ok=True)
        status_path = target / "status.json"
        if status_path.exists():
            status_path.unlink()

        (target / "spec.yaml").write_text(spec_yaml_text, encoding="utf-8")
        (target / "env.json").write_text(json.dumps(env.to_dict(), indent=2), encoding="utf-8")
        point_payload = {
            "run_id": point.run_id,
            "index": point.index,
            "model": point.model,
            "params": point.params,
            "merged_engine_args": point.merged_engine_args,
            "merged_workload": point.merged_workload.model_dump(),
        }
        (target / "point.json").write_text(json.dumps(point_payload, indent=2), encoding="utf-8")

        req_table = _table_from_dataclasses(requests, REQUESTS_SCHEMA)
        pq.write_table(req_table, target / "requests.parquet")

        gpu_table = _table_from_dataclasses(gpu_samples, GPU_SCHEMA)
        pq.write_table(gpu_table, target / "gpu.parquet")

        (target / "status.json").write_text(json.dumps(asdict(status), indent=2), encoding="utf-8")
        return target
