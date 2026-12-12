"""Declarative YAML experiment specification and deterministic sweep expander."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
import yaml


class WorkloadSpec(BaseModel):
    """Workload parameters for offline or online execution."""

    model_config = ConfigDict(extra="forbid")

    dataset: str = "synthetic"
    prompt_len: int = Field(default=128, ge=1)
    output_len: int = Field(default=128, ge=1)
    num_requests: int = Field(default=1, ge=1)
    concurrency: int = Field(default=1, ge=1)
    arrival_mode: Literal["closed_loop", "poisson", "offline_batch"] = "offline_batch"
    prefix_share_ratio: float = Field(default=0.0, ge=0.0, le=1.0)


class CollectorToggles(BaseModel):
    """Collector switches attached to an experiment run."""

    model_config = ConfigDict(extra="forbid")

    client: bool = True
    server_metrics: bool = False
    step_trace: bool = False
    gpu_nvml: bool = True
    profiler: Literal["none", "nsys", "ncu", "torch"] = "none"


class PredictionRef(BaseModel):
    """Reference to analytical prediction function and extra keyword parameters."""

    model_config = ConfigDict(extra="forbid")

    fn: str = "predict_decode_step_ms"
    params: dict[str, Any] = Field(default_factory=dict)


class ExperimentSpec(BaseModel):
    """Validated declarative experiment specification loaded from YAML."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    mode: Literal["offline", "online"]
    model: str = Field(min_length=1)
    engine_args: dict[str, Any] = Field(default_factory=dict)
    sweep: dict[str, list[Any]] = Field(default_factory=dict)
    workload: WorkloadSpec = Field(default_factory=WorkloadSpec)
    repeats: int = Field(default=1, ge=1)
    warmup: int = Field(default=0, ge=0)
    collectors: CollectorToggles = Field(default_factory=CollectorToggles)
    prediction: PredictionRef = Field(default_factory=PredictionRef)


@dataclass(frozen=True)
class SweepPoint:
    """Single materialized sweep configuration ready for execution."""

    run_id: str
    index: int
    params: dict[str, Any]
    merged_engine_args: dict[str, Any]
    merged_workload: WorkloadSpec
    model: str


def load_spec(path: Path) -> ExperimentSpec:
    """Load and validate an experiment specification YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Experiment spec at {path} must decode to a mapping")
    return ExperimentSpec.model_validate(raw)


def _make_run_id(index: int, config_payload: dict[str, Any]) -> str:
    payload = json.dumps(config_payload, sort_keys=True, default=str)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    return f"p{index:02d}_{digest}"


def expand_sweep(spec: ExperimentSpec) -> list[SweepPoint]:
    """Expand `spec.sweep` into deterministic Cartesian `SweepPoint` entries."""
    if not spec.sweep:
        effective = {
            "model": spec.model,
            "engine_args": dict(spec.engine_args),
            "workload": spec.workload.model_dump(),
        }
        return [
            SweepPoint(
                run_id=_make_run_id(0, effective),
                index=0,
                params={},
                merged_engine_args=dict(spec.engine_args),
                merged_workload=spec.workload.model_copy(deep=True),
                model=spec.model,
            )
        ]

    for key, values in spec.sweep.items():
        if not values:
            raise ValueError(f"Sweep axis '{key}' must contain at least one value")

    keys = list(spec.sweep.keys())
    value_lists = [spec.sweep[k] for k in keys]
    points: list[SweepPoint] = []

    for index, combo in enumerate(itertools.product(*value_lists)):
        params = dict(zip(keys, combo))
        model = spec.model
        engine_args = dict(spec.engine_args)
        workload_data = spec.workload.model_dump()

        for key, value in params.items():
            if key == "model":
                model = str(value)
            elif key.startswith("workload."):
                field = key.split(".", 1)[1]
                workload_data[field] = value
            elif key.startswith("engine_args."):
                field = key.split(".", 1)[1]
                engine_args[field] = value
            else:
                engine_args[key] = value

        merged_workload = WorkloadSpec.model_validate(workload_data)
        effective = {
            "model": model,
            "engine_args": engine_args,
            "workload": merged_workload.model_dump(),
        }
        points.append(
            SweepPoint(
                run_id=_make_run_id(index, effective),
                index=index,
                params=params,
                merged_engine_args=engine_args,
                merged_workload=merged_workload,
                model=model,
            )
        )

    return points
