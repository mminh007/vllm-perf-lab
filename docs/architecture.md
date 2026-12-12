# Architecture — `vllm-lab`

> **Living Architecture Document** — Last Updated: `2026-12-12`  
> High-level overview of system boundaries, module responsibilities, 4-tier evidence collection flow, and key runtime contracts for empirical vLLM V1 performance analysis and internals research.

---

## 1. System Context & Boundaries

```mermaid
flowchart LR
    Spec["YAML Experiment Spec"] --> Runner["lab.runners.offline"]
    Runner -->|Isolated Child Process| OffEng["In-Process vLLM V1 Engine"]
    OffEng --> Col["Collectors (Client Requests + 10 Hz NVML)"]
    Col --> Store["Parquet Store + env.json + status.json"]
    Store --> Ana["lab.report (Predict vs. Measured)"]
    Cal["0.1 Calibration JSON"] --> Ana
    Ana --> Rep["Published Markdown Reports (reports/)"]
```

| Boundary / Interface | Direction | Contract / Protocol |
|---|---|---|
| Experiment Spec (`experiments/*.yaml`) | Inbound | Pydantic-validated `ExperimentSpec` + Cartesian `expand_sweep` |
| Hardware Calibration (`results/0.1/calibration.json`) | Internal | Sustained VRAM BW, FP32-acc & FP16-acc GEMM TFLOPS, PCIe pinned/pageable BW |
| GPU & Host Telemetry | Inbound | `EnvFingerprint` + 10 Hz `NvmlPoller` (`nvml.gpu_parquet`) on shared `ClockAnchor` |
| Subprocess Worker Boundary | Internal | Fresh child `python -m lab.runners.offline --worker-payload` isolating CUDA OOMs |
| Published Reports (`reports/*.md`) | Outbound | 7-section Predict-vs-Measured Markdown + optional Matplotlib PNG figures |

---

## 2. Module & Directory Map

| Path | Responsibility | Key Entrypoints |
|---|---|---|
| `lab/__init__.py` | Package version & shared `ClockAnchor` monotonic origin | `ClockAnchor.capture()` |
| `lab/spec.py` | Declarative YAML schema & deterministic sweep expansion | `load_spec()`, `expand_sweep()` |
| `lab/prediction.py` | Hardware-calibrated analytical roofline & KV capacity models | `predict_decode_step_ms()`, `predict_kv_capacity()`, `predict_prefill_ms()` |
| `lab/env_fingerprint.py` | Host/GPU/PCIe fingerprinter & NVML throttle bitmask classifier | `collect_env_fingerprint()`, `decode_throttle_reasons()` |
| `lab/collectors/gpu_nvml.py` | 10 Hz background NVML telemetry poller | `NvmlPoller` |
| `lab/store.py` | Typed PyArrow Parquet storage & crash/OOM-safe resume gate | `RunStore` |
| `lab/runners/offline.py` | Subprocess-isolated offline vLLM sweep runner | `run_offline_experiment()` |
| `lab/calibration.py` | Exp `0.1` sustained GPU benchmarks & Exp `0.2` capability probe | `run_hardware_calibration()`, `probe_capabilities()` |
| `lab/report.py` | 7-section Predict-vs-Measured Markdown & chart generator | `generate_experiment_report()` |
| `lab/cli.py` | Unified CLI (`validate`, `run`, `calibrate`, `probe`, `report`) | `python -m lab.cli` / `vllm-lab` |
| `experiments/` | Declarative YAML specs (`0.1`, `0.2`, `B1`) | `experiments/B1_single_stream_decode.yaml` |
| `scripts/` | M0 EngineCore V1 spike & Vast.ai Sprint 01 batch runner | `scripts/m0_enginecore_spike.py`, `scripts/vastai_run_sprint01.sh` |
| `tests/` | CPU-safe unit & regression tests across all modules | `pytest -v` |
| `docs/` | Public architecture and documentation index | `docs/README.md`, `docs/architecture.md` |

---

## 3. Core Data & Execution Flow

1. **Calibration & Fingerprinting:** Capture GPU/PCIe/driver/clock fingerprint (`env.json`) and calibrate sustained RTX 3090 memory bandwidth, FP16 (FP32-acc) TFLOPS, and PCIe H2D/D2H bandwidth (`lab.cli calibrate`).
2. **Controlled Offline Sweep Execution:** Expand YAML axes into `SweepPoint`s, skip valid `"ok"` or terminal `"oom"` runs when resuming, and execute each point in a fresh subprocess while polling NVML at 10 Hz.
3. **Anomaly Isolation:** Any CUDA OOM yields `status="oom"` and continues the sweep; any hardware thermal/power throttle bitmask invalidates the run (`status="throttled"`).
4. **Analytical Reconciliation:** `lab.cli report` reads `requests.parquet`, `gpu.parquet`, and `calibration.json` to compare measured median/P95 TPOT against hardware-calibrated predictions within the `±20%` target band.

---

## 4. Key Architectural Decisions & Contracts

- **Zero-Blocking GPU Step Timing:** Never call `torch.cuda.synchronize()` on the EngineCore measurement path; record `torch.cuda.Event(enable_timing=True)` pairs into a ring buffer (`scripts/m0_enginecore_spike.py`) and query `elapsed_time()` lazily via `end_ev.query()`.
- **Subprocess Sweep Isolation:** Each offline `SweepPoint` runs in a fresh child process so CUDA OOMs or driver states never leak across configurations.
- **Ampere SM86 Calibration Discipline:** Use sustained FP16 Tensor Core throughput with **FP32 accumulation** as the predictor baseline for vLLM kernels on RTX 3090.

---

## 5. Build, Test & Verification

- **Run test suite:** `pytest -v`
- **Validate specs:** `python -m lab.cli validate experiments/B1_single_stream_decode.yaml`
