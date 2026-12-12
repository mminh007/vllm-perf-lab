# Architecture — `vllm-lab`

> **Living Architecture Document** — Last Updated: `2026-12-11`  
> High-level overview of system boundaries, module responsibilities, 4-tier evidence collection flow, and key runtime contracts for empirical vLLM V1 performance analysis and internals research.

---

## 1. System Context & Boundaries

```mermaid
flowchart LR
    Spec["YAML Experiment Spec"] --> Runner["lab.runner"]
    Runner -->|Offline Mode| OffEng["In-Process vLLM V1 Engine"]
    Runner -->|Online Mode| SrvEng["vllm serve + Load Generator"]
    OffEng --> Col["4-Tier Collectors (Client / Server / Step / GPU)"]
    SrvEng --> Col
    Col --> Store["Parquet Store + env.json"]
    Store --> Ana["Prediction vs. Measured Analyzer"]
    Ana --> Rep["Published Markdown Reports (reports/)"]
```

| Boundary / Interface | Direction | Contract / Protocol |
|---|---|---|
| Experiment Spec (`experiments/*.yaml`) | Inbound | Declarative YAML (baseline config, sweep axes, workload, analytical predictor) |
| vLLM V1 EngineCore Hook | Internal | `vllm.general_plugins` instance wrapper + non-blocking CUDA Event ring buffer |
| Hardware & Server Telemetry | Inbound | NVML/DCGM polling (`~10 Hz`), Prometheus `/metrics`, optional `nsys` / `ncu` |
| Published Reports (`reports/*.md`) | Outbound | Reproducible Markdown + charts comparing hardware-calibrated predictions vs. measurements |

---

## 2. Module & Directory Map

| Path | Responsibility | Key Entrypoints |
|---|---|---|
| `lab/` | Core Python package: spec schema, runner, 4-tier collectors, prediction formulas, analysis | _TBD (Milestone M1)_ |
| `experiments/` | Declarative YAML experiment definitions (Groups 0, A, B, C, D, E) | _TBD (Milestone M1)_ |
| `reports/` | Public experiment reports (`Question -> Prediction -> Result -> Explanation`) | _TBD_ |
| `results/` | Raw per-run Parquet tables, `env.json`, and Nsight profiles (gitignored) | _N/A_ |
| `scripts/` | Vast.ai RTX 3090 bootstrap, M0 capability spike, and sync helpers | _TBD (Milestone M0)_ |
| `tests/` | Automated unit tests for analytical models, spec validation, and trace schemas | _TBD_ |
| `docs/` | Public architecture and project design specifications | `docs/README.md`, `docs/architecture.md` |

---

## 3. Core Data & Execution Flow

1. **Calibration & Fingerprinting:** Capture GPU/PCIe/driver/clock fingerprint (`env.json`) and calibrate sustained RTX 3090 memory bandwidth, FP16 (FP32-acc) TFLOPS, and PCIe H2D/D2H bandwidth (Experiment `0.1`).
2. **Controlled Sweep Execution:** For each sweep point, run warm-up and `N` repeats in either `offline` (`LLM`) or `online` (`vllm serve` + `vllm bench serve` / custom thin driver) mode while flagging throttling or OOM events.
3. **4-Tier Synchronized Collection:** Collect per-request latencies, `/metrics` counters, EngineCore per-step token composition & non-blocking CUDA Event forward timings (`steps.parquet`), and NVML/DCGM telemetry on a shared monotonic timeline.
4. **Analytical Reconciliation:** Compare measured outputs against hardware-calibrated roofline/memory formulas and explain residuals using step-level and GPU-level evidence.

---

## 4. Key Architectural Decisions & Contracts

- **Zero-Blocking GPU Step Timing:** Never call `torch.cuda.synchronize()` on the measurement path; record `torch.cuda.Event(enable_timing=True)` pairs into a ring buffer and query `elapsed_time()` lazily once `end_ev.query()` is complete.
- **Composable EngineCore Hooking:** Wrap the live scheduler instance via `vllm.general_plugins` rather than monkeypatching the base `Scheduler` class so custom Project 2 scheduler subclasses remain observable under the exact same `steps.parquet` schema.
- **Ampere SM86 Calibration Discipline:** Use sustained FP16 Tensor Core throughput with **FP32 accumulation** (~62-67 TFLOPS measured vs. 71 TFLOPS spec) as the predictor baseline for vLLM kernels on RTX 3090.

---

## 5. Build, Test & Verification

- **Run test suite:** `pytest`
- **Build / lint:** _TBD_
