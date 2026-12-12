# vllm-lab

Empirical performance laboratory and internals testbed for **vLLM (V1 EngineCore)** on single-GPU hardware (NVIDIA RTX 3090, Ampere SM86): predict via hardware-calibrated analytical models, run controlled 4-tier instrumented experiments, explain discrepancies from step-level and GPU telemetry, and evaluate custom kernels and schedulers.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run offline CPU unit tests
pytest -v

# Validate an experiment spec
python -m lab.cli validate experiments/B1_single_stream_decode.yaml
```

On a Vast.ai RTX 3090 instance, run the unattended Sprint 01 pipeline (M0 spike, `0.2`, `0.1`, `B1`, and `reports/B1.md`):

```bash
bash scripts/vastai_run_sprint01.sh
```

- **Documentation Index:** [docs/README.md](./docs/README.md)
- **System Architecture:** [docs/architecture.md](./docs/architecture.md)
