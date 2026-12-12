#!/usr/bin/env bash
set -euo pipefail

# Unattended Sprint 01 batch runner on Vast.ai RTX 3090 (24GB)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

RESULTS_DIR="${RESULTS_DIR:-results}"
CAL_FILE="${RESULTS_DIR}/0.1/calibration.json"
PROBE_FILE="${RESULTS_DIR}/0.2/capabilities.json"

python3 -m pip install -e ".[dev]"

echo "[0/5] CPU Preflight — Running Unit Tests"
python3 -m pytest -v

echo "[1/5] Experiment 0.2 — Environment & Profiler Capability Probe"
python3 -m lab.cli probe --out "${PROBE_FILE}"

echo "[2/5] Milestone M0 — EngineCore V1 Plugin & Zero-Sync CUDA Event Spike"
python3 scripts/m0_enginecore_spike.py --out "${RESULTS_DIR}/M0/spike_report.json" \
  || echo "[WARN] M0 spike exited non-zero ($?); continuing calibration and B1."

echo "[3/5] Experiment 0.1 — Sustained Hardware Roofline Calibration"
python3 -m lab.cli calibrate --out "${CAL_FILE}" --sustained-seconds 3.0

echo "[4/5] Experiment B1 — Single-Stream Decode Ceiling (Offline + Resume)"
python3 -m lab.cli run experiments/B1_single_stream_decode.yaml --results-dir "${RESULTS_DIR}"

echo "[5/5] Generating Predict-vs-Measured Report (reports/B1.md)"
python3 -m lab.cli report experiments/B1_single_stream_decode.yaml \
  --results-dir "${RESULTS_DIR}" \
  --calibration "${CAL_FILE}" \
  --out reports/B1.md

echo "Sprint 01 batch completed cleanly."
