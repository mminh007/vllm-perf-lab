"""Hardware-calibrated analytical prediction models for vLLM V1 on single-GPU hardware."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class HardwareCalibration:
    """Measured sustained hardware metrics from Experiment 0.1."""

    vram_total_bytes: int
    vram_bw_gbs: float
    fp16_fp32acc_tflops: float
    fp16_fp16acc_tflops: float
    pcie_h2d_pinned_gbs: float
    pcie_d2h_pinned_gbs: float
    pcie_h2d_pageable_gbs: float

    @property
    def ridge_point_flops_per_byte(self) -> float:
        """Roofline ridge point using FP32-accumulate FP16 Tensor Core throughput."""
        if self.vram_bw_gbs <= 0:
            raise ValueError("vram_bw_gbs must be positive")
        return (self.fp16_fp32acc_tflops * 1000.0) / self.vram_bw_gbs

    def to_json(self, path: Path) -> None:
        """Persist calibration measurements to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "HardwareCalibration":
        """Load calibration measurements from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


@dataclass(frozen=True)
class ModelArch:
    """Minimal transformer architecture parameters required for roofline and KV sizing."""

    name: str
    n_params: int
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    weight_bytes_per_param: float
    kv_dtype_bytes: int = 2

    @property
    def weight_bytes(self) -> int:
        """Estimated resident model weight footprint in bytes."""
        return int(self.n_params * self.weight_bytes_per_param)


PRESET_MODELS: dict[str, ModelArch] = {
    "Qwen/Qwen2.5-7B-Instruct": ModelArch(
        name="Qwen/Qwen2.5-7B-Instruct",
        n_params=7_615_616_512,
        n_layers=28,
        d_model=3584,
        n_heads=28,
        n_kv_heads=4,
        head_dim=128,
        weight_bytes_per_param=2.0,
    ),
    "Qwen/Qwen2.5-7B-Instruct-AWQ": ModelArch(
        name="Qwen/Qwen2.5-7B-Instruct-AWQ",
        n_params=7_615_616_512,
        n_layers=28,
        d_model=3584,
        n_heads=28,
        n_kv_heads=4,
        head_dim=128,
        # Unquantized embeddings/lm_head (~1.09B FP16) + INT4 linear layers (~0.5B/param + scales)
        weight_bytes_per_param=0.72,
    ),
    "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4": ModelArch(
        name="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
        n_params=7_615_616_512,
        n_layers=28,
        d_model=3584,
        n_heads=28,
        n_kv_heads=4,
        head_dim=128,
        weight_bytes_per_param=0.72,
    ),
    "Qwen/Qwen2.5-1.5B-Instruct": ModelArch(
        name="Qwen/Qwen2.5-1.5B-Instruct",
        n_params=1_543_714_304,
        n_layers=28,
        d_model=1536,
        n_heads=12,
        n_kv_heads=2,
        head_dim=128,
        weight_bytes_per_param=2.0,
    ),
}


@dataclass(frozen=True)
class KvCapacityPrediction:
    """Predicted KV cache pool capacity and concurrency limit before preemption."""

    kv_bytes_per_token: int
    available_kv_bytes: int
    num_kv_blocks: int
    total_kv_tokens: int
    max_concurrency_before_preemption: int


@dataclass(frozen=True)
class DecodePrediction:
    """Predicted decode step timing and roofline classification."""

    step_time_ms: float
    memory_bound_ms: float
    compute_bound_ms: float
    bytes_moved: int
    flops: int
    arithmetic_intensity: float
    is_compute_bound: bool
    achieved_bw_gbs: float


def kv_bytes_per_token(arch: ModelArch) -> int:
    """Return KV cache memory footprint in bytes per cached token (2 for K and V)."""
    return 2 * arch.n_layers * arch.n_kv_heads * arch.head_dim * arch.kv_dtype_bytes


def predict_kv_capacity(
    arch: ModelArch,
    hw: HardwareCalibration,
    gpu_mem_util: float,
    activation_bytes: int,
    cuda_graph_bytes: int,
    runtime_overhead_bytes: int,
    block_size: int = 16,
    tokens_per_seq: int = 2048,
) -> KvCapacityPrediction:
    """Predict available KV cache blocks and concurrent sequences before preemption."""
    if block_size <= 0 or tokens_per_seq <= 0:
        raise ValueError("block_size and tokens_per_seq must be positive")
    per_tok = kv_bytes_per_token(arch)
    budget = int(hw.vram_total_bytes * gpu_mem_util)
    available = max(
        0,
        budget - arch.weight_bytes - activation_bytes - cuda_graph_bytes - runtime_overhead_bytes,
    )
    block_bytes = block_size * per_tok
    num_blocks = available // block_bytes
    total_tokens = num_blocks * block_size
    max_conc = total_tokens // tokens_per_seq
    return KvCapacityPrediction(
        kv_bytes_per_token=per_tok,
        available_kv_bytes=available,
        num_kv_blocks=num_blocks,
        total_kv_tokens=total_tokens,
        max_concurrency_before_preemption=max_conc,
    )


def predict_decode_step_ms(
    arch: ModelArch,
    hw: HardwareCalibration,
    context_lens: list[int],
) -> DecodePrediction:
    """Predict single decode step latency and roofline regime for a batch of active contexts."""
    if not context_lens:
        raise ValueError("context_lens must not be empty")
    batch_size = len(context_lens)
    total_ctx = sum(context_lens)
    per_tok = kv_bytes_per_token(arch)

    bytes_moved = arch.weight_bytes + total_ctx * per_tok
    # 2 FLOPs/param per token in linear layers + attention Q*K^T & probs*V (2 * 2 * d_attn * ctx)
    flops = 2 * batch_size * arch.n_params + 4 * arch.n_layers * arch.n_heads * arch.head_dim * total_ctx
    ai = flops / bytes_moved

    mem_ms = (bytes_moved / (hw.vram_bw_gbs * 1e9)) * 1000.0
    compute_ms = (flops / (hw.fp16_fp32acc_tflops * 1e12)) * 1000.0
    step_ms = max(mem_ms, compute_ms)
    achieved_bw = (bytes_moved / (step_ms / 1000.0)) / 1e9
    return DecodePrediction(
        step_time_ms=step_ms,
        memory_bound_ms=mem_ms,
        compute_bound_ms=compute_ms,
        bytes_moved=bytes_moved,
        flops=flops,
        arithmetic_intensity=ai,
        is_compute_bound=ai >= hw.ridge_point_flops_per_byte,
        achieved_bw_gbs=achieved_bw,
    )


def predict_prefill_ms(
    arch: ModelArch,
    hw: HardwareCalibration,
    prompt_len: int,
) -> float:
    """Predict compute-bound prefill latency using calibrated FP32-accumulate TFLOPS."""
    if prompt_len <= 0:
        raise ValueError("prompt_len must be positive")
    linear_flops = 2 * arch.n_params * prompt_len
    # Causal self-attention: 0.5 * 4 * n_layers * n_heads * head_dim * L^2
    attn_flops = 2 * arch.n_layers * arch.n_heads * arch.head_dim * (prompt_len ** 2)
    total_flops = linear_flops + attn_flops
    return (total_flops / (hw.fp16_fp32acc_tflops * 1e12)) * 1000.0


def predict_spec_tokens_per_step(alpha: float, k: int) -> float:
    """Return expected accepted tokens per step given acceptance probability `alpha` and `k` drafts."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0.0, 1.0]")
    if k < 0:
        raise ValueError("k must be non-negative")
    if alpha == 1.0:
        return float(k + 1)
    return (1.0 - (alpha ** (k + 1))) / (1.0 - alpha)


def predict_pcie_transfer_ms(
    num_bytes: int,
    hw: HardwareCalibration,
    direction: Literal["h2d", "d2h"] = "h2d",
    pinned: bool = True,
) -> float:
    """Predict host-device PCIe transfer duration in milliseconds."""
    if num_bytes < 0:
        raise ValueError("num_bytes must be non-negative")
    if direction == "h2d":
        bw = hw.pcie_h2d_pinned_gbs if pinned else hw.pcie_h2d_pageable_gbs
    else:
        bw = hw.pcie_d2h_pinned_gbs if pinned else hw.pcie_h2d_pageable_gbs
    if bw <= 0:
        raise ValueError("PCIe bandwidth must be positive")
    return (num_bytes / (bw * 1e9)) * 1000.0


def predict_sleep_wakeup_ms(
    arch: ModelArch,
    hw: HardwareCalibration,
    level: Literal[1, 2],
    disk_read_gbs: float = 2.0,
) -> float:
    """Predict lower-bound wake-up time for vLLM sleep mode level 1 (RAM->GPU) or level 2 (disk->GPU)."""
    if level == 1:
        return predict_pcie_transfer_ms(arch.weight_bytes, hw, direction="h2d", pinned=True)
    if disk_read_gbs <= 0:
        raise ValueError("disk_read_gbs must be positive")
    disk_ms = (arch.weight_bytes / (disk_read_gbs * 1e9)) * 1000.0
    pcie_ms = predict_pcie_transfer_ms(arch.weight_bytes, hw, direction="h2d", pinned=True)
    return max(disk_ms, pcie_ms)
