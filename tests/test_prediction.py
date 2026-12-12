import pytest
from lab.prediction import (
    PRESET_MODELS,
    HardwareCalibration,
    kv_bytes_per_token,
    predict_decode_step_ms,
    predict_kv_capacity,
    predict_prefill_ms,
    predict_sleep_wakeup_ms,
    predict_spec_tokens_per_step,
)

RTX3090_CAL = HardwareCalibration(
    vram_total_bytes=24 * 1024**3,
    vram_bw_gbs=860.0,           # sustained measured GB/s (< 936 spec)
    fp16_fp32acc_tflops=65.0,    # sustained FP32-acc (< 71 spec)
    fp16_fp16acc_tflops=128.0,   # sustained FP16-acc (< 142 spec)
    pcie_h2d_pinned_gbs=12.5,
    pcie_d2h_pinned_gbs=12.0,
    pcie_h2d_pageable_gbs=6.0,
)


def test_qwen25_7b_gqa_kv_bytes_uses_n_kv_heads_not_n_heads() -> None:
    # Qwen2.5-7B: 28 layers, n_heads=28, n_kv_heads=4, head_dim=128, FP16 (2B) -> 57,344 B (56 KiB)
    arch = PRESET_MODELS["Qwen/Qwen2.5-7B-Instruct"]
    assert arch.n_heads == 28
    assert arch.n_kv_heads == 4
    assert kv_bytes_per_token(arch) == 2 * 28 * 4 * 128 * 2 == 57_344


def test_decode_prediction_single_stream_and_compute_bound_crossover() -> None:
    awq = PRESET_MODELS["Qwen/Qwen2.5-7B-Instruct-AWQ"]
    single = predict_decode_step_ms(awq, RTX3090_CAL, context_lens=[512])
    assert not single.is_compute_bound
    assert 4.0 < single.step_time_ms < 8.0
    # Batch 64 pushes arithmetic intensity above ridge (~75.6 F/B)
    batched = predict_decode_step_ms(awq, RTX3090_CAL, context_lens=[512] * 64)
    assert batched.arithmetic_intensity > RTX3090_CAL.ridge_point_flops_per_byte
    assert batched.is_compute_bound


def test_prefill_uses_fp32_accumulate_tflops_not_fp16_acc() -> None:
    fp16 = PRESET_MODELS["Qwen/Qwen2.5-7B-Instruct"]
    t_2048 = predict_prefill_ms(fp16, RTX3090_CAL, prompt_len=2048)
    t_4096 = predict_prefill_ms(fp16, RTX3090_CAL, prompt_len=4096)
    # Quadratic attention makes 4096 > 2.0x of 2048
    assert t_4096 > 2.05 * t_2048


def test_kv_capacity_spec_decode_and_sleep_l1_lower_bound() -> None:
    fp16 = PRESET_MODELS["Qwen/Qwen2.5-7B-Instruct"]
    cap = predict_kv_capacity(
        fp16,
        RTX3090_CAL,
        gpu_mem_util=0.90,
        activation_bytes=1 * 1024**3,
        cuda_graph_bytes=1536 * 1024**2,
        runtime_overhead_bytes=800 * 1024**2,
        block_size=16,
        tokens_per_seq=2048,
    )
    assert cap.num_kv_blocks > 0
    assert cap.max_concurrency_before_preemption >= 1
    assert predict_spec_tokens_per_step(alpha=1.0, k=4) == pytest.approx(5.0)
    assert predict_spec_tokens_per_step(alpha=0.7, k=4) == pytest.approx((1 - 0.7**5) / 0.3)
    awq = PRESET_MODELS["Qwen/Qwen2.5-7B-Instruct-AWQ"]
    wake_l1_ms = predict_sleep_wakeup_ms(awq, RTX3090_CAL, level=1)
    expected_min_ms = (awq.weight_bytes / (RTX3090_CAL.pcie_h2d_pinned_gbs * 1e9)) * 1000.0
    assert wake_l1_ms == pytest.approx(expected_min_ms)
