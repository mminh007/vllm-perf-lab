import time
from lab.collectors.gpu_nvml import NvmlPoller
from lab.env_fingerprint import (
    THROTTLE_APP_CLOCKS,
    THROTTLE_GPU_IDLE,
    THROTTLE_HW_THERMAL,
    THROTTLE_SW_POWER_CAP,
    collect_env_fingerprint,
    decode_throttle_reasons,
)


class FakeNvmlBackend:
    def __init__(self, throttle_masks: list[int]) -> None:
        self._masks = list(throttle_masks)
        self._calls = 0

    def device_info(self, index: int) -> dict:
        return {
            "gpu_name": "NVIDIA GeForce RTX 3090",
            "driver_version": "550.90.07",
            "cuda_version": "12.4",
            "vram_total_bytes": 24 * 1024**3,
            "sm_clock_max_mhz": 2100,
            "mem_clock_max_mhz": 9751,
            "power_limit_w": 350.0,
            "pcie_gen_max": 4,
            "pcie_width_max": 16,
        }

    def sample(self, index: int) -> dict:
        mask = self._masks[min(self._calls, len(self._masks) - 1)]
        self._calls += 1
        return {
            "sm_util_pct": 82,
            "mem_util_pct": 74,
            "vram_used_bytes": 16 * 1024**3,
            "sm_clock_mhz": 1845,
            "mem_clock_mhz": 9501,
            "power_w": 342.5,
            "temp_c": 79,
            "throttle_bitmask": mask,
            "pcie_tx_kbs": 1200,
            "pcie_rx_kbs": 8400,
            "pcie_gen_current": 4,
            "pcie_width_current": 8,
        }


def test_benign_idle_and_app_clock_bits_do_not_flag_hardware_throttled() -> None:
    benign = decode_throttle_reasons(THROTTLE_GPU_IDLE | THROTTLE_APP_CLOCKS)
    assert not benign.hardware_throttled
    assert "gpu_idle" in benign.active_reasons

    power_cap_only = decode_throttle_reasons(THROTTLE_SW_POWER_CAP)
    assert not power_cap_only.hardware_throttled
    assert "sw_power_cap" in power_cap_only.active_reasons

    severe = decode_throttle_reasons(THROTTLE_GPU_IDLE | THROTTLE_HW_THERMAL | THROTTLE_SW_POWER_CAP)
    assert severe.hardware_throttled
    assert "hw_thermal_slowdown" in severe.active_reasons


def test_poller_collects_samples_and_detects_mid_run_throttle() -> None:
    fake = FakeNvmlBackend([THROTTLE_GPU_IDLE, THROTTLE_HW_THERMAL, THROTTLE_GPU_IDLE])
    with NvmlPoller(interval_s=0.02, backend=fake) as poller:
        time.sleep(0.07)
    assert len(poller.samples) >= 2
    assert poller.had_hardware_throttle
    assert poller.samples[0].mono_ns > 0


def test_fingerprint_degrades_cleanly_when_no_gpu_present() -> None:
    fp = collect_env_fingerprint(backend=None, allow_missing_gpu=True)
    assert isinstance(fp.to_dict(), dict)
    assert "python_version" in fp.to_dict()
