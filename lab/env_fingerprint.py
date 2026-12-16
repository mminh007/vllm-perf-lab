"""Environment fingerprinting and NVML throttle bitmask decoding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.metadata
import os
import platform
from typing import Any, Protocol

from lab import ClockAnchor

THROTTLE_GPU_IDLE = 0x1
THROTTLE_APP_CLOCKS = 0x2
THROTTLE_SW_POWER_CAP = 0x4
THROTTLE_HW_SLOWDOWN = 0x8
THROTTLE_SYNC_BOOST = 0x10
THROTTLE_SW_THERMAL = 0x20
THROTTLE_HW_THERMAL = 0x40
THROTTLE_HW_POWER_BRAKE = 0x80

HARDWARE_THROTTLE_MASK = (
    THROTTLE_HW_SLOWDOWN
    | THROTTLE_SW_THERMAL
    | THROTTLE_HW_THERMAL
    | THROTTLE_HW_POWER_BRAKE
)

_THROTTLE_BIT_NAMES: tuple[tuple[int, str], ...] = (
    (THROTTLE_GPU_IDLE, "gpu_idle"),
    (THROTTLE_APP_CLOCKS, "app_clocks_setting"),
    (THROTTLE_SW_POWER_CAP, "sw_power_cap"),
    (THROTTLE_HW_SLOWDOWN, "hw_slowdown"),
    (THROTTLE_SYNC_BOOST, "sync_boost"),
    (THROTTLE_SW_THERMAL, "sw_thermal_slowdown"),
    (THROTTLE_HW_THERMAL, "hw_thermal_slowdown"),
    (THROTTLE_HW_POWER_BRAKE, "hw_power_brake_slowdown"),
)


class NvmlBackend(Protocol):
    """Minimal NVML backend protocol for real GPU polling and CPU unit-test injection."""

    def device_info(self, index: int) -> dict[str, Any]: ...
    def sample(self, index: int) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ThrottleReport:
    """Decoded NVML clock throttle state separating benign bits from hardware slowdown."""

    bitmask: int
    active_reasons: list[str]
    hardware_throttled: bool


_KNOWN_THROTTLE_BITS = sum(bit for bit, _ in _THROTTLE_BIT_NAMES)


def decode_throttle_reasons(bitmask: int) -> ThrottleReport:
    """Decode an NVML throttle bitmask into named reasons and hardware throttle flag."""
    mask = int(bitmask)
    reasons = [name for bit, name in _THROTTLE_BIT_NAMES if (mask & bit) != 0]
    unknown = mask & ~_KNOWN_THROTTLE_BITS
    if unknown:
        reasons.append(f"unknown_0x{unknown:x}")
    hw_throttled = (mask & HARDWARE_THROTTLE_MASK) != 0
    return ThrottleReport(
        bitmask=mask,
        active_reasons=reasons,
        hardware_throttled=hw_throttled,
    )


class RealNvmlBackend:
    """Live pynvml wrapper initialized lazily to allow safe imports on CPU-only hosts."""

    def __init__(self) -> None:
        import pynvml  # type: ignore[import-untyped]

        self._nvml = pynvml
        self._nvml.nvmlInit()

    def _safe(self, fn: Any, default: Any = 0) -> Any:
        try:
            return fn()
        except Exception:
            return default

    def device_info(self, index: int) -> dict[str, Any]:
        nv = self._nvml
        handle = nv.nvmlDeviceGetHandleByIndex(index)
        raw_name = nv.nvmlDeviceGetName(handle)
        gpu_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
        raw_drv = nv.nvmlSystemGetDriverVersion()
        driver = raw_drv.decode("utf-8") if isinstance(raw_drv, bytes) else str(raw_drv)
        cuda_int = self._safe(lambda: nv.nvmlSystemGetCudaDriverVersion_v2(), 0)
        cuda_str = f"{cuda_int // 1000}.{(cuda_int % 1000) // 10}" if cuda_int else "unknown"
        mem = nv.nvmlDeviceGetMemoryInfo(handle)
        power_mw = self._safe(lambda: nv.nvmlDeviceGetPowerManagementLimit(handle), 0)
        return {
            "gpu_name": gpu_name,
            "driver_version": driver,
            "cuda_version": cuda_str,
            "vram_total_bytes": int(mem.total),
            "sm_clock_max_mhz": int(self._safe(lambda: nv.nvmlDeviceGetMaxClockInfo(handle, nv.NVML_CLOCK_SM), 0)),
            "mem_clock_max_mhz": int(self._safe(lambda: nv.nvmlDeviceGetMaxClockInfo(handle, nv.NVML_CLOCK_MEM), 0)),
            "power_limit_w": float(power_mw) / 1000.0,
            "pcie_gen_max": int(self._safe(lambda: nv.nvmlDeviceGetMaxPcieLinkGeneration(handle), 0)),
            "pcie_width_max": int(self._safe(lambda: nv.nvmlDeviceGetMaxPcieLinkWidth(handle), 0)),
        }

    def sample(self, index: int) -> dict[str, Any]:
        nv = self._nvml
        handle = nv.nvmlDeviceGetHandleByIndex(index)
        util = self._safe(lambda: nv.nvmlDeviceGetUtilizationRates(handle))
        mem = nv.nvmlDeviceGetMemoryInfo(handle)
        power_mw = self._safe(lambda: nv.nvmlDeviceGetPowerUsage(handle), 0)
        tx = self._safe(lambda: nv.nvmlDeviceGetPcieThroughput(handle, nv.NVML_PCIE_UTIL_TX_BYTES), 0)
        rx = self._safe(lambda: nv.nvmlDeviceGetPcieThroughput(handle, nv.NVML_PCIE_UTIL_RX_BYTES), 0)
        return {
            "sm_util_pct": int(getattr(util, "gpu", 0)),
            "mem_util_pct": int(getattr(util, "memory", 0)),
            "vram_used_bytes": int(mem.used),
            "sm_clock_mhz": int(self._safe(lambda: nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM), 0)),
            "mem_clock_mhz": int(self._safe(lambda: nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_MEM), 0)),
            "power_w": float(power_mw) / 1000.0,
            "temp_c": int(self._safe(lambda: nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU), 0)),
            "throttle_bitmask": int(self._safe(lambda: nv.nvmlDeviceGetCurrentClocksThrottleReasons(handle), 0)),
            "pcie_tx_kbs": int(tx),
            "pcie_rx_kbs": int(rx),
            "pcie_gen_current": int(self._safe(lambda: nv.nvmlDeviceGetCurrPcieLinkGeneration(handle), 0)),
            "pcie_width_current": int(self._safe(lambda: nv.nvmlDeviceGetCurrPcieLinkWidth(handle), 0)),
        }


@dataclass(frozen=True)
class EnvFingerprint:
    """Full host, GPU, PCIe, and pinned software versions captured per run."""

    clock_anchor: dict[str, int]
    python_version: str
    platform_system: str
    cpu_model: str
    vast_container_id: str | None
    vllm_version: str | None
    torch_version: str | None
    gpu_available: bool
    gpu_name: str
    driver_version: str
    cuda_version: str
    vram_total_bytes: int
    sm_clock_mhz: int
    sm_clock_max_mhz: int
    mem_clock_mhz: int
    power_limit_w: float
    pcie_gen_current: int
    pcie_gen_max: int
    pcie_width_current: int
    pcie_width_max: int
    temp_c: int
    throttle: ThrottleReport

    def to_dict(self) -> dict[str, Any]:
        """Serialize fingerprint to JSON-compatible dictionary."""
        return asdict(self)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_env_fingerprint(
    device_index: int = 0,
    backend: NvmlBackend | None = None,
    allow_missing_gpu: bool = False,
    anchor: ClockAnchor | None = None,
) -> EnvFingerprint:
    """Collect hardware, PCIe, clock, and software versions for the active environment."""
    clk = anchor or ClockAnchor.capture()
    active_backend = backend
    if active_backend is None:
        try:
            active_backend = RealNvmlBackend()
        except Exception:
            if not allow_missing_gpu:
                raise
            active_backend = None

    vast_id = os.environ.get("VAST_CONTAINERLABEL") or os.environ.get("CONTAINER_ID")
    cpu_model = platform.processor() or platform.machine() or "unknown"
    vllm_ver = _pkg_version("vllm")
    torch_ver = _pkg_version("torch")

    if active_backend is None:
        return EnvFingerprint(
            clock_anchor=clk.to_dict(),
            python_version=platform.python_version(),
            platform_system=platform.platform(),
            cpu_model=cpu_model,
            vast_container_id=vast_id,
            vllm_version=vllm_ver,
            torch_version=torch_ver,
            gpu_available=False,
            gpu_name="none",
            driver_version="none",
            cuda_version="none",
            vram_total_bytes=0,
            sm_clock_mhz=0,
            sm_clock_max_mhz=0,
            mem_clock_mhz=0,
            power_limit_w=0.0,
            pcie_gen_current=0,
            pcie_gen_max=0,
            pcie_width_current=0,
            pcie_width_max=0,
            temp_c=0,
            throttle=decode_throttle_reasons(0),
        )

    info = active_backend.device_info(device_index)
    samp = active_backend.sample(device_index)
    return EnvFingerprint(
        clock_anchor=clk.to_dict(),
        python_version=platform.python_version(),
        platform_system=platform.platform(),
        cpu_model=cpu_model,
        vast_container_id=vast_id,
        vllm_version=vllm_ver,
        torch_version=torch_ver,
        gpu_available=True,
        gpu_name=str(info["gpu_name"]),
        driver_version=str(info["driver_version"]),
        cuda_version=str(info["cuda_version"]),
        vram_total_bytes=int(info["vram_total_bytes"]),
        sm_clock_mhz=int(samp["sm_clock_mhz"]),
        sm_clock_max_mhz=int(info["sm_clock_max_mhz"]),
        mem_clock_mhz=int(samp["mem_clock_mhz"]),
        power_limit_w=float(info["power_limit_w"]),
        pcie_gen_current=int(samp["pcie_gen_current"]),
        pcie_gen_max=int(info["pcie_gen_max"]),
        pcie_width_current=int(samp["pcie_width_current"]),
        pcie_width_max=int(info["pcie_width_max"]),
        temp_c=int(samp["temp_c"]),
        throttle=decode_throttle_reasons(int(samp["throttle_bitmask"])),
    )
