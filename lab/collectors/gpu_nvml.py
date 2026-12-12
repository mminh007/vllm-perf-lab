"""10 Hz NVML background telemetry poller."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time

from lab.env_fingerprint import NvmlBackend, RealNvmlBackend, decode_throttle_reasons


@dataclass(frozen=True)
class NvmlSample:
    """Single NVML telemetry sample aligned to `time.monotonic_ns()`."""

    mono_ns: int
    sm_util_pct: int
    mem_util_pct: int
    vram_used_bytes: int
    sm_clock_mhz: int
    mem_clock_mhz: int
    power_w: float
    temp_c: int
    throttle_bitmask: int
    hardware_throttled: bool
    pcie_tx_kbs: int
    pcie_rx_kbs: int
    pcie_gen_current: int
    pcie_width_current: int


class NvmlPoller:
    """Context-managed background poller collecting GPU metrics at a fixed interval."""

    def __init__(
        self,
        device_index: int = 0,
        interval_s: float = 0.1,
        backend: NvmlBackend | None = None,
        allow_missing_gpu: bool = True,
    ) -> None:
        self.device_index = device_index
        self.interval_s = interval_s
        self._allow_missing_gpu = allow_missing_gpu
        self._backend: NvmlBackend | None = backend
        self._samples: list[NvmlSample] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def samples(self) -> list[NvmlSample]:
        """Return a snapshot copy of collected NVML samples."""
        with self._lock:
            return list(self._samples)

    @property
    def had_hardware_throttle(self) -> bool:
        """Return True if any sample recorded hardware thermal/power throttling."""
        with self._lock:
            return any(s.hardware_throttled for s in self._samples)

    def _resolve_backend(self) -> NvmlBackend | None:
        if self._backend is not None:
            return self._backend
        try:
            self._backend = RealNvmlBackend()
            return self._backend
        except Exception:
            if self._allow_missing_gpu:
                return None
            raise

    def _poll_once(self, backend: NvmlBackend) -> None:
        raw = backend.sample(self.device_index)
        mask = int(raw["throttle_bitmask"])
        report = decode_throttle_reasons(mask)
        sample = NvmlSample(
            mono_ns=time.monotonic_ns(),
            sm_util_pct=int(raw["sm_util_pct"]),
            mem_util_pct=int(raw["mem_util_pct"]),
            vram_used_bytes=int(raw["vram_used_bytes"]),
            sm_clock_mhz=int(raw["sm_clock_mhz"]),
            mem_clock_mhz=int(raw["mem_clock_mhz"]),
            power_w=float(raw["power_w"]),
            temp_c=int(raw["temp_c"]),
            throttle_bitmask=mask,
            hardware_throttled=report.hardware_throttled,
            pcie_tx_kbs=int(raw["pcie_tx_kbs"]),
            pcie_rx_kbs=int(raw["pcie_rx_kbs"]),
            pcie_gen_current=int(raw["pcie_gen_current"]),
            pcie_width_current=int(raw["pcie_width_current"]),
        )
        with self._lock:
            self._samples.append(sample)

    def _loop(self, backend: NvmlBackend) -> None:
        while not self._stop_event.is_set():
            self._poll_once(backend)
            self._stop_event.wait(self.interval_s)

    def __enter__(self) -> "NvmlPoller":
        backend = self._resolve_backend()
        if backend is not None:
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._loop, args=(backend,), daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_s * 5))
            self._thread = None
