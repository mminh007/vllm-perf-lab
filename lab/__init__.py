"""Core package metadata and shared monotonic clock anchor for vllm-lab."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any

__version__ = "0.1.0"


@dataclass(frozen=True)
class ClockAnchor:
    """Shared monotonic/wall-clock origin captured once per run to align 4-tier collectors."""

    mono_origin_ns: int
    wall_origin_unix_ns: int

    @classmethod
    def capture(cls) -> "ClockAnchor":
        """Capture a synchronized monotonic and wall-clock origin in nanoseconds."""
        return cls(
            mono_origin_ns=time.monotonic_ns(),
            wall_origin_unix_ns=time.time_ns(),
        )

    def elapsed_ms(self, mono_ns: int | None = None) -> float:
        """Return milliseconds elapsed since `mono_origin_ns`."""
        now = time.monotonic_ns() if mono_ns is None else mono_ns
        return (now - self.mono_origin_ns) / 1_000_000.0

    def to_dict(self) -> dict[str, int]:
        """Serialize anchor to plain integer dictionary."""
        return asdict(self)
