from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
import time

from aigen.cpu_status import CpuUsageSampler
from aigen.gpu_status import GpuStatusError, nvidia_smi_memory_snapshot


@dataclass(frozen=True)
class GpuTelemetry:
    gpu_percent: int
    vram_used_mb: int
    vram_total_mb: int


@dataclass(frozen=True)
class SystemTelemetry:
    cpu_percent: float
    gpu: GpuTelemetry | None


class _GpuReadings:
    """Asking the driver takes longer than many workflow nodes. All samplers share a reading for a second."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._read_at = float("-inf")
        self._latest: GpuTelemetry | None = None

    def latest(self) -> GpuTelemetry | None:
        with self._lock:
            if time.monotonic() - self._read_at >= 1:
                try:
                    gpu = nvidia_smi_memory_snapshot()
                except GpuStatusError:
                    self._latest = None
                else:
                    self._latest = GpuTelemetry(
                        gpu_percent=gpu["nvidia_smi_utilization_gpu"],
                        vram_used_mb=gpu["nvidia_smi_used_mb"],
                        vram_total_mb=gpu["nvidia_smi_device_total_mb"],
                    )
                self._read_at = time.monotonic()
            return self._latest


_GPU_READINGS = _GpuReadings()


class SystemTelemetrySampler:
    def __init__(self) -> None:
        self._cpu = CpuUsageSampler()

    def sample(self) -> SystemTelemetry:
        return SystemTelemetry(cpu_percent=self._cpu.percent(), gpu=_GPU_READINGS.latest())
