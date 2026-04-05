"""
GPU Monitor - Real-time GPU metrics collection for RL scheduling (v11: 3 GPUs).

v11 adds GPU 2 (RTX 5090 32GB) to the monitor configuration.

Collects per-GPU metrics:
- Memory usage (used/total)
- GPU utilization percentage
- Running task count
- Temperature

Supports both local and remote GPU monitoring.
"""

import time
import logging
import threading
from typing import Dict, List, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False
    logger.warning("pynvml not available, GPU monitoring will use simulation mode")


@dataclass
class GPUState:
    """State of a single GPU."""
    gpu_id: int
    name: str
    memory_total_mb: float
    memory_used_mb: float
    memory_free_mb: float
    gpu_utilization: float  # 0-1
    memory_utilization: float  # 0-1
    temperature: float
    running_task_count: int = 0
    max_concurrent_tasks: int = 3

    @property
    def normalized_state(self) -> List[float]:
        """Return normalized state vector for RL: [mem_util, gpu_util, task_ratio]"""
        return [
            self.memory_utilization,
            self.gpu_utilization,
            self.running_task_count / max(self.max_concurrent_tasks, 1),
        ]


class GPUMonitor:
    """
    Real-time GPU metrics collector.

    Monitors GPUs on local machine or remote machines via HTTP API.
    Provides state vectors for the RL scheduling environment.
    """

    def __init__(self, gpu_configs: Optional[List[Dict]] = None):
        self.gpu_configs = gpu_configs or self._default_configs()
        self.gpu_states: Dict[int, GPUState] = {}
        self._lock = threading.Lock()
        self._nvml_initialized = False

        for cfg in self.gpu_configs:
            self.gpu_states[cfg['gpu_id']] = GPUState(
                gpu_id=cfg['gpu_id'],
                name=cfg.get('name', f'GPU-{cfg["gpu_id"]}'),
                memory_total_mb=cfg.get('memory_total_mb', 12288),
                memory_used_mb=0,
                memory_free_mb=cfg.get('memory_total_mb', 12288),
                gpu_utilization=0.0,
                memory_utilization=0.0,
                temperature=0.0,
                max_concurrent_tasks=cfg.get('max_concurrent', 3),
            )

        self._init_nvml()

    def _default_configs(self) -> List[Dict]:
        return [
            {'gpu_id': 0, 'name': 'RTX 3060', 'memory_total_mb': 12288, 'max_concurrent': 3},
            {'gpu_id': 1, 'name': 'RTX 3090', 'memory_total_mb': 24576, 'max_concurrent': 4},
            {'gpu_id': 2, 'name': 'RTX 5090', 'memory_total_mb': 32768, 'max_concurrent': 5},
        ]

    def _init_nvml(self):
        if PYNVML_AVAILABLE and not self._nvml_initialized:
            try:
                pynvml.nvmlInit()
                self._nvml_initialized = True
                device_count = pynvml.nvmlDeviceGetCount()
                logger.info(f"NVML initialized, {device_count} GPU(s) detected")
            except Exception as e:
                logger.warning(f"NVML initialization failed: {e}")

    def update(self):
        with self._lock:
            if self._nvml_initialized:
                self._update_from_nvml()

    def _update_from_nvml(self):
        try:
            device_count = pynvml.nvmlDeviceGetCount()
            for i in range(min(device_count, len(self.gpu_configs))):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                try:
                    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                except Exception:
                    temp = 0.0

                gpu_id = self.gpu_configs[i]['gpu_id']
                if gpu_id in self.gpu_states:
                    state = self.gpu_states[gpu_id]
                    state.memory_used_mb = mem_info.used / (1024 * 1024)
                    state.memory_free_mb = mem_info.free / (1024 * 1024)
                    state.memory_total_mb = mem_info.total / (1024 * 1024)
                    state.gpu_utilization = util.gpu / 100.0
                    state.memory_utilization = mem_info.used / mem_info.total
                    state.temperature = temp
        except Exception as e:
            logger.error(f"NVML update failed: {e}")

    def get_state(self, gpu_id: int) -> GPUState:
        with self._lock:
            return self.gpu_states.get(gpu_id)

    def get_all_states(self) -> Dict[int, GPUState]:
        with self._lock:
            return dict(self.gpu_states)

    def get_state_vector(self) -> List[float]:
        self.update()
        vector = []
        for gpu_id in sorted(self.gpu_states.keys()):
            vector.extend(self.gpu_states[gpu_id].normalized_state)
        return vector

    def can_allocate(self, gpu_id: int, memory_required_mb: float) -> bool:
        state = self.gpu_states.get(gpu_id)
        if state is None:
            return False
        return state.memory_free_mb >= memory_required_mb

    def allocate_task(self, gpu_id: int, task_memory_mb: float):
        with self._lock:
            state = self.gpu_states.get(gpu_id)
            if state:
                state.running_task_count += 1
                state.memory_used_mb += task_memory_mb
                state.memory_free_mb = state.memory_total_mb - state.memory_used_mb
                state.memory_utilization = state.memory_used_mb / state.memory_total_mb

    def release_task(self, gpu_id: int, task_memory_mb: float):
        with self._lock:
            state = self.gpu_states.get(gpu_id)
            if state:
                state.running_task_count = max(0, state.running_task_count - 1)
                state.memory_used_mb = max(0, state.memory_used_mb - task_memory_mb)
                state.memory_free_mb = state.memory_total_mb - state.memory_used_mb
                state.memory_utilization = state.memory_used_mb / state.memory_total_mb

    def reset(self):
        with self._lock:
            for state in self.gpu_states.values():
                state.memory_used_mb = 0
                state.memory_free_mb = state.memory_total_mb
                state.gpu_utilization = 0.0
                state.memory_utilization = 0.0
                state.running_task_count = 0

    def shutdown(self):
        if self._nvml_initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
