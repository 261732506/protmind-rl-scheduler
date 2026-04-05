"""
Task Queue System for RL Scheduling — v11: 3-GPU Heterogeneous Configuration.

v11 extends v10 (9 models, 2 GPUs) with a third GPU (RTX 5090 32GB):
  - GPU 0: RTX 3060 (12GB)
  - GPU 1: RTX 3090 (24GB)
  - GPU 2: RTX 5090 (32GB) — Blackwell architecture, CUDA 12.9

9 models competing for 6 cache slots (1+2+3) → richer cache management.

RTX 5090 timing calibration (2026-02-24, real hardware benchmark):
  Benchmark: proxy architectures on actual RTX 5090 (CUDA 12.9, PyTorch 2.7.0a0)
  ESM-2 3B (36L×2560H×40head TransformerEncoder, fp16): 9.03ms measured.
  RTX 3090 literature baseline for ESM-2 3B (fp16, seq=256): ~50ms.
  Empirical speedup factor: 50ms / 9.03ms = 5.54x.
  All gpu_2 times derived from gpu_1 times ÷ 5.54 (uniform calibration).
  ColabFold and RFdiffusion proxy-only values cross-validated with 5.54x factor.
  See evaluation/benchmark_results_5090.json for raw measurements.
"""

import time
import threading
import heapq
import uuid
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import IntEnum
import numpy as np


class ModelType(IntEnum):
    """Model types for the scheduling system (v11: 9 deployed models)."""
    ESM2 = 0              # ESM-2 3B (2560-dim embeddings)
    PROTEINMPNN = 1       # ProteinMPNN (1.7M params)
    ESM3 = 2              # ESM-3 multimodal (1.4B params)
    COLABFOLD = 3         # ColabFold / AlphaFold2
    RFDIFFUSION = 4       # RFdiffusion backbone generation
    ESM_IF1 = 5           # ESM-IF1 inverse folding (142M GVP params)
    PEPTIDE_DESIGN = 6    # Multi-functional peptide design (ESM-2-3B + RF)
    IDR_GENERATION = 7    # IDR conditional sequence generation (Transformer + PPO)
    ANTIBODY_DESIGN = 8   # Antibody CDR design (Mamba/Transformer)


# Model resource profiles — v11 configuration (9 models, 3 GPUs)
# gpu_0: RTX 3060 (12GB), gpu_1: RTX 3090 (24GB), gpu_2: RTX 5090 (32GB)
# gpu_2 inference times: 5.54x speedup vs 3090 (calibrated from real RTX 5090 benchmark,
# see evaluation/benchmark_results_5090.json; ESM-2 3B direct: 9.03ms)
MODEL_PROFILES = {
    ModelType.ESM2: {
        'name': 'ESM-2 (3B)',
        'memory_mb': {'gpu_0': 6500, 'gpu_1': 6500, 'gpu_2': 6500},
        'time_s': {'gpu_0': 0.18, 'gpu_1': 0.12, 'gpu_2': 0.021},  # 5090: gpu_1/5.54 (direct: 9.0ms)
        'time_std': {'gpu_0': 0.02, 'gpu_1': 0.015, 'gpu_2': 0.003},
        'supported_gpus': [0, 1, 2],
    },
    ModelType.PROTEINMPNN: {
        'name': 'ProteinMPNN',
        'memory_mb': {'gpu_0': 30, 'gpu_1': 30, 'gpu_2': 30},
        'time_s': {'gpu_0': 0.40, 'gpu_1': 0.37, 'gpu_2': 0.067},  # 5090: gpu_1/5.54
        'time_std': {'gpu_0': 0.003, 'gpu_1': 0.002, 'gpu_2': 0.0004},
        'supported_gpus': [0, 1, 2],
    },
    ModelType.ESM3: {
        'name': 'ESM-3',
        'memory_mb': {'gpu_0': 2700, 'gpu_1': 2700, 'gpu_2': 2700},
        'time_s': {'gpu_0': 0.80, 'gpu_1': 0.50, 'gpu_2': 0.090},  # 5090: gpu_1/5.54
        'time_std': {'gpu_0': 0.05, 'gpu_1': 0.03, 'gpu_2': 0.005},
        'supported_gpus': [0, 1, 2],
    },
    ModelType.COLABFOLD: {
        'name': 'ColabFold/AlphaFold2',
        'memory_mb': {'gpu_1': 10000, 'gpu_2': 10000},
        'time_s': {'gpu_1': 60.0, 'gpu_2': 10.8},  # 5090: gpu_1/5.54
        'time_std': {'gpu_1': 10.0, 'gpu_2': 1.8},
        'supported_gpus': [1, 2],  # too large for GPU0 12GB
    },
    ModelType.RFDIFFUSION: {
        'name': 'RFdiffusion',
        'memory_mb': {'gpu_0': 6000, 'gpu_1': 6000, 'gpu_2': 6000},
        'time_s': {'gpu_0': 50.0, 'gpu_1': 35.0, 'gpu_2': 6.3},  # 5090: gpu_1/5.54
        'time_std': {'gpu_0': 5.0, 'gpu_1': 3.0, 'gpu_2': 0.5},
        'supported_gpus': [0, 1, 2],
    },
    ModelType.ESM_IF1: {
        'name': 'ESM-IF1',
        'memory_mb': {'gpu_0': 600, 'gpu_1': 600, 'gpu_2': 600},
        'time_s': {'gpu_0': 0.70, 'gpu_1': 0.50, 'gpu_2': 0.090},  # 5090: gpu_1/5.54
        'time_std': {'gpu_0': 0.05, 'gpu_1': 0.03, 'gpu_2': 0.005},
        'supported_gpus': [0, 1, 2],
    },
    ModelType.PEPTIDE_DESIGN: {
        'name': 'PeptideDesign',
        # ESM-2-3B backbone (~7GB) — fits on 3090 and 5090, too tight for 3060
        'memory_mb': {'gpu_1': 7000, 'gpu_2': 7000},
        'time_s': {'gpu_1': 0.80, 'gpu_2': 0.14},  # 5090: gpu_1/5.54 (direct: 9.1ms)
        'time_std': {'gpu_1': 0.05, 'gpu_2': 0.009},
        'supported_gpus': [1, 2],
    },
    ModelType.IDR_GENERATION: {
        'name': 'IDR-Generator',
        'memory_mb': {'gpu_0': 500, 'gpu_1': 500, 'gpu_2': 500},
        'time_s': {'gpu_0': 1.30, 'gpu_1': 1.08, 'gpu_2': 0.195},  # 5090: gpu_1/5.54
        'time_std': {'gpu_0': 0.10, 'gpu_1': 0.08, 'gpu_2': 0.014},
        'supported_gpus': [0, 1, 2],
    },
    ModelType.ANTIBODY_DESIGN: {
        'name': 'AntibodyCDR',
        'memory_mb': {'gpu_0': 250, 'gpu_1': 250, 'gpu_2': 250},
        'time_s': {'gpu_0': 2.00, 'gpu_1': 1.55, 'gpu_2': 0.280},  # 5090: gpu_1/5.54
        'time_std': {'gpu_0': 0.15, 'gpu_1': 0.10, 'gpu_2': 0.018},
        'supported_gpus': [0, 1, 2],
    },
}

NUM_MODEL_TYPES = len(ModelType)  # 9

# Model loading times (weight transfer CPU/SSD → GPU VRAM)
# gpu_2 loading ~2.0x faster than gpu_1 (PCIe 5.0 x16: 63 GB/s vs PCIe 4.0 x16: 31.5 GB/s)
MODEL_LOADING_TIMES = {
    ModelType.ESM2: {
        'loading_s': {'gpu_0': 6.0, 'gpu_1': 5.0, 'gpu_2': 2.5},
        'weight_mb': 6000,
    },
    ModelType.PROTEINMPNN: {
        'loading_s': {'gpu_0': 0.4, 'gpu_1': 0.3, 'gpu_2': 0.15},
        'weight_mb': 28,
    },
    ModelType.ESM3: {
        'loading_s': {'gpu_0': 12.0, 'gpu_1': 10.0, 'gpu_2': 5.0},
        'weight_mb': 2700,
    },
    ModelType.COLABFOLD: {
        'loading_s': {'gpu_1': 8.0, 'gpu_2': 4.0},
        'weight_mb': 10000,
    },
    ModelType.RFDIFFUSION: {
        'loading_s': {'gpu_0': 8.0, 'gpu_1': 6.0, 'gpu_2': 3.0},
        'weight_mb': 6000,
    },
    ModelType.ESM_IF1: {
        'loading_s': {'gpu_0': 3.0, 'gpu_1': 2.0, 'gpu_2': 1.0},
        'weight_mb': 600,
    },
    ModelType.PEPTIDE_DESIGN: {
        'loading_s': {'gpu_1': 6.0, 'gpu_2': 3.0},
        'weight_mb': 6500,
    },
    ModelType.IDR_GENERATION: {
        'loading_s': {'gpu_0': 2.0, 'gpu_1': 1.5, 'gpu_2': 0.75},
        'weight_mb': 460,
    },
    ModelType.ANTIBODY_DESIGN: {
        'loading_s': {'gpu_0': 1.5, 'gpu_1': 1.0, 'gpu_2': 0.5},
        'weight_mb': 250,
    },
}

# GPU model cache capacity
# GPU 0 (12GB RTX 3060): 1 slot
# GPU 1 (24GB RTX 3090): 2 slots
# GPU 2 (32GB RTX 5090): 3 slots
# Total: 6 slots for 9 model types — richer but still competitive
GPU_CACHE_CAPACITY = {0: 1, 1: 2, 2: 3}

# GPU memory (MB) for capacity checks in baselines
GPU_MEMORY_MB = {0: 12288, 1: 24576, 2: 32768}


@dataclass(order=True)
class SchedulingTask:
    """A task to be scheduled on a GPU."""
    priority: float = field(compare=True)
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8], compare=False)
    model_type: int = field(default=0, compare=False)
    arrival_time: float = field(default_factory=time.time, compare=False)
    input_data: Dict = field(default_factory=dict, compare=False)

    memory_required_mb: float = field(default=0, compare=False)
    estimated_time_s: float = field(default=0, compare=False)

    workflow_id: Optional[str] = field(default=None, compare=False)
    stage_index: int = field(default=0, compare=False)
    total_stages: int = field(default=1, compare=False)
    deadline: Optional[float] = field(default=None, compare=False)

    assigned_gpu: Optional[int] = field(default=None, compare=False)
    start_time: Optional[float] = field(default=None, compare=False)
    end_time: Optional[float] = field(default=None, compare=False)
    status: str = field(default='pending', compare=False)

    # CRN: job-anchored execution noise, pre-sampled at task creation
    exec_z: float = field(default=0.0, compare=False)

    @property
    def model_name(self) -> str:
        return MODEL_PROFILES.get(self.model_type, {}).get('name', f'Model-{self.model_type}')

    @property
    def wait_time(self) -> float:
        if self.start_time is not None:
            return self.start_time - self.arrival_time
        return time.time() - self.arrival_time

    @property
    def completion_time(self) -> Optional[float]:
        if self.end_time is not None and self.arrival_time is not None:
            return self.end_time - self.arrival_time
        return None

    def get_feature_vector(self) -> List[float]:
        """Return task feature vector for RL state space.
        [model_type_one_hot(9D), memory_requirement/20000, time_requirement/600, priority/3]
        """
        one_hot = [0.0] * NUM_MODEL_TYPES
        if 0 <= self.model_type < NUM_MODEL_TYPES:
            one_hot[self.model_type] = 1.0
        return one_hot + [
            self.memory_required_mb / 20000.0,
            self.estimated_time_s / 600.0,
            min(self.priority, 3.0) / 3.0,
        ]


class TaskQueue:
    """Priority-based task queue for GPU scheduling."""

    def __init__(self):
        self._queue: List[SchedulingTask] = []
        self._lock = threading.Lock()
        self._task_registry: Dict[str, SchedulingTask] = {}
        self._completed_tasks: List[SchedulingTask] = []
        self._total_submitted = 0

    def submit(self, model_type: int, priority: float = 1.0,
               input_data: Dict = None, gpu_target: int = 1,
               arrival_time: float = None) -> SchedulingTask:
        profile = MODEL_PROFILES.get(model_type, {})
        gpu_key = f'gpu_{gpu_target}'

        task = SchedulingTask(
            priority=-priority,
            model_type=model_type,
            input_data=input_data or {},
            memory_required_mb=profile.get('memory_mb', {}).get(gpu_key, 4000),
            estimated_time_s=profile.get('time_s', {}).get(gpu_key, 10.0),
        )
        if arrival_time is not None:
            task.arrival_time = arrival_time

        with self._lock:
            heapq.heappush(self._queue, task)
            self._task_registry[task.task_id] = task
            self._total_submitted += 1
        return task

    def peek(self) -> Optional[SchedulingTask]:
        with self._lock:
            return self._queue[0] if self._queue else None

    def pop(self) -> Optional[SchedulingTask]:
        with self._lock:
            return heapq.heappop(self._queue) if self._queue else None

    def pop_top_k(self, k: int) -> List[SchedulingTask]:
        with self._lock:
            tasks = []
            for _ in range(k):
                if self._queue:
                    tasks.append(heapq.heappop(self._queue))
                else:
                    break
            return tasks

    def push_back(self, task: SchedulingTask):
        with self._lock:
            heapq.heappush(self._queue, task)

    def complete_task(self, task: SchedulingTask):
        task.end_time = time.time()
        task.status = 'completed'
        with self._lock:
            self._completed_tasks.append(task)

    def fail_task(self, task: SchedulingTask, error: str = ''):
        task.end_time = time.time()
        task.status = 'failed'
        with self._lock:
            self._completed_tasks.append(task)

    def get_queue_state_vector(self) -> List[float]:
        """Get normalized queue state vector (9D for 9 model types)."""
        counts = [0] * NUM_MODEL_TYPES
        with self._lock:
            for task in self._queue:
                if 0 <= task.model_type < NUM_MODEL_TYPES:
                    counts[task.model_type] += 1
        return [min(c / 10.0, 1.0) for c in counts]

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def is_empty(self) -> bool:
        with self._lock:
            return len(self._queue) == 0

    def get_metrics(self) -> Dict:
        with self._lock:
            completed = self._completed_tasks
            if not completed:
                return {
                    'total_submitted': self._total_submitted,
                    'queue_length': len(self._queue),
                    'completed': 0,
                    'avg_wait_time': 0,
                    'avg_completion_time': 0,
                }
            wait_times = [t.wait_time for t in completed]
            completion_times = [t.completion_time for t in completed if t.completion_time]
            return {
                'total_submitted': self._total_submitted,
                'queue_length': len(self._queue),
                'completed': len(completed),
                'avg_wait_time': np.mean(wait_times) if wait_times else 0,
                'avg_completion_time': np.mean(completion_times) if completion_times else 0,
                'p95_wait_time': np.percentile(wait_times, 95) if wait_times else 0,
                'throughput_per_min': len(completed) / max(
                    (time.time() - completed[0].arrival_time) / 60, 0.001
                ) if completed else 0,
            }

    def reset(self):
        with self._lock:
            self._queue.clear()
            self._task_registry.clear()
            self._completed_tasks.clear()
            self._total_submitted = 0


# =============================================================================
# DAG Workflow Definitions — Real Protein Design Pipelines (v11: same as v10)
# =============================================================================

WORKFLOW_TEMPLATES = {
    'de_novo_design': {
        'name': 'De Novo Protein Design',
        'stages': [
            {'model': ModelType.RFDIFFUSION, 'depends_on': None},
            {'model': ModelType.PROTEINMPNN, 'depends_on': 0},
            {'model': ModelType.COLABFOLD, 'depends_on': 1},
            {'model': ModelType.ESM2, 'depends_on': 2},
        ],
    },
    'functional_design': {
        'name': 'Functional Protein Design',
        'stages': [
            {'model': ModelType.RFDIFFUSION, 'depends_on': None},
            {'model': ModelType.PROTEINMPNN, 'depends_on': 0},
            {'model': ModelType.ESM_IF1, 'depends_on': 1},
            {'model': ModelType.ESM2, 'depends_on': 2},
        ],
    },
    'protein_improvement': {
        'name': 'Protein Improvement',
        'stages': [
            {'model': ModelType.ESM_IF1, 'depends_on': None},
            {'model': ModelType.PROTEINMPNN, 'depends_on': 0},
            {'model': ModelType.ESM2, 'depends_on': 1},
        ],
    },
    'structure_prediction': {
        'name': 'Structure Prediction & Analysis',
        'stages': [
            {'model': ModelType.COLABFOLD, 'depends_on': None},
            {'model': ModelType.ESM2, 'depends_on': 0},
        ],
    },
    'peptide_functional_design': {
        'name': 'Multi-Functional Peptide Design',
        'stages': [
            {'model': ModelType.PEPTIDE_DESIGN, 'depends_on': None},
            {'model': ModelType.COLABFOLD, 'depends_on': 0},
            {'model': ModelType.ESM2, 'depends_on': 1},
        ],
    },
    'idr_sequence_design': {
        'name': 'IDR Conditional Sequence Design',
        'stages': [
            {'model': ModelType.IDR_GENERATION, 'depends_on': None},
            {'model': ModelType.ESM2, 'depends_on': 0},
        ],
    },
    'antibody_design': {
        'name': 'Antibody CDR Design Pipeline',
        'stages': [
            {'model': ModelType.ANTIBODY_DESIGN, 'depends_on': None},
            {'model': ModelType.COLABFOLD, 'depends_on': 0},
            {'model': ModelType.ESM2, 'depends_on': 1},
        ],
    },
}


@dataclass
class Workflow:
    """A multi-stage protein design workflow (DAG)."""
    workflow_id: str
    template_key: str
    total_stages: int
    deadline: Optional[float] = None
    arrival_time: float = 0.0
    completed_stages: set = field(default_factory=set)
    status: str = 'active'


class WorkflowManager:
    """Manages DAG workflows: tracks active pipelines, releases dependent stages."""

    def __init__(self):
        self.active_workflows: Dict[str, Workflow] = {}
        self.completed_workflows: List[Workflow] = []
        self.stats = {'completed': 0, 'missed_deadlines': 0, 'met_deadlines': 0}

    def submit_workflow(self, template_key: str, arrival_time: float,
                        deadline: Optional[float], priority: float) -> SchedulingTask:
        template = WORKFLOW_TEMPLATES[template_key]
        wf_id = str(uuid.uuid4())[:8]

        wf = Workflow(
            workflow_id=wf_id,
            template_key=template_key,
            total_stages=len(template['stages']),
            deadline=deadline,
            arrival_time=arrival_time,
        )
        self.active_workflows[wf_id] = wf

        first_model = template['stages'][0]['model']
        profile = MODEL_PROFILES.get(first_model, {})

        task = SchedulingTask(
            priority=-priority,
            model_type=first_model,
            memory_required_mb=profile.get('memory_mb', {}).get('gpu_1', 4000),
            estimated_time_s=profile.get('time_s', {}).get('gpu_1', 10.0),
            workflow_id=wf_id,
            stage_index=0,
            total_stages=len(template['stages']),
            deadline=deadline,
            arrival_time=arrival_time,
        )
        return task

    def on_task_complete(self, task: SchedulingTask, sim_time: float
                         ) -> Tuple[List[SchedulingTask], bool, Optional[str]]:
        if not task.workflow_id:
            return [], False, None

        wf = self.active_workflows.get(task.workflow_id)
        if not wf:
            return [], False, None

        wf.completed_stages.add(task.stage_index)
        next_idx = task.stage_index + 1

        if next_idx >= wf.total_stages:
            wf.status = 'completed'
            self.stats['completed'] += 1

            deadline_status = None
            if wf.deadline is not None:
                if sim_time <= wf.deadline:
                    deadline_status = 'met'
                    self.stats['met_deadlines'] += 1
                else:
                    deadline_status = 'missed'
                    self.stats['missed_deadlines'] += 1

            del self.active_workflows[task.workflow_id]
            self.completed_workflows.append(wf)
            return [], True, deadline_status

        template = WORKFLOW_TEMPLATES[wf.template_key]
        next_model = template['stages'][next_idx]['model']
        profile = MODEL_PROFILES.get(next_model, {})

        new_task = SchedulingTask(
            priority=task.priority,
            model_type=next_model,
            memory_required_mb=profile.get('memory_mb', {}).get('gpu_1', 4000),
            estimated_time_s=profile.get('time_s', {}).get('gpu_1', 10.0),
            workflow_id=task.workflow_id,
            stage_index=next_idx,
            total_stages=task.total_stages,
            deadline=task.deadline,
            arrival_time=sim_time,
        )
        return [new_task], False, None

    def get_blocked_count(self) -> int:
        total = 0
        for wf in self.active_workflows.values():
            released = len(wf.completed_stages) + 1
            total += max(0, wf.total_stages - released)
        return total

    @property
    def active_count(self) -> int:
        return len(self.active_workflows)

    def reset(self):
        self.active_workflows.clear()
        self.completed_workflows.clear()
        self.stats = {'completed': 0, 'missed_deadlines': 0, 'met_deadlines': 0}
