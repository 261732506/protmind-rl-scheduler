"""
Task Queue System for N-GPU Scale Simulation.

Extends v11 (3-GPU) to support arbitrary GPU topologies.
Model profiles keyed by card type (rtx3060/rtx3090/rtx4090/rtx5090)
instead of positional gpu_0/gpu_1/gpu_2.

RTX 4090 profile: conservative interpolation between 3090 and 5090.
  - VRAM: 24GB (same as 3090)
  - Inference: 3090 / 2.5 (conservative 2.5x speedup)
  - Loading: 3090 * 0.7 (faster PCIe/VRAM bandwidth)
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
    """Model types for the scheduling system (9 deployed models)."""
    ESM2 = 0
    PROTEINMPNN = 1
    ESM3 = 2
    COLABFOLD = 3
    RFDIFFUSION = 4
    ESM_IF1 = 5
    PEPTIDE_DESIGN = 6
    IDR_GENERATION = 7
    ANTIBODY_DESIGN = 8


NUM_MODEL_TYPES = len(ModelType)  # 9

# Model resource profiles keyed by card type
# Each model has per-card-type: memory_mb, time_s, time_std, supported
MODEL_PROFILES_BY_CARD = {
    ModelType.ESM2: {
        'name': 'ESM-2 (3B)',
        'rtx3060': {'memory_mb': 6500, 'time_s': 0.18,  'time_std': 0.02,   'supported': True},
        'rtx3090': {'memory_mb': 6500, 'time_s': 0.12,  'time_std': 0.015,  'supported': True},
        'rtx4090': {'memory_mb': 6500, 'time_s': 0.048, 'time_std': 0.006,  'supported': True},
        'rtx5090': {'memory_mb': 6500, 'time_s': 0.021, 'time_std': 0.003,  'supported': True},
    },
    ModelType.PROTEINMPNN: {
        'name': 'ProteinMPNN',
        'rtx3060': {'memory_mb': 30,  'time_s': 0.40,  'time_std': 0.003,  'supported': True},
        'rtx3090': {'memory_mb': 30,  'time_s': 0.37,  'time_std': 0.002,  'supported': True},
        'rtx4090': {'memory_mb': 30,  'time_s': 0.148, 'time_std': 0.0008, 'supported': True},
        'rtx5090': {'memory_mb': 30,  'time_s': 0.067, 'time_std': 0.0004, 'supported': True},
    },
    ModelType.ESM3: {
        'name': 'ESM-3',
        'rtx3060': {'memory_mb': 2700, 'time_s': 0.80,  'time_std': 0.05,  'supported': True},
        'rtx3090': {'memory_mb': 2700, 'time_s': 0.50,  'time_std': 0.03,  'supported': True},
        'rtx4090': {'memory_mb': 2700, 'time_s': 0.20,  'time_std': 0.012, 'supported': True},
        'rtx5090': {'memory_mb': 2700, 'time_s': 0.090, 'time_std': 0.005, 'supported': True},
    },
    ModelType.COLABFOLD: {
        'name': 'ColabFold/AlphaFold2',
        'rtx3060': {'memory_mb': 10000, 'time_s': 0,    'time_std': 0,    'supported': False},
        'rtx3090': {'memory_mb': 10000, 'time_s': 60.0, 'time_std': 10.0, 'supported': True},
        'rtx4090': {'memory_mb': 10000, 'time_s': 24.0, 'time_std': 4.0,  'supported': True},
        'rtx5090': {'memory_mb': 10000, 'time_s': 10.8, 'time_std': 1.8,  'supported': True},
    },
    ModelType.RFDIFFUSION: {
        'name': 'RFdiffusion',
        'rtx3060': {'memory_mb': 6000, 'time_s': 50.0,  'time_std': 5.0,  'supported': True},
        'rtx3090': {'memory_mb': 6000, 'time_s': 35.0,  'time_std': 3.0,  'supported': True},
        'rtx4090': {'memory_mb': 6000, 'time_s': 14.0,  'time_std': 1.2,  'supported': True},
        'rtx5090': {'memory_mb': 6000, 'time_s': 6.3,   'time_std': 0.5,  'supported': True},
    },
    ModelType.ESM_IF1: {
        'name': 'ESM-IF1',
        'rtx3060': {'memory_mb': 600, 'time_s': 0.70,  'time_std': 0.05,  'supported': True},
        'rtx3090': {'memory_mb': 600, 'time_s': 0.50,  'time_std': 0.03,  'supported': True},
        'rtx4090': {'memory_mb': 600, 'time_s': 0.20,  'time_std': 0.012, 'supported': True},
        'rtx5090': {'memory_mb': 600, 'time_s': 0.090, 'time_std': 0.005, 'supported': True},
    },
    ModelType.PEPTIDE_DESIGN: {
        'name': 'PeptideDesign',
        'rtx3060': {'memory_mb': 7000, 'time_s': 0,     'time_std': 0,     'supported': False},
        'rtx3090': {'memory_mb': 7000, 'time_s': 0.80,  'time_std': 0.05,  'supported': True},
        'rtx4090': {'memory_mb': 7000, 'time_s': 0.32,  'time_std': 0.02,  'supported': True},
        'rtx5090': {'memory_mb': 7000, 'time_s': 0.14,  'time_std': 0.009, 'supported': True},
    },
    ModelType.IDR_GENERATION: {
        'name': 'IDR-Generator',
        'rtx3060': {'memory_mb': 500, 'time_s': 1.30,  'time_std': 0.10,  'supported': True},
        'rtx3090': {'memory_mb': 500, 'time_s': 1.08,  'time_std': 0.08,  'supported': True},
        'rtx4090': {'memory_mb': 500, 'time_s': 0.432, 'time_std': 0.032, 'supported': True},
        'rtx5090': {'memory_mb': 500, 'time_s': 0.195, 'time_std': 0.014, 'supported': True},
    },
    ModelType.ANTIBODY_DESIGN: {
        'name': 'AntibodyCDR',
        'rtx3060': {'memory_mb': 250, 'time_s': 2.00,  'time_std': 0.15,  'supported': True},
        'rtx3090': {'memory_mb': 250, 'time_s': 1.55,  'time_std': 0.10,  'supported': True},
        'rtx4090': {'memory_mb': 250, 'time_s': 0.62,  'time_std': 0.04,  'supported': True},
        'rtx5090': {'memory_mb': 250, 'time_s': 0.280, 'time_std': 0.018, 'supported': True},
    },
}

# Model loading times keyed by card type
MODEL_LOADING_TIMES_BY_CARD = {
    ModelType.ESM2:            {'rtx3060': 6.0,  'rtx3090': 5.0,  'rtx4090': 3.5, 'rtx5090': 2.5},
    ModelType.PROTEINMPNN:     {'rtx3060': 0.4,  'rtx3090': 0.3,  'rtx4090': 0.21, 'rtx5090': 0.15},
    ModelType.ESM3:            {'rtx3060': 12.0, 'rtx3090': 10.0, 'rtx4090': 7.0, 'rtx5090': 5.0},
    ModelType.COLABFOLD:       {'rtx3060': 0,    'rtx3090': 8.0,  'rtx4090': 5.6, 'rtx5090': 4.0},
    ModelType.RFDIFFUSION:     {'rtx3060': 8.0,  'rtx3090': 6.0,  'rtx4090': 4.2, 'rtx5090': 3.0},
    ModelType.ESM_IF1:         {'rtx3060': 3.0,  'rtx3090': 2.0,  'rtx4090': 1.4, 'rtx5090': 1.0},
    ModelType.PEPTIDE_DESIGN:  {'rtx3060': 0,    'rtx3090': 6.0,  'rtx4090': 4.2, 'rtx5090': 3.0},
    ModelType.IDR_GENERATION:  {'rtx3060': 2.0,  'rtx3090': 1.5,  'rtx4090': 1.05, 'rtx5090': 0.75},
    ModelType.ANTIBODY_DESIGN: {'rtx3060': 1.5,  'rtx3090': 1.0,  'rtx4090': 0.7, 'rtx5090': 0.5},
}


def get_model_profile(model_type: int, card_type: str) -> Dict:
    """Get profile for a model on a specific card type."""
    profiles = MODEL_PROFILES_BY_CARD.get(model_type, {})
    return profiles.get(card_type, {})


def is_model_supported(model_type: int, card_type: str) -> bool:
    """Check if a model can run on a specific card type."""
    profile = get_model_profile(model_type, card_type)
    return profile.get('supported', False)


def get_loading_time(model_type: int, card_type: str) -> float:
    """Get model loading time for a specific card type."""
    return MODEL_LOADING_TIMES_BY_CARD.get(model_type, {}).get(card_type, 2.0)


def build_gpu_profiles(topology):
    """Build per-GPU-ID profile lookup from topology config.

    Returns dicts mapping gpu_id -> per-model profile info,
    compatible with the original v11 env interface.
    """
    # MODEL_PROFILES[model_type] = {'memory_mb': {gpu_id: X}, 'time_s': {gpu_id: X}, ...}
    model_profiles = {}
    loading_times = {}
    gpu_memory = {}
    gpu_cache_cap = {}
    supported_gpus = {}

    for model_type in ModelType:
        mem_dict = {}
        time_dict = {}
        std_dict = {}
        load_dict = {}
        sup_list = []

        for gpu_cfg in topology:
            gid = gpu_cfg['gpu_id']
            ctype = gpu_cfg['card_type']
            prof = get_model_profile(model_type, ctype)

            if prof.get('supported', False):
                mem_dict[f'gpu_{gid}'] = prof['memory_mb']
                time_dict[f'gpu_{gid}'] = prof['time_s']
                std_dict[f'gpu_{gid}'] = prof['time_std']
                load_dict[f'gpu_{gid}'] = get_loading_time(model_type, ctype)
                sup_list.append(gid)

        mp = MODEL_PROFILES_BY_CARD[model_type]
        model_profiles[model_type] = {
            'name': mp['name'],
            'memory_mb': mem_dict,
            'time_s': time_dict,
            'time_std': std_dict,
            'supported_gpus': sup_list,
        }
        loading_times[model_type] = {
            'loading_s': load_dict,
        }
        supported_gpus[model_type] = sup_list

    for gpu_cfg in topology:
        gid = gpu_cfg['gpu_id']
        gpu_memory[gid] = gpu_cfg['memory_total_mb']
        gpu_cache_cap[gid] = gpu_cfg.get('cache_capacity', 2)

    return model_profiles, loading_times, gpu_memory, gpu_cache_cap


# ---- Task and Queue classes (unchanged from v11) ----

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

    exec_z: float = field(default=0.0, compare=False)

    @property
    def model_name(self) -> str:
        mp = MODEL_PROFILES_BY_CARD.get(self.model_type, {})
        return mp.get('name', f'Model-{self.model_type}')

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
               input_data: Dict = None, arrival_time: float = None,
               memory_mb: float = 4000, time_s: float = 10.0) -> SchedulingTask:
        task = SchedulingTask(
            priority=-priority,
            model_type=model_type,
            input_data=input_data or {},
            memory_required_mb=memory_mb,
            estimated_time_s=time_s,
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

    def get_queue_state_vector(self) -> List[float]:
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

    def reset(self):
        with self._lock:
            self._queue.clear()
            self._task_registry.clear()
            self._completed_tasks.clear()
            self._total_submitted = 0


# ---- DAG Workflows (unchanged from v11) ----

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
    workflow_id: str
    template_key: str
    total_stages: int
    deadline: Optional[float] = None
    arrival_time: float = 0.0
    completed_stages: set = field(default_factory=set)
    status: str = 'active'


class WorkflowManager:
    def __init__(self):
        self.active_workflows: Dict[str, Workflow] = {}
        self.completed_workflows: List[Workflow] = []
        self.stats = {'completed': 0, 'missed_deadlines': 0, 'met_deadlines': 0}

    def submit_workflow(self, template_key: str, arrival_time: float,
                        deadline: Optional[float], priority: float,
                        model_profiles: Dict) -> SchedulingTask:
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
        profile = model_profiles.get(first_model, {})
        # Use first supported GPU's profile for initial memory/time estimate
        sup = profile.get('supported_gpus', [0])
        ref_gpu = sup[len(sup) // 2] if sup else 0
        ref_key = f'gpu_{ref_gpu}'

        task = SchedulingTask(
            priority=-priority,
            model_type=first_model,
            memory_required_mb=profile.get('memory_mb', {}).get(ref_key, 4000),
            estimated_time_s=profile.get('time_s', {}).get(ref_key, 10.0),
            workflow_id=wf_id,
            stage_index=0,
            total_stages=len(template['stages']),
            deadline=deadline,
            arrival_time=arrival_time,
        )
        return task

    def on_task_complete(self, task: SchedulingTask, sim_time: float,
                         model_profiles: Dict) -> Tuple[List[SchedulingTask], bool, Optional[str]]:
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
        profile = model_profiles.get(next_model, {})
        sup = profile.get('supported_gpus', [0])
        ref_gpu = sup[len(sup) // 2] if sup else 0
        ref_key = f'gpu_{ref_gpu}'

        new_task = SchedulingTask(
            priority=task.priority,
            model_type=next_model,
            memory_required_mb=profile.get('memory_mb', {}).get(ref_key, 4000),
            estimated_time_s=profile.get('time_s', {}).get(ref_key, 10.0),
            workflow_id=task.workflow_id,
            stage_index=next_idx,
            total_stages=task.total_stages,
            deadline=task.deadline,
            arrival_time=sim_time,
        )
        return [new_task], False, None

    @property
    def active_count(self) -> int:
        return len(self.active_workflows)

    def reset(self):
        self.active_workflows.clear()
        self.completed_workflows.clear()
        self.stats = {'completed': 0, 'missed_deadlines': 0, 'met_deadlines': 0}
