"""
Baseline Scheduling Algorithms for comparison with RL scheduler (v11: 3 GPUs).

9 models: ESM-2 3B, ProteinMPNN, ESM-3, ColabFold, RFdiffusion, ESM-IF1,
          PeptideDesign, IDR-Generator, AntibodyCDR
3 GPUs: RTX 3060 (12GB), RTX 3090 (24GB), RTX 5090 (32GB)

Observation: 132D layout:
  [0-8]    GPU states (3 × 3D: mem_util, compute_util, cache_fullness)
  [9-17]   Queue states (9D)
  [18-102] Candidates (5 × 17D)
  [103-111] GPU0 cache (9D)
  [112-120] GPU1 cache (9D)
  [121-129] GPU2 cache (9D)
  [130]    starvation_norm
  [131]    deadline_pressure

Action space: Discrete(16) — 5 cands × 3 GPUs + wait
"""

import numpy as np
from typing import Dict, List
from .task_queue import (
    MODEL_PROFILES, ModelType, MODEL_LOADING_TIMES, NUM_MODEL_TYPES,
    GPU_MEMORY_MB,
)
from .scheduling_env import TOP_K, CANDIDATE_DIM, CACHE_DIM, GLOBAL_EXTRA, WAIT_ACTION, NUM_GPUS, GPU_IDS

# v11: 3 GPUs
_NUM_GPUS = NUM_GPUS  # 3
_GPU_IDS = GPU_IDS    # [0, 1, 2]

# Observation layout constants
_GPU_STATE_DIM = _NUM_GPUS * 3          # 9
_QUEUE_OFFSET = _GPU_STATE_DIM          # 9
_CAND_OFFSET = _QUEUE_OFFSET + NUM_MODEL_TYPES  # 9 + 9 = 18
_CACHE_OFFSET = _CAND_OFFSET + TOP_K * CANDIDATE_DIM  # 18 + 85 = 103
_GLOBAL_OFFSET = _CACHE_OFFSET + CACHE_DIM  # 103 + 27 = 130


class BaseScheduler:
    """Base class for all schedulers."""

    def __init__(self, name: str):
        self.name = name
        self.decisions = 0

    def select_action(self, observation: np.ndarray) -> int:
        raise NotImplementedError

    def reset(self):
        self.decisions = 0

    def _parse_observation(self, obs: np.ndarray) -> Dict:
        parsed = {}

        # GPU states: 3 × 3D
        for gid in _GPU_IDS:
            base = gid * 3
            parsed[f'gpu{gid}_mem_util'] = obs[base]
            parsed[f'gpu{gid}_compute_util'] = obs[base + 1]
            parsed[f'gpu{gid}_cache_fullness'] = obs[base + 2]

        # Queue states (9D): indices 9..17
        queue_names = ['esm2', 'proteinmpnn', 'esm3', 'colabfold', 'rfdiffusion',
                       'esm_if1', 'peptide_design', 'idr_generation', 'antibody_design']
        for i, name in enumerate(queue_names):
            parsed[f'queue_{name}'] = obs[_QUEUE_OFFSET + i]

        # Parse candidates (17D each: 9 one-hot + 8 features)
        candidates = []
        for i in range(TOP_K):
            offset = _CAND_OFFSET + i * CANDIDATE_DIM  # 18 + i*17
            model_onehot = obs[offset:offset + NUM_MODEL_TYPES]  # 9D
            exists = np.sum(model_onehot) > 0
            feat_offset = offset + NUM_MODEL_TYPES
            cand = {
                'model_onehot': model_onehot,
                'memory_norm': obs[feat_offset],
                'time_norm': obs[feat_offset + 1],
                'priority_norm': obs[feat_offset + 2],
                'is_pipeline': obs[feat_offset + 3],
                'pipeline_progress': obs[feat_offset + 4],
                'has_deadline': obs[feat_offset + 5],
                'deadline_urgency': obs[feat_offset + 6],
                'wait_time_norm': obs[feat_offset + 7],
                'exists': exists,
                'model_type': int(np.argmax(model_onehot)) if exists else -1,
            }
            candidates.append(cand)
        parsed['candidates'] = candidates

        # Parse GPU cache states (27D: 3 × 9D)
        for gid in _GPU_IDS:
            cache_start = _CACHE_OFFSET + gid * NUM_MODEL_TYPES
            parsed[f'gpu{gid}_cache'] = obs[cache_start:cache_start + NUM_MODEL_TYPES]

        # Parse global extras (2D)
        parsed['starvation_norm'] = obs[_GLOBAL_OFFSET]
        parsed['deadline_pressure'] = obs[_GLOBAL_OFFSET + 1]

        return parsed

    def _make_action(self, cand_idx: int, gpu_id: int) -> int:
        return cand_idx + gpu_id * TOP_K

    def _get_memory_req(self, model_type: int, gpu_id: int) -> float:
        profile = MODEL_PROFILES.get(model_type, {})
        return profile.get('memory_mb', {}).get(f'gpu_{gpu_id}', 4000)

    def _get_exec_time(self, model_type: int, gpu_id: int) -> float:
        profile = MODEL_PROFILES.get(model_type, {})
        return profile.get('time_s', {}).get(f'gpu_{gpu_id}', 10.0)

    def _gpu_free_mb(self, parsed: Dict, gpu_id: int) -> float:
        total = GPU_MEMORY_MB[gpu_id]
        util = parsed[f'gpu{gpu_id}_mem_util']
        return total * (1.0 - util)

    def _can_fit(self, parsed: Dict, model_type: int, gpu_id: int) -> bool:
        profile = MODEL_PROFILES.get(model_type, {})
        supported = profile.get('supported_gpus', _GPU_IDS)
        if gpu_id not in supported:
            return False
        mem_req = self._get_memory_req(model_type, gpu_id)
        free = self._gpu_free_mb(parsed, gpu_id)
        return free >= mem_req


class FIFOScheduler(BaseScheduler):
    """FIFO: first valid candidate, prefer fastest available GPU."""

    def __init__(self):
        super().__init__("FIFO")

    def select_action(self, observation: np.ndarray) -> int:
        self.decisions += 1
        parsed = self._parse_observation(observation)
        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            model_type = cand['model_type']
            for gpu_id in _GPU_IDS:
                if self._can_fit(parsed, model_type, gpu_id):
                    return self._make_action(i, gpu_id)
        return WAIT_ACTION


class RoundRobinScheduler(BaseScheduler):
    """Round-Robin: first valid candidate, cycle through GPUs."""

    def __init__(self):
        super().__init__("Round-Robin")
        self._last_gpu = 2  # start from GPU2, cycle 0→1→2→0

    def select_action(self, observation: np.ndarray) -> int:
        self.decisions += 1
        parsed = self._parse_observation(observation)
        next_gpu = (self._last_gpu + 1) % _NUM_GPUS

        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            model_type = cand['model_type']
            # Try next GPU first, then others in order
            for gpu_id in [next_gpu] + [g for g in _GPU_IDS if g != next_gpu]:
                if self._can_fit(parsed, model_type, gpu_id):
                    self._last_gpu = gpu_id
                    return self._make_action(i, gpu_id)
        return WAIT_ACTION

    def reset(self):
        super().reset()
        self._last_gpu = 2


class SJFScheduler(BaseScheduler):
    """Shortest Job First: pick candidate + GPU with shortest execution time."""

    def __init__(self):
        super().__init__("SJF")

    def select_action(self, observation: np.ndarray) -> int:
        self.decisions += 1
        parsed = self._parse_observation(observation)
        best_action = WAIT_ACTION
        best_time = float('inf')

        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            model_type = cand['model_type']
            for gpu_id in _GPU_IDS:
                if self._can_fit(parsed, model_type, gpu_id):
                    exec_time = self._get_exec_time(model_type, gpu_id)
                    if exec_time < best_time:
                        best_time = exec_time
                        best_action = self._make_action(i, gpu_id)
        return best_action


class BestFitScheduler(BaseScheduler):
    """Best-Fit: minimize wasted memory (tightest fit)."""

    def __init__(self):
        super().__init__("Best-Fit")

    def select_action(self, observation: np.ndarray) -> int:
        self.decisions += 1
        parsed = self._parse_observation(observation)
        best_action = WAIT_ACTION
        min_waste = float('inf')

        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            model_type = cand['model_type']
            for gpu_id in _GPU_IDS:
                if self._can_fit(parsed, model_type, gpu_id):
                    free = self._gpu_free_mb(parsed, gpu_id)
                    mem_req = self._get_memory_req(model_type, gpu_id)
                    waste = free - mem_req
                    if waste < min_waste:
                        min_waste = waste
                        best_action = self._make_action(i, gpu_id)
        return best_action


class MemoryFirstScheduler(BaseScheduler):
    """Memory-First: first valid candidate, GPU with most free memory."""

    def __init__(self):
        super().__init__("Memory-First")

    def select_action(self, observation: np.ndarray) -> int:
        self.decisions += 1
        parsed = self._parse_observation(observation)

        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            model_type = cand['model_type']
            best_gpu = None
            max_free = -1
            for gpu_id in _GPU_IDS:
                if self._can_fit(parsed, model_type, gpu_id):
                    free = self._gpu_free_mb(parsed, gpu_id)
                    if free > max_free:
                        max_free = free
                        best_gpu = gpu_id
            if best_gpu is not None:
                return self._make_action(i, best_gpu)
        return WAIT_ACTION


class ModelAwareScheduler(BaseScheduler):
    """
    Model-Aware: route models to preferred GPU based on size and speed tier.
    - Lightweight (ProteinMPNN, ESM-IF1, IDR, Antibody) → GPU 0 (3060, save 3090/5090)
    - Medium (ESM2, ESM3, RFdiffusion) → GPU 1 (3090)
    - Heavy/Large (ColabFold, PeptideDesign) → GPU 2 (5090, 32GB, fast)
    Fallback: any available GPU in order.
    """

    def __init__(self):
        super().__init__("Model-Aware")

    def select_action(self, observation: np.ndarray) -> int:
        self.decisions += 1
        parsed = self._parse_observation(observation)

        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            model_type = cand['model_type']

            # Tier routing for 3 GPUs
            if model_type in (ModelType.COLABFOLD, ModelType.PEPTIDE_DESIGN):
                # Heavy: prefer 5090 (32GB, fast)
                gpu_order = [2, 1]
            elif model_type in (ModelType.ESM2, ModelType.ESM3, ModelType.RFDIFFUSION):
                # Medium: prefer 3090
                gpu_order = [1, 2, 0]
            else:
                # Lightweight: prefer 3060 (free up 3090/5090)
                gpu_order = [0, 1, 2]

            for gpu_id in gpu_order:
                if self._can_fit(parsed, model_type, gpu_id):
                    return self._make_action(i, gpu_id)
        return WAIT_ACTION


class EDFScheduler(BaseScheduler):
    """Earliest Deadline First: most urgent deadline candidate gets fastest GPU."""

    def __init__(self):
        super().__init__("EDF")

    def select_action(self, observation: np.ndarray) -> int:
        self.decisions += 1
        parsed = self._parse_observation(observation)

        best_deadline_action = WAIT_ACTION
        best_urgency = -1

        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            if cand['has_deadline'] > 0.5 and cand['deadline_urgency'] > best_urgency:
                model_type = cand['model_type']
                best_gpu = None
                best_time = float('inf')
                for gpu_id in _GPU_IDS:
                    if self._can_fit(parsed, model_type, gpu_id):
                        exec_time = self._get_exec_time(model_type, gpu_id)
                        if exec_time < best_time:
                            best_time = exec_time
                            best_gpu = gpu_id
                if best_gpu is not None:
                    best_urgency = cand['deadline_urgency']
                    best_deadline_action = self._make_action(i, best_gpu)

        if best_deadline_action != WAIT_ACTION:
            return best_deadline_action

        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            model_type = cand['model_type']
            for gpu_id in _GPU_IDS:
                if self._can_fit(parsed, model_type, gpu_id):
                    return self._make_action(i, gpu_id)
        return WAIT_ACTION


class PipelineAwareScheduler(BaseScheduler):
    """Pipeline-Aware: prefer pipeline tasks, route by stage progress."""

    def __init__(self):
        super().__init__("Pipeline-Aware")

    def select_action(self, observation: np.ndarray) -> int:
        self.decisions += 1
        parsed = self._parse_observation(observation)

        best_pipe_action = WAIT_ACTION
        best_pipe_score = -1

        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            if cand['is_pipeline'] <= 0.5:
                continue

            progress = cand['pipeline_progress']
            has_deadline = cand['has_deadline'] > 0.5
            score = progress + (0.5 if has_deadline else 0)

            if score > best_pipe_score:
                model_type = cand['model_type']
                if progress > 0.5 or has_deadline:
                    # Late stage / deadline: use fastest GPU
                    best_gpu = None
                    best_time = float('inf')
                    for gpu_id in _GPU_IDS:
                        if self._can_fit(parsed, model_type, gpu_id):
                            exec_time = self._get_exec_time(model_type, gpu_id)
                            if exec_time < best_time:
                                best_time = exec_time
                                best_gpu = gpu_id
                else:
                    # Early stage: use GPU with most free memory
                    best_gpu = None
                    max_free = -1
                    for gpu_id in _GPU_IDS:
                        if self._can_fit(parsed, model_type, gpu_id):
                            free = self._gpu_free_mb(parsed, gpu_id)
                            if free > max_free:
                                max_free = free
                                best_gpu = gpu_id

                if best_gpu is not None:
                    best_pipe_score = score
                    best_pipe_action = self._make_action(i, best_gpu)

        if best_pipe_action != WAIT_ACTION:
            return best_pipe_action

        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            model_type = cand['model_type']
            for gpu_id in _GPU_IDS:
                if self._can_fit(parsed, model_type, gpu_id):
                    return self._make_action(i, gpu_id)
        return WAIT_ACTION


class AffinitySJFScheduler(BaseScheduler):
    """
    Affinity-SJF: Cache-aware Shortest Job First.

    Computes effective execution time including model loading overhead for
    cache misses. Prefers (candidate, GPU) pairs where model is already cached.
    Extended for 3 GPUs: checks all 3 GPU caches.

    This is the strongest heuristic baseline and the BC expert.
    """

    def __init__(self):
        super().__init__("Affinity-SJF")

    def _is_model_cached(self, parsed: Dict, model_type: int, gpu_id: int) -> bool:
        cache_key = f'gpu{gpu_id}_cache'
        cache_vec = parsed.get(cache_key, np.zeros(NUM_MODEL_TYPES))
        if 0 <= model_type < len(cache_vec):
            return cache_vec[model_type] > 0.5
        return False

    def _get_effective_time(self, model_type: int, gpu_id: int, cached: bool) -> float:
        exec_time = self._get_exec_time(model_type, gpu_id)
        if not cached:
            loading_info = MODEL_LOADING_TIMES.get(model_type, {})
            loading_time = loading_info.get('loading_s', {}).get(f'gpu_{gpu_id}', 2.0)
            exec_time += loading_time
        return exec_time

    def select_action(self, observation: np.ndarray) -> int:
        self.decisions += 1
        parsed = self._parse_observation(observation)

        best_action = WAIT_ACTION
        best_eff_time = float('inf')

        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            model_type = cand['model_type']
            for gpu_id in _GPU_IDS:
                if self._can_fit(parsed, model_type, gpu_id):
                    cached = self._is_model_cached(parsed, model_type, gpu_id)
                    eff_time = self._get_effective_time(model_type, gpu_id, cached)
                    if eff_time < best_eff_time:
                        best_eff_time = eff_time
                        best_action = self._make_action(i, gpu_id)
        return best_action


class ModelAwareCacheScheduler(BaseScheduler):
    """
    Hybrid expert: model_aware tier routing + affinity_sjf cache awareness.

    Combines the throughput advantage of model_aware (GPU tier routing → higher
    utilization, prevents GPU starvation) with cache-aware tie-breaking from
    affinity_sjf (avoid model loading overhead).

    Decision logic:
    1. For each candidate, determine GPU preference order by model tier:
       - Heavy (ColabFold, PeptideDesign) → prefer GPU2 (5090), fallback GPU1
       - Medium (ESM2, ESM3, RFdiffusion) → prefer GPU1 (3090), fallback GPU2/GPU0
       - Lightweight (MPNN, IF1, IDR, Antibody) → prefer GPU0 (3060), fallback GPU1/GPU2
    2. Score each valid (candidate, GPU) pair by effective execution time + tier penalty
    3. Prefer cached models (score bonus for cache hit)
    4. Pick globally best-scoring (candidate, GPU) pair
    """

    def __init__(self):
        super().__init__("ModelAwareCache")

    def _is_model_cached(self, parsed: Dict, model_type: int, gpu_id: int) -> bool:
        cache_vec = parsed.get(f'gpu{gpu_id}_cache', np.zeros(NUM_MODEL_TYPES))
        if 0 <= model_type < len(cache_vec):
            return cache_vec[model_type] > 0.5
        return False

    def _get_effective_time(self, model_type: int, gpu_id: int, cached: bool) -> float:
        exec_time = self._get_exec_time(model_type, gpu_id)
        if not cached:
            loading_info = MODEL_LOADING_TIMES.get(model_type, {})
            exec_time += loading_info.get('loading_s', {}).get(f'gpu_{gpu_id}', 2.0)
        return exec_time

    def select_action(self, observation: np.ndarray) -> int:
        self.decisions += 1
        parsed = self._parse_observation(observation)
        best_action = WAIT_ACTION
        best_score = float('inf')

        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            model_type = cand['model_type']

            # model_aware tier routing
            if model_type in (ModelType.COLABFOLD, ModelType.PEPTIDE_DESIGN):
                gpu_order = [2, 1]  # Heavy → 5090, fallback 3090
            elif model_type in (ModelType.ESM2, ModelType.ESM3, ModelType.RFDIFFUSION):
                gpu_order = [1, 2, 0]  # Medium → 3090, fallback 5090/3060
            else:
                gpu_order = [0, 1, 2]  # Lightweight → 3060, fallback others

            for rank, gpu_id in enumerate(gpu_order):
                if self._can_fit(parsed, model_type, gpu_id):
                    cached = self._is_model_cached(parsed, model_type, gpu_id)
                    eff_time = self._get_effective_time(model_type, gpu_id, cached)
                    # Tier penalty: prefer model_aware-recommended GPU
                    score = eff_time + rank * 2.0
                    # Cache hit bonus: prefer GPUs where model is already loaded
                    if cached:
                        score -= 1.5
                    if score < best_score:
                        best_score = score
                        best_action = self._make_action(i, gpu_id)

        return best_action


class DeadlineAwareCacheScheduler(BaseScheduler):
    """
    Enhanced expert: model_aware_cache + deadline urgency + pipeline progress.

    Extends ModelAwareCacheScheduler with awareness of:
    - Deadline urgency: prioritize tasks close to their deadline
    - Pipeline progress: prioritize later-stage pipeline tasks
    - Wait time: prevent starvation of long-waiting tasks

    Used as BC teacher (NOT a baseline) to train RL policies that are
    natively aware of deadlines and pipelines — something model_aware_cache ignores.
    """

    def __init__(self):
        super().__init__("DeadlineAwareCache")

    def _is_model_cached(self, parsed, model_type, gpu_id):
        cache_vec = parsed.get(f'gpu{gpu_id}_cache', np.zeros(NUM_MODEL_TYPES))
        if 0 <= model_type < len(cache_vec):
            return cache_vec[model_type] > 0.5
        return False

    def _get_effective_time(self, model_type, gpu_id, cached):
        exec_time = self._get_exec_time(model_type, gpu_id)
        if not cached:
            loading_info = MODEL_LOADING_TIMES.get(model_type, {})
            exec_time += loading_info.get('loading_s', {}).get(f'gpu_{gpu_id}', 2.0)
        return exec_time

    def select_action(self, observation: np.ndarray) -> int:
        self.decisions += 1
        parsed = self._parse_observation(observation)
        best_action = WAIT_ACTION
        best_score = float('inf')

        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            model_type = cand['model_type']
            urgency = cand.get('deadline_urgency', 0.0)
            pipeline_prog = cand.get('pipeline_progress', 0.0)
            is_pipeline = cand.get('is_pipeline', 0.0)
            wait_norm = cand.get('wait_time_norm', 0.0)

            # model_aware tier routing (same as ModelAwareCacheScheduler)
            if model_type in (ModelType.COLABFOLD, ModelType.PEPTIDE_DESIGN):
                gpu_order = [2, 1]
            elif model_type in (ModelType.ESM2, ModelType.ESM3, ModelType.RFDIFFUSION):
                gpu_order = [1, 2, 0]
            else:
                gpu_order = [0, 1, 2]

            for rank, gpu_id in enumerate(gpu_order):
                if self._can_fit(parsed, model_type, gpu_id):
                    cached = self._is_model_cached(parsed, model_type, gpu_id)
                    eff_time = self._get_effective_time(model_type, gpu_id, cached)
                    # Base score: effective time + tier penalty (same as model_aware_cache)
                    score = eff_time + rank * 2.0
                    # Cache hit bonus (same as model_aware_cache)
                    if cached:
                        score -= 1.5
                    # NEW: Deadline urgency — small tie-breaking bonus for urgent tasks
                    score -= urgency * 0.5
                    # NEW: Pipeline progress — small bonus for later pipeline stages
                    if is_pipeline > 0.5:
                        score -= pipeline_prog * 0.3
                    # NEW: Anti-starvation — tiny bonus for long-waiting tasks
                    score -= wait_norm * 0.2

                    if score < best_score:
                        best_score = score
                        best_action = self._make_action(i, gpu_id)

        return best_action


# Registry
BASELINE_SCHEDULERS = {
    'fifo': FIFOScheduler,
    'round_robin': RoundRobinScheduler,
    'sjf': SJFScheduler,
    'best_fit': BestFitScheduler,
    'memory_first': MemoryFirstScheduler,
    'model_aware': ModelAwareScheduler,
    'edf': EDFScheduler,
    'pipeline_aware': PipelineAwareScheduler,
    'affinity_sjf': AffinitySJFScheduler,
    'model_aware_cache': ModelAwareCacheScheduler,
}


# Teacher-only schedulers (not in baselines for evaluation)
_TEACHER_SCHEDULERS = {
    'deadline_aware_cache': DeadlineAwareCacheScheduler,
}


def get_scheduler(name: str) -> BaseScheduler:
    cls = BASELINE_SCHEDULERS.get(name.lower())
    if cls is None:
        cls = _TEACHER_SCHEDULERS.get(name.lower())
    if cls is None:
        raise ValueError(f"Unknown scheduler: {name}. Available: "
                         f"{list(BASELINE_SCHEDULERS.keys()) + list(_TEACHER_SCHEDULERS.keys())}")
    return cls()
