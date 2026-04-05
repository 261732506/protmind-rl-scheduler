"""
N-GPU Baseline Scheduling Algorithms.

All baselines parameterized for arbitrary GPU count via topology config.
ModelAware uses dynamic tier routing based on GPU VRAM sorting.
"""

import numpy as np
from typing import Dict, List
from .task_queue import (
    ModelType, NUM_MODEL_TYPES, MODEL_PROFILES_BY_CARD,
)
from .scheduling_env import TOP_K, CANDIDATE_DIM, GLOBAL_EXTRA


class BaseScheduler:
    """Base class for N-GPU schedulers."""

    def __init__(self, name: str, topology):
        self.name = name
        self.topology = topology
        self.num_gpus = len(topology)
        self.gpu_ids = list(range(self.num_gpus))
        self.decisions = 0

        # Compute observation layout offsets dynamically
        self._gpu_state_dim = self.num_gpus * 3
        self._queue_offset = self._gpu_state_dim
        self._cand_offset = self._queue_offset + NUM_MODEL_TYPES
        self._cache_offset = self._cand_offset + TOP_K * CANDIDATE_DIM
        self._global_offset = self._cache_offset + self.num_gpus * NUM_MODEL_TYPES

        # Action dims
        self.action_dim = self.num_gpus * TOP_K + 1
        self.wait_action = self.action_dim - 1

        # Per-GPU memory for free-space calculation
        self._gpu_memory = {g['gpu_id']: g['memory_total_mb'] for g in topology}
        self._gpu_card_type = {g['gpu_id']: g['card_type'] for g in topology}

        # Build model support map: model_type -> list of supported gpu_ids
        self._model_support = {}
        for mt in ModelType:
            sup = []
            for g in topology:
                prof = MODEL_PROFILES_BY_CARD.get(mt, {}).get(g['card_type'], {})
                if prof.get('supported', False):
                    sup.append(g['gpu_id'])
            self._model_support[mt] = sup

    def select_action(self, observation: np.ndarray) -> int:
        raise NotImplementedError

    def reset(self):
        self.decisions = 0

    def _parse_observation(self, obs: np.ndarray) -> Dict:
        parsed = {}

        for gid in self.gpu_ids:
            base = gid * 3
            parsed[f'gpu{gid}_mem_util'] = obs[base]
            parsed[f'gpu{gid}_compute_util'] = obs[base + 1]
            parsed[f'gpu{gid}_cache_fullness'] = obs[base + 2]

        candidates = []
        for i in range(TOP_K):
            offset = self._cand_offset + i * CANDIDATE_DIM
            model_onehot = obs[offset:offset + NUM_MODEL_TYPES]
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

        for gid in self.gpu_ids:
            cache_start = self._cache_offset + gid * NUM_MODEL_TYPES
            parsed[f'gpu{gid}_cache'] = obs[cache_start:cache_start + NUM_MODEL_TYPES]

        parsed['starvation_norm'] = obs[self._global_offset]
        parsed['deadline_pressure'] = obs[self._global_offset + 1]
        return parsed

    def _make_action(self, cand_idx: int, gpu_id: int) -> int:
        return gpu_id * TOP_K + cand_idx

    def _get_memory_req(self, model_type: int, gpu_id: int) -> float:
        ctype = self._gpu_card_type.get(gpu_id, 'rtx3090')
        prof = MODEL_PROFILES_BY_CARD.get(model_type, {}).get(ctype, {})
        return prof.get('memory_mb', 4000)

    def _get_exec_time(self, model_type: int, gpu_id: int) -> float:
        ctype = self._gpu_card_type.get(gpu_id, 'rtx3090')
        prof = MODEL_PROFILES_BY_CARD.get(model_type, {}).get(ctype, {})
        return prof.get('time_s', 10.0)

    def _get_loading_time(self, model_type: int, gpu_id: int) -> float:
        from .task_queue import MODEL_LOADING_TIMES_BY_CARD
        ctype = self._gpu_card_type.get(gpu_id, 'rtx3090')
        return MODEL_LOADING_TIMES_BY_CARD.get(model_type, {}).get(ctype, 2.0)

    def _gpu_free_mb(self, parsed: Dict, gpu_id: int) -> float:
        total = self._gpu_memory.get(gpu_id, 24576)
        util = parsed.get(f'gpu{gpu_id}_mem_util', 0)
        return total * (1.0 - util)

    def _can_fit(self, parsed: Dict, model_type: int, gpu_id: int) -> bool:
        supported = self._model_support.get(model_type, self.gpu_ids)
        if gpu_id not in supported:
            return False
        mem_req = self._get_memory_req(model_type, gpu_id)
        free = self._gpu_free_mb(parsed, gpu_id)
        return free >= mem_req

    def _is_model_cached(self, parsed: Dict, model_type: int, gpu_id: int) -> bool:
        cache_vec = parsed.get(f'gpu{gpu_id}_cache', np.zeros(NUM_MODEL_TYPES))
        if 0 <= model_type < len(cache_vec):
            return cache_vec[model_type] > 0.5
        return False


class FIFOScheduler(BaseScheduler):
    def __init__(self, topology):
        super().__init__("FIFO", topology)

    def select_action(self, obs):
        self.decisions += 1
        parsed = self._parse_observation(obs)
        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            for gpu_id in self.gpu_ids:
                if self._can_fit(parsed, cand['model_type'], gpu_id):
                    return self._make_action(i, gpu_id)
        return self.wait_action


class RoundRobinScheduler(BaseScheduler):
    def __init__(self, topology):
        super().__init__("Round-Robin", topology)
        self._last_gpu = self.num_gpus - 1

    def select_action(self, obs):
        self.decisions += 1
        parsed = self._parse_observation(obs)
        next_gpu = (self._last_gpu + 1) % self.num_gpus
        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            mt = cand['model_type']
            for gpu_id in [next_gpu] + [g for g in self.gpu_ids if g != next_gpu]:
                if self._can_fit(parsed, mt, gpu_id):
                    self._last_gpu = gpu_id
                    return self._make_action(i, gpu_id)
        return self.wait_action

    def reset(self):
        super().reset()
        self._last_gpu = self.num_gpus - 1


class SJFScheduler(BaseScheduler):
    def __init__(self, topology):
        super().__init__("SJF", topology)

    def select_action(self, obs):
        self.decisions += 1
        parsed = self._parse_observation(obs)
        best_action = self.wait_action
        best_time = float('inf')
        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            mt = cand['model_type']
            for gpu_id in self.gpu_ids:
                if self._can_fit(parsed, mt, gpu_id):
                    t = self._get_exec_time(mt, gpu_id)
                    if t < best_time:
                        best_time = t
                        best_action = self._make_action(i, gpu_id)
        return best_action


class BestFitScheduler(BaseScheduler):
    def __init__(self, topology):
        super().__init__("Best-Fit", topology)

    def select_action(self, obs):
        self.decisions += 1
        parsed = self._parse_observation(obs)
        best_action = self.wait_action
        min_waste = float('inf')
        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            mt = cand['model_type']
            for gpu_id in self.gpu_ids:
                if self._can_fit(parsed, mt, gpu_id):
                    waste = self._gpu_free_mb(parsed, gpu_id) - self._get_memory_req(mt, gpu_id)
                    if waste < min_waste:
                        min_waste = waste
                        best_action = self._make_action(i, gpu_id)
        return best_action


class MemoryFirstScheduler(BaseScheduler):
    def __init__(self, topology):
        super().__init__("Memory-First", topology)

    def select_action(self, obs):
        self.decisions += 1
        parsed = self._parse_observation(obs)
        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            mt = cand['model_type']
            best_gpu = None
            max_free = -1
            for gpu_id in self.gpu_ids:
                if self._can_fit(parsed, mt, gpu_id):
                    free = self._gpu_free_mb(parsed, gpu_id)
                    if free > max_free:
                        max_free = free
                        best_gpu = gpu_id
            if best_gpu is not None:
                return self._make_action(i, best_gpu)
        return self.wait_action


class ModelAwareScheduler(BaseScheduler):
    """Dynamic tier routing: sort GPUs by VRAM, route heavy models to top tier."""

    def __init__(self, topology):
        super().__init__("Model-Aware", topology)
        # Sort GPUs by VRAM ascending
        sorted_gpus = sorted(self.gpu_ids,
                             key=lambda gid: topology[gid]['memory_total_mb'])
        self._heavy_order = list(reversed(sorted_gpus))      # big VRAM first
        mid = len(sorted_gpus) // 2
        self._medium_order = sorted_gpus[mid:] + sorted_gpus[:mid]  # mid-tier first
        self._light_order = sorted_gpus                       # small VRAM first

    def select_action(self, obs):
        self.decisions += 1
        parsed = self._parse_observation(obs)
        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            mt = cand['model_type']
            if mt in (ModelType.COLABFOLD, ModelType.PEPTIDE_DESIGN):
                gpu_order = self._heavy_order
            elif mt in (ModelType.ESM2, ModelType.ESM3, ModelType.RFDIFFUSION):
                gpu_order = self._medium_order
            else:
                gpu_order = self._light_order
            for gpu_id in gpu_order:
                if self._can_fit(parsed, mt, gpu_id):
                    return self._make_action(i, gpu_id)
        return self.wait_action


class EDFScheduler(BaseScheduler):
    def __init__(self, topology):
        super().__init__("EDF", topology)

    def select_action(self, obs):
        self.decisions += 1
        parsed = self._parse_observation(obs)
        best_action = self.wait_action
        best_urgency = -1
        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            if cand['has_deadline'] > 0.5 and cand['deadline_urgency'] > best_urgency:
                mt = cand['model_type']
                best_gpu = None
                best_time = float('inf')
                for gpu_id in self.gpu_ids:
                    if self._can_fit(parsed, mt, gpu_id):
                        t = self._get_exec_time(mt, gpu_id)
                        if t < best_time:
                            best_time = t
                            best_gpu = gpu_id
                if best_gpu is not None:
                    best_urgency = cand['deadline_urgency']
                    best_action = self._make_action(i, best_gpu)
        if best_action != self.wait_action:
            return best_action
        # Fallback: first fit
        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            for gpu_id in self.gpu_ids:
                if self._can_fit(parsed, cand['model_type'], gpu_id):
                    return self._make_action(i, gpu_id)
        return self.wait_action


class AffinitySJFScheduler(BaseScheduler):
    def __init__(self, topology):
        super().__init__("Affinity-SJF", topology)

    def _get_effective_time(self, model_type, gpu_id, cached):
        t = self._get_exec_time(model_type, gpu_id)
        if not cached:
            t += self._get_loading_time(model_type, gpu_id)
        return t

    def select_action(self, obs):
        self.decisions += 1
        parsed = self._parse_observation(obs)
        best_action = self.wait_action
        best_eff = float('inf')
        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            mt = cand['model_type']
            for gpu_id in self.gpu_ids:
                if self._can_fit(parsed, mt, gpu_id):
                    cached = self._is_model_cached(parsed, mt, gpu_id)
                    eff = self._get_effective_time(mt, gpu_id, cached)
                    if eff < best_eff:
                        best_eff = eff
                        best_action = self._make_action(i, gpu_id)
        return best_action


class ModelAwareCacheScheduler(BaseScheduler):
    """Hybrid: model_aware tier routing + cache-aware tie-breaking."""

    def __init__(self, topology):
        super().__init__("ModelAwareCache", topology)
        sorted_gpus = sorted(self.gpu_ids,
                             key=lambda gid: topology[gid]['memory_total_mb'])
        self._heavy_order = list(reversed(sorted_gpus))
        mid = len(sorted_gpus) // 2
        self._medium_order = sorted_gpus[mid:] + sorted_gpus[:mid]
        self._light_order = sorted_gpus

    def select_action(self, obs):
        self.decisions += 1
        parsed = self._parse_observation(obs)
        best_action = self.wait_action
        best_score = float('inf')
        for i, cand in enumerate(parsed['candidates']):
            if not cand['exists']:
                continue
            mt = cand['model_type']
            if mt in (ModelType.COLABFOLD, ModelType.PEPTIDE_DESIGN):
                gpu_order = self._heavy_order
            elif mt in (ModelType.ESM2, ModelType.ESM3, ModelType.RFDIFFUSION):
                gpu_order = self._medium_order
            else:
                gpu_order = self._light_order
            for rank, gpu_id in enumerate(gpu_order):
                if self._can_fit(parsed, mt, gpu_id):
                    cached = self._is_model_cached(parsed, mt, gpu_id)
                    eff = self._get_exec_time(mt, gpu_id)
                    if not cached:
                        eff += self._get_loading_time(mt, gpu_id)
                    score = eff + rank * 2.0
                    if cached:
                        score -= 1.5
                    if score < best_score:
                        best_score = score
                        best_action = self._make_action(i, gpu_id)
        return best_action


# Registry — all schedulers take topology as constructor arg
BASELINE_SCHEDULER_CLASSES = {
    'fifo': FIFOScheduler,
    'round_robin': RoundRobinScheduler,
    'sjf': SJFScheduler,
    'best_fit': BestFitScheduler,
    'memory_first': MemoryFirstScheduler,
    'model_aware': ModelAwareScheduler,
    'edf': EDFScheduler,
    'affinity_sjf': AffinitySJFScheduler,
    'model_aware_cache': ModelAwareCacheScheduler,
}


def get_scheduler(name: str, topology) -> BaseScheduler:
    cls = BASELINE_SCHEDULER_CLASSES.get(name.lower())
    if cls is None:
        raise ValueError(f"Unknown scheduler: {name}. Available: {list(BASELINE_SCHEDULER_CLASSES.keys())}")
    return cls(topology)
