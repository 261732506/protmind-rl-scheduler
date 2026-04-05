"""
Real State Adapter: Maps real Django/GPU state to the 96D RL observation vector.

This bridges the gap between the simulation environment (which generates synthetic
observations) and real system state (Django models, NVML GPU metrics).

The 96D observation matches proteinmind/infrastructure/scheduling_env.py:
  - GPU states (6D): [gpu0_mem_util, gpu0_compute_util, gpu0_task_ratio,
                       gpu1_mem_util, gpu1_compute_util, gpu1_task_ratio]
  - Queue states (6D): per-model-type normalized waiting counts
  - Top-K candidate features (70D = 5 * 14D):
      [model_type_one_hot(6D), mem_req_norm, time_norm,
       priority_norm, is_pipeline, pipeline_progress,
       has_deadline, deadline_urgency, wait_time_norm]
  - GPU cache states (12D): per-GPU cached model one-hot (2 * 6D)
  - Starvation count (1D): tasks waiting > threshold
  - Deadline pressure (1D): mean urgency of deadline tasks
"""

import time
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple, Any

logger = logging.getLogger(__name__)

from .task_queue import ModelType, MODEL_PROFILES, NUM_MODEL_TYPES
from .scheduling_env import (
    TOP_K, CANDIDATE_DIM, CACHE_DIM, GLOBAL_EXTRA,
    STATE_DIM, ACTION_DIM, WAIT_ACTION,
    STARVATION_THRESHOLD_S,
)
from .gpu_monitor import GPUMonitor

# Mapping from Django workflow_type to ModelType
WORKFLOW_TO_MODEL = {
    'design_from_scratch': ModelType.RFDIFFUSION,
    'de_novo_design': ModelType.RFDIFFUSION,
    'functional_design': ModelType.RFDIFFUSION,
    'protein_improvement': ModelType.ESM_IF1,
    'structure_prediction': ModelType.COLABFOLD,
    'sequence_optimization': ModelType.PROTEINMPNN,
}

# Mapping from WorkflowStep model_name to ModelType
STEP_MODEL_TO_TYPE = {
    'ESM-2': ModelType.ESM2,
    'ESM2': ModelType.ESM2,
    'esm2': ModelType.ESM2,
    'ESM-2 3B': ModelType.ESM2,
    'ProteinMPNN': ModelType.PROTEINMPNN,
    'proteinmpnn': ModelType.PROTEINMPNN,
    'ESM-3': ModelType.ESM3,
    'esm3': ModelType.ESM3,
    'ESM3': ModelType.ESM3,
    'ColabFold': ModelType.COLABFOLD,
    'colabfold': ModelType.COLABFOLD,
    'AlphaFold2': ModelType.COLABFOLD,
    'RFdiffusion': ModelType.RFDIFFUSION,
    'rfdiffusion': ModelType.RFDIFFUSION,
    'ESM-IF1': ModelType.ESM_IF1,
    'esm_if1': ModelType.ESM_IF1,
}


class RealStateAdapter:
    """Translates real system state into the 96D observation vector."""

    def __init__(self):
        self.gpu_monitor = GPUMonitor()
        self._model_cache_state = {0: set(), 1: set()}  # Track loaded models per GPU
        self._start_time = time.time()

    def build_observation(self, job=None, pending_jobs=None,
                         gpu_state_override=None) -> Tuple[np.ndarray, np.ndarray]:
        """Build 96D observation and action mask from real state.

        Args:
            job: Current Django WorkflowJob to schedule (or None)
            pending_jobs: List of pending WorkflowJob instances (or None to query DB)
            gpu_state_override: Optional dict to override GPU state (for testing)

        Returns:
            (observation, action_mask) - both numpy arrays
        """
        obs = np.zeros(STATE_DIM, dtype=np.float32)
        idx = 0

        # 1. GPU states (6D)
        gpu_vec = self._get_gpu_state(gpu_state_override)
        obs[idx:idx + 6] = gpu_vec
        idx += 6

        # 2. Queue states (6D)
        queue_vec = self._get_queue_state(pending_jobs)
        obs[idx:idx + NUM_MODEL_TYPES] = queue_vec
        idx += NUM_MODEL_TYPES

        # 3. Top-K candidate features (70D = 5 * 14D)
        candidates = self._get_candidates(job, pending_jobs)
        for k in range(TOP_K):
            if k < len(candidates):
                obs[idx:idx + CANDIDATE_DIM] = candidates[k]
            # else: zero-padded
            idx += CANDIDATE_DIM

        # 4. Cache states (12D)
        cache_vec = self._get_cache_state()
        obs[idx:idx + CACHE_DIM] = cache_vec
        idx += CACHE_DIM

        # 5. Global extras (2D)
        starvation, deadline_pressure = self._get_global_extras(pending_jobs)
        obs[idx] = starvation
        obs[idx + 1] = deadline_pressure
        idx += GLOBAL_EXTRA

        assert idx == STATE_DIM, f"Observation dim mismatch: {idx} != {STATE_DIM}"

        # Action mask
        action_mask = self._build_action_mask(candidates, gpu_state_override)

        return obs, action_mask

    def _get_gpu_state(self, override=None) -> np.ndarray:
        """Get 6D GPU state vector from NVML or override."""
        if override:
            return np.array([
                override.get('gpu0_mem_util', 0),
                override.get('gpu0_compute_util', 0),
                override.get('gpu0_task_ratio', 0),
                override.get('gpu1_mem_util', 0),
                override.get('gpu1_compute_util', 0),
                override.get('gpu1_task_ratio', 0),
            ], dtype=np.float32)

        self.gpu_monitor.update()
        vec = np.array(self.gpu_monitor.get_state_vector(), dtype=np.float32)
        if len(vec) < 6:
            vec = np.pad(vec, (0, 6 - len(vec)))
        return vec[:6]

    def _get_queue_state(self, pending_jobs=None) -> np.ndarray:
        """Get 6D queue state (per-model waiting counts, normalized)."""
        counts = np.zeros(NUM_MODEL_TYPES, dtype=np.float32)

        if pending_jobs is None:
            pending_jobs = self._query_pending_jobs()

        for job in pending_jobs:
            mt = self._job_to_model_type(job)
            if mt is not None and 0 <= mt < NUM_MODEL_TYPES:
                counts[mt] += 1

        # Normalize by max expected queue (10 tasks)
        return np.clip(counts / 10.0, 0, 1)

    def _get_candidates(self, current_job=None, pending_jobs=None) -> List[np.ndarray]:
        """Get top-K candidate feature vectors (each 14D)."""
        if pending_jobs is None:
            pending_jobs = self._query_pending_jobs()

        # Include current job as first candidate
        all_jobs = []
        if current_job is not None:
            all_jobs.append(current_job)
        for j in pending_jobs:
            if current_job is None or self._get_job_id(j) != self._get_job_id(current_job):
                all_jobs.append(j)

        # Take top K (ordered by created_at)
        candidates = []
        for j in all_jobs[:TOP_K]:
            feat = self._job_to_features(j)
            candidates.append(feat)

        return candidates

    def _job_to_features(self, job) -> np.ndarray:
        """Convert a job to 14D feature vector."""
        feat = np.zeros(CANDIDATE_DIM, dtype=np.float32)

        mt = self._job_to_model_type(job)
        if mt is not None and 0 <= mt < NUM_MODEL_TYPES:
            feat[mt] = 1.0  # one-hot (6D)

        # Memory requirement (normalized by 24GB)
        profile = MODEL_PROFILES.get(mt, {})
        mem = 0
        if isinstance(profile, dict):
            mem_dict = profile.get('memory_mb', {})
            mem = max(mem_dict.values()) if mem_dict else 0
        feat[6] = min(mem / 24576.0, 1.0)

        # Execution time (normalized by 30s)
        time_dict = profile.get('time_s', {}) if isinstance(profile, dict) else {}
        exec_time = max(time_dict.values()) if time_dict else 5.0
        feat[7] = min(exec_time / 30.0, 1.0)

        # Priority (normalized)
        feat[8] = 0.5  # Default normal priority

        # Is pipeline
        if hasattr(job, 'total_steps'):
            feat[9] = 1.0 if job.total_steps > 1 else 0.0
        feat[10] = 0.0  # pipeline_progress placeholder

        # Deadline
        feat[11] = 0.0  # has_deadline
        feat[12] = 0.0  # deadline_urgency

        # Wait time (normalized by 120s)
        wait_s = self._get_wait_time(job)
        feat[13] = min(wait_s / 120.0, 1.0)

        return feat

    def _get_cache_state(self) -> np.ndarray:
        """Get 12D cache state (6D per GPU, binary: model loaded or not)."""
        vec = np.zeros(CACHE_DIM, dtype=np.float32)
        for gpu_id in [0, 1]:
            offset = gpu_id * NUM_MODEL_TYPES
            for mt in self._model_cache_state.get(gpu_id, set()):
                if 0 <= mt < NUM_MODEL_TYPES:
                    vec[offset + mt] = 1.0
        return vec

    def _get_global_extras(self, pending_jobs=None) -> Tuple[float, float]:
        """Get starvation count and deadline pressure."""
        if pending_jobs is None:
            pending_jobs = self._query_pending_jobs()

        starvation_count = 0
        for j in pending_jobs:
            wait_s = self._get_wait_time(j)
            if wait_s > STARVATION_THRESHOLD_S:
                starvation_count += 1

        # Normalize starvation (by 10)
        starvation = min(starvation_count / 10.0, 1.0)
        deadline_pressure = 0.0  # Placeholder

        return starvation, deadline_pressure

    def _build_action_mask(self, candidates, gpu_override=None) -> np.ndarray:
        """Build action mask: which (candidate, GPU) pairs are valid.

        Respects MODEL_PROFILES['supported_gpus'] — e.g. ColabFold is GPU1-only
        because RTX 3060 (12GB) cannot fit ColabFold (10GB) with CUDA overhead.
        """
        mask = np.zeros(ACTION_DIM, dtype=np.float32)

        # Wait is always valid
        mask[WAIT_ACTION] = 1.0

        for k in range(min(len(candidates), TOP_K)):
            feat = candidates[k]
            # Decode model type from one-hot (first 6D of candidate feature)
            model_type = int(np.argmax(feat[:NUM_MODEL_TYPES]))
            profile = MODEL_PROFILES.get(model_type, {})
            supported = profile.get('supported_gpus', [0, 1])

            if 0 in supported:
                mask[k] = 1.0           # GPU 0 action
            if 1 in supported:
                mask[TOP_K + k] = 1.0   # GPU 1 action

        return mask

    # ---------- Helper methods ----------

    def _query_pending_jobs(self) -> List:
        """Query pending jobs from Django database."""
        try:
            from backend.workflows.models import WorkflowJob
            return list(WorkflowJob.objects.filter(
                status='pending'
            ).order_by('created_at')[:20])
        except Exception as e:
            logger.debug("Cannot query WorkflowJob: %s", e)
            return []

    def _job_to_model_type(self, job) -> Optional[int]:
        """Map a job to ModelType integer."""
        if isinstance(job, dict):
            wtype = job.get('workflow_type', '')
            model_name = job.get('model_name', '')
        elif hasattr(job, 'workflow_type'):
            wtype = job.workflow_type
            model_name = getattr(job, 'model_name', '')
        else:
            return None

        # Try model_name mapping first
        if model_name and model_name in STEP_MODEL_TO_TYPE:
            return int(STEP_MODEL_TO_TYPE[model_name])

        # Fall back to workflow_type mapping
        if wtype in WORKFLOW_TO_MODEL:
            return int(WORKFLOW_TO_MODEL[wtype])

        return int(ModelType.ESM2)  # Default

    def _get_job_id(self, job):
        """Get job ID from various job representations."""
        if isinstance(job, dict):
            return job.get('id')
        return getattr(job, 'id', None)

    def _get_wait_time(self, job) -> float:
        """Get waiting time in seconds."""
        if isinstance(job, dict):
            created = job.get('created_at')
            if created:
                return time.time() - created
            return 0.0

        if hasattr(job, 'created_at') and job.created_at:
            try:
                from django.utils import timezone
                now = timezone.now()
                delta = now - job.created_at
                return delta.total_seconds()
            except Exception:
                return 0.0
        return 0.0

    # ---------- Cache tracking ----------

    def on_model_loaded(self, model_type: int, gpu_id: int):
        """Track model loading event."""
        self._model_cache_state.setdefault(gpu_id, set()).add(model_type)

    def on_model_unloaded(self, model_type: int, gpu_id: int):
        """Track model unloading event."""
        self._model_cache_state.get(gpu_id, set()).discard(model_type)

    def get_cache_summary(self) -> Dict:
        """Get human-readable cache state summary."""
        model_names = {int(mt): mt.name for mt in ModelType}
        summary = {}
        for gpu_id, models in self._model_cache_state.items():
            summary[f'gpu_{gpu_id}'] = [model_names.get(mt, str(mt)) for mt in models]
        return summary
