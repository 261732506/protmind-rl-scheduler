"""
Real-Time Dispatcher: Bridge between RL scheduler and real GPU inference.

v11 upgrade: 3 GPUs (RTX 3060, RTX 3090, RTX 5090), 132D state, 16 actions.

Modes:
  - shadow: Real jobs dispatched via Celery default routing; RL makes parallel
            decisions that are LOGGED but NOT enforced. Zero risk to production.
  - live: RL decisions control which GPU backend each task is routed to.

The dispatcher:
  1. Observes real GPU state (NVML) and real job queue (Django WorkflowJob)
  2. Builds the same 132D observation vector used during v11 RL training
  3. Runs the trained PPO model to produce a scheduling decision
  4. Logs the decision alongside actual routing for comparison

Usage:
    from proteinmind.infrastructure.dispatcher import get_dispatcher, init_dispatcher
    init_dispatcher(mode='live', model_path='checkpoints/rl_scheduler_v11/best_model.pt')
    dispatcher = get_dispatcher()
    decision = dispatcher.decide(job)
"""

import os
import sys
import time
import json
import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Singleton dispatcher instance
_dispatcher_instance = None
_dispatcher_lock = threading.Lock()


def init_dispatcher(mode='shadow', model_path=None):
    """Initialize the global dispatcher singleton."""
    global _dispatcher_instance
    with _dispatcher_lock:
        _dispatcher_instance = RealTimeDispatcher(mode=mode, model_path=model_path)
    return _dispatcher_instance


def get_dispatcher():
    """Get the global dispatcher instance (None if not initialized)."""
    return _dispatcher_instance


# v11 constants (must match rl_v11_3gpu/scheduling_env.py)
NUM_GPUS = 3
TOP_K = 5
STATE_DIM = 132
ACTION_DIM = 16
WAIT_ACTION = 15   # NUM_GPUS * TOP_K = 15
NUM_MODEL_TYPES = 9
CANDIDATE_DIM = 17


class RealTimeDispatcher:
    """Bridge between RL scheduler and real GPU inference.

    v11: 3 GPUs × 5 candidates + wait = 16 actions, 132D state.
    """

    DEFAULT_MODEL_PATH = Path(__file__).parent.parent.parent / "checkpoints" / "rl_scheduler_v11" / "best_model.pt"

    def __init__(self, mode='shadow', model_path=None):
        self.mode = mode
        self.model = None
        self.device = 'cpu'
        self._decision_log = []
        self._log_lock = threading.Lock()
        self._initialized = False

        model_path = model_path or str(self.DEFAULT_MODEL_PATH)
        self._load_model(model_path)

        self._initialized = True
        logger.info("RealTimeDispatcher v11 initialized (mode=%s, model=%s)", mode, model_path)

    def _load_model(self, model_path):
        """Load trained v11 PPO model from checkpoint."""
        if not TORCH_AVAILABLE:
            logger.error("PyTorch not available, dispatcher cannot load model")
            return

        path = Path(model_path)
        if not path.exists():
            logger.warning("Model checkpoint not found: %s", model_path)
            return

        try:
            # Import v11 PPOActorCritic
            v11_dir = Path(__file__).parent.parent.parent / "rl_v11_3gpu"
            if str(v11_dir.parent) not in sys.path:
                sys.path.insert(0, str(v11_dir.parent))
            from rl_v11_3gpu.train_rl import PPOActorCritic

            self.model = PPOActorCritic(
                state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_dim=256
            )
            ckpt = torch.load(str(path), map_location='cpu', weights_only=False)
            self.model.load_state_dict(ckpt['model_state_dict'])
            self.model.eval()
            logger.info("v11 RL model loaded from %s (132D→16A)", model_path)
        except Exception as e:
            logger.error("Failed to load v11 RL model: %s", e)
            self.model = None

    def decide(self, job, gpu_state_override=None) -> Dict:
        """Make an RL scheduling decision for a real job.

        Args:
            job: Django WorkflowJob instance or dict with job info
            gpu_state_override: Optional dict to override GPU state

        Returns:
            dict with: action, candidate_idx, gpu_id, model_type, confidence, etc.
        """
        timestamp = time.time()

        if self.model is None:
            return self._fallback_decision(job, timestamp, reason="no_model")

        try:
            obs, action_mask = self._build_simple_observation(job)

            state_t = torch.FloatTensor(obs).unsqueeze(0)
            mask_t = torch.FloatTensor(action_mask).unsqueeze(0)

            with torch.no_grad():
                logits, value = self.model(state_t, mask_t)
                probs = torch.softmax(logits, dim=-1)
                action = logits.argmax(dim=-1).item()
                confidence = probs[0, action].item()
                prob_distribution = probs[0].cpu().numpy().tolist()
                raw_logit_max = logits[0, action].item()
                entropy = float(-(probs[0] * (probs[0] + 1e-10).log()).sum().item())

            # Decode v11 action: 3 GPUs × 5 candidates + wait
            if action == WAIT_ACTION:
                candidate_idx = -1
                gpu_id = -1
            else:
                gpu_id = action // TOP_K     # 0, 1, or 2
                candidate_idx = action % TOP_K

            decision = {
                'action': int(action),
                'candidate_idx': int(candidate_idx),
                'gpu_id': int(gpu_id),
                'model_type': self._get_model_type(job),
                'confidence': float(confidence),
                'entropy': entropy,
                'raw_logit': raw_logit_max,
                'prob_distribution': prob_distribution,
                'value_estimate': float(value.item()),
                'timestamp': timestamp,
                'mode': self.mode,
                'observation_norm': float(np.linalg.norm(obs)),
                'version': 'v11_3gpu',
            }

            return decision

        except Exception as e:
            logger.error("RL decision failed: %s", e, exc_info=True)
            return self._fallback_decision(job, timestamp, reason=str(e))

    def _build_simple_observation(self, job) -> tuple:
        """Build a simplified 132D observation for routing decisions.

        This is a lightweight version that doesn't require NVML or Django DB.
        It constructs the observation from the job dict directly.
        """
        obs = np.zeros(STATE_DIM, dtype=np.float32)
        idx = 0

        # 1. GPU states (9D = 3 GPUs × 3 features: mem_util, compute_util, cache_fullness)
        # Try to get real GPU metrics from the GPU Router
        try:
            from llmagent.gpu_router import get_gpu_metrics
            real_metrics = get_gpu_metrics()
            for i, gpu_id in enumerate([0, 1, 2]):
                m = real_metrics.get(gpu_id, {})
                obs[idx + i*3]     = m.get('memory_utilization', 0.3)
                obs[idx + i*3 + 1] = m.get('gpu_utilization', 0.2)
                obs[idx + i*3 + 2] = m.get('cache_fullness', 0.3)
        except Exception:
            # Fallback: reasonable defaults if router unavailable
            obs[idx:idx+3] = [0.4, 0.3, 0.5]  # GPU0 (3060)
            obs[idx+3:idx+6] = [0.6, 0.5, 0.5]  # GPU1 (3090)
            obs[idx+6:idx+9] = [0.2, 0.1, 0.3]  # GPU2 (5090)
        idx += 9

        # 2. Queue states (9D = 9 model types)
        model_type_int = self._get_model_type_int(job)
        if 0 <= model_type_int < NUM_MODEL_TYPES:
            obs[idx + model_type_int] = 0.1  # One task in queue
        idx += NUM_MODEL_TYPES  # +9

        # 3. Top-K candidate features (85D = 5 × 17D)
        # Place current job as candidate 0
        cand = np.zeros(CANDIDATE_DIM, dtype=np.float32)
        if 0 <= model_type_int < NUM_MODEL_TYPES:
            cand[model_type_int] = 1.0  # one-hot
        cand[9] = 0.3   # mem_req_norm
        cand[10] = 0.2  # time_norm
        cand[11] = 0.5  # priority_norm
        cand[12] = 0.0  # is_pipeline
        cand[13] = 0.0  # pipeline_progress
        cand[14] = 0.0  # has_deadline
        cand[15] = 0.0  # deadline_urgency
        cand[16] = 0.1  # wait_time_norm
        obs[idx:idx + CANDIDATE_DIM] = cand
        idx += TOP_K * CANDIDATE_DIM  # +85

        # 4. Cache states (27D = 3 × 9)
        # Assume some models cached on each GPU
        idx += NUM_GPUS * NUM_MODEL_TYPES  # +27

        # 5. Global extras (2D)
        obs[idx] = 0.0      # starvation_count
        obs[idx + 1] = 0.0  # deadline_pressure

        # Action mask: enable candidate 0 on all GPUs + wait
        action_mask = np.zeros(ACTION_DIM, dtype=np.float32)
        # Candidate 0 on each GPU
        _SUPPORTED = self._get_supported_gpus(model_type_int)
        for g in _SUPPORTED:
            action_mask[g * TOP_K + 0] = 1.0  # candidate 0 on GPU g
        action_mask[WAIT_ACTION] = 1.0  # wait always valid

        return obs, action_mask

    def _get_supported_gpus(self, model_type_int: int) -> list:
        """Get supported GPUs for a model type (matches v11 MODEL_PROFILES)."""
        # ColabFold and RFdiffusion too large for 3060
        large_models = {3, 4}  # COLABFOLD=3, RFDIFFUSION=4
        if model_type_int in large_models:
            return [1, 2]  # 3090 + 5090 only
        return [0, 1, 2]  # All GPUs

    def _fallback_decision(self, job, timestamp, reason="unknown"):
        """Fallback when RL model is unavailable."""
        return {
            'action': -1,
            'candidate_idx': -1,
            'gpu_id': 1,  # Default to 3090
            'model_type': self._get_model_type(job),
            'confidence': 0.0,
            'value_estimate': 0.0,
            'timestamp': timestamp,
            'mode': 'fallback',
            'fallback_reason': reason,
            'version': 'v11_3gpu',
        }

    # v11: 3 GPU backends
    GPU_QUEUE_MAP = {
        0: 'http://localhost:8010',  # RTX 3060
        1: 'http://localhost:8005',  # RTX 3090
        2: 'http://localhost:8020',  # RTX 5090
    }

    def _get_model_type(self, job) -> str:
        """Extract model type string from job."""
        if hasattr(job, 'workflow_type'):
            return str(job.workflow_type)
        if isinstance(job, dict):
            return job.get('workflow_type', job.get('model_name', 'unknown'))
        return 'unknown'

    def _get_model_type_int(self, job) -> int:
        """Map job to v11 ModelType integer."""
        name_map = {
            'esm2': 0, 'proteinmpnn': 1, 'esm3': 2, 'colabfold': 3,
            'rfdiffusion': 4, 'esm_if1': 5, 'peptide': 6, 'idr': 7,
            'antibody': 8,
        }
        model_name = ""
        if isinstance(job, dict):
            model_name = job.get('model_name', job.get('workflow_type', '')).lower()
        elif hasattr(job, 'workflow_type'):
            model_name = str(job.workflow_type).lower()
        return name_map.get(model_name, 0)

    def get_celery_queue(self, decision) -> Optional[str]:
        """Get backend URL for the decided GPU."""
        if self.mode != 'live':
            return None
        gpu_id = decision.get('gpu_id', -1)
        if gpu_id < 0:
            return None
        return self.GPU_QUEUE_MAP.get(gpu_id)

    def log_decision(self, decision, actual_routing=None, actual_gpu=None):
        """Log an RL decision alongside actual routing for comparison."""
        entry = {
            'rl_decision': decision,
            'actual_routing': actual_routing,
            'actual_gpu': actual_gpu,
            'rl_gpu': decision.get('gpu_id', -1),
            'agreement': decision.get('gpu_id') == actual_gpu if actual_gpu is not None else None,
            'timestamp': time.time(),
        }
        with self._log_lock:
            self._decision_log.append(entry)
        logger.info(
            "Dispatcher [%s]: RL->GPU%d (conf=%.2f), actual->%s, agree=%s",
            self.mode, decision.get('gpu_id', -1), decision.get('confidence', 0),
            actual_routing or 'unknown', entry['agreement'],
        )

    def log_completion(self, job_id, result, execution_time=None):
        """Log job completion."""
        entry = {
            'type': 'completion', 'job_id': str(job_id),
            'success': result.get('success', False) if isinstance(result, dict) else bool(result),
            'execution_time': execution_time, 'timestamp': time.time(),
        }
        with self._log_lock:
            self._decision_log.append(entry)

    def get_shadow_report(self) -> Dict:
        """Generate routing report."""
        with self._log_lock:
            decisions = [e for e in self._decision_log if 'rl_decision' in e]
            completions = [e for e in self._decision_log if e.get('type') == 'completion']
        total = len(decisions)
        if total == 0:
            return {'total_decisions': 0, 'message': 'No decisions logged yet', 'mode': self.mode}
        agreed = sum(1 for d in decisions if d.get('agreement') is True)
        total_with_actual = sum(1 for d in decisions if d.get('agreement') is not None)
        rl_gpu_dist = {}
        for d in decisions:
            g = d.get('rl_gpu', -1)
            rl_gpu_dist[g] = rl_gpu_dist.get(g, 0) + 1
        confidences = [d['rl_decision'].get('confidence', 0) for d in decisions]
        return {
            'mode': self.mode, 'version': 'v11_3gpu',
            'total_decisions': total, 'total_completions': len(completions),
            'agreement_rate': agreed / total_with_actual if total_with_actual > 0 else None,
            'rl_gpu_distribution': rl_gpu_dist,
            'confidence_mean': float(np.mean(confidences)) if confidences else 0,
            'confidence_std': float(np.std(confidences)) if confidences else 0,
            'recent_decisions': decisions[-20:],
        }

    def get_decision_count(self) -> int:
        with self._log_lock:
            return len([e for e in self._decision_log if 'rl_decision' in e])

    def clear_log(self):
        with self._log_lock:
            self._decision_log.clear()

    def save_log(self, path=None):
        if path is None:
            path = Path(__file__).parent.parent.parent / "evaluation" / "dispatcher_log.json"
        with self._log_lock:
            log_copy = list(self._decision_log)
        def convert(obj):
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        with open(str(path), 'w') as f:
            json.dump(log_copy, f, indent=2, default=convert)
        logger.info("Dispatcher log saved to %s (%d entries)", path, len(log_copy))
