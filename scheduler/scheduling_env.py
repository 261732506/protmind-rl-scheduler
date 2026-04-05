"""
Gymnasium RL Environment for Protein Model GPU Scheduling (v11: 3 GPUs).

v11: 9 models across 3 heterogeneous GPUs:
  - GPU 0: RTX 3060 (12GB, low-tier)
  - GPU 1: RTX 3090 (24GB, mid-tier)
  - GPU 2: RTX 5090 (32GB, high-tier, ~2.5x faster)

State space (132D):
  - GPU states (9D): memory_util, compute_util, cache_fullness per GPU × 3
  - Queue states (9D): per-model-type normalized waiting counts
  - Top-K candidate features (K * 17D = 85D):
      For each candidate: [model_type_one_hot(9D), mem_req_norm, time_norm,
                           priority_norm, is_pipeline, pipeline_progress,
                           has_deadline, deadline_urgency, wait_time_norm]
  - GPU cache states (27D): per-GPU cached model one-hot (3 * 9D)
  - Starvation count (1D) + Deadline pressure (1D)

Action space: Discrete(3*K + 1) = Discrete(16)
  - Actions  0.. 4: Schedule candidate i on GPU 0 (RTX 3060, 12GB)
  - Actions  5.. 9: Schedule candidate i on GPU 1 (RTX 3090, 24GB)
  - Actions 10..14: Schedule candidate i on GPU 2 (RTX 5090, 32GB)
  - Action  15:     Wait (defer scheduling this step)

9 models, 6 cache slots (1+2+3) → richer but still competitive cache management.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from collections import OrderedDict
import logging

try:
    import gymnasium as gym
    from gymnasium import spaces
    GYM_AVAILABLE = True
except ImportError:
    try:
        import gym
        from gym import spaces
        GYM_AVAILABLE = True
    except ImportError:
        GYM_AVAILABLE = False

from .gpu_monitor import GPUMonitor
from .task_queue import (
    TaskQueue, SchedulingTask, ModelType, MODEL_PROFILES, NUM_MODEL_TYPES,
    WORKFLOW_TEMPLATES, WorkflowManager,
    MODEL_LOADING_TIMES, GPU_CACHE_CAPACITY,
)

logger = logging.getLogger(__name__)

# v11: 3-GPU heterogeneous configuration
NUM_GPUS = 3
GPU_IDS = [0, 1, 2]

GPU_CONFIGS = [
    {'gpu_id': 0, 'name': 'RTX 3060', 'memory_total_mb': 12288, 'max_concurrent': 8},
    {'gpu_id': 1, 'name': 'RTX 3090', 'memory_total_mb': 24576, 'max_concurrent': 12},
    {'gpu_id': 2, 'name': 'RTX 5090', 'memory_total_mb': 32768, 'max_concurrent': 15},
]

# Joint task selection + GPU placement
TOP_K = 5              # Number of candidate tasks agent can choose from
CANDIDATE_DIM = 17     # Feature dimensions per candidate: 9D one-hot + 8 features
CACHE_DIM = NUM_GPUS * NUM_MODEL_TYPES   # 3 * 9 = 27
GLOBAL_EXTRA = 2       # starvation_count + deadline_pressure

# State: 9 (gpu) + 9 (queue) + 85 (candidates) + 27 (cache) + 2 (global) = 132
STATE_DIM = NUM_GPUS * 3 + NUM_MODEL_TYPES + TOP_K * CANDIDATE_DIM + CACHE_DIM + GLOBAL_EXTRA
ACTION_DIM = NUM_GPUS * TOP_K + 1   # = 16
WAIT_ACTION = NUM_GPUS * TOP_K      # = 15

assert STATE_DIM == 132, f"Expected STATE_DIM=132, got {STATE_DIM}"
assert ACTION_DIM == 16, f"Expected ACTION_DIM=16, got {ACTION_DIM}"

TIME_STEP = 1.0  # seconds per env step

# Starvation threshold
STARVATION_THRESHOLD_S = 30.0
SEVERE_STARVATION_S = 90.0

# Interference: slowdown factor per additional concurrent task on same GPU
INTERFERENCE_FACTOR = 0.10

# Ablation override for cache reward
FLAT_CACHE_REWARD_SCALE = None


class GPUModelCache:
    """LRU model cache per GPU. Tracks which model weights are loaded in VRAM."""

    def __init__(self, gpu_id: int, capacity: int):
        self.gpu_id = gpu_id
        self.capacity = capacity
        self._cache: OrderedDict = OrderedDict()

    def is_cached(self, model_type: int) -> bool:
        return model_type in self._cache

    def access(self, model_type: int) -> bool:
        """Access a model. Returns True if cache hit, False if miss."""
        if model_type in self._cache:
            self._cache.move_to_end(model_type)
            return True
        if len(self._cache) >= self.capacity:
            self._cache.popitem(last=False)  # Evict LRU
        self._cache[model_type] = True
        return False

    def get_state_vector(self) -> List[float]:
        """Return 9D binary vector indicating which model types are cached."""
        vec = [0.0] * NUM_MODEL_TYPES
        for model_type in self._cache:
            if 0 <= model_type < NUM_MODEL_TYPES:
                vec[model_type] = 1.0
        return vec

    def reset(self):
        self._cache.clear()


class ProteinSchedulingEnv:
    """
    RL environment for heterogeneous GPU scheduling of protein AI models (v11).

    v11: 9 deployed models, 3 GPUs (3060/3090/5090). 132D observation, 16D action.
    6 cache slots for 9 models → richer cache management vs v10's 3 slots.
    """

    def __init__(self, mode: str = 'simulation', workload_type: str = 'normal',
                 max_steps: int = 600, seed: int = 42, arrival_rate: float = 0.5,
                 workflow_fraction: float = 0.4, deadline_fraction: float = 0.3,
                 urgency_bonus_scale: float = 3.5,
                 cache_reward_mode: str = 'symmetric',
                 work_conserving: bool = False):
        self.mode = mode
        self.workload_type = workload_type
        self.max_steps = max_steps
        self.arrival_rate = arrival_rate
        self.workflow_fraction = workflow_fraction
        self.deadline_fraction = deadline_fraction
        self.urgency_bonus_scale = urgency_bonus_scale
        self.cache_reward_mode = cache_reward_mode  # 'symmetric' (v11.3) or 'cost' (v11.4)
        self.work_conserving = work_conserving       # If True, mask wait when feasible actions exist

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(STATE_DIM,), dtype=np.float32
        ) if GYM_AVAILABLE else None
        self.action_space = spaces.Discrete(ACTION_DIM) if GYM_AVAILABLE else None

        self.gpu_monitor = GPUMonitor(gpu_configs=GPU_CONFIGS)
        self.task_queue = TaskQueue()
        self.workflow_manager = WorkflowManager()
        self._candidates: List[SchedulingTask] = []
        self.step_count = 0
        self.episode_reward = 0.0

        # CRN: separate RNGs for arrival generation vs execution noise
        # _arrival_rng: controls task arrivals (type, priority, deadline, inter-arrival)
        #   → identical across agents for same seed (never consumed by scheduling decisions)
        # _exec_rng: pre-samples per-task execution noise at creation time (job-anchored)
        #   → stored as task.exec_z, consumed deterministically at scheduling
        self._arrival_rng = np.random.RandomState(seed)
        self._exec_rng = np.random.RandomState(seed + 1_000_000 if seed is not None else 42)
        # Legacy alias for any code that still references self.rng
        self.rng = self._arrival_rng

        self._sim_time = 0.0
        self._running_tasks: List[Dict] = []
        self._next_arrival_time = 0.0

        # 3 GPU caches: GPU0=1 slot, GPU1=2 slots, GPU2=3 slots
        self._gpu_caches: Dict[int, GPUModelCache] = {
            gpu_id: GPUModelCache(gpu_id, GPU_CACHE_CAPACITY.get(gpu_id, 2))
            for gpu_id in GPU_IDS
        }

        self.episode_metrics = self._empty_metrics()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def reset(self, seed=None) -> Tuple[np.ndarray, Dict]:
        if seed is not None:
            self._arrival_rng = np.random.RandomState(seed)
            self._exec_rng = np.random.RandomState(seed + 1_000_000)
            self.rng = self._arrival_rng  # legacy alias

        self.gpu_monitor.reset()
        self.task_queue.reset()
        self.workflow_manager.reset()
        self._candidates = []
        self.step_count = 0
        self.episode_reward = 0.0
        self._sim_time = 0.0
        self._running_tasks.clear()
        self._next_arrival_time = 0.0
        for cache in self._gpu_caches.values():
            cache.reset()
        self.episode_metrics = self._empty_metrics()

        self._generate_arrivals_until(TIME_STEP)
        self._candidates = self.task_queue.pop_top_k(TOP_K)

        return self._get_observation(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """One scheduling step = 1 second of simulated time."""
        self.step_count += 1
        reward = 0.0
        info = {}

        # 1. Complete finished tasks
        completion_reward = self._process_completions()
        reward += completion_reward
        self.episode_metrics['reward_completion'] += completion_reward

        # 2. Execute scheduling action
        sched_reward = 0.0
        cache_reward = 0.0
        if not self._candidates:
            self.episode_metrics['wait_actions'] += 1
        elif action == WAIT_ACTION:
            self.episode_metrics['wait_actions'] += 1
            if self._any_schedulable():
                sched_reward -= 0.2
                reward -= 0.2
            self._return_all_candidates()
        else:
            # Decode action: which candidate and which GPU
            if action < TOP_K:
                cand_idx, gpu_id = action, 0
            elif action < 2 * TOP_K:
                cand_idx, gpu_id = action - TOP_K, 1
            else:
                cand_idx, gpu_id = action - 2 * TOP_K, 2

            if cand_idx >= len(self._candidates):
                sched_reward -= 0.5
                reward -= 0.5
                self.episode_metrics['failed_allocations'] += 1
                self._return_all_candidates()
            else:
                task = self._candidates[cand_idx]
                profile = MODEL_PROFILES.get(task.model_type, {})
                gpu_key = f'gpu_{gpu_id}'
                mem_req = profile.get('memory_mb', {}).get(gpu_key, 4000)
                supported = profile.get('supported_gpus', GPU_IDS)

                if gpu_id not in supported or not self.gpu_monitor.can_allocate(gpu_id, mem_req):
                    sched_reward -= 0.5
                    reward -= 0.5
                    self.episode_metrics['failed_allocations'] += 1
                    self._return_all_candidates()
                else:
                    # Valid allocation
                    sched_reward += 0.3
                    reward += 0.3

                    exec_time = profile.get('time_s', {}).get(gpu_key, 10.0)
                    time_std = profile.get('time_std', {}).get(gpu_key, exec_time * 0.1)
                    # CRN: use job-anchored noise instead of consuming shared RNG
                    exec_time = max(0.001, exec_time + time_std * task.exec_z)

                    # Model loading overhead (cache hit/miss)
                    cache = self._gpu_caches[gpu_id]
                    loading_info = MODEL_LOADING_TIMES.get(task.model_type, {})
                    loading_time = loading_info.get('loading_s', {}).get(gpu_key, 2.0)

                    cache_hit = cache.access(task.model_type)
                    if self.cache_reward_mode == 'cost':
                        # v11.4: Cost-based cache reward
                        # hit = 0 (no bonus for avoiding cost)
                        # miss = -loading_time / T_ref (real cost in seconds)
                        T_REF = 3.0  # normalizer: max penalty ~-4.0 for 12s load
                        if cache_hit:
                            self.episode_metrics['cache_hits'] += 1
                            # No reward for hit — it's just "no cost"
                        else:
                            exec_time += loading_time
                            miss_cost = -loading_time / T_REF
                            cache_reward += miss_cost
                            reward += miss_cost
                            self.episode_metrics['cache_misses'] += 1
                    else:
                        # v11.3 symmetric: cache ±[5,9]
                        if FLAT_CACHE_REWARD_SCALE is not None:
                            cache_scale = FLAT_CACHE_REWARD_SCALE
                        else:
                            cache_scale = 5.0 + 4.0 * min(loading_time / 10.0, 1.0)
                        if cache_hit:
                            cache_reward += cache_scale
                            reward += cache_scale
                            self.episode_metrics['cache_hits'] += 1
                        else:
                            exec_time += loading_time
                            cache_reward -= cache_scale
                            reward -= cache_scale
                            self.episode_metrics['cache_misses'] += 1

                    # v11.2s: Dense scheduling-time bonuses (PPO can learn, BC ignores)
                    # 1a. Urgency-aware: bonus for scheduling urgent deadline tasks
                    if task.deadline is not None:
                        time_left = max(0, task.deadline - self._sim_time)
                        total_window = max(task.deadline - task.arrival_time, 0.001)
                        urgency = max(0.0, min(1.0, 1.0 - time_left / total_window))
                        if urgency > 0.3:
                            urgency_sched_bonus = urgency * 2.0
                            sched_reward += urgency_sched_bonus
                            reward += urgency_sched_bonus

                    # 1b. RELATIVE urgency: bonus for picking the MOST urgent candidate
                    #     model_aware_cache selects by cache score (random re: urgency)
                    #     RL with bypass can learn to always pick the most urgent
                    if len(self._candidates) > 1:
                        cand_urgencies = []
                        for c in self._candidates:
                            if c.deadline is not None:
                                tl = max(0, c.deadline - self._sim_time)
                                tw = max(c.deadline - c.arrival_time, 0.001)
                                cand_urgencies.append(max(0.0, min(1.0, 1.0 - tl / tw)))
                            else:
                                cand_urgencies.append(0.0)
                        max_urg = max(cand_urgencies)
                        selected_urg = cand_urgencies[cand_idx]
                        if max_urg > 0.3 and selected_urg >= max_urg - 0.01:
                            # Selected the most urgent candidate: urgency_bonus_scale
                            sched_reward += self.urgency_bonus_scale
                            reward += self.urgency_bonus_scale

                    # 2. Pipeline priority: bonus for scheduling later stages
                    if task.workflow_id and task.stage_index > 0:
                        progress = task.stage_index / max(task.total_stages - 1, 1)
                        pipe_sched_bonus = 1.5 * progress  # up to +1.5
                        sched_reward += pipe_sched_bonus
                        reward += pipe_sched_bonus

                    # 3. Anti-starvation: bonus for scheduling long-waiting tasks
                    wait_time_s = max(0, self._sim_time - task.arrival_time)
                    if wait_time_s > STARVATION_THRESHOLD_S:
                        starvation_relief = min(wait_time_s / SEVERE_STARVATION_S, 1.0) * 1.0
                        sched_reward += starvation_relief
                        reward += starvation_relief

                    # Concurrent execution interference
                    running_on_gpu = sum(
                        1 for t in self._running_tasks if t['gpu_id'] == gpu_id
                    )
                    if running_on_gpu > 0:
                        interference = 1.0 + INTERFERENCE_FACTOR * running_on_gpu
                        exec_time *= interference

                    self.gpu_monitor.allocate_task(gpu_id, mem_req)

                    task.assigned_gpu = gpu_id
                    task.start_time = self._sim_time
                    task.status = 'running'

                    self._running_tasks.append({
                        'task': task,
                        'gpu_id': gpu_id,
                        'memory_mb': mem_req,
                        'finish_time': self._sim_time + exec_time,
                    })

                    self.episode_metrics['total_scheduled'] += 1
                    wait_time = max(0, self._sim_time - task.arrival_time)
                    self.episode_metrics['total_wait_time'] += wait_time

                    if task.workflow_id:
                        self.episode_metrics['pipeline_stages_scheduled'] += 1

                    self._return_candidates_except(cand_idx)

        self.episode_metrics['reward_scheduling'] += sched_reward
        self.episode_metrics['reward_cache'] += cache_reward

        # 3. Queue-length penalty (v11.2: increased 5x to incentivize throughput)
        q_len = self.task_queue.size
        q_penalty = -0.005 * np.log1p(q_len / 30.0)
        reward += q_penalty
        self.episode_metrics['queue_lengths'].append(q_len)
        self.episode_metrics['reward_queue_penalty'] += q_penalty

        # 4. GPU utilization bonus (all 3 GPUs)
        util_vals = []
        for gid in GPU_IDS:
            s = self.gpu_monitor.gpu_states.get(gid)
            if s:
                util_vals.append(s.memory_utilization)
                self.episode_metrics['gpu_utilizations'][gid].append(s.memory_utilization)
        util_bonus = 0.1 * np.mean(util_vals) if util_vals else 0.0
        reward += util_bonus
        self.episode_metrics['reward_utilization'] += util_bonus

        # 5. Task starvation penalty
        starvation_penalty = self._compute_starvation_penalty()
        reward += starvation_penalty
        self.episode_metrics['reward_starvation'] += starvation_penalty

        # 6. Per-step reward components for Reward-Decomposed Critic (v12)
        info['reward_components'] = np.array([
            completion_reward,
            sched_reward,
            cache_reward,
            q_penalty,
            util_bonus,
            starvation_penalty,
        ], dtype=np.float32)

        # 7. Advance simulation clock
        self._sim_time += TIME_STEP

        # 8. Generate new arrivals
        self._generate_arrivals_until(self._sim_time)

        # 9. Refresh candidates
        self._candidates = self.task_queue.pop_top_k(TOP_K)

        # 10. Observation & termination
        self.episode_reward += reward
        obs = self._get_observation()
        terminated = self.step_count >= self.max_steps

        if terminated:
            self._flush_near_complete()
            info['episode_metrics'] = self._compute_episode_metrics()

        return obs, reward, terminated, False, info

    def get_action_mask(self) -> np.ndarray:
        """Binary mask: 1 = valid action, 0 = invalid."""
        mask = np.zeros(ACTION_DIM, dtype=np.float32)
        mask[WAIT_ACTION] = 1.0

        has_feasible = False
        for i, task in enumerate(self._candidates):
            profile = MODEL_PROFILES.get(task.model_type, {})
            supported = profile.get('supported_gpus', GPU_IDS)
            for gpu_id in GPU_IDS:
                if gpu_id in supported:
                    gpu_key = f'gpu_{gpu_id}'
                    mem_req = profile.get('memory_mb', {}).get(gpu_key, 4000)
                    if self.gpu_monitor.can_allocate(gpu_id, mem_req):
                        action_idx = i + gpu_id * TOP_K
                        mask[action_idx] = 1.0
                        has_feasible = True

        # Work-conserving: if any (task, gpu) is feasible, forbid wait
        if self.work_conserving and has_feasible:
            mask[WAIT_ACTION] = 0.0

        return mask

    # ------------------------------------------------------------------
    # Starvation tracking
    # ------------------------------------------------------------------

    def _compute_starvation_penalty(self) -> float:
        moderate_count = 0
        severe_count = 0
        all_waiting = list(self._candidates) + list(self.task_queue._queue)
        for task in all_waiting:
            wait = self._sim_time - task.arrival_time
            if wait > SEVERE_STARVATION_S:
                severe_count += 1
            elif wait > STARVATION_THRESHOLD_S:
                moderate_count += 1

        starving_count = moderate_count + severe_count
        self.episode_metrics['starving_tasks'] += starving_count

        # v11.2: increased starvation penalty to incentivize fairness
        penalty = -(0.005 * moderate_count + 0.02 * severe_count)
        return max(penalty, -2.0)

    # ------------------------------------------------------------------
    # Observation (132D)
    # ------------------------------------------------------------------

    def _get_observation(self) -> np.ndarray:
        """Build 132D state vector.

        Layout:
          [0-8]    GPU states (3 GPUs × 3D)
          [9-17]   Queue states (9D per model type)
          [18-102] Candidate features (5 × 17D)
          [103-129] GPU cache states (3 × 9D)
          [130-131] Global: starvation_norm, deadline_pressure
        """
        # GPU states (9D): 3 GPUs × [mem_util, compute_util, cache_fullness]
        gpu_vec = []
        for gpu_id in GPU_IDS:
            s = self.gpu_monitor.gpu_states.get(gpu_id)
            if s:
                running_on_gpu = sum(1 for t in self._running_tasks if t['gpu_id'] == gpu_id)
                compute_util = min(running_on_gpu / max(s.max_concurrent_tasks, 1), 1.0)
                cache = self._gpu_caches[gpu_id]
                cache_fullness = len(cache._cache) / max(cache.capacity, 1)
                gpu_vec.extend([
                    s.memory_utilization,
                    compute_util,
                    cache_fullness,
                ])
            else:
                gpu_vec.extend([0.0, 0.0, 0.0])

        # Queue states (9D)
        queue_vec = self.task_queue.get_queue_state_vector()

        # Candidate features (K * 17D = 85D)
        candidate_vec = []
        for i in range(TOP_K):
            if i < len(self._candidates):
                candidate_vec.extend(self._get_candidate_features(self._candidates[i]))
            else:
                candidate_vec.extend([0.0] * CANDIDATE_DIM)

        # GPU cache states (27D): 3 GPUs × 9D one-hot
        cache_vec = []
        for gpu_id in GPU_IDS:
            cache_vec.extend(self._gpu_caches[gpu_id].get_state_vector())

        # Global extra features (2D)
        starvation_count = 0
        all_waiting = list(self._candidates) + list(self.task_queue._queue)
        for task in all_waiting:
            if self._sim_time - task.arrival_time > STARVATION_THRESHOLD_S:
                starvation_count += 1
        starvation_norm = min(starvation_count / 20.0, 1.0)

        deadline_urgencies = []
        for task in all_waiting:
            if task.deadline is not None:
                time_left = max(0, task.deadline - self._sim_time)
                total_window = max(task.deadline - task.arrival_time, 0.001)
                urgency = min(1.0 - time_left / total_window, 1.0)
                deadline_urgencies.append(max(urgency, 0.0))
        deadline_pressure = float(np.mean(deadline_urgencies)) if deadline_urgencies else 0.0

        obs = np.array(
            gpu_vec + queue_vec + candidate_vec + cache_vec +
            [starvation_norm, deadline_pressure],
            dtype=np.float32
        )
        assert len(obs) == STATE_DIM, f"State vector size mismatch: {len(obs)} != {STATE_DIM}"
        return np.clip(obs, 0.0, 1.0)

    def _get_candidate_features(self, task: SchedulingTask) -> List[float]:
        """Build 17D feature vector for a candidate task."""
        # Model one-hot (9D)
        one_hot = [0.0] * NUM_MODEL_TYPES
        if 0 <= task.model_type < NUM_MODEL_TYPES:
            one_hot[task.model_type] = 1.0

        memory_norm = task.memory_required_mb / 20000.0
        time_norm = task.estimated_time_s / 600.0
        priority_norm = min(abs(task.priority), 5.0) / 5.0

        if task.workflow_id:
            is_pipeline = 1.0
            pipeline_progress = task.stage_index / max(task.total_stages, 1)
        else:
            is_pipeline = 0.0
            pipeline_progress = 0.0

        if task.deadline is not None:
            has_deadline = 1.0
            time_left = max(0, task.deadline - self._sim_time)
            total_window = max(task.deadline - task.arrival_time, 0.001)
            deadline_urgency = min(1.0 - time_left / total_window, 1.0)
            deadline_urgency = max(deadline_urgency, 0.0)
        else:
            has_deadline = 0.0
            deadline_urgency = 0.0

        wait_time = max(0, self._sim_time - task.arrival_time)
        wait_time_norm = min(wait_time / 120.0, 1.0)

        return one_hot + [
            memory_norm, time_norm, priority_norm,
            is_pipeline, pipeline_progress,
            has_deadline, deadline_urgency,
            wait_time_norm,
        ]

    # ------------------------------------------------------------------
    # Task arrival (single + workflow)
    # ------------------------------------------------------------------

    def _generate_arrivals_until(self, until_time: float):
        while self._next_arrival_time <= until_time:
            if self._arrival_rng.random() < self.workflow_fraction:
                self._emit_workflow(self._next_arrival_time)
            else:
                self._emit_single_task(self._next_arrival_time)

            if self.workload_type == 'bursty':
                period = int(self._next_arrival_time / 30) % 2
                rate = self.arrival_rate * 3.0 if period == 0 else self.arrival_rate * 0.3
            elif self.workload_type == 'pipeline':
                rate = self.arrival_rate * 0.7
            else:
                rate = self.arrival_rate

            self._next_arrival_time += self._arrival_rng.exponential(1.0 / max(rate, 0.01))

    def _emit_single_task(self, arrival_time: float):
        """Create a single inference task with 9-model distribution."""
        weights = [0.18, 0.18, 0.12, 0.08, 0.08, 0.12, 0.10, 0.07, 0.07]
        model_type = self._arrival_rng.choice(list(ModelType), p=weights)
        priority = self._arrival_rng.uniform(1, 3)

        deadline = None
        if self._arrival_rng.random() < self.deadline_fraction * 0.6:
            profile = MODEL_PROFILES.get(model_type, {})
            est_time = profile.get('time_s', {}).get('gpu_1', 10.0)
            deadline = arrival_time + est_time * self._arrival_rng.uniform(2.0, 4.0)
            priority *= 1.3

        task = self.task_queue.submit(
            model_type=model_type, priority=priority, arrival_time=arrival_time,
        )
        task.deadline = deadline
        task.exec_z = self._exec_rng.normal(0.0, 1.0)  # CRN: job-anchored noise
        self.episode_metrics['total_submitted'] += 1

    def _emit_workflow(self, arrival_time: float):
        """Submit a multi-stage protein design workflow."""
        template_keys = list(WORKFLOW_TEMPLATES.keys())
        wf_weights = [0.20, 0.15, 0.15, 0.12, 0.15, 0.10, 0.13]
        template_key = self._arrival_rng.choice(template_keys, p=wf_weights)

        priority = self._arrival_rng.uniform(1.5, 3.0)

        deadline = None
        if self._arrival_rng.random() < self.deadline_fraction:
            template = WORKFLOW_TEMPLATES[template_key]
            total_est = sum(
                MODEL_PROFILES[s['model']]['time_s'].get('gpu_1',
                    MODEL_PROFILES[s['model']]['time_s'].get('gpu_0', 10.0))
                for s in template['stages']
            )
            deadline = arrival_time + total_est * self._arrival_rng.uniform(1.5, 3.0)
            priority *= 1.5

        task = self.workflow_manager.submit_workflow(
            template_key, arrival_time, deadline, priority,
        )
        task.exec_z = self._exec_rng.normal(0.0, 1.0)  # CRN: job-anchored noise

        self.task_queue.push_back(task)
        self.episode_metrics['total_submitted'] += 1
        self.episode_metrics['workflows_submitted'] += 1

    # ------------------------------------------------------------------
    # Task completion
    # ------------------------------------------------------------------

    def _process_completions(self) -> float:
        """v11.2: Amplified completion/deadline/pipeline rewards.

        BC teacher ignores deadline urgency and pipeline progress,
        so these rewards create optimization space for PPO to surpass BC.
        """
        reward = 0.0
        still_running = []

        for ti in self._running_tasks:
            if self._sim_time >= ti['finish_time']:
                task = ti['task']
                task.end_time = ti['finish_time']
                task.status = 'completed'
                self.gpu_monitor.release_task(ti['gpu_id'], ti['memory_mb'])

                self.episode_metrics['completed_tasks'] += 1
                jct = task.end_time - task.arrival_time
                self.episode_metrics['total_completion_time'] += jct
                self.episode_metrics['completion_times'].append(jct)

                # Base completion reward
                reward += 3.0

                # Urgency bonus: reward completing deadline tasks early (up to +3)
                if task.deadline is not None:
                    total_window = max(task.deadline - task.arrival_time, 0.001)
                    time_used_frac = jct / total_window
                    urgency_bonus = max(0.0, 3.0 * (1.0 - time_used_frac))
                    reward += urgency_bonus

                if task.workflow_id:
                    # Progressive pipeline stage reward: later stages worth more
                    stage_reward = 2.0 + 2.0 * (task.stage_index / max(task.total_stages - 1, 1))
                    reward += stage_reward

                    new_tasks, wf_completed, deadline_status = \
                        self.workflow_manager.on_task_complete(task, self._sim_time)

                    for new_task in new_tasks:
                        new_task.exec_z = self._exec_rng.normal(0.0, 1.0)  # CRN: job-anchored
                        self.task_queue.push_back(new_task)
                        self.episode_metrics['total_submitted'] += 1

                    if wf_completed:
                        reward += 12.0
                        self.episode_metrics['workflows_completed'] += 1
                        if deadline_status == 'met':
                            reward += 12.0
                            self.episode_metrics['deadlines_met'] += 1
                        elif deadline_status == 'missed':
                            reward -= 12.0
                            self.episode_metrics['deadlines_missed'] += 1

                elif task.deadline is not None:
                    if task.end_time <= task.deadline:
                        reward += 5.0
                        self.episode_metrics['deadlines_met'] += 1
                    else:
                        reward -= 6.0
                        self.episode_metrics['deadlines_missed'] += 1
            else:
                still_running.append(ti)

        self._running_tasks = still_running
        return reward

    def _flush_near_complete(self):
        for ti in self._running_tasks:
            total = ti['finish_time'] - ti['task'].start_time
            remaining = ti['finish_time'] - self._sim_time
            if total > 0 and remaining / total < 0.10:
                self.episode_metrics['completed_tasks'] += 1
                jct = ti['finish_time'] - ti['task'].arrival_time
                self.episode_metrics['completion_times'].append(jct)

    # ------------------------------------------------------------------
    # Candidate management
    # ------------------------------------------------------------------

    def _return_all_candidates(self):
        for task in self._candidates:
            self.task_queue.push_back(task)
        self._candidates = []

    def _return_candidates_except(self, selected_idx: int):
        for i, task in enumerate(self._candidates):
            if i != selected_idx:
                self.task_queue.push_back(task)
        self._candidates = []

    def _any_schedulable(self) -> bool:
        for task in self._candidates:
            if self._can_schedule_somewhere(task):
                return True
        return False

    def _can_schedule_somewhere(self, task: SchedulingTask) -> bool:
        profile = MODEL_PROFILES.get(task.model_type, {})
        supported = profile.get('supported_gpus', GPU_IDS)
        for gpu_id in supported:
            mem_req = profile.get('memory_mb', {}).get(f'gpu_{gpu_id}', 4000)
            if self.gpu_monitor.can_allocate(gpu_id, mem_req):
                return True
        return False

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def _empty_metrics(self) -> Dict:
        return {
            'total_submitted': 0,
            'total_scheduled': 0,
            'completed_tasks': 0,
            'failed_allocations': 0,
            'wait_actions': 0,
            'total_wait_time': 0.0,
            'total_completion_time': 0.0,
            'completion_times': [],
            'gpu_utilizations': {gid: [] for gid in GPU_IDS},
            'queue_lengths': [],
            'workflows_submitted': 0,
            'workflows_completed': 0,
            'pipeline_stages_scheduled': 0,
            'deadlines_met': 0,
            'deadlines_missed': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'starving_tasks': 0,
            'reward_completion': 0.0,
            'reward_scheduling': 0.0,
            'reward_cache': 0.0,
            'reward_queue_penalty': 0.0,
            'reward_utilization': 0.0,
            'reward_starvation': 0.0,
        }

    def _compute_episode_metrics(self) -> Dict:
        m = self.episode_metrics
        completed = max(m['completed_tasks'], 1)

        gpu_utils = {}
        for gid in GPU_IDS:
            vals = m['gpu_utilizations'][gid]
            gpu_utils[f'gpu_{gid}_avg_util'] = float(np.mean(vals)) if vals else 0.0

        utils_list = [gpu_utils.get(f'gpu_{gid}_avg_util', 0) for gid in GPU_IDS]
        sum_u = sum(utils_list)
        sum_u2 = sum(u ** 2 for u in utils_list)
        jains = (sum_u ** 2) / (len(utils_list) * sum_u2) if sum_u2 > 0 else 1.0

        ct = m['completion_times']
        avg_jct = float(np.mean(ct)) if ct else 0.0
        p95_jct = float(np.percentile(ct, 95)) if len(ct) >= 2 else avg_jct

        throughput = m['completed_tasks'] / max(self._sim_time / 60.0, 0.001)

        deadline_total = m['deadlines_met'] + m['deadlines_missed']
        deadline_rate = m['deadlines_met'] / max(deadline_total, 1)

        total_cache = m['cache_hits'] + m['cache_misses']
        cache_hit_rate = m['cache_hits'] / max(total_cache, 1)

        return {
            'total_submitted': m['total_submitted'],
            'total_scheduled': m['total_scheduled'],
            'completed_tasks': m['completed_tasks'],
            'failed_allocations': m['failed_allocations'],
            'wait_actions': m['wait_actions'],
            'avg_wait_time': m['total_wait_time'] / completed,
            'avg_jct': avg_jct,
            'p95_jct': p95_jct,
            'throughput_per_min': throughput,
            'jains_fairness': jains,
            'episode_reward': self.episode_reward,
            'avg_queue_length': float(np.mean(m['queue_lengths'])) if m['queue_lengths'] else 0,
            'workflows_submitted': m['workflows_submitted'],
            'workflows_completed': m['workflows_completed'],
            'pipeline_stages_scheduled': m['pipeline_stages_scheduled'],
            'deadlines_met': m['deadlines_met'],
            'deadlines_missed': m['deadlines_missed'],
            'deadline_compliance_rate': deadline_rate,
            'cache_hits': m['cache_hits'],
            'cache_misses': m['cache_misses'],
            'cache_hit_rate': cache_hit_rate,
            'starving_tasks': m['starving_tasks'],
            'completion_times': list(ct),
            'reward_completion': m['reward_completion'],
            'reward_scheduling': m['reward_scheduling'],
            'reward_cache': m['reward_cache'],
            'reward_queue_penalty': m['reward_queue_penalty'],
            'reward_utilization': m['reward_utilization'],
            'reward_starvation': m['reward_starvation'],
            **gpu_utils,
        }

    def render(self):
        states = self.gpu_monitor.get_all_states()
        print(f"\n--- Step {self.step_count} | Time: {self._sim_time:.1f}s ---")
        for gid, state in sorted(states.items()):
            running = sum(1 for t in self._running_tasks if t['gpu_id'] == gid)
            cache = self._gpu_caches[gid]
            cached_models = [ModelType(m).name for m in cache._cache]
            print(f"  GPU {gid} ({state.name}): "
                  f"Mem {state.memory_used_mb:.0f}/{state.memory_total_mb:.0f}MB "
                  f"({state.memory_utilization:.1%}) | Running: {running} | "
                  f"Cache({cache.capacity}): {cached_models}")
        print(f"  Queue: {self.task_queue.size} | Candidates: {len(self._candidates)} | "
              f"Completed: {self.episode_metrics['completed_tasks']} | "
              f"Cache: {self.episode_metrics['cache_hits']}hit/{self.episode_metrics['cache_misses']}miss | "
              f"Workflows: {self.episode_metrics['workflows_completed']}/{self.episode_metrics['workflows_submitted']} | "
              f"Deadlines: {self.episode_metrics['deadlines_met']}met {self.episode_metrics['deadlines_missed']}miss | "
              f"Reward: {self.episode_reward:.2f}")
