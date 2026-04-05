"""
N-GPU Parameterized RL Environment for Protein Model Scheduling.

Extends the v11 3-GPU environment to support arbitrary GPU topologies (4/5/6 cards).
State and action dimensions scale with the number of GPUs:
  STATE_DIM = 12*N + 96  (N*3 GPU + 9 queue + 85 candidates + N*9 cache + 2 global)
  ACTION_DIM = N*5 + 1   (N GPUs * 5 candidates + 1 wait)
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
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
    TaskQueue, SchedulingTask, ModelType, NUM_MODEL_TYPES,
    WORKFLOW_TEMPLATES, WorkflowManager,
    build_gpu_profiles,
)

logger = logging.getLogger(__name__)

TOP_K = 5
CANDIDATE_DIM = 17
GLOBAL_EXTRA = 2
TIME_STEP = 1.0
STARVATION_THRESHOLD_S = 30.0
SEVERE_STARVATION_S = 90.0
INTERFERENCE_FACTOR = 0.10
NUM_REWARD_COMPONENTS = 6


def compute_dims(num_gpus):
    """Compute state/action dims for N GPUs."""
    cache_dim = num_gpus * NUM_MODEL_TYPES
    state_dim = num_gpus * 3 + NUM_MODEL_TYPES + TOP_K * CANDIDATE_DIM + cache_dim + GLOBAL_EXTRA
    action_dim = num_gpus * TOP_K + 1
    return state_dim, action_dim, cache_dim


class GPUModelCache:
    """LRU model cache per GPU."""

    def __init__(self, gpu_id: int, capacity: int):
        self.gpu_id = gpu_id
        self.capacity = capacity
        self._cache: OrderedDict = OrderedDict()

    def is_cached(self, model_type: int) -> bool:
        return model_type in self._cache

    def access(self, model_type: int) -> bool:
        if model_type in self._cache:
            self._cache.move_to_end(model_type)
            return True
        if len(self._cache) >= self.capacity:
            self._cache.popitem(last=False)
        self._cache[model_type] = True
        return False

    def get_state_vector(self) -> List[float]:
        vec = [0.0] * NUM_MODEL_TYPES
        for model_type in self._cache:
            if 0 <= model_type < NUM_MODEL_TYPES:
                vec[model_type] = 1.0
        return vec

    def reset(self):
        self._cache.clear()


class ProteinSchedulingEnv:
    """N-GPU RL environment for protein model scheduling."""

    def __init__(self, topology, workload_type='normal',
                 max_steps=600, seed=42, arrival_rate=0.5,
                 workflow_fraction=0.4, deadline_fraction=0.3,
                 urgency_bonus_scale=3.5,
                 cache_reward_mode='cost',
                 work_conserving=True,
                 model_weights=None):
        # Topology-driven parameterization
        self.topology = topology
        self.num_gpus = len(topology)
        self.gpu_ids = list(range(self.num_gpus))

        self.state_dim, self.action_dim, self.cache_dim = compute_dims(self.num_gpus)
        self.wait_action = self.action_dim - 1

        # Build per-GPU profiles from topology
        self.model_profiles, self.loading_times, self.gpu_memory, self.gpu_cache_cap = \
            build_gpu_profiles(topology)

        self.workload_type = workload_type
        self.max_steps = max_steps
        self.arrival_rate = arrival_rate
        self.workflow_fraction = workflow_fraction
        self.deadline_fraction = deadline_fraction
        self.urgency_bonus_scale = urgency_bonus_scale
        self.cache_reward_mode = cache_reward_mode
        self.work_conserving = work_conserving
        self.model_weights = model_weights  # custom model distribution

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.state_dim,), dtype=np.float32
        ) if GYM_AVAILABLE else None
        self.action_space = spaces.Discrete(self.action_dim) if GYM_AVAILABLE else None

        gpu_configs = [
            {'gpu_id': g['gpu_id'], 'name': g['name'],
             'memory_total_mb': g['memory_total_mb'],
             'max_concurrent': g['max_concurrent']}
            for g in topology
        ]
        self.gpu_monitor = GPUMonitor(gpu_configs=gpu_configs)
        self.task_queue = TaskQueue()
        self.workflow_manager = WorkflowManager()
        self._candidates: List[SchedulingTask] = []
        self.step_count = 0
        self.episode_reward = 0.0

        self._arrival_rng = np.random.RandomState(seed)
        self._exec_rng = np.random.RandomState(seed + 1_000_000 if seed is not None else 42)
        self.rng = self._arrival_rng

        self._sim_time = 0.0
        self._running_tasks: List[Dict] = []
        self._next_arrival_time = 0.0

        self._gpu_caches: Dict[int, GPUModelCache] = {
            gid: GPUModelCache(gid, self.gpu_cache_cap.get(gid, 2))
            for gid in self.gpu_ids
        }

        self.episode_metrics = self._empty_metrics()

    def reset(self, seed=None) -> Tuple[np.ndarray, Dict]:
        if seed is not None:
            self._arrival_rng = np.random.RandomState(seed)
            self._exec_rng = np.random.RandomState(seed + 1_000_000)
            self.rng = self._arrival_rng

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
        self.step_count += 1
        reward = 0.0
        info = {}

        completion_reward = self._process_completions()
        reward += completion_reward
        self.episode_metrics['reward_completion'] += completion_reward

        sched_reward = 0.0
        cache_reward = 0.0
        if not self._candidates:
            self.episode_metrics['wait_actions'] += 1
        elif action == self.wait_action:
            self.episode_metrics['wait_actions'] += 1
            if self._any_schedulable():
                sched_reward -= 0.2
                reward -= 0.2
            self._return_all_candidates()
        else:
            # Decode action: gpu_id = action // TOP_K, cand_idx = action % TOP_K
            gpu_id = action // TOP_K
            cand_idx = action % TOP_K

            if gpu_id >= self.num_gpus or cand_idx >= len(self._candidates):
                sched_reward -= 0.5
                reward -= 0.5
                self.episode_metrics['failed_allocations'] += 1
                self._return_all_candidates()
            else:
                task = self._candidates[cand_idx]
                profile = self.model_profiles.get(task.model_type, {})
                gpu_key = f'gpu_{gpu_id}'
                mem_req = profile.get('memory_mb', {}).get(gpu_key, 4000)
                supported = profile.get('supported_gpus', self.gpu_ids)

                if gpu_id not in supported or not self.gpu_monitor.can_allocate(gpu_id, mem_req):
                    sched_reward -= 0.5
                    reward -= 0.5
                    self.episode_metrics['failed_allocations'] += 1
                    self._return_all_candidates()
                else:
                    sched_reward += 0.3
                    reward += 0.3

                    exec_time = profile.get('time_s', {}).get(gpu_key, 10.0)
                    time_std = profile.get('time_std', {}).get(gpu_key, exec_time * 0.1)
                    exec_time = max(0.001, exec_time + time_std * task.exec_z)

                    cache = self._gpu_caches[gpu_id]
                    loading_info = self.loading_times.get(task.model_type, {})
                    loading_time = loading_info.get('loading_s', {}).get(gpu_key, 2.0)

                    cache_hit = cache.access(task.model_type)
                    if self.cache_reward_mode == 'cost':
                        T_REF = 3.0
                        if cache_hit:
                            self.episode_metrics['cache_hits'] += 1
                        else:
                            exec_time += loading_time
                            miss_cost = -loading_time / T_REF
                            cache_reward += miss_cost
                            reward += miss_cost
                            self.episode_metrics['cache_misses'] += 1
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

                    # Urgency-aware scheduling bonus
                    if task.deadline is not None:
                        time_left = max(0, task.deadline - self._sim_time)
                        total_window = max(task.deadline - task.arrival_time, 0.001)
                        urgency = max(0.0, min(1.0, 1.0 - time_left / total_window))
                        if urgency > 0.3:
                            urgency_sched_bonus = urgency * 2.0
                            sched_reward += urgency_sched_bonus
                            reward += urgency_sched_bonus

                    # Relative urgency bonus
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
                            sched_reward += self.urgency_bonus_scale
                            reward += self.urgency_bonus_scale

                    # Pipeline priority bonus
                    if task.workflow_id and task.stage_index > 0:
                        progress = task.stage_index / max(task.total_stages - 1, 1)
                        pipe_sched_bonus = 1.5 * progress
                        sched_reward += pipe_sched_bonus
                        reward += pipe_sched_bonus

                    # Anti-starvation bonus
                    wait_time_s = max(0, self._sim_time - task.arrival_time)
                    if wait_time_s > STARVATION_THRESHOLD_S:
                        starvation_relief = min(wait_time_s / SEVERE_STARVATION_S, 1.0) * 1.0
                        sched_reward += starvation_relief
                        reward += starvation_relief

                    # Interference
                    running_on_gpu = sum(1 for t in self._running_tasks if t['gpu_id'] == gpu_id)
                    if running_on_gpu > 0:
                        interference = 1.0 + INTERFERENCE_FACTOR * running_on_gpu
                        exec_time *= interference

                    self.gpu_monitor.allocate_task(gpu_id, mem_req)
                    task.assigned_gpu = gpu_id
                    task.start_time = self._sim_time
                    task.status = 'running'

                    self._running_tasks.append({
                        'task': task, 'gpu_id': gpu_id,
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

        # Queue-length penalty
        q_len = self.task_queue.size
        q_penalty = -0.005 * np.log1p(q_len / 30.0)
        reward += q_penalty
        self.episode_metrics['queue_lengths'].append(q_len)
        self.episode_metrics['reward_queue_penalty'] += q_penalty

        # GPU utilization bonus
        util_vals = []
        for gid in self.gpu_ids:
            s = self.gpu_monitor.gpu_states.get(gid)
            if s:
                util_vals.append(s.memory_utilization)
                self.episode_metrics['gpu_utilizations'][gid].append(s.memory_utilization)
        util_bonus = 0.1 * np.mean(util_vals) if util_vals else 0.0
        reward += util_bonus
        self.episode_metrics['reward_utilization'] += util_bonus

        # Starvation penalty
        starvation_penalty = self._compute_starvation_penalty()
        reward += starvation_penalty
        self.episode_metrics['reward_starvation'] += starvation_penalty

        # Reward components for RD critic
        info['reward_components'] = np.array([
            completion_reward, sched_reward, cache_reward,
            q_penalty, util_bonus, starvation_penalty,
        ], dtype=np.float32)

        self._sim_time += TIME_STEP
        self._generate_arrivals_until(self._sim_time)
        self._candidates = self.task_queue.pop_top_k(TOP_K)

        self.episode_reward += reward
        obs = self._get_observation()
        terminated = self.step_count >= self.max_steps

        if terminated:
            self._flush_near_complete()
            info['episode_metrics'] = self._compute_episode_metrics()

        return obs, reward, terminated, False, info

    def get_action_mask(self) -> np.ndarray:
        mask = np.zeros(self.action_dim, dtype=np.float32)
        mask[self.wait_action] = 1.0

        has_feasible = False
        for i, task in enumerate(self._candidates):
            profile = self.model_profiles.get(task.model_type, {})
            supported = profile.get('supported_gpus', self.gpu_ids)
            for gpu_id in self.gpu_ids:
                if gpu_id in supported:
                    gpu_key = f'gpu_{gpu_id}'
                    mem_req = profile.get('memory_mb', {}).get(gpu_key, 4000)
                    if self.gpu_monitor.can_allocate(gpu_id, mem_req):
                        action_idx = gpu_id * TOP_K + i
                        mask[action_idx] = 1.0
                        has_feasible = True

        if self.work_conserving and has_feasible:
            mask[self.wait_action] = 0.0

        return mask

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
        penalty = -(0.005 * moderate_count + 0.02 * severe_count)
        return max(penalty, -2.0)

    def _get_observation(self) -> np.ndarray:
        # GPU states (N*3D)
        gpu_vec = []
        for gpu_id in self.gpu_ids:
            s = self.gpu_monitor.gpu_states.get(gpu_id)
            if s:
                running_on_gpu = sum(1 for t in self._running_tasks if t['gpu_id'] == gpu_id)
                compute_util = min(running_on_gpu / max(s.max_concurrent_tasks, 1), 1.0)
                cache = self._gpu_caches[gpu_id]
                cache_fullness = len(cache._cache) / max(cache.capacity, 1)
                gpu_vec.extend([s.memory_utilization, compute_util, cache_fullness])
            else:
                gpu_vec.extend([0.0, 0.0, 0.0])

        # Queue states (9D)
        queue_vec = self.task_queue.get_queue_state_vector()

        # Candidates (K*17D = 85D)
        candidate_vec = []
        for i in range(TOP_K):
            if i < len(self._candidates):
                candidate_vec.extend(self._get_candidate_features(self._candidates[i]))
            else:
                candidate_vec.extend([0.0] * CANDIDATE_DIM)

        # Cache states (N*9D)
        cache_vec = []
        for gpu_id in self.gpu_ids:
            cache_vec.extend(self._gpu_caches[gpu_id].get_state_vector())

        # Global (2D)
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
        assert len(obs) == self.state_dim, f"State size mismatch: {len(obs)} != {self.state_dim}"
        return np.clip(obs, 0.0, 1.0)

    def _get_candidate_features(self, task: SchedulingTask) -> List[float]:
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
            deadline_urgency = max(0.0, min(1.0, 1.0 - time_left / total_window))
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

    # ---- Task arrival ----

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
        if self.model_weights is not None:
            weights = self.model_weights
        else:
            weights = [0.18, 0.18, 0.12, 0.08, 0.08, 0.12, 0.10, 0.07, 0.07]
        model_type = self._arrival_rng.choice(list(ModelType), p=weights)
        priority = self._arrival_rng.uniform(1, 3)

        deadline = None
        if self._arrival_rng.random() < self.deadline_fraction * 0.6:
            profile = self.model_profiles.get(model_type, {})
            # Use median GPU for time estimate
            time_vals = list(profile.get('time_s', {}).values())
            est_time = sorted(time_vals)[len(time_vals) // 2] if time_vals else 10.0
            deadline = arrival_time + est_time * self._arrival_rng.uniform(2.0, 4.0)
            priority *= 1.3

        # Use median GPU for default memory/time
        profile = self.model_profiles.get(model_type, {})
        mem_vals = list(profile.get('memory_mb', {}).values())
        time_vals = list(profile.get('time_s', {}).values())
        def_mem = sorted(mem_vals)[len(mem_vals) // 2] if mem_vals else 4000
        def_time = sorted(time_vals)[len(time_vals) // 2] if time_vals else 10.0

        task = self.task_queue.submit(
            model_type=model_type, priority=priority, arrival_time=arrival_time,
            memory_mb=def_mem, time_s=def_time,
        )
        task.deadline = deadline
        task.exec_z = self._exec_rng.normal(0.0, 1.0)
        self.episode_metrics['total_submitted'] += 1

    def _emit_workflow(self, arrival_time: float):
        template_keys = list(WORKFLOW_TEMPLATES.keys())
        wf_weights = [0.20, 0.15, 0.15, 0.12, 0.15, 0.10, 0.13]
        template_key = self._arrival_rng.choice(template_keys, p=wf_weights)
        priority = self._arrival_rng.uniform(1.5, 3.0)

        deadline = None
        if self._arrival_rng.random() < self.deadline_fraction:
            template = WORKFLOW_TEMPLATES[template_key]
            total_est = 0
            for s in template['stages']:
                m = s['model']
                p = self.model_profiles.get(m, {})
                tvals = list(p.get('time_s', {}).values())
                total_est += sorted(tvals)[len(tvals) // 2] if tvals else 10.0
            deadline = arrival_time + total_est * self._arrival_rng.uniform(1.5, 3.0)
            priority *= 1.5

        task = self.workflow_manager.submit_workflow(
            template_key, arrival_time, deadline, priority,
            model_profiles=self.model_profiles,
        )
        task.exec_z = self._exec_rng.normal(0.0, 1.0)
        self.task_queue.push_back(task)
        self.episode_metrics['total_submitted'] += 1
        self.episode_metrics['workflows_submitted'] += 1

    # ---- Completions ----

    def _process_completions(self) -> float:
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

                reward += 3.0

                if task.deadline is not None:
                    total_window = max(task.deadline - task.arrival_time, 0.001)
                    time_used_frac = jct / total_window
                    urgency_bonus = max(0.0, 3.0 * (1.0 - time_used_frac))
                    reward += urgency_bonus

                if task.workflow_id:
                    stage_reward = 2.0 + 2.0 * (task.stage_index / max(task.total_stages - 1, 1))
                    reward += stage_reward

                    new_tasks, wf_completed, deadline_status = \
                        self.workflow_manager.on_task_complete(
                            task, self._sim_time, model_profiles=self.model_profiles)

                    for new_task in new_tasks:
                        new_task.exec_z = self._exec_rng.normal(0.0, 1.0)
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

    # ---- Candidates ----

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
        profile = self.model_profiles.get(task.model_type, {})
        supported = profile.get('supported_gpus', self.gpu_ids)
        for gpu_id in supported:
            mem_req = profile.get('memory_mb', {}).get(f'gpu_{gpu_id}', 4000)
            if self.gpu_monitor.can_allocate(gpu_id, mem_req):
                return True
        return False

    # ---- Metrics ----

    def _empty_metrics(self) -> Dict:
        return {
            'total_submitted': 0, 'total_scheduled': 0, 'completed_tasks': 0,
            'failed_allocations': 0, 'wait_actions': 0,
            'total_wait_time': 0.0, 'total_completion_time': 0.0,
            'completion_times': [],
            'gpu_utilizations': {gid: [] for gid in self.gpu_ids},
            'queue_lengths': [],
            'workflows_submitted': 0, 'workflows_completed': 0,
            'pipeline_stages_scheduled': 0,
            'deadlines_met': 0, 'deadlines_missed': 0,
            'cache_hits': 0, 'cache_misses': 0, 'starving_tasks': 0,
            'reward_completion': 0.0, 'reward_scheduling': 0.0,
            'reward_cache': 0.0, 'reward_queue_penalty': 0.0,
            'reward_utilization': 0.0, 'reward_starvation': 0.0,
        }

    def _compute_episode_metrics(self) -> Dict:
        m = self.episode_metrics
        completed = max(m['completed_tasks'], 1)

        gpu_utils = {}
        for gid in self.gpu_ids:
            vals = m['gpu_utilizations'][gid]
            gpu_utils[f'gpu_{gid}_avg_util'] = float(np.mean(vals)) if vals else 0.0

        utils_list = [gpu_utils.get(f'gpu_{gid}_avg_util', 0) for gid in self.gpu_ids]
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
            'avg_jct': avg_jct, 'p95_jct': p95_jct,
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
            'cache_hits': m['cache_hits'], 'cache_misses': m['cache_misses'],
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
