"""
RL Training Infrastructure for v11 (3-GPU heterogeneous configuration).

PPOActorCritic: 132D state → 256 hidden → 16D action
Includes behavioral cloning, PPO fine-tuning, and metrics aggregation.
"""

import os
import sys
import json
import time
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from .scheduling_env import ProteinSchedulingEnv, STATE_DIM, ACTION_DIM, GPU_IDS
from .baselines import BASELINE_SCHEDULERS, get_scheduler

logger = logging.getLogger(__name__)

CHECKPOINT_DIR = Path(__file__).parent.parent / "checkpoints" / "rl_scheduler_v11"


class PPOActorCritic(nn.Module):
    """PPO Actor-Critic with action masking and urgency bypass for GPU scheduling.

    Input: 132D state (3-GPU states + queue + K candidates + 3-GPU cache + global)
    Output: 16 action logits (K per GPU × 3 + wait)

    v11.2s: Actor receives shared backbone features (256D) PLUS direct bypass
    features (deadline_urgency, pipeline_progress, wait_time_norm) for each
    candidate. This gives the actor a direct gradient path for learning
    urgency-based task selection even with a frozen backbone.
    """

    # Candidate feature layout: 9D one-hot + 8 scalar features per candidate
    # Bypass indices within each candidate's 17D feature vector:
    _BYPASS_OFFSETS = [13, 15, 16]  # pipeline_progress, deadline_urgency, wait_time_norm
    _N_CANDIDATES = 5
    _CANDIDATE_START = 18  # state index where candidates begin (after 9 GPU + 9 queue)
    _CANDIDATE_DIM = 17

    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM,
                 hidden_dim: int = 256):
        super().__init__()
        bypass_dim = self._N_CANDIDATES * len(self._BYPASS_OFFSETS)  # 5 × 3 = 15

        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.actor = nn.Sequential(
            nn.Linear(hidden_dim + bypass_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Initialize bypass weights to near-zero so BC training starts cache-optimal
        with torch.no_grad():
            self.actor[0].weight[:, hidden_dim:] *= 0.01

    def _extract_bypass(self, state: torch.Tensor) -> torch.Tensor:
        """Extract bypass features (urgency/pipeline/wait) directly from state."""
        indices = []
        for i in range(self._N_CANDIDATES):
            base = self._CANDIDATE_START + i * self._CANDIDATE_DIM
            for offset in self._BYPASS_OFFSETS:
                indices.append(base + offset)
        return state[:, indices]  # [batch, 15]

    def forward(self, state: torch.Tensor, action_mask: torch.Tensor = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(state)
        bypass = self._extract_bypass(state)
        actor_input = torch.cat([features, bypass], dim=1)
        logits = self.actor(actor_input)

        if action_mask is not None:
            logits = logits.masked_fill(action_mask == 0, float('-inf'))

        value = self.critic(features)
        return logits, value

    def get_action(self, state: torch.Tensor, action_mask: torch.Tensor = None
                   ) -> Tuple[int, float, float]:
        logits, value = self.forward(state, action_mask)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item()

    def evaluate(self, states: torch.Tensor, actions: torch.Tensor,
                 action_masks: torch.Tensor = None
                 ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, values = self.forward(states, action_masks)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, values.squeeze(-1), entropy


NUM_REWARD_COMPONENTS = 6  # completion, scheduling, cache, queue, utilization, starvation


class PPOActorCriticRD(PPOActorCritic):
    """Reward-Decomposed PPO: 6-head critic for multi-objective GPU scheduling.

    Each critic head predicts the value function for one reward component:
    [completion, scheduling, cache, queue_penalty, utilization, starvation].
    Total value = sum of 6 component values.

    This decomposition improves credit assignment: the completion critic
    can focus on throughput prediction while the cache/urgency critics
    specialize without interference.

    Reference: Hybrid Reward Architecture (van Seijen et al., NeurIPS 2017)
    """

    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM,
                 hidden_dim: int = 256):
        super().__init__(state_dim, action_dim, hidden_dim)
        # Override critic: 6 outputs (one per reward component) instead of 1
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, NUM_REWARD_COMPONENTS),
        )

    def forward(self, state: torch.Tensor, action_mask: torch.Tensor = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(state)
        bypass = self._extract_bypass(state)
        actor_input = torch.cat([features, bypass], dim=1)
        logits = self.actor(actor_input)
        if action_mask is not None:
            logits = logits.masked_fill(action_mask == 0, float('-inf'))
        component_values = self.critic(features)                    # [B, 6]
        total_value = component_values.sum(dim=-1, keepdim=True)    # [B, 1]
        return logits, total_value

    def get_component_values(self, state: torch.Tensor) -> torch.Tensor:
        """Return per-component value predictions [B, 6]."""
        features = self.shared(state)
        return self.critic(features)

    def evaluate(self, states: torch.Tensor, actions: torch.Tensor,
                 action_masks: torch.Tensor = None
                 ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, total_values = self.forward(states, action_masks)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, total_values.squeeze(-1), entropy


def _aggregate_metrics(metrics_list: List[Dict]) -> Dict:
    """Aggregate episode metrics with statistical measures."""
    rewards = [m.get('episode_reward', 0) for m in metrics_list]
    completed = [m.get('completed_tasks', 0) for m in metrics_list]
    scheduled = [m.get('total_scheduled', 0) for m in metrics_list]
    submitted = [m.get('total_submitted', 0) for m in metrics_list]
    wait_times = [m.get('avg_wait_time', 0) for m in metrics_list]
    fairness = [m.get('jains_fairness', 0) for m in metrics_list]
    avg_jcts = [m.get('avg_jct', 0) for m in metrics_list]
    p95_jcts = [m.get('p95_jct', 0) for m in metrics_list]
    throughputs = [m.get('throughput_per_min', 0) for m in metrics_list]
    failed = [m.get('failed_allocations', 0) for m in metrics_list]
    gpu0_utils = [m.get('gpu_0_avg_util', 0) for m in metrics_list]
    gpu1_utils = [m.get('gpu_1_avg_util', 0) for m in metrics_list]
    gpu2_utils = [m.get('gpu_2_avg_util', 0) for m in metrics_list]
    queue_lens = [m.get('avg_queue_length', 0) for m in metrics_list]

    wf_submitted = [m.get('workflows_submitted', 0) for m in metrics_list]
    wf_completed = [m.get('workflows_completed', 0) for m in metrics_list]
    pipeline_stages = [m.get('pipeline_stages_scheduled', 0) for m in metrics_list]
    deadlines_met = [m.get('deadlines_met', 0) for m in metrics_list]
    deadlines_missed = [m.get('deadlines_missed', 0) for m in metrics_list]
    deadline_rates = [m.get('deadline_compliance_rate', 0) for m in metrics_list]

    cache_hits = [m.get('cache_hits', 0) for m in metrics_list]
    cache_misses = [m.get('cache_misses', 0) for m in metrics_list]
    cache_hit_rates = [m.get('cache_hit_rate', 0) for m in metrics_list]
    starving_tasks = [m.get('starving_tasks', 0) for m in metrics_list]

    rw_completion = [m.get('reward_completion', 0) for m in metrics_list]
    rw_scheduling = [m.get('reward_scheduling', 0) for m in metrics_list]
    rw_cache = [m.get('reward_cache', 0) for m in metrics_list]
    rw_queue = [m.get('reward_queue_penalty', 0) for m in metrics_list]
    rw_util = [m.get('reward_utilization', 0) for m in metrics_list]
    rw_starvation = [m.get('reward_starvation', 0) for m in metrics_list]

    n = len(metrics_list)
    ci_factor = 1.96 / np.sqrt(max(n, 1))

    return {
        'reward_mean': float(np.mean(rewards)),
        'reward_std': float(np.std(rewards)),
        'reward_ci95': float(np.std(rewards) * ci_factor),
        'completed_mean': float(np.mean(completed)),
        'completed_std': float(np.std(completed)),
        'scheduled_mean': float(np.mean(scheduled)),
        'submitted_mean': float(np.mean(submitted)),
        'wait_time_mean': float(np.mean(wait_times)),
        'wait_time_std': float(np.std(wait_times)),
        'fairness_mean': float(np.mean(fairness)),
        'fairness_std': float(np.std(fairness)),
        'avg_jct_mean': float(np.mean(avg_jcts)),
        'avg_jct_std': float(np.std(avg_jcts)),
        'p95_jct_mean': float(np.mean(p95_jcts)),
        'throughput_mean': float(np.mean(throughputs)),
        'throughput_std': float(np.std(throughputs)),
        'failed_mean': float(np.mean(failed)),
        'gpu0_util_mean': float(np.mean(gpu0_utils)),
        'gpu1_util_mean': float(np.mean(gpu1_utils)),
        'gpu2_util_mean': float(np.mean(gpu2_utils)),
        'avg_queue_len_mean': float(np.mean(queue_lens)),
        'wf_submitted_mean': float(np.mean(wf_submitted)),
        'wf_completed_mean': float(np.mean(wf_completed)),
        'pipeline_stages_mean': float(np.mean(pipeline_stages)),
        'deadlines_met_mean': float(np.mean(deadlines_met)),
        'deadlines_missed_mean': float(np.mean(deadlines_missed)),
        'deadline_rate_mean': float(np.mean(deadline_rates)),
        'deadline_rate_std': float(np.std(deadline_rates)),
        'cache_hits_mean': float(np.mean(cache_hits)),
        'cache_misses_mean': float(np.mean(cache_misses)),
        'cache_hit_rate_mean': float(np.mean(cache_hit_rates)),
        'starving_tasks_mean': float(np.mean(starving_tasks)),
        'reward_completion_mean': float(np.mean(rw_completion)),
        'reward_scheduling_mean': float(np.mean(rw_scheduling)),
        'reward_cache_mean': float(np.mean(rw_cache)),
        'reward_queue_penalty_mean': float(np.mean(rw_queue)),
        'reward_utilization_mean': float(np.mean(rw_util)),
        'reward_starvation_mean': float(np.mean(rw_starvation)),
        'num_episodes': n,
    }
