"""
RL Model Architecture for N-GPU Scale Simulation.

PPOActorCritic and PPOActorCriticRD with parameterized state/action dims.
Bypass architecture unchanged: 5 candidates * 3 features = 15D.
"""

import numpy as np
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

NUM_REWARD_COMPONENTS = 6


class PPOActorCritic(nn.Module):
    """PPO Actor-Critic with action masking and urgency bypass.

    state_dim and action_dim are required args (no defaults) since they
    vary with GPU count.
    """

    _BYPASS_OFFSETS = [13, 15, 16]  # pipeline_progress, deadline_urgency, wait_time_norm
    _N_CANDIDATES = 5
    _CANDIDATE_DIM = 17

    def __init__(self, state_dim: int, action_dim: int, num_gpus: int,
                 hidden_dim: int = 256):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_gpus = num_gpus

        # Candidate start offset: after N*3 GPU states + 9 queue states
        self._candidate_start = num_gpus * 3 + 9
        bypass_dim = self._N_CANDIDATES * len(self._BYPASS_OFFSETS)  # 15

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

        with torch.no_grad():
            self.actor[0].weight[:, hidden_dim:] *= 0.01

    def _extract_bypass(self, state: torch.Tensor) -> torch.Tensor:
        indices = []
        for i in range(self._N_CANDIDATES):
            base = self._candidate_start + i * self._CANDIDATE_DIM
            for offset in self._BYPASS_OFFSETS:
                indices.append(base + offset)
        return state[:, indices]

    def forward(self, state, action_mask=None):
        features = self.shared(state)
        bypass = self._extract_bypass(state)
        actor_input = torch.cat([features, bypass], dim=1)
        logits = self.actor(actor_input)
        if action_mask is not None:
            logits = logits.masked_fill(action_mask == 0, float('-inf'))
        value = self.critic(features)
        return logits, value

    def get_action(self, state, action_mask=None):
        logits, value = self.forward(state, action_mask)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item()

    def evaluate(self, states, actions, action_masks=None):
        logits, values = self.forward(states, action_masks)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, values.squeeze(-1), entropy


class PPOActorCriticRD(PPOActorCritic):
    """Reward-Decomposed PPO: 6-head critic."""

    def __init__(self, state_dim: int, action_dim: int, num_gpus: int,
                 hidden_dim: int = 256):
        super().__init__(state_dim, action_dim, num_gpus, hidden_dim)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, NUM_REWARD_COMPONENTS),
        )

    def forward(self, state, action_mask=None):
        features = self.shared(state)
        bypass = self._extract_bypass(state)
        actor_input = torch.cat([features, bypass], dim=1)
        logits = self.actor(actor_input)
        if action_mask is not None:
            logits = logits.masked_fill(action_mask == 0, float('-inf'))
        component_values = self.critic(features)
        total_value = component_values.sum(dim=-1, keepdim=True)
        return logits, total_value

    def get_component_values(self, state):
        features = self.shared(state)
        return self.critic(features)

    def evaluate(self, states, actions, action_masks=None):
        logits, total_values = self.forward(states, action_masks)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, total_values.squeeze(-1), entropy


def _aggregate_metrics(metrics_list: List[Dict]) -> Dict:
    """Aggregate episode metrics with statistical measures."""
    if not metrics_list:
        return {}

    def _safe_mean(key):
        vals = [m.get(key, 0) for m in metrics_list]
        return float(np.mean(vals))

    def _safe_std(key):
        vals = [m.get(key, 0) for m in metrics_list]
        return float(np.std(vals))

    n = len(metrics_list)
    ci_factor = 1.96 / np.sqrt(max(n, 1))

    rewards = [m.get('episode_reward', 0) for m in metrics_list]

    result = {
        'reward_mean': float(np.mean(rewards)),
        'reward_std': float(np.std(rewards)),
        'reward_ci95': float(np.std(rewards) * ci_factor),
        'completed_mean': _safe_mean('completed_tasks'),
        'completed_std': _safe_std('completed_tasks'),
        'scheduled_mean': _safe_mean('total_scheduled'),
        'submitted_mean': _safe_mean('total_submitted'),
        'wait_time_mean': _safe_mean('avg_wait_time'),
        'fairness_mean': _safe_mean('jains_fairness'),
        'avg_jct_mean': _safe_mean('avg_jct'),
        'p95_jct_mean': _safe_mean('p95_jct'),
        'throughput_mean': _safe_mean('throughput_per_min'),
        'throughput_std': _safe_std('throughput_per_min'),
        'failed_mean': _safe_mean('failed_allocations'),
        'avg_queue_len_mean': _safe_mean('avg_queue_length'),
        'wf_completed_mean': _safe_mean('workflows_completed'),
        'deadline_rate_mean': _safe_mean('deadline_compliance_rate'),
        'cache_hit_rate_mean': _safe_mean('cache_hit_rate'),
        'starving_tasks_mean': _safe_mean('starving_tasks'),
        'reward_completion_mean': _safe_mean('reward_completion'),
        'reward_scheduling_mean': _safe_mean('reward_scheduling'),
        'reward_cache_mean': _safe_mean('reward_cache'),
        'reward_queue_penalty_mean': _safe_mean('reward_queue_penalty'),
        'reward_utilization_mean': _safe_mean('reward_utilization'),
        'reward_starvation_mean': _safe_mean('reward_starvation'),
        'num_episodes': n,
    }

    # Dynamic GPU util keys
    for m in metrics_list:
        for k in m:
            if k.startswith('gpu_') and k.endswith('_avg_util'):
                if k not in result:
                    result[k] = _safe_mean(k)

    return result
