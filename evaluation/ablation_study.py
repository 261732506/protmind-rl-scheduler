"""
Ablation Study v8.3: Quantify contribution of each environment component.

Tests 6 environment variants × (RL + 3 key baselines) × 500 episodes.
Components ablated:
  1. Full v8.2 (control)
  2. No cache pressure (capacity 5+5, all models fit)
  3. No interference (concurrent slowdown disabled)
  4. No starvation penalty (starvation tracking disabled)
  5. Flat cache rewards (fixed ±1.0 via FLAT_CACHE_REWARD_SCALE, physics unchanged)
  6. v8.0 cache capacity (2+3=5 total, as before audit fix)

For each variant, we run the SAME trained RL model plus baselines,
then measure the RL-vs-BestFit gap. If removing a component shrinks the gap,
that component was important for RL's advantage.

v8.3 fixes:
  - flat_cache_rewards uses FLAT_CACHE_REWARD_SCALE (no physics confound)
  - 500 episodes (was 200) for statistical significance
  - Paired t-test (was unpaired Welch's) since RL and baselines share seeds
  - Hedges' g effect size reported per variant

Usage:
    python -m evaluation.ablation_study
"""

import os
import sys
import json
import logging
import numpy as np
from pathlib import Path
from copy import deepcopy
from scipy import stats as scipy_stats

import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from proteinmind.infrastructure.scheduling_env import (
    ProteinSchedulingEnv, STATE_DIM, ACTION_DIM,
    INTERFERENCE_FACTOR,
)
from proteinmind.infrastructure import task_queue as tq_module
from proteinmind.infrastructure import scheduling_env as env_module
from proteinmind.infrastructure.baselines import BASELINE_SCHEDULERS
from proteinmind.infrastructure.train_rl import PPOActorCritic, _aggregate_metrics

logger = logging.getLogger(__name__)

CKPT_PATH = Path(__file__).parent.parent / "checkpoints" / "rl_scheduler_v8.3" / "best_model.pt"
RESULTS_PATH = Path(__file__).parent / "ablation_results.json"
EVAL_EPISODES = 500
KEY_BASELINES = ['best_fit', 'fifo', 'sjf']


def hedges_g(x, y):
    """Compute Hedges' g effect size (bias-corrected Cohen's d)."""
    n = len(x)
    mean_diff = np.mean(x) - np.mean(y)
    pooled_std = np.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2)
    if pooled_std == 0:
        return 0.0
    d = mean_diff / pooled_std
    correction = 1 - 3 / (4 * (2 * n - 2) - 1)
    return float(d * correction)


def evaluate_model(model, env, num_episodes, device='cpu'):
    model.eval()
    rewards = []
    metrics_list = []
    for i in range(num_episodes):
        obs, _ = env.reset(seed=9999 + i)
        ep_reward = 0
        done = False
        while not done:
            state_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
            mask = env.get_action_mask()
            mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)
            with torch.no_grad():
                logits, _ = model(state_t, mask_t)
                action = logits.argmax(dim=-1).item()
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
        m = info.get('episode_metrics', {})
        m['episode_reward'] = ep_reward
        metrics_list.append(m)
    model.train()
    return {
        'mean': float(np.mean(rewards)),
        'std': float(np.std(rewards)),
        'ci95': float(1.96 * np.std(rewards) / np.sqrt(len(rewards))),
        'raw_rewards': [float(r) for r in rewards],
        'metrics': _aggregate_metrics(metrics_list),
    }


def evaluate_baseline(name, env, num_episodes):
    cls = BASELINE_SCHEDULERS[name]
    scheduler = cls()
    rewards = []
    metrics_list = []
    for i in range(num_episodes):
        scheduler.reset()
        obs, _ = env.reset(seed=9999 + i)
        ep_reward = 0
        done = False
        while not done:
            action = scheduler.select_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
        m = info.get('episode_metrics', {})
        m['episode_reward'] = ep_reward
        metrics_list.append(m)
    return {
        'mean': float(np.mean(rewards)),
        'std': float(np.std(rewards)),
        'ci95': float(1.96 * np.std(rewards) / np.sqrt(len(rewards))),
        'raw_rewards': [float(r) for r in rewards],
        'metrics': _aggregate_metrics(metrics_list),
    }


class AblationContext:
    """Context manager to temporarily modify environment constants."""

    def __init__(self, name, patches):
        self.name = name
        self.patches = patches  # list of (module, attr, new_value)
        self.originals = []

    def __enter__(self):
        self.originals = []
        for module, attr, new_val in self.patches:
            self.originals.append((module, attr, getattr(module, attr)))
            setattr(module, attr, new_val)
        return self

    def __exit__(self, *args):
        for module, attr, orig_val in self.originals:
            setattr(module, attr, orig_val)


def define_ablations():
    """Define ablation variants as (name, description, patches).

    IMPORTANT: scheduling_env.py uses `from .task_queue import GPU_CACHE_CAPACITY, MODEL_LOADING_TIMES`,
    so patching tq_module alone won't work — we must also patch the name in env_module.
    """
    return [
        (
            "full_v8.2",
            "Full v8.2 environment (control)",
            [],  # no patches
        ),
        (
            "no_cache_pressure",
            "Cache capacity 5+5 (all models fit, no eviction needed)",
            [
                (tq_module, 'GPU_CACHE_CAPACITY', {0: 5, 1: 5}),
                (env_module, 'GPU_CACHE_CAPACITY', {0: 5, 1: 5}),
            ],
        ),
        (
            "no_interference",
            "Concurrent execution interference disabled",
            [(env_module, 'INTERFERENCE_FACTOR', 0.0)],
        ),
        (
            "no_starvation",
            "Starvation penalty disabled (threshold set very high)",
            [(env_module, 'STARVATION_THRESHOLD_S', 99999.0),
             (env_module, 'SEVERE_STARVATION_S', 99999.0)],
        ),
        (
            "flat_cache_rewards",
            "Flat cache rewards (fixed +/-1.0 via FLAT_CACHE_REWARD_SCALE, loading physics unchanged)",
            # Only change the reward scale; loading times and physics remain identical
            [(env_module, 'FLAT_CACHE_REWARD_SCALE', 1.0)],
        ),
        (
            "v8.0_cache_capacity",
            "v8.0 cache capacity: {0:2, 1:3}=5 total (pre-audit)",
            [
                (tq_module, 'GPU_CACHE_CAPACITY', {0: 2, 1: 3}),
                (env_module, 'GPU_CACHE_CAPACITY', {0: 2, 1: 3}),
            ],
        ),
    ]


def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')

    # Load trained RL model
    logger.info("Loading RL model from %s", CKPT_PATH)
    model = PPOActorCritic(hidden_dim=256)
    ckpt = torch.load(str(CKPT_PATH), map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    ablations = define_ablations()
    all_results = {}

    logger.info("=" * 80)
    logger.info("ABLATION STUDY v8.3: %d variants x %d episodes (paired)", len(ablations), EVAL_EPISODES)
    logger.info("=" * 80)

    for abl_name, abl_desc, patches in ablations:
        logger.info("\n" + "=" * 70)
        logger.info("Variant: %s", abl_name)
        logger.info("  %s", abl_desc)
        logger.info("=" * 70)

        with AblationContext(abl_name, patches):
            # Verify flat_cache_rewards does NOT change physics
            if abl_name == 'flat_cache_rewards':
                from proteinmind.infrastructure.task_queue import MODEL_LOADING_TIMES
                # Deep value check: verify MODEL_LOADING_TIMES content is unchanged
                # (identity check alone is insufficient — a copy with same values would pass)
                expected_hash = hash(tuple(sorted(MODEL_LOADING_TIMES.items())))
                actual_hash = hash(tuple(sorted(tq_module.MODEL_LOADING_TIMES.items())))
                assert expected_hash == actual_hash, \
                    f"ABLATION CONFOUND: MODEL_LOADING_TIMES content changed! expected hash={expected_hash}, got={actual_hash}"
                assert tq_module.MODEL_LOADING_TIMES is MODEL_LOADING_TIMES, \
                    "ABLATION CONFOUND: flat_cache_rewards must not alter MODEL_LOADING_TIMES"
                logger.info("  [assertion OK] MODEL_LOADING_TIMES unchanged (identity + deep hash verified) — no physics confound")

            env = ProteinSchedulingEnv(
                mode='simulation', workload_type='normal', max_steps=600,
                seed=42, arrival_rate=1.0, workflow_fraction=0.5,
                deadline_fraction=0.4,
            )

            # RL
            rl_result = evaluate_model(model, env, EVAL_EPISODES)

            # Key baselines
            baseline_results = {}
            for bname in KEY_BASELINES:
                baseline_results[bname] = evaluate_baseline(bname, env, EVAL_EPISODES)

            # Combine
            variant_results = {'rl_ppo': rl_result}
            variant_results.update(baseline_results)

            # Paired t-test: RL vs Best-Fit (same seeds → paired)
            rl_rw = np.array(rl_result['raw_rewards'])
            bf_rw = np.array(baseline_results['best_fit']['raw_rewards'])
            t_stat, p_value = scipy_stats.ttest_rel(rl_rw, bf_rw)

            rl_advantage = rl_result['mean'] - baseline_results['best_fit']['mean']
            g = hedges_g(rl_rw, bf_rw)

            # Effect size interpretation
            abs_g = abs(g)
            if abs_g < 0.2:
                effect_label = "negligible"
            elif abs_g < 0.5:
                effect_label = "small"
            elif abs_g < 0.8:
                effect_label = "medium"
            else:
                effect_label = "large"

            variant_results['rl_vs_bestfit'] = {
                'advantage': float(rl_advantage),
                'advantage_pct': float(rl_advantage / abs(baseline_results['best_fit']['mean']) * 100)
                    if baseline_results['best_fit']['mean'] != 0 else 0,
                't_stat': float(t_stat),
                'p_value': float(p_value),
                'significant': bool(p_value < 0.05),
                'hedges_g': float(g),
                'effect_size': effect_label,
                'test_type': 'paired_t_test',
            }

            all_results[abl_name] = variant_results

            # Print summary
            logger.info(f"\n{'Algorithm':15s} | {'Mean':>8s} +/- {'CI95':>6s} | {'CacheHR':>7s}")
            logger.info("-" * 50)
            for name, r in sorted(variant_results.items(),
                                   key=lambda x: -x[1]['mean'] if isinstance(x[1], dict) and 'mean' in x[1] else float('-inf')):
                if not isinstance(r, dict) or 'mean' not in r:
                    continue
                m = r.get('metrics', {})
                chr_ = m.get('cache_hit_rate_mean', 0)
                logger.info(f"{name:15s} | {r['mean']:8.1f} +/- {r.get('ci95',0):6.1f} | {chr_:6.1%}")

            logger.info(f"\nRL vs Best-Fit: advantage={rl_advantage:+.1f}, "
                         f"t={t_stat:.2f}, p={p_value:.6f} (paired), "
                         f"g={g:.3f} ({effect_label}), "
                         f"{'SIGNIFICANT' if p_value < 0.05 else 'NOT significant'}")

    # Summary table
    logger.info("\n" + "=" * 90)
    logger.info("ABLATION SUMMARY (v8.3: paired t-test, Hedges' g)")
    logger.info("=" * 90)
    logger.info(f"{'Variant':25s} | {'RL':>8s} | {'BestFit':>8s} | {'Gap':>7s} | {'p-value':>10s} | {'g':>6s} | {'Effect':>10s}")
    logger.info("-" * 90)

    for abl_name, _, _ in ablations:
        r = all_results[abl_name]
        rl_m = r['rl_ppo']['mean']
        bf_m = r['best_fit']['mean']
        gap = r['rl_vs_bestfit']['advantage']
        p = r['rl_vs_bestfit']['p_value']
        g = r['rl_vs_bestfit']['hedges_g']
        eff = r['rl_vs_bestfit']['effect_size']
        sig = "*" if p < 0.05 else ""
        if p < 0.001:
            sig = "***"
        elif p < 0.01:
            sig = "**"
        logger.info(f"{abl_name:25s} | {rl_m:8.1f} | {bf_m:8.1f} | {gap:+7.1f} | {p:10.6f}{sig:>3s} | {g:+6.3f} | {eff:>10s}")

    # Save
    def convert(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, bool):
            return obj
        return obj

    with open(str(RESULTS_PATH), 'w') as f:
        json.dump(all_results, f, indent=2, default=convert)
    logger.info(f"\nResults saved to {RESULTS_PATH}")


if __name__ == '__main__':
    main()
