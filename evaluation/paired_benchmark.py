"""
Paired Benchmark: Rigorous statistical comparison of RL vs baselines.

Key improvements over train_v8.py's built-in benchmark:
  1. Paired t-test (ttest_rel) — exploits shared seeds for higher power
  2. Hedges' g effect size — bias-corrected measure of practical significance
  3. Holm-Bonferroni correction — controls family-wise error rate across 9 comparisons
  4. Per-episode paired data saved for reproducibility

Usage:
    python -m evaluation.paired_benchmark [--checkpoint PATH] [--episodes N]
"""

import os
import sys
import json
import logging
import argparse
import numpy as np
from pathlib import Path
from scipy import stats as scipy_stats

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from proteinmind.infrastructure.scheduling_env import (
    ProteinSchedulingEnv, STATE_DIM, ACTION_DIM,
)
from proteinmind.infrastructure.baselines import BASELINE_SCHEDULERS
from proteinmind.infrastructure.train_rl import PPOActorCritic, _aggregate_metrics

logger = logging.getLogger(__name__)

DEFAULT_CKPT = Path(__file__).parent.parent / "checkpoints" / "rl_scheduler_v8.3" / "best_model.pt"
DEFAULT_EPISODES = 500
WORKLOADS = ['normal', 'bursty', 'pipeline']
BASELINE_NAMES = list(BASELINE_SCHEDULERS.keys())


# ---------- Statistics ----------

def hedges_g(x, y):
    """Hedges' g: bias-corrected standardized mean difference."""
    n = len(x)
    mean_diff = np.mean(x) - np.mean(y)
    pooled_std = np.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2)
    if pooled_std == 0:
        return 0.0
    d = mean_diff / pooled_std
    correction = 1 - 3 / (4 * (2 * n - 2) - 1)
    return float(d * correction)


def effect_label(g_value):
    """Interpret Hedges' g using standard thresholds."""
    ag = abs(g_value)
    if ag < 0.2:
        return "negligible"
    elif ag < 0.5:
        return "small"
    elif ag < 0.8:
        return "medium"
    else:
        return "large"


def holm_bonferroni(p_values):
    """Holm-Bonferroni correction for multiple comparisons.

    Args:
        p_values: list of raw p-values

    Returns:
        list of adjusted p-values (same order as input)
    """
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m

    for rank, (orig_idx, p) in enumerate(indexed):
        adjusted[orig_idx] = min(p * (m - rank), 1.0)

    # Enforce monotonicity (adjusted values can't decrease in sorted order)
    for i in range(1, m):
        idx = indexed[i][0]
        prev_idx = indexed[i - 1][0]
        adjusted[idx] = max(adjusted[idx], adjusted[prev_idx])

    return adjusted


# ---------- Evaluation ----------

def run_rl_episode(model, env, seed, device='cpu'):
    """Run single RL episode, return reward and metrics."""
    obs, _ = env.reset(seed=seed)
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
    m = info.get('episode_metrics', {})
    m['episode_reward'] = ep_reward
    return ep_reward, m


def run_baseline_episode(scheduler, env, seed):
    """Run single baseline episode, return reward and metrics."""
    scheduler.reset()
    obs, _ = env.reset(seed=seed)
    ep_reward = 0
    done = False
    while not done:
        action = scheduler.select_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward
        done = terminated or truncated
    m = info.get('episode_metrics', {})
    m['episode_reward'] = ep_reward
    return ep_reward, m


def run_paired_evaluation(model, env, num_episodes, device='cpu'):
    """Run RL and all baselines on identical seeds (paired evaluation).

    Returns:
        paired_data: dict of {algorithm_name: [reward_ep0, reward_ep1, ...]}
        metrics_data: dict of {algorithm_name: [metrics_ep0, ...]}
    """
    seeds = [9999 + i for i in range(num_episodes)]
    algorithms = ['rl_ppo'] + BASELINE_NAMES

    paired_data = {alg: [] for alg in algorithms}
    metrics_data = {alg: [] for alg in algorithms}

    # Instantiate all baseline schedulers
    baseline_instances = {}
    for bname in BASELINE_NAMES:
        baseline_instances[bname] = BASELINE_SCHEDULERS[bname]()

    for i, seed in enumerate(seeds):
        if (i + 1) % 100 == 0:
            logger.info(f"  Episode {i + 1}/{num_episodes}")

        # RL
        r, m = run_rl_episode(model, env, seed, device)
        paired_data['rl_ppo'].append(r)
        metrics_data['rl_ppo'].append(m)

        # Baselines (same seed)
        for bname, scheduler in baseline_instances.items():
            r, m = run_baseline_episode(scheduler, env, seed)
            paired_data[bname].append(r)
            metrics_data[bname].append(m)

    return paired_data, metrics_data


def compute_statistics(paired_data, metrics_data):
    """Compute paired statistics for RL vs each baseline.

    Returns:
        summary: dict with per-algorithm stats and pairwise comparisons
    """
    rl_rewards = np.array(paired_data['rl_ppo'])
    n = len(rl_rewards)

    # Per-algorithm summary
    algo_summaries = {}
    for alg, rewards in paired_data.items():
        rw = np.array(rewards)
        ml = metrics_data[alg]
        algo_summaries[alg] = {
            'mean': float(np.mean(rw)),
            'std': float(np.std(rw)),
            'ci95': float(1.96 * np.std(rw) / np.sqrt(n)),
            'raw_rewards': [float(r) for r in rw],
            'metrics': _aggregate_metrics(ml),
        }

    # Pairwise comparisons: RL vs each baseline
    comparisons = {}
    raw_p_values = []
    baseline_order = []

    for bname in BASELINE_NAMES:
        b_rewards = np.array(paired_data[bname])
        diff = rl_rewards - b_rewards

        # Paired t-test
        t_stat, p_value = scipy_stats.ttest_rel(rl_rewards, b_rewards)

        # Effect size
        g = hedges_g(rl_rewards, b_rewards)

        # Mean advantage
        advantage = float(np.mean(diff))
        advantage_pct = float(advantage / abs(np.mean(b_rewards)) * 100) if np.mean(b_rewards) != 0 else 0

        comparisons[bname] = {
            'advantage': advantage,
            'advantage_pct': advantage_pct,
            't_stat': float(t_stat),
            'p_value_raw': float(p_value),
            'hedges_g': float(g),
            'effect_size': effect_label(g),
            'test_type': 'paired_t_test',
            'n_episodes': n,
        }

        raw_p_values.append(float(p_value))
        baseline_order.append(bname)

    # Holm-Bonferroni correction
    adjusted_p = holm_bonferroni(raw_p_values)
    for i, bname in enumerate(baseline_order):
        comparisons[bname]['p_value_adjusted'] = adjusted_p[i]
        comparisons[bname]['significant_raw'] = bool(raw_p_values[i] < 0.05)
        comparisons[bname]['significant_adjusted'] = bool(adjusted_p[i] < 0.05)

    return algo_summaries, comparisons


# ---------- Main ----------

def main():
    parser = argparse.ArgumentParser(description='Paired benchmark evaluation')
    parser.add_argument('--checkpoint', type=str, default=str(DEFAULT_CKPT),
                        help='Path to RL model checkpoint')
    parser.add_argument('--episodes', type=int, default=DEFAULT_EPISODES,
                        help='Episodes per workload')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON path')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')

    ckpt_path = Path(args.checkpoint)
    if args.output:
        results_path = Path(args.output)
    else:
        results_path = Path(__file__).parent / "paired_results.json"

    # Load model
    logger.info("Loading RL model from %s", ckpt_path)
    model = PPOActorCritic(hidden_dim=256)
    ckpt = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    logger.info("=" * 100)
    logger.info("PAIRED BENCHMARK: %d episodes x %d workloads, paired t-test + Hedges' g + Holm-Bonferroni",
                args.episodes, len(WORKLOADS))
    logger.info("=" * 100)

    all_results = {}

    for workload in WORKLOADS:
        logger.info(f"\n{'=' * 80}")
        logger.info(f"  Workload: {workload.upper()} ({args.episodes} episodes)")
        logger.info(f"{'=' * 80}")

        env = ProteinSchedulingEnv(
            mode='simulation', workload_type=workload, max_steps=600,
            seed=42, arrival_rate=1.0, workflow_fraction=0.5,
            deadline_fraction=0.4,
        )

        # Run paired evaluation
        paired_data, metrics_data = run_paired_evaluation(
            model, env, args.episodes)

        # Compute statistics
        algo_summaries, comparisons = compute_statistics(paired_data, metrics_data)

        # Results table
        logger.info(f"\n{'Algorithm':18s} | {'Mean':>8s} +/- {'CI95':>6s} | {'CacheHR':>7s} | "
                     f"{'DL Rate':>7s} | {'Thru/m':>6s}")
        logger.info("-" * 80)

        for name, s in sorted(algo_summaries.items(), key=lambda x: -x[1]['mean']):
            m = s.get('metrics', {})
            cache_hr = m.get('cache_hit_rate_mean', 0)
            dl_rate = m.get('deadline_rate_mean', 0)
            throughput = m.get('throughput_mean', 0)
            logger.info(f"{name:18s} | {s['mean']:8.1f} +/- {s.get('ci95', 0):6.1f} | "
                        f"{cache_hr:6.1%} | {dl_rate:6.1%} | {throughput:6.1f}")

        # Pairwise comparison table
        logger.info(f"\n  Paired Comparison: RL vs baselines (Holm-Bonferroni corrected)")
        logger.info(f"  {'Baseline':18s} | {'Adv':>7s} | {'t-stat':>8s} | {'p(raw)':>10s} | "
                     f"{'p(adj)':>10s} | {'g':>6s} | {'Effect':>10s} | {'Sig?':>5s}")
        logger.info("  " + "-" * 95)

        for bname in sorted(comparisons.keys(),
                            key=lambda x: -comparisons[x]['advantage']):
            c = comparisons[bname]
            sig = "YES" if c['significant_adjusted'] else "NO"
            stars = ""
            if c['p_value_adjusted'] < 0.001:
                stars = "***"
            elif c['p_value_adjusted'] < 0.01:
                stars = "**"
            elif c['p_value_adjusted'] < 0.05:
                stars = "*"
            logger.info(f"  {bname:18s} | {c['advantage']:+7.1f} | {c['t_stat']:8.2f} | "
                        f"{c['p_value_raw']:10.6f} | {c['p_value_adjusted']:10.6f} | "
                        f"{c['hedges_g']:+6.3f} | {c['effect_size']:>10s} | {sig:>3s}{stars}")

        # Count significant results
        n_sig = sum(1 for c in comparisons.values() if c['significant_adjusted'])
        logger.info(f"\n  RL significantly beats {n_sig}/{len(comparisons)} baselines "
                     f"(Holm-Bonferroni corrected, alpha=0.05)")

        # Store
        workload_results = {
            'algorithms': algo_summaries,
            'comparisons': comparisons,
            'config': {
                'episodes': args.episodes,
                'workload': workload,
                'test_type': 'paired_t_test',
                'correction': 'holm_bonferroni',
                'effect_size': 'hedges_g',
            },
        }
        all_results[workload] = workload_results

    # Cross-workload summary
    logger.info(f"\n{'=' * 100}")
    logger.info("CROSS-WORKLOAD SUMMARY")
    logger.info(f"{'=' * 100}")
    logger.info(f"{'Workload':10s} | {'RL Mean':>8s} | {'BestFit':>8s} | {'Adv%':>6s} | "
                 f"{'p(adj)':>10s} | {'g':>6s} | {'#Sig':>5s}/{len(BASELINE_NAMES)}")
    logger.info("-" * 75)

    for wl in WORKLOADS:
        rl_m = all_results[wl]['algorithms']['rl_ppo']['mean']
        bf_c = all_results[wl]['comparisons']['best_fit']
        bf_m = all_results[wl]['algorithms']['best_fit']['mean']
        n_sig = sum(1 for c in all_results[wl]['comparisons'].values()
                    if c['significant_adjusted'])
        logger.info(f"{wl:10s} | {rl_m:8.1f} | {bf_m:8.1f} | {bf_c['advantage_pct']:+5.1f}% | "
                     f"{bf_c['p_value_adjusted']:10.6f} | {bf_c['hedges_g']:+6.3f} | "
                     f"{n_sig:5d}/{len(BASELINE_NAMES)}")

    # Save
    def convert(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, bool):
            return obj
        return obj

    with open(str(results_path), 'w') as f:
        json.dump(all_results, f, indent=2, default=convert)
    logger.info(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()
