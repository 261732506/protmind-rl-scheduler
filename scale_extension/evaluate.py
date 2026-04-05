"""
36-Block Evaluation Script for 4/5/6-GPU Scale Simulation.

Evaluation matrix: 3 GPU counts × 2 topologies × 3 workloads × (RL + 9 baselines) = 36 blocks.
Each block: 50 episodes (configurable).
Statistical tests: Welch t-test + Bonferroni correction.

Usage:
    cd /home/linux/protein
    python -m 456ka.rl_scale_sim.evaluate --ngpu 4 5 6
    python -m 456ka.rl_scale_sim.evaluate --ngpu 4 --smoke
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

from .scheduling_env import ProteinSchedulingEnv, compute_dims
from .topologies import TOPOLOGIES, get_topologies_for_ngpu, get_hourly_cost
from .workloads import WORKLOAD_CONFIGS, WORKLOAD_NAMES
from .baselines import BASELINE_SCHEDULER_CLASSES, get_scheduler
from .train_rl import PPOActorCriticRD, _aggregate_metrics

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
EVAL_URGENCY_BONUS = 3.5
EVAL_SEED_OFFSET = 9999


def _make_eval_env(topology, workload_key, seed):
    """Create evaluation env."""
    wl = WORKLOAD_CONFIGS[workload_key]
    return ProteinSchedulingEnv(
        topology=topology,
        workload_type='normal',
        max_steps=600,
        seed=seed,
        arrival_rate=wl['arrival_rate'],
        workflow_fraction=wl['workflow_fraction'],
        deadline_fraction=wl['deadline_fraction'],
        urgency_bonus_scale=EVAL_URGENCY_BONUS,
        cache_reward_mode='cost',
        work_conserving=True,
        model_weights=wl['model_weights'],
    )


def evaluate_rl(model, topology, workload_key, num_episodes=50, device='cpu'):
    """Evaluate RL model with greedy policy."""
    model.eval()
    rewards = []
    metrics_list = []

    for i in range(num_episodes):
        env = _make_eval_env(topology, workload_key, seed=EVAL_SEED_OFFSET + i)
        obs, _ = env.reset(seed=EVAL_SEED_OFFSET + i)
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

    return {
        'mean': float(np.mean(rewards)),
        'std': float(np.std(rewards)),
        'ci95': float(1.96 * np.std(rewards) / np.sqrt(max(len(rewards), 1))),
        'raw_rewards': [float(r) for r in rewards],
        'metrics': _aggregate_metrics(metrics_list),
    }


def evaluate_baseline(scheduler_name, topology, workload_key, num_episodes=50):
    """Evaluate a baseline scheduler."""
    rewards = []
    metrics_list = []

    for i in range(num_episodes):
        scheduler = get_scheduler(scheduler_name, topology)
        env = _make_eval_env(topology, workload_key, seed=EVAL_SEED_OFFSET + i)
        scheduler.reset()
        obs, _ = env.reset(seed=EVAL_SEED_OFFSET + i)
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
        'ci95': float(1.96 * np.std(rewards) / np.sqrt(max(len(rewards), 1))),
        'raw_rewards': [float(r) for r in rewards],
        'metrics': _aggregate_metrics(metrics_list),
    }


def run_significance_tests(rl_result, baseline_results, n_baselines_total):
    """Welch t-test + Bonferroni correction."""
    rl_rewards = np.array(rl_result['raw_rewards'])
    bonferroni_alpha = 0.05 / max(n_baselines_total, 1)
    sig_tests = {}

    for bname, br in baseline_results.items():
        b_rewards = np.array(br['raw_rewards'])
        t_stat, p_val = scipy_stats.ttest_ind(rl_rewards, b_rewards, equal_var=False)
        pooled_std = np.sqrt((np.var(rl_rewards, ddof=1) + np.var(b_rewards, ddof=1)) / 2.0)
        cohens_d = (np.mean(rl_rewards) - np.mean(b_rewards)) / max(pooled_std, 1e-6)
        sig_tests[bname] = {
            't_stat': float(t_stat),
            'p_value': float(p_val),
            'cohens_d': float(cohens_d),
            'significant_005': bool(p_val < 0.05),
            'significant_bonferroni': bool(p_val < bonferroni_alpha),
            'rl_wins': bool(rl_result['mean'] > br['mean']),
        }
    return sig_tests


def evaluate_ngpu(ngpu, num_episodes=50, device='cpu', smoke=False):
    """Full evaluation for a given GPU count."""
    h_key, x_key = get_topologies_for_ngpu(ngpu)
    topo_keys = [h_key, x_key]
    state_dim, action_dim, cache_dim = compute_dims(ngpu)

    # Load trained model
    model_path = BASE_DIR / 'runs' / f'train_{ngpu}gpu' / 'best_model.pt'
    if not model_path.exists():
        logger.warning(f"No trained model found at {model_path}, skipping {ngpu}-GPU evaluation")
        return None

    model = PPOActorCriticRD(
        state_dim=state_dim, action_dim=action_dim, num_gpus=ngpu, hidden_dim=256
    ).to(device)
    ckpt = torch.load(str(model_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    logger.info(f"Loaded model from {model_path} (best_reward={ckpt.get('best_reward', '?')})")

    baseline_names = list(BASELINE_SCHEDULER_CLASSES.keys())
    n_baselines = len(baseline_names)
    n_total_tests = n_baselines * len(topo_keys) * len(WORKLOAD_NAMES)

    results = {}

    for topo_key in topo_keys:
        topo = TOPOLOGIES[topo_key]
        hourly_cost = get_hourly_cost(topo_key)

        for wl_key in WORKLOAD_NAMES:
            block_name = f"{topo_key}_{wl_key}"
            logger.info(f"\n{'='*60}")
            logger.info(f"Block: {block_name} ({num_episodes} episodes)")
            logger.info(f"{'='*60}")

            # RL
            logger.info("  Running RL...")
            rl_result = evaluate_rl(model, topo, wl_key, num_episodes, device)
            logger.info(f"  RL: {rl_result['mean']:.1f} +/- {rl_result['ci95']:.1f}")

            # Baselines
            baseline_results = {}
            for bname in baseline_names:
                logger.info(f"  Running {bname}...")
                baseline_results[bname] = evaluate_baseline(bname, topo, wl_key, num_episodes)

            # Statistical tests
            sig_tests = run_significance_tests(rl_result, baseline_results, n_total_tests)

            # Throughput per cost
            rl_tp = rl_result['metrics'].get('throughput_mean', 0)
            tp_per_cost = rl_tp / max(hourly_cost, 0.01)

            # Summary
            all_agents = {'rl': rl_result}
            all_agents.update(baseline_results)
            sorted_agents = sorted(all_agents.items(), key=lambda x: -x[1]['mean'])

            logger.info(f"\n  {'Agent':20s} | {'Mean':>8s} +/- {'CI95':>5s} | "
                        f"{'vs RL':>8s} | {'Throughput':>10s}")
            logger.info('  ' + '-' * 65)
            for name, r in sorted_agents:
                diff = r['mean'] - rl_result['mean']
                diff_s = f'{diff:+.1f}' if name != 'rl' else '  ---'
                tp = r['metrics'].get('throughput_mean', 0)
                marker = ' <-- RL' if name == 'rl' else ''
                logger.info(f"  {name:20s} | {r['mean']:8.1f} +/- {r['ci95']:5.1f} | "
                            f"{diff_s:>8s} | {tp:10.2f}{marker}")

            # Significance summary
            wins = sum(1 for v in sig_tests.values() if v['rl_wins'])
            bonf_wins = sum(1 for v in sig_tests.values()
                           if v['rl_wins'] and v['significant_bonferroni'])
            logger.info(f"\n  RL beats {wins}/{n_baselines}, "
                        f"Bonferroni significant: {bonf_wins}/{n_baselines}")

            results[block_name] = {
                'topo_key': topo_key,
                'workload': wl_key,
                'num_episodes': num_episodes,
                'hourly_cost': hourly_cost,
                'rl': rl_result,
                'baselines': baseline_results,
                'significance': sig_tests,
                'tp_per_cost': tp_per_cost,
            }

    return results


def main():
    parser = argparse.ArgumentParser(description='4/5/6-GPU Evaluation')
    parser.add_argument('--ngpu', type=int, nargs='+', required=True,
                        help='GPU counts to evaluate (e.g., 4 5 6)')
    parser.add_argument('--episodes', type=int, default=50,
                        help='Episodes per evaluation block')
    parser.add_argument('--smoke', action='store_true',
                        help='Smoke test with reduced episodes')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    report_dir = BASE_DIR / 'reports' / 'summary_tables'
    os.makedirs(report_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[
            logging.FileHandler(str(report_dir / 'evaluate.log'), mode='w'),
            logging.StreamHandler(sys.stdout),
        ]
    )

    num_episodes = 5 if args.smoke else args.episodes
    if args.smoke:
        logger.info("*** SMOKE TEST MODE ***")

    all_results = {}

    for ngpu in args.ngpu:
        logger.info(f"\n{'#'*70}")
        logger.info(f"# Evaluating {ngpu}-GPU")
        logger.info(f"{'#'*70}")

        ngpu_results = evaluate_ngpu(ngpu, num_episodes=num_episodes,
                                     device=args.device, smoke=args.smoke)
        if ngpu_results is not None:
            all_results[f'{ngpu}gpu'] = ngpu_results

    # Cross-GPU summary
    logger.info(f"\n{'='*70}")
    logger.info("CROSS-GPU SUMMARY")
    logger.info(f"{'='*70}")

    summary_rows = []
    for ngpu_key, ngpu_results in all_results.items():
        for block_name, block in ngpu_results.items():
            rl_mean = block['rl']['mean']
            ma_mean = block['baselines'].get('model_aware', {}).get('mean', 0)
            gap = rl_mean - ma_mean
            n_baselines = len(block['baselines'])
            bonf_wins = sum(1 for v in block['significance'].values()
                           if v['rl_wins'] and v['significant_bonferroni'])
            row = {
                'ngpu': ngpu_key,
                'block': block_name,
                'topo': block['topo_key'],
                'workload': block['workload'],
                'rl_mean': rl_mean,
                'ma_mean': ma_mean,
                'gap': gap,
                'bonf_wins': f"{bonf_wins}/{n_baselines}",
                'tp_per_cost': block['tp_per_cost'],
            }
            summary_rows.append(row)
            logger.info(f"  {block_name:20s} | RL={rl_mean:8.1f} | MA={ma_mean:8.1f} | "
                        f"gap={gap:+7.1f} | Bonf={bonf_wins}/{n_baselines} | "
                        f"TP/¥={block['tp_per_cost']:.2f}")

    # Save
    def convert(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, bool):
            return obj
        return obj

    results_path = str(report_dir / 'eval_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=convert)
    logger.info(f"\nFull results saved to {results_path}")

    # CSV summary
    csv_path = str(report_dir / 'eval_summary.csv')
    with open(csv_path, 'w') as f:
        headers = ['ngpu', 'block', 'topo', 'workload', 'rl_mean', 'ma_mean',
                    'gap', 'bonf_wins', 'tp_per_cost']
        f.write(','.join(headers) + '\n')
        for row in summary_rows:
            f.write(','.join(str(row[h]) for h in headers) + '\n')
    logger.info(f"Summary CSV saved to {csv_path}")

    # Handoff summary
    total_blocks = len(summary_rows)
    if total_blocks > 0:
        rl_wins_ma = sum(1 for r in summary_rows if r['gap'] > 0)
        avg_gap = np.mean([r['gap'] for r in summary_rows])
        logger.info(f"\n  Total blocks: {total_blocks}")
        logger.info(f"  RL > ModelAware: {rl_wins_ma}/{total_blocks}")
        logger.info(f"  Avg RL-MA gap: {avg_gap:+.1f}")


if __name__ == '__main__':
    main()
