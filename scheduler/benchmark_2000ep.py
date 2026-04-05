#!/usr/bin/env python3
"""Standalone 2000-episode benchmark for v11.5 RL scheduler.

Loads the saved best_model.pt and runs Phase 3 evaluation with 2000 episodes
per workload for statistical significance (power ≈ 0.80 at d=0.17).

Usage:
    cd /home/linux/protein
    python -m rl_v11_3gpu.benchmark_2000ep
"""
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats as scipy_stats

from .scheduling_env import ProteinSchedulingEnv, STATE_DIM, ACTION_DIM
from .baselines import BASELINE_SCHEDULERS, get_scheduler
from .train_rl import PPOActorCritic
from .train_v11 import evaluate_model, evaluate_baselines

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(Path(__file__).parent.parent / "checkpoints" / "rl_scheduler_v11" / "benchmark_2000ep.log"), mode='w'),
    ]
)
logger = logging.getLogger(__name__)

SAVE_DIR = Path(__file__).parent.parent / "checkpoints" / "rl_scheduler_v11"
EVAL_EPISODES = 2000
EVAL_URGENCY_BONUS = 3.5


def main():
    logger.info("=" * 70)
    logger.info(f"v11.5 Standalone Benchmark: {EVAL_EPISODES} episodes × 3 workloads")
    logger.info("=" * 70)

    model_path = SAVE_DIR / 'best_model.pt'
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return

    logger.info(f"Loading model from {model_path}")
    model = PPOActorCritic(state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_dim=256)
    ckpt = torch.load(str(model_path), map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    all_results = {}
    significance_report = {}
    t0 = time.time()

    for workload in ['normal', 'bursty', 'pipeline']:
        eval_env = ProteinSchedulingEnv(
            mode='simulation', workload_type=workload, max_steps=600, seed=42,
            arrival_rate=1.0, workflow_fraction=0.5, deadline_fraction=0.4,
            urgency_bonus_scale=EVAL_URGENCY_BONUS,
            cache_reward_mode='cost', work_conserving=True,
        )

        logger.info(f'\n{"="*70}')
        logger.info(f'Workload: {workload.upper()}  ({EVAL_EPISODES} episodes)')
        logger.info(f'{"="*70}')

        logger.info('  >>> Running RL (best model)...')
        rl_result = evaluate_model(model, eval_env, num_episodes=EVAL_EPISODES, seed_offset=9999)
        logger.info(f'  RL: mean={rl_result["mean"]:.1f} +/- {rl_result["ci95"]:.1f} '
                    f'[{rl_result["min"]:.0f}, {rl_result["max"]:.0f}]')

        logger.info('  >>> Running baselines...')
        baseline_results = evaluate_baselines(eval_env, num_episodes=EVAL_EPISODES, seed_offset=9999)

        results = {'rl_v11': rl_result}
        results.update(baseline_results)
        all_results[workload] = results

        # Summary table
        logger.info(f'\n  {"Algorithm":18s} | {"Mean":>8s} +/- {"CI95":>5s} | '
                    f'{"vs RL":>8s} | {"CacheHR":>7s} | {"DLRate":>6s}')
        logger.info('  ' + '-' * 70)
        sorted_items = sorted(results.items(), key=lambda x: -x[1]['mean'])
        for name, r in sorted_items:
            m = r.get('metrics', {})
            diff = r['mean'] - rl_result['mean']
            diff_s = f'{diff:+.1f}' if name != 'rl_v11' else '  ---'
            cache_hr = m.get('cache_hit_rate_mean', 0)
            dl_rate = m.get('deadline_rate_mean', 0)
            marker = ' <-- RL' if name == 'rl_v11' else (' (Teacher)' if name == 'model_aware' else '')
            logger.info(f'  {name:18s} | {r["mean"]:8.1f} +/- {r["ci95"]:5.1f} | '
                        f'{diff_s:>8s} | {cache_hr:6.1%} | {dl_rate:6.1%}{marker}')

        # Welch's t-test
        rl_rewards = np.array(rl_result['raw_rewards'])
        n_baselines = len(baseline_results)
        bonferroni_alpha = 0.05 / (n_baselines * 3)
        sig_tests = {}
        logger.info(f'\n  Statistical Significance (Welch\'s t-test, Bonferroni α={bonferroni_alpha:.4f}):')
        logger.info(f'  {"Baseline":18s} | {"t-stat":>7s} | {"p-value":>9s} | '
                    f'{"Cohen d":>7s} | {"Sig":>7s} | {"Bonf":>7s} | {"Result"}')
        logger.info('  ' + '-' * 85)
        for bname, br in sorted(baseline_results.items(), key=lambda x: -x[1]['mean']):
            b_rewards = np.array(br['raw_rewards'])
            t_stat, p_val = scipy_stats.ttest_ind(rl_rewards, b_rewards, equal_var=False)
            pooled_std = np.sqrt((np.var(rl_rewards, ddof=1) + np.var(b_rewards, ddof=1)) / 2.0)
            cohens_d = (np.mean(rl_rewards) - np.mean(b_rewards)) / max(pooled_std, 1e-6)
            sig = 'p<0.001' if p_val < 0.001 else \
                  'p<0.01 ' if p_val < 0.01 else \
                  'p<0.05 ' if p_val < 0.05 else 'NS     '
            sig_bonf = 'p<αB   ' if p_val < bonferroni_alpha else 'NS(B)  '
            win = 'RL WINS' if rl_result['mean'] > br['mean'] else 'RL LOSES'
            logger.info(f'  {bname:18s} | {t_stat:+7.2f} | {p_val:9.5f} | '
                        f'{cohens_d:+7.3f} | {sig} | {sig_bonf} | {win}')
            sig_tests[bname] = {
                't_stat': float(t_stat), 'p_value': float(p_val),
                'cohens_d': float(cohens_d),
                'significant_005': bool(p_val < 0.05),
                'significant_bonferroni': bool(p_val < bonferroni_alpha),
                'rl_wins': bool(rl_result['mean'] > br['mean']),
            }
        significance_report[workload] = sig_tests

        wins = sum(1 for v in sig_tests.values() if v['rl_wins'])
        sig_wins = sum(1 for v in sig_tests.values() if v['rl_wins'] and v['significant_005'])
        bonf_wins = sum(1 for v in sig_tests.values() if v['rl_wins'] and v['significant_bonferroni'])
        logger.info(f'\n  SUMMARY [{workload.upper()}]: RL beats {wins}/{n_baselines}, '
                    f'{sig_wins}/{n_baselines} sig (p<0.05), {bonf_wins}/{n_baselines} Bonferroni')

    elapsed = time.time() - t0
    logger.info(f'\nTotal benchmark time: {elapsed/3600:.1f} hours ({elapsed:.0f}s)')

    # Save results
    all_results['significance_tests'] = significance_report
    all_results['metadata'] = {
        'version': 'v11.5',
        'eval_episodes': EVAL_EPISODES,
        'eval_urgency_bonus': EVAL_URGENCY_BONUS,
        'seed_offset': 9999,
        'elapsed_seconds': elapsed,
    }

    results_path = str(SAVE_DIR / 'benchmark_2000ep_results.json')

    def convert(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, bool):
            return bool(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=convert)
    logger.info(f'Results saved to {results_path}')

    # Print key RL vs model_aware comparison
    logger.info('\n' + '=' * 70)
    logger.info('KEY RESULT: RL vs model_aware')
    logger.info('=' * 70)
    for wl in ['normal', 'bursty', 'pipeline']:
        rl_mean = all_results[wl]['rl_v11']['mean']
        ma_mean = all_results[wl]['model_aware']['mean']
        sig = significance_report[wl]['model_aware']
        logger.info(f'  {wl.upper():10s}: RL={rl_mean:.1f} vs MA={ma_mean:.1f} '
                    f'diff={rl_mean-ma_mean:+.1f} p={sig["p_value"]:.5f} d={sig["cohens_d"]:+.3f} '
                    f'{"*** SIG ***" if sig["significant_005"] else "NS"}')


if __name__ == '__main__':
    main()
