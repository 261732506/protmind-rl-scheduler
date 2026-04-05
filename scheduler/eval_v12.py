"""
eval_v12.py — Standalone Phase 3 evaluation for v12 best_model.pt

Loads checkpoints/rl_scheduler_v12/best_model.pt and runs:
  - Phase 3:   100 episodes × 3 workloads, all baselines, Welch t-test + Bonferroni
  - Phase 3.5: Reward component decomposition
  - Phase 4:   Ablation (urgency=0)

Usage:
    cd /home/linux/protein
    python -m rl_v11_3gpu.eval_v12
"""

import os
import json
import logging
import numpy as np
from pathlib import Path
from scipy import stats as scipy_stats

import torch

from .scheduling_env import ProteinSchedulingEnv, STATE_DIM, ACTION_DIM
from .baselines import BASELINE_SCHEDULERS
from .train_rl import PPOActorCriticRD, _aggregate_metrics
from .train_v12 import (
    evaluate_model, evaluate_baselines, _evaluate_single_baseline,
    EVAL_URGENCY_BONUS, SAVE_DIR
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

EVAL_EPISODES = 100


def main():
    # Load best model
    ckpt_path = SAVE_DIR / 'best_model.pt'
    logger.info(f"Loading best model from {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
    model = PPOActorCriticRD()
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    eval_score = ckpt.get('eval_score', None)
    eval_str = f"{eval_score:.1f}" if eval_score is not None else "?"
    logger.info(f"  Checkpoint: epoch={ckpt.get('epoch','?')}, eval={eval_str}")

    all_results = {}
    significance_report = {}

    # ------------------------------------------------------------------ Phase 3
    logger.info(f"\n{'='*70}")
    logger.info(f"Phase 3: Comprehensive evaluation ({EVAL_EPISODES} episodes x 3 workloads)")
    logger.info(f"{'='*70}")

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
        logger.info(f'  RL FINAL: mean={rl_result["mean"]:.1f} +/- {rl_result["ci95"]:.1f} '
                    f'[{rl_result["min"]:.0f}, {rl_result["max"]:.0f}]')

        logger.info('  >>> Running baselines...')
        baseline_results = evaluate_baselines(eval_env, num_episodes=EVAL_EPISODES, seed_offset=9999)

        results = {'rl_v12': rl_result}
        results.update(baseline_results)
        all_results[workload] = results

        # Summary table
        logger.info(f'\n  {"Algorithm":18s} | {"Mean":>8s} +/- {"CI95":>5s} | '
                    f'{"vs RL":>8s} | {"CacheHR":>7s} | {"DLRate":>6s}')
        logger.info('  ' + '-' * 70)
        for name, r in sorted(results.items(), key=lambda x: -x[1]['mean']):
            m = r.get('metrics', {})
            diff = r['mean'] - rl_result['mean']
            diff_s = f'{diff:+.1f}' if name != 'rl_v12' else '  ---'
            cache_hr = m.get('cache_hit_rate_mean', 0)
            dl_rate = m.get('deadline_rate_mean', 0)
            marker = ' <-- RL' if name == 'rl_v12' else (' (Teacher)' if name == 'model_aware' else '')
            logger.info(f'  {name:18s} | {r["mean"]:8.1f} +/- {r["ci95"]:5.1f} | '
                        f'{diff_s:>8s} | {cache_hr:6.1%} | {dl_rate:6.1%}{marker}')

        # Welch t-test + Bonferroni
        rl_rewards = np.array(rl_result['raw_rewards'])
        n_baselines = len(baseline_results)
        bonferroni_alpha = 0.05 / (n_baselines * 3)
        sig_tests = {}
        logger.info(f'\n  Statistical Significance (Welch\'s t-test, Bonferroni α={bonferroni_alpha:.4f}):')
        logger.info(f'  {"Baseline":18s} | {"t-stat":>7s} | {"p-value":>9s} | '
                    f'{"Cohen d":>7s} | {"Sig":>7s} | {"Bonf":>7s} | Result')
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
        logger.info(f'\n  SUMMARY [{workload.upper()}]: RL beats {wins}/{n_baselines} baselines, '
                    f'{sig_wins}/{n_baselines} sig (p<0.05), '
                    f'{bonf_wins}/{n_baselines} sig (Bonferroni)')

    all_results['significance_tests'] = significance_report

    # ---------------------------------------------------------------- Phase 3.5
    logger.info(f"\n{'='*70}")
    logger.info("Phase 3.5: Reward Component Decomposition (RL vs Teacher vs model_aware_cache)")
    logger.info(f"{'='*70}")
    for workload in ['normal', 'bursty', 'pipeline']:
        logger.info(f"\n  [{workload.upper()}]")
        for agent_name in ['rl_v12', 'model_aware', 'model_aware_cache']:
            m = all_results[workload][agent_name].get('metrics', {})
            label = 'RL' if agent_name == 'rl_v12' else ('MA' if agent_name == 'model_aware' else 'MAC')
            logger.info(f"    {label:4s}: cache={m.get('reward_cache_mean',0):+7.1f} "
                        f"sched={m.get('reward_scheduling_mean',0):+7.1f} "
                        f"compl={m.get('reward_completion_mean',0):+7.1f} "
                        f"queue={m.get('reward_queue_penalty_mean',0):+7.1f} "
                        f"util={m.get('reward_utilization_mean',0):+5.2f} "
                        f"starv={m.get('reward_starvation_mean',0):+7.1f}")

    # ------------------------------------------------------------------ Phase 4
    logger.info(f"\n{'='*70}")
    logger.info("Phase 4: Ablation — urgency_bonus_scale=0 (isolate urgency contribution)")
    logger.info(f"{'='*70}")
    ablation_results = {}
    for workload in ['normal', 'bursty', 'pipeline']:
        abl_env = ProteinSchedulingEnv(
            mode='simulation', workload_type=workload, max_steps=600, seed=42,
            arrival_rate=1.0, workflow_fraction=0.5, deadline_fraction=0.4,
            urgency_bonus_scale=0.0,
            cache_reward_mode='cost', work_conserving=True,
        )
        rl_abl = evaluate_model(model, abl_env, num_episodes=EVAL_EPISODES, seed_offset=9999)
        ma_abl = _evaluate_single_baseline(abl_env, 'model_aware', EVAL_EPISODES, seed_offset=9999)
        gap = rl_abl['mean'] - ma_abl['mean']
        t_stat, p_val = scipy_stats.ttest_ind(
            np.array(rl_abl['raw_rewards']),
            np.array(ma_abl['raw_rewards']),
            equal_var=False)
        ablation_results[workload] = {
            'rl': {'mean': rl_abl['mean'], 'std': rl_abl['std']},
            'teacher_ma': {'mean': ma_abl['mean'], 'std': ma_abl['std']},
            'gap': gap, 'p_value': float(p_val),
        }
        logger.info(f"  [{workload.upper():8s}] RL={rl_abl['mean']:.1f} MA={ma_abl['mean']:.1f} "
                    f"gap={gap:+.1f} p={p_val:.3f}")

    all_results['ablation_no_urgency'] = ablation_results
    all_results['metadata'] = {
        'version': 'v12',
        'algorithm': 'RD-PPO + Dual-Clip',
        'checkpoint': str(ckpt_path),
        'checkpoint_eval': float(ckpt.get('eval_score', 0)),
        'eval_episodes': EVAL_EPISODES,
        'eval_urgency_bonus': EVAL_URGENCY_BONUS,
    }

    # Save
    def convert(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    results_path = str(SAVE_DIR / 'benchmark_results.json')
    eval_path = str(Path(__file__).parent.parent / "evaluation" / "thesis_results_v12.json")
    os.makedirs(os.path.dirname(eval_path), exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=convert)
    with open(eval_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=convert)

    logger.info(f"\nResults saved to {results_path} and {eval_path}")

    # Final summary
    logger.info("\n" + "=" * 70)
    logger.info("v12 FINAL RESULTS SUMMARY (RD-PPO + Dual-Clip, best_model.pt)")
    logger.info("=" * 70)
    for workload in ['normal', 'bursty', 'pipeline']:
        rl = all_results[workload]['rl_v12']
        ma = all_results[workload]['model_aware']
        diff = rl['mean'] - ma['mean']
        sig = significance_report[workload].get('model_aware', {})
        p = sig.get('p_value', 1.0)
        logger.info(f"  {workload.upper():8s}: RL={rl['mean']:.1f} vs MA={ma['mean']:.1f}  "
                    f"diff={diff:+.1f}  p={p:.3f}")

    wl_scores = [all_results[w]['rl_v12']['mean'] for w in ['normal', 'bursty', 'pipeline']]
    logger.info(f"  3-WL avg : {np.mean(wl_scores):.1f}")


if __name__ == '__main__':
    main()
