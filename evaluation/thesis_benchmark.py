"""
Thesis Benchmark - Comprehensive scheduling experiment for ProteinMind thesis.

Produces all experimental results needed for:
"面向异构AI计算任务的智能调度系统研究——以蛋白质设计平台为例"

Experiments:
1. RL vs 4 baselines across 3 workload types
2. Statistical analysis with 95% confidence intervals
3. Per-metric comparison tables
4. Training convergence analysis

Usage:
    cd /home/linux/protein
    python -m evaluation.thesis_benchmark
"""

import os
import sys
import json
import time
import logging
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_full_experiment(num_episodes: int = 100, max_steps: int = 200,
                        num_seeds: int = 5) -> Dict:
    """
    Run the complete thesis experiment.

    Args:
        num_episodes: Episodes per seed per workload
        max_steps: Max steps per episode
        num_seeds: Number of random seeds for statistical robustness
    """
    from proteinmind.infrastructure.scheduling_env import ProteinSchedulingEnv
    from proteinmind.infrastructure.train_rl import PPOTrainer, PPOActorCritic
    from proteinmind.infrastructure.baselines import BASELINE_SCHEDULERS

    workload_types = ['normal', 'bursty', 'pipeline']
    seeds = [42, 123, 456, 789, 1024][:num_seeds]

    all_results = {}

    for workload in workload_types:
        logger.info(f"\n{'='*70}")
        logger.info(f"EXPERIMENT: {workload.upper()} WORKLOAD")
        logger.info(f"{'='*70}")

        workload_results = {}

        # --- Train RL agent for this workload ---
        logger.info(f"Training RL agent for {workload} workload...")
        train_env = ProteinSchedulingEnv(
            mode='simulation', workload_type=workload,
            max_steps=max_steps, seed=42
        )
        trainer = PPOTrainer(train_env, lr=3e-4)

        checkpoint_dir = PROJECT_ROOT / 'checkpoints' / f'rl_scheduler_{workload}'
        checkpoint_path = checkpoint_dir / 'best_model.pt'

        if checkpoint_path.exists():
            logger.info(f"Loading pretrained model from {checkpoint_path}")
            trainer.load_checkpoint(str(checkpoint_path))
        else:
            logger.info(f"No pretrained model found, training from scratch...")
            training_log = trainer.train(
                num_episodes=500,
                rollout_steps=max_steps,
                eval_interval=100,
                save_dir=str(checkpoint_dir)
            )

        # --- Evaluate RL agent ---
        rl_all_metrics = {seed: [] for seed in seeds}
        for seed in seeds:
            eval_env = ProteinSchedulingEnv(
                mode='simulation', workload_type=workload,
                max_steps=max_steps, seed=seed
            )
            for ep in range(num_episodes):
                obs, _ = eval_env.reset(seed=seed + ep * 100)
                ep_reward = 0
                done = False
                while not done:
                    state_t = torch.FloatTensor(obs).unsqueeze(0)
                    with torch.no_grad():
                        logits, _ = trainer.model(state_t)
                        action = logits.argmax(dim=-1).item()
                    obs, reward, terminated, truncated, info = eval_env.step(action)
                    ep_reward += reward
                    done = terminated or truncated
                metrics = info.get('episode_metrics', {})
                metrics['episode_reward'] = ep_reward
                rl_all_metrics[seed].append(metrics)

        workload_results['rl_ppo'] = _aggregate_multi_seed(rl_all_metrics)

        # --- Evaluate baselines ---
        for baseline_name, scheduler_cls in BASELINE_SCHEDULERS.items():
            baseline_all_metrics = {seed: [] for seed in seeds}
            for seed in seeds:
                eval_env = ProteinSchedulingEnv(
                    mode='simulation', workload_type=workload,
                    max_steps=max_steps, seed=seed
                )
                scheduler = scheduler_cls()
                for ep in range(num_episodes):
                    obs, _ = eval_env.reset(seed=seed + ep * 100)
                    ep_reward = 0
                    done = False
                    while not done:
                        action = scheduler.select_action(obs)
                        obs, reward, terminated, truncated, info = eval_env.step(action)
                        ep_reward += reward
                        done = terminated or truncated
                    metrics = info.get('episode_metrics', {})
                    metrics['episode_reward'] = ep_reward
                    baseline_all_metrics[seed].append(metrics)

            workload_results[baseline_name] = _aggregate_multi_seed(baseline_all_metrics)

        all_results[workload] = workload_results

        # Print comparison table
        _print_comparison_table(workload, workload_results)

    return all_results


def _aggregate_multi_seed(seed_metrics: Dict[int, List[Dict]]) -> Dict:
    """Aggregate metrics across multiple seeds."""
    all_rewards = []
    all_completed = []
    all_wait = []
    all_fairness = []
    all_oom = []
    all_invalid = []

    for seed, metrics_list in seed_metrics.items():
        for m in metrics_list:
            all_rewards.append(m.get('episode_reward', 0))
            all_completed.append(m.get('completed_tasks', 0))
            all_wait.append(m.get('avg_wait_time', 0))
            all_fairness.append(m.get('jains_fairness', 0))
            all_oom.append(m.get('oom_count', 0))
            all_invalid.append(m.get('invalid_count', 0))

    n = len(all_rewards)
    ci_factor = 1.96 / np.sqrt(max(n, 1))

    return {
        'reward_mean': float(np.mean(all_rewards)),
        'reward_std': float(np.std(all_rewards)),
        'reward_ci95': float(np.std(all_rewards) * ci_factor),
        'completed_mean': float(np.mean(all_completed)),
        'completed_std': float(np.std(all_completed)),
        'wait_time_mean': float(np.mean(all_wait)),
        'wait_time_std': float(np.std(all_wait)),
        'fairness_mean': float(np.mean(all_fairness)),
        'fairness_std': float(np.std(all_fairness)),
        'oom_mean': float(np.mean(all_oom)),
        'invalid_mean': float(np.mean(all_invalid)),
        'num_samples': n,
        'num_seeds': len(seed_metrics),
    }


def _print_comparison_table(workload: str, results: Dict):
    """Print a formatted comparison table."""
    logger.info(f"\n{'─'*90}")
    logger.info(f"Results: {workload.upper()} workload")
    logger.info(f"{'─'*90}")
    logger.info(f"{'Algorithm':<18} {'Reward':>12} {'Completed':>12} {'Wait(s)':>12} {'Fairness':>12} {'OOM':>8}")
    logger.info(f"{'─'*90}")

    for algo, m in sorted(results.items(), key=lambda x: -x[1]['reward_mean']):
        reward_str = f"{m['reward_mean']:.2f}±{m['reward_ci95']:.2f}"
        completed_str = f"{m['completed_mean']:.1f}±{m['completed_std']:.1f}"
        wait_str = f"{m['wait_time_mean']:.2f}±{m['wait_time_std']:.2f}"
        fairness_str = f"{m['fairness_mean']:.3f}±{m['fairness_std']:.3f}"
        oom_str = f"{m['oom_mean']:.1f}"
        logger.info(f"{algo:<18} {reward_str:>12} {completed_str:>12} {wait_str:>12} {fairness_str:>12} {oom_str:>8}")

    logger.info(f"{'─'*90}")


def analyze_training_convergence(checkpoint_dir: str = 'checkpoints/rl_scheduler') -> Dict:
    """Analyze training convergence from saved logs."""
    log_path = Path(checkpoint_dir) / 'training_log.json'
    if not log_path.exists():
        return {'error': f'No training log at {log_path}'}

    with open(log_path) as f:
        log = json.load(f)

    rewards = [entry.get('reward', 0) for entry in log]
    avg50 = [entry.get('avg_reward_50', 0) for entry in log]

    # Find convergence point (when avg50 stabilizes within 5% for 50 episodes)
    convergence_ep = len(rewards)
    if len(avg50) > 100:
        for i in range(50, len(avg50)):
            window = avg50[max(0, i-50):i]
            if len(window) > 10:
                mean_w = np.mean(window)
                std_w = np.std(window)
                if std_w / (abs(mean_w) + 1e-8) < 0.05:
                    convergence_ep = i
                    break

    return {
        'total_episodes': len(rewards),
        'initial_reward': rewards[0] if rewards else 0,
        'final_reward': rewards[-1] if rewards else 0,
        'best_reward': max(rewards) if rewards else 0,
        'convergence_episode': convergence_ep,
        'final_avg50': avg50[-1] if avg50 else 0,
        'reward_improvement': (rewards[-1] - rewards[0]) if rewards else 0,
    }


def main():
    parser = argparse.ArgumentParser(description='Thesis Benchmark')
    parser.add_argument('--episodes', type=int, default=100, help='Episodes per seed')
    parser.add_argument('--seeds', type=int, default=5, help='Number of random seeds')
    parser.add_argument('--max-steps', type=int, default=200, help='Max steps per episode')
    parser.add_argument('--output', type=str, default='evaluation/thesis_results.json')
    args = parser.parse_args()

    logger.info("="*70)
    logger.info("ProteinMind Thesis Benchmark")
    logger.info("面向异构AI计算任务的智能调度系统研究")
    logger.info("="*70)
    logger.info(f"Config: {args.episodes} episodes x {args.seeds} seeds x 3 workloads")

    start_time = time.time()

    # Run full experiment
    results = run_full_experiment(
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        num_seeds=args.seeds,
    )

    elapsed = time.time() - start_time

    # Analyze training convergence
    convergence = {}
    for workload in ['normal', 'bursty', 'pipeline']:
        ckpt_dir = f'checkpoints/rl_scheduler_{workload}' if workload != 'normal' else 'checkpoints/rl_scheduler'
        convergence[workload] = analyze_training_convergence(ckpt_dir)

    # Save all results
    output = {
        'experiment_config': {
            'episodes_per_seed': args.episodes,
            'num_seeds': args.seeds,
            'max_steps': args.max_steps,
            'total_time_s': elapsed,
        },
        'scheduling_comparison': results,
        'training_convergence': convergence,
        'gpu_info': {
            'gpu_0': 'RTX 3060 12GB',
            'gpu_1': 'RTX 3090 24GB',
        },
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    output_path = PROJECT_ROOT / args.output
    os.makedirs(output_path.parent, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)

    logger.info(f"\nAll results saved to {output_path}")
    logger.info(f"Total experiment time: {elapsed:.1f}s ({elapsed/60:.1f}min)")


if __name__ == '__main__':
    main()
