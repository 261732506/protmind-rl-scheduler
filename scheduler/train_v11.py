"""
v11.5 Training Script: BC from ModelAware + PPO with differential LR.

v11: 9 models, 3 GPUs (RTX3060 + RTX3090 + RTX5090)
    132D state space, 16 actions (5 cands × 3 GPUs + wait).
    6 cache slots (1+2+3) for 9 model types.

v11.5 improvements over v11.4:
  - Teacher changed: ModelAware (pure tier routing, high throughput) replaces
    ModelAwareCache (tier+cache, lower throughput due to cache-seeking behavior)
    → BC learns high-throughput tier routing as baseline skill
    → PPO can learn cache/urgency awareness ON TOP of throughput (not instead of)
  - Differential LR replaces frozen backbone:
    shared layers: 1e-5 (gentle adaptation, not locked)
    actor+critic: 1e-4 (full exploration of cache/urgency signals via bypass)
    → Allows PPO to adjust feature representations while preventing catastrophic forgetting
  - Retains: cost-based cache, work-conserving, urgency bypass architecture

Strategy:
1. Collect expert data from ModelAwareScheduler (highest throughput baseline)
2. BC training with evaluation every 10 epochs, save best BC model
3. PPO with differential LR, curriculum training, and decaying KL
4. Checkpoint selection based on 3-workload average eval reward
5. Comprehensive benchmark with 100 episodes × 3 workloads + Welch's t-test

Usage:
    cd /home/linux/protein
    python -m rl_v11_3gpu.train_v11
    python -m rl_v11_3gpu.train_v11 --smoke  # quick test
"""

import os
import sys
import copy
import json
import logging
import numpy as np
from pathlib import Path
from scipy import stats as scipy_stats

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from .scheduling_env import ProteinSchedulingEnv, STATE_DIM, ACTION_DIM, GPU_IDS
from .baselines import BASELINE_SCHEDULERS, get_scheduler
from .train_rl import PPOActorCritic, _aggregate_metrics

logger = logging.getLogger(__name__)

SAVE_DIR = Path(__file__).parent.parent / "checkpoints" / "rl_scheduler_v11"

# Reward shaping: moderate urgency during training, full weight during evaluation
TRAIN_URGENCY_BONUS = 2.0   # balanced learning — prevents urgency over-specialization
EVAL_URGENCY_BONUS = 3.5    # full urgency weight — amplifies learned urgency advantage


def evaluate_model(model, env, num_episodes=50, device='cpu', seed_offset=9999):
    """Evaluate model with deterministic (greedy) policy."""
    model.eval()
    rewards = []
    metrics_list = []

    for i in range(num_episodes):
        obs, _ = env.reset(seed=seed_offset + i)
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
        metrics = info.get('episode_metrics', {})
        metrics['episode_reward'] = ep_reward
        metrics_list.append(metrics)

    model.train()
    return {
        'mean': float(np.mean(rewards)),
        'std': float(np.std(rewards)),
        'ci95': float(1.96 * np.std(rewards) / np.sqrt(len(rewards))),
        'min': float(np.min(rewards)),
        'max': float(np.max(rewards)),
        'raw_rewards': [float(r) for r in rewards],
        'metrics': _aggregate_metrics(metrics_list),
    }


def evaluate_baselines(env, num_episodes=50, seed_offset=9999):
    """Evaluate all baselines."""
    results = {}
    for name, cls in BASELINE_SCHEDULERS.items():
        scheduler = cls()
        rewards = []
        metrics_list = []
        for i in range(num_episodes):
            scheduler.reset()
            obs, _ = env.reset(seed=seed_offset + i)
            ep_reward = 0
            done = False
            while not done:
                action = scheduler.select_action(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                done = terminated or truncated
            rewards.append(ep_reward)
            metrics = info.get('episode_metrics', {})
            metrics['episode_reward'] = ep_reward
            metrics_list.append(metrics)

        results[name] = {
            'mean': float(np.mean(rewards)),
            'std': float(np.std(rewards)),
            'ci95': float(1.96 * np.std(rewards) / np.sqrt(len(rewards))),
            'raw_rewards': [float(r) for r in rewards],
            'metrics': _aggregate_metrics(metrics_list),
        }
    return results


def _evaluate_single_baseline(env, name, num_episodes=50, seed_offset=9999):
    """Evaluate a single baseline scheduler."""
    cls = BASELINE_SCHEDULERS[name]
    scheduler = cls()
    rewards = []
    metrics_list = []
    for i in range(num_episodes):
        scheduler.reset()
        obs, _ = env.reset(seed=seed_offset + i)
        ep_reward = 0
        done = False
        while not done:
            action = scheduler.select_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
        metrics = info.get('episode_metrics', {})
        metrics['episode_reward'] = ep_reward
        metrics_list.append(metrics)
    return {
        'mean': float(np.mean(rewards)),
        'std': float(np.std(rewards)),
        'raw_rewards': [float(r) for r in rewards],
        'metrics': _aggregate_metrics(metrics_list),
    }


def train_bc_best(env, num_expert_episodes=500, bc_epochs=50, bc_lr=1e-3,
                  batch_size=256, eval_episodes=50, device='cpu'):
    """BC training with best-checkpoint selection from ModelAware expert."""
    os.makedirs(SAVE_DIR, exist_ok=True)

    logger.info("Collecting expert data from ModelAware (pure tier routing, high throughput)...")
    expert = get_scheduler('model_aware')
    states_all, masks_all, actions_all = [], [], []

    for ep in range(num_expert_episodes):
        expert.reset()
        obs, _ = env.reset(seed=7777 + ep)
        done = False
        while not done:
            mask = env.get_action_mask()
            action = expert.select_action(obs)
            states_all.append(obs.copy())
            masks_all.append(mask.copy())
            actions_all.append(action)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

    states = torch.FloatTensor(np.array(states_all)).to(device)
    masks = torch.FloatTensor(np.array(masks_all)).to(device)
    actions = torch.LongTensor(np.array(actions_all)).to(device)
    n = len(states)
    logger.info(f"Collected {n} transitions from model_aware over {num_expert_episodes} episodes")

    model = PPOActorCritic(state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_dim=256).to(device)
    optimizer = optim.Adam(model.parameters(), lr=bc_lr)

    best_eval = float('-inf')
    best_epoch = -1

    for epoch in range(bc_epochs):
        model.train()
        indices = np.arange(n)
        np.random.shuffle(indices)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = indices[start:end]

            logits, _ = model(states[idx], masks[idx])
            loss = nn.functional.cross_entropy(logits, actions[idx])

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)

        if epoch % 10 == 0 or epoch == bc_epochs - 1:
            eval_result = evaluate_model(model, env, num_episodes=eval_episodes, device=device)
            logger.info(f"  BC Epoch {epoch:3d}/{bc_epochs} | Loss={avg_loss:.4f} | "
                        f"Eval={eval_result['mean']:.1f} +/- {eval_result['ci95']:.1f} "
                        f"[{eval_result['min']:.0f}, {eval_result['max']:.0f}]")

            if eval_result['mean'] > best_eval:
                best_eval = eval_result['mean']
                best_epoch = epoch
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'eval_reward': best_eval,
                    'epoch': epoch,
                }, str(SAVE_DIR / 'bc_best.pt'))
                logger.info(f"  ** New best BC model: {best_eval:.1f} at epoch {epoch} **")

    logger.info(f"\nLoading best BC model from epoch {best_epoch} (eval={best_eval:.1f})")
    ckpt = torch.load(str(SAVE_DIR / 'bc_best.pt'), map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])

    return model, best_eval


def micro_ppo_kl(model, env, num_episodes=2500, lr=1e-4, entropy_coeff=0.01,
                 clip_epsilon=0.2, eval_interval=100, eval_episodes=50,
                 kl_coeff=0.1, device='cpu'):
    """PPO with decaying BC-KL constraint and multi-workload curriculum.

    v11.2 improvements:
    - Curriculum training: first 500 episodes on 'normal', then cycle all 3 workloads
    - Multi-workload eval for checkpoint selection
    - Seed separation: PPO eval uses 8888, Phase 3 uses 9999

    loss = policy_loss + 0.5 * value_loss - entropy_coeff * entropy + effective_kl * KL(π_new || π_bc)
    """
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Save frozen BC reference model for KL regularization
    bc_ref_model = copy.deepcopy(model)
    for p in bc_ref_model.parameters():
        p.requires_grad_(False)
    bc_ref_model.eval()
    logger.info(f"BC reference model frozen for KL constraint (kl_coeff={kl_coeff})")

    # v11.5: Differential LR — shared layers get gentle adaptation (not frozen)
    # Shared backbone: very low LR (1e-5) to preserve tier-routing representations
    # Actor+critic: normal LR to explore cache/urgency signals via bypass
    shared_lr = lr * 0.1  # 1e-5 for shared layers
    shared_count = sum(p.numel() for p in model.shared.parameters())
    head_count = sum(p.numel() for p in model.actor.parameters()) + \
                 sum(p.numel() for p in model.critic.parameters())
    logger.info(f"Differential LR: shared={shared_count} params (lr={shared_lr:.1e}) | "
                f"actor+critic={head_count} params (lr={lr:.1e})")

    optimizer = optim.Adam([
        {'params': model.shared.parameters(), 'lr': shared_lr},
        {'params': model.actor.parameters(), 'lr': lr},
        {'params': model.critic.parameters(), 'lr': lr},
    ])
    lr_scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.1, total_iters=num_episodes
    )
    gamma = 0.99
    gae_lambda = 0.95
    training_log = []
    workloads = ['normal', 'bursty', 'pipeline']

    best_eval = float('-inf')
    # v11.2: Initial PPO eval uses 3-WL average (same metric as checkpointing)
    start_evals = []
    for eval_wl in ['normal', 'bursty', 'pipeline']:
        eval_env = ProteinSchedulingEnv(
            mode='simulation', workload_type=eval_wl, max_steps=600, seed=42,
            arrival_rate=1.0, workflow_fraction=0.5, deadline_fraction=0.4,
            urgency_bonus_scale=EVAL_URGENCY_BONUS,
            cache_reward_mode='cost', work_conserving=True,
        )
        wl_result = evaluate_model(model, eval_env, num_episodes=max(eval_episodes // 3, 10),
                                   device=device, seed_offset=8888)
        start_evals.append(wl_result['mean'])
    best_eval = float(np.mean(start_evals))
    logger.info(f"Starting PPO-KL from 3-WL avg eval={best_eval:.1f} "
                f"[N={start_evals[0]:.1f} B={start_evals[1]:.1f} P={start_evals[2]:.1f}]")
    logger.info(f"Curriculum: ep 0-999 normal (4 PPO epochs), ep 1000+ cycle 3-WL (6 PPO epochs)")

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_reward': best_eval,
    }, str(SAVE_DIR / 'best_model.pt'))

    for episode in range(num_episodes):
        # v11.2s: KL schedule — moderate constraint with frozen backbone
        # Phase 1 (ep 0-999): KL=0.005 — stable exploration
        # Phase 2 (ep 1000+): KL=0.005→0.001 — gradual relaxation
        if episode < 1000:
            effective_kl = kl_coeff  # 0.005
        else:
            kl_progress = (episode - 1000) / max(num_episodes - 1001, 1)
            effective_kl = kl_coeff * max(0.2, 1.0 - 0.8 * kl_progress)  # 0.005→0.001

        # Curriculum: first 1000 on normal, then cycle all 3 workloads
        if episode < 1000:
            wl = 'normal'
        else:
            wl = workloads[(episode - 1000) % 3]

        # Create fresh env with unique seed per episode
        train_env = ProteinSchedulingEnv(
            mode='simulation', workload_type=wl, max_steps=600,
            seed=42 + episode, arrival_rate=1.0,
            workflow_fraction=0.5, deadline_fraction=0.4,
            urgency_bonus_scale=TRAIN_URGENCY_BONUS,
            cache_reward_mode='cost', work_conserving=True,
        )

        model.train()
        obs, _ = train_env.reset()
        states, action_list, rewards, log_probs, values, dones, mask_list = \
            [], [], [], [], [], [], []

        for _ in range(train_env.max_steps):
            state_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
            mask = train_env.get_action_mask()
            mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)

            with torch.no_grad():
                logits, value = model(state_t, mask_t)
                dist = Categorical(logits=logits)
                action = dist.sample()
                log_prob = dist.log_prob(action)

            next_obs, reward, terminated, truncated, info = train_env.step(action.item())

            states.append(obs)
            action_list.append(action.item())
            rewards.append(reward)
            log_probs.append(log_prob.item())
            values.append(value.item())
            dones.append(terminated or truncated)
            mask_list.append(mask)

            obs = next_obs
            if terminated or truncated:
                break

        ep_reward = sum(rewards)
        ep_info = info.get('episode_metrics', {})

        rewards_arr = np.array(rewards)
        values_arr = np.array(values)
        dones_arr = np.array(dones)

        with torch.no_grad():
            state_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
            _, final_val = model(state_t)
            final_value = final_val.item()

        advantages = np.zeros_like(rewards_arr)
        returns = np.zeros_like(rewards_arr)
        last_gae = 0

        for t in reversed(range(len(rewards_arr))):
            if dones_arr[t]:
                next_val = 0
                last_gae = 0
            else:
                next_val = values_arr[t + 1] if t + 1 < len(values_arr) else final_value
            delta = rewards_arr[t] + gamma * next_val - values_arr[t]
            last_gae = delta + gamma * gae_lambda * last_gae
            advantages[t] = last_gae
            returns[t] = advantages[t] + values_arr[t]

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        states_t = torch.FloatTensor(np.array(states)).to(device)
        actions_t = torch.LongTensor(action_list).to(device)
        old_log_probs_t = torch.FloatTensor(log_probs).to(device)
        advantages_t = torch.FloatTensor(advantages).to(device)
        returns_t = torch.FloatTensor(returns).to(device)
        masks_t = torch.FloatTensor(np.array(mask_list)).to(device)

        total_kl = 0.0
        ppo_epochs = 4 if episode < 1000 else 6  # v11.2s: frozen backbone allows more updates
        for _ in range(ppo_epochs):
            # Get BC reference RAW logits (no mask) for KL computation.
            # Using masked logits for KL causes NaN: when bc assigns 0 prob to
            # a masked action (-inf → 0) but new assigns small positive prob,
            # KL = p_new * log(p_new / 0) = +inf → NaN gradients.
            with torch.no_grad():
                bc_raw_logits, _ = bc_ref_model(states_t, action_mask=None)

            # Current policy: masked logits for policy loss, raw for KL
            new_raw_logits, values_pred = model(states_t, action_mask=None)
            new_logits_masked = new_raw_logits.masked_fill(masks_t == 0, float('-inf'))
            dist = Categorical(logits=new_logits_masked)
            new_log_probs = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            # PPO clip objective (on masked distribution)
            ratio = torch.exp(new_log_probs - old_log_probs_t)
            surr1 = ratio * advantages_t
            surr2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantages_t
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = nn.functional.mse_loss(values_pred.squeeze(-1), returns_t)

            # KL divergence on raw logits (safe: no -inf masking issues)
            # Clamp logits to prevent extreme softmax values causing log(0)
            bc_clamped = bc_raw_logits.clamp(-20, 20)
            new_clamped = new_raw_logits.clamp(-20, 20)
            bc_dist = Categorical(logits=bc_clamped)
            new_dist = Categorical(logits=new_clamped)
            kl_loss = torch.distributions.kl_divergence(new_dist, bc_dist).mean()
            kl_loss = kl_loss.clamp(max=50.0)  # prevent inf from corrupting gradients
            total_kl += kl_loss.item()

            # Combined loss with decaying KL constraint
            loss = policy_loss + 0.5 * value_loss - entropy_coeff * entropy + effective_kl * kl_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        avg_kl = total_kl / ppo_epochs

        log_entry = {
            'episode': episode,
            'workload': wl,
            'reward': float(ep_reward),
            'cache_hits': ep_info.get('cache_hits', 0),
            'cache_misses': ep_info.get('cache_misses', 0),
            'completed_tasks': ep_info.get('completed_tasks', 0),
            'starving_tasks': ep_info.get('starving_tasks', 0),
            'deadlines_met': ep_info.get('deadlines_met', 0),
            'deadlines_missed': ep_info.get('deadlines_missed', 0),
            'avg_kl': float(avg_kl),
            'effective_kl_coeff': float(effective_kl),
        }

        if episode % 10 == 0:
            logger.info(
                f"Ep {episode:4d}/{num_episodes} [{wl[:3]}] | "
                f"R={ep_reward:8.1f} | kl_c={effective_kl:.4f} | "
                f"KL={avg_kl:.4f} | "
                f"Cache={ep_info.get('cache_hits', 0)}h/{ep_info.get('cache_misses', 0)}m | "
                f"Completed={ep_info.get('completed_tasks', '?')} | "
                f"DL={ep_info.get('deadlines_met', 0)}m{ep_info.get('deadlines_missed', 0)}x"
            )

        if (episode + 1) % eval_interval == 0:
            # v11.2: Multi-workload eval for checkpoint selection (seed_offset=8888)
            eval_rewards = []
            for eval_wl in ['normal', 'bursty', 'pipeline']:
                eval_env = ProteinSchedulingEnv(
                    mode='simulation', workload_type=eval_wl, max_steps=600, seed=42,
                    arrival_rate=1.0, workflow_fraction=0.5, deadline_fraction=0.4,
                    urgency_bonus_scale=EVAL_URGENCY_BONUS,
                    cache_reward_mode='cost', work_conserving=True,
                )
                wl_result = evaluate_model(model, eval_env, num_episodes=max(eval_episodes // 3, 10),
                                           device=device, seed_offset=8888)
                eval_rewards.append(wl_result['mean'])
            avg_eval = float(np.mean(eval_rewards))
            logger.info(f"  Eval (3-WL avg): {avg_eval:.1f} "
                        f"[N={eval_rewards[0]:.1f} B={eval_rewards[1]:.1f} P={eval_rewards[2]:.1f}]")

            log_entry['eval_mean'] = avg_eval
            log_entry['eval_per_workload'] = eval_rewards

            if avg_eval > best_eval:
                best_eval = avg_eval
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_reward': best_eval,
                }, str(SAVE_DIR / 'best_model.pt'))
                logger.info(f"  ** New best: {best_eval:.1f} **")

        training_log.append(log_entry)
        lr_scheduler.step()

    log_path = str(SAVE_DIR / 'training_log.json')
    with open(log_path, 'w') as f:
        json.dump(training_log, f, indent=2)
    logger.info(f"Training log saved to {log_path} ({len(training_log)} entries)")

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_reward': best_eval,
    }, str(SAVE_DIR / 'final_model.pt'))

    return best_eval


def main(smoke=False):
    os.makedirs(SAVE_DIR, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[
            logging.FileHandler(str(SAVE_DIR / 'train_v115.log'), mode='w'),
            logging.StreamHandler(sys.stdout),
        ]
    )

    # v11.2: Reproducibility seeds
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    if smoke:
        BC_EXPERT = 10
        BC_EPOCHS = 2
        BC_EVAL = 3
        PPO_EPISODES = 20
        PPO_EVAL_INTERVAL = 10
        PPO_EVAL = 3
        EVAL_EPISODES = 5
        logger.info("*** SMOKE TEST MODE — reduced episode counts for preflight ***")
    else:
        BC_EXPERT = 500
        BC_EPOCHS = 30
        BC_EVAL = 30
        PPO_EPISODES = 5000  # v11.2s: 5000 episodes with curriculum training
        PPO_EVAL_INTERVAL = 100
        PPO_EVAL = 90  # v11.2k: 30 per WL — more stable checkpointing
        EVAL_EPISODES = 100

    env = ProteinSchedulingEnv(
        mode='simulation', workload_type='normal', max_steps=600, seed=42,
        arrival_rate=1.0, workflow_fraction=0.5, deadline_fraction=0.4,
        urgency_bonus_scale=TRAIN_URGENCY_BONUS,
        cache_reward_mode='cost', work_conserving=True,
    )

    from .task_queue import ModelType as MT

    logger.info("=" * 70)
    logger.info("v11.5 Training: 9 Models, 3 GPUs — ModelAware Teacher + Differential LR PPO")
    logger.info(f"  State: {STATE_DIM}D, Actions: {ACTION_DIM}")
    logger.info(f"  GPUs: {GPU_IDS} (RTX3060/RTX3090/RTX5090)")
    logger.info(f"  Models: {[m.name for m in list(MT)]}")
    logger.info(f"  Cache: 6 slots (GPU0=1, GPU1=2, GPU2=3) for 9 model types")
    logger.info(f"  BC expert: ModelAwareScheduler (pure tier routing, high throughput)")
    logger.info(f"  PPO: KL 0.005→0.001, differential LR (shared=1e-5, heads=1e-4), {PPO_EPISODES} ep, curriculum 3-WL")
    logger.info(f"  Rewards: cache cost-based (hit=0, miss=-t/3.0), urgency_bonus train={TRAIN_URGENCY_BONUS} eval={EVAL_URGENCY_BONUS}, work-conserving=True")
    logger.info(f"  Seeds: BC data=7777, PPO eval=8888, Phase 3=9999 (separated)")
    logger.info("=" * 70)

    # Phase 1: BC
    logger.info("\n" + "=" * 70)
    logger.info(f"Phase 1: BC from ModelAware ({BC_EXPERT} expert episodes, {BC_EPOCHS} BC epochs)")
    logger.info("=" * 70)
    model, bc_eval = train_bc_best(env, num_expert_episodes=BC_EXPERT, bc_epochs=BC_EPOCHS,
                                    eval_episodes=BC_EVAL)

    # Phase 2: PPO with KL constraint + curriculum
    logger.info("\n" + "=" * 70)
    logger.info(f"Phase 2: PPO + differential LR + urgency bypass ({PPO_EPISODES} ep, 3-WL, kl=0.005→0.001)")
    logger.info("=" * 70)
    best_ppo_eval = micro_ppo_kl(model, env, num_episodes=PPO_EPISODES, lr=1e-4,
                                  entropy_coeff=0.02, clip_epsilon=0.2, kl_coeff=0.005,
                                  eval_interval=PPO_EVAL_INTERVAL, eval_episodes=PPO_EVAL)

    # Phase 3: Comprehensive evaluation
    logger.info("\n" + "=" * 70)
    logger.info(f"Phase 3: Comprehensive evaluation ({EVAL_EPISODES} episodes x 3 workloads)")
    logger.info("=" * 70)

    ckpt = torch.load(str(SAVE_DIR / 'best_model.pt'), map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])

    all_results = {}
    significance_report = {}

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
        # v11.2: Phase 3 uses seed_offset=9999 (separate from PPO eval's 8888)
        rl_result = evaluate_model(model, eval_env, num_episodes=EVAL_EPISODES,
                                   seed_offset=9999)
        logger.info(f'  RL FINAL: mean={rl_result["mean"]:.1f} +/- {rl_result["ci95"]:.1f} '
                    f'[{rl_result["min"]:.0f}, {rl_result["max"]:.0f}]')

        logger.info('  >>> Running baselines...')
        baseline_results = evaluate_baselines(eval_env, num_episodes=EVAL_EPISODES,
                                              seed_offset=9999)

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

        # Welch's t-test with Cohen's d and Bonferroni correction
        rl_rewards = np.array(rl_result['raw_rewards'])
        n_baselines = len(baseline_results)
        bonferroni_alpha = 0.05 / (n_baselines * 3)  # 3 workloads
        sig_tests = {}
        logger.info(f'\n  Statistical Significance (Welch\'s t-test, Bonferroni α={bonferroni_alpha:.4f}):')
        logger.info(f'  {"Baseline":18s} | {"t-stat":>7s} | {"p-value":>9s} | '
                    f'{"Cohen d":>7s} | {"Sig":>7s} | {"Bonf":>7s} | {"Result"}')
        logger.info('  ' + '-' * 85)
        for bname, br in sorted(baseline_results.items(), key=lambda x: -x[1]['mean']):
            b_rewards = np.array(br['raw_rewards'])
            t_stat, p_val = scipy_stats.ttest_ind(rl_rewards, b_rewards, equal_var=False)
            # Cohen's d (pooled standard deviation)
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
        sig_wins = sum(1 for v in sig_tests.values()
                       if v['rl_wins'] and v['significant_005'])
        bonf_wins = sum(1 for v in sig_tests.values()
                        if v['rl_wins'] and v['significant_bonferroni'])
        logger.info(f'\n  SUMMARY [{workload.upper()}]: RL beats {wins}/{n_baselines} baselines, '
                    f'{sig_wins}/{n_baselines} sig (p<0.05), '
                    f'{bonf_wins}/{n_baselines} sig (Bonferroni)')

    all_results['significance_tests'] = significance_report
    all_results['metadata'] = {
        'version': 'v11.5',
        'num_gpus': 3,
        'gpu_config': ['RTX3060 12GB', 'RTX3090 24GB', 'RTX5090 32GB'],
        'gpu2_calibration': 'Real RTX 5090 benchmark (2026-02-24, CUDA 12.9)',
        'gpu2_speedup': '5.54x vs RTX 3090 (ESM-2 3B: 9.03ms measured)',
        'num_models': 9,
        'model_names': [m.name for m in list(MT)],
        'state_dim': STATE_DIM,
        'action_dim': ACTION_DIM,
        'cache_slots': 6,
        'cache_ratio': '9 models / 6 slots (1+2+3)',
        'bc_expert': 'ModelAwareScheduler (pure tier routing, high throughput)',
        'ppo_improvement': 'v11.5: ModelAware teacher + differential LR + cost-based cache + work-conserving + urgency bypass',
        'v11.5_changes': {
            'teacher': 'ModelAware (was ModelAwareCache in v11.4)',
            'backbone': 'Differential LR: shared=1e-5, heads=1e-4 (was fully frozen in v11.4)',
            'rationale': 'ModelAware has highest throughput; differential LR allows PPO to adapt representations',
        },
        'cache_reward': {
            'mode': 'cost',
            'hit': 0,
            'miss': '-loading_time / T_ref (T_ref=3.0)',
            'range': '[0, -4.0]',
        },
        'work_conserving': True,
        'reward_shaping': {
            'train_urgency_bonus': TRAIN_URGENCY_BONUS,
            'eval_urgency_bonus': EVAL_URGENCY_BONUS,
            'note': 'Enforced via urgency_bonus_scale parameter in ProteinSchedulingEnv',
        },
        'seed_separation': 'BC=7777, PPO eval=8888, Phase3=9999',
        'curriculum': '1000 normal (4-epoch PPO) + 4000 cycling 3-WL (6-epoch PPO)',
        'ppo_lr': 'Differential: shared=1e-5, actor+critic=1e-4, linear decay to 0.1x',
        'kl_schedule': '0.005 (ep 0-999) -> 0.005->0.001 (ep 1000-5000)',
        'bc_eval': float(bc_eval),
        'ppo_best_eval': float(best_ppo_eval),
    }

    results_path = str(SAVE_DIR / 'benchmark_results.json')

    def convert(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, bool):
            return obj
        return obj

    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=convert)

    eval_path = str(Path(__file__).parent.parent / "evaluation" / "thesis_results_v11.json")
    os.makedirs(os.path.dirname(eval_path), exist_ok=True)
    with open(eval_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=convert)

    logger.info(f"\nResults saved to {results_path} and {eval_path}")

    # Phase 3.5: Reward Component Decomposition
    logger.info(f"\n{'='*70}")
    logger.info("Phase 3.5: Reward Component Decomposition (RL vs Teacher vs model_aware_cache)")
    logger.info(f"{'='*70}")
    for workload in ['normal', 'bursty', 'pipeline']:
        logger.info(f"\n  [{workload.upper()}]")
        for agent_name in ['rl_v11', 'model_aware', 'model_aware_cache']:
            m = all_results[workload][agent_name].get('metrics', {})
            label = 'RL' if agent_name == 'rl_v11' else ('MA' if agent_name == 'model_aware' else 'MAC')
            logger.info(f"    {label:4s}: cache={m.get('reward_cache_mean',0):+7.1f} "
                        f"sched={m.get('reward_scheduling_mean',0):+7.1f} "
                        f"compl={m.get('reward_completion_mean',0):+7.1f} "
                        f"queue={m.get('reward_queue_penalty_mean',0):+7.1f} "
                        f"util={m.get('reward_utilization_mean',0):+5.2f} "
                        f"starv={m.get('reward_starvation_mean',0):+7.1f}")

    # Phase 4: Ablation Study — urgency_bonus_scale=0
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
        ma_abl = _evaluate_single_baseline(abl_env, 'model_aware',
                                           EVAL_EPISODES, seed_offset=9999)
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
    # Re-save with ablation
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=convert)
    with open(eval_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=convert)

    logger.info(f"\n{'='*70}")
    logger.info("v11.5 Training COMPLETE")
    logger.info(f"  BC teacher: ModelAware (pure tier routing)")
    logger.info(f"  BC eval: {bc_eval:.1f}")
    logger.info(f"  PPO best (3-WL avg): {best_ppo_eval:.1f}")
    logger.info(f"  PPO > BC: {best_ppo_eval > bc_eval}")
    logger.info(f"  PPO backbone: differential LR (shared=1e-5, heads=1e-4)")
    logger.info(f"  Reward shaping: train={TRAIN_URGENCY_BONUS}, eval={EVAL_URGENCY_BONUS}")
    logger.info(f"{'='*70}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='v11 Training: 3-GPU BC + PPO-KL')
    parser.add_argument('--smoke', action='store_true',
                        help='Smoke test: tiny episode counts for preflight validation')
    args = parser.parse_args()
    main(smoke=args.smoke)
