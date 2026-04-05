"""
Unified BC→PPO Training Script for 4/5/6-GPU Scale Simulation.

Replicates v12 (RD-PPO + Dual-Clip) algorithm for arbitrary GPU counts.
Topology mixing: random choice between H/X topologies per episode.
Workload curriculum: W1 for first 1000ep, then cycle W1/W2/W3.

Usage:
    cd /home/linux/protein
    python -m 456ka.rl_scale_sim.train --ngpu 4 --smoke
    python -m 456ka.rl_scale_sim.train --ngpu 5
    python -m 456ka.rl_scale_sim.train --ngpu 6
"""

import os
import sys
import copy
import json
import logging
import argparse
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from .scheduling_env import ProteinSchedulingEnv, compute_dims
from .topologies import TOPOLOGIES, get_topologies_for_ngpu
from .workloads import WORKLOAD_CONFIGS, WORKLOAD_NAMES
from .baselines import ModelAwareScheduler, get_scheduler
from .train_rl import PPOActorCriticRD, NUM_REWARD_COMPONENTS, _aggregate_metrics

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
TRAIN_URGENCY_BONUS = 2.0
EVAL_URGENCY_BONUS = 3.5
DUAL_CLIP_C = 3.0


def _make_env(topology, workload_key='W1-LowLoad', urgency_bonus=TRAIN_URGENCY_BONUS,
              seed=42, max_steps=600):
    """Create env from topology config and workload key."""
    wl = WORKLOAD_CONFIGS[workload_key]
    return ProteinSchedulingEnv(
        topology=topology,
        workload_type='normal',
        max_steps=max_steps,
        seed=seed,
        arrival_rate=wl['arrival_rate'],
        workflow_fraction=wl['workflow_fraction'],
        deadline_fraction=wl['deadline_fraction'],
        urgency_bonus_scale=urgency_bonus,
        cache_reward_mode='cost',
        work_conserving=True,
        model_weights=wl['model_weights'],
    )


def evaluate_model(model, topology, workload_key, num_episodes=50,
                   device='cpu', seed_offset=9999):
    """Evaluate model with greedy policy on a specific topology + workload."""
    model.eval()
    rewards = []
    metrics_list = []

    for i in range(num_episodes):
        env = _make_env(topology, workload_key,
                        urgency_bonus=EVAL_URGENCY_BONUS, seed=seed_offset + i)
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
        'ci95': float(1.96 * np.std(rewards) / np.sqrt(max(len(rewards), 1))),
        'raw_rewards': [float(r) for r in rewards],
        'metrics': _aggregate_metrics(metrics_list),
    }


def evaluate_3wl_avg(model, topology, num_episodes_per_wl, device='cpu',
                     seed_offset=8888):
    """Evaluate model on all 3 workloads, return per-WL means and average."""
    wl_means = []
    for wl_key in WORKLOAD_NAMES:
        result = evaluate_model(model, topology, wl_key,
                                num_episodes=num_episodes_per_wl,
                                device=device, seed_offset=seed_offset)
        wl_means.append(result['mean'])
    return wl_means, float(np.mean(wl_means))


def train_bc(ngpu, topo_h, topo_x, state_dim, action_dim,
             num_expert_episodes=300, bc_epochs=20, bc_lr=1e-3,
             batch_size=256, eval_episodes=20, device='cpu',
             save_dir=None):
    """BC phase: collect expert data from ModelAware, train PPOActorCriticRD."""
    logger.info(f"Phase 1: BC — {num_expert_episodes} expert episodes, {bc_epochs} epochs")

    rng = np.random.RandomState(42)
    states_all, masks_all, actions_all = [], [], []

    for ep in range(num_expert_episodes):
        # Alternate H/X topologies
        topo = topo_h if ep % 2 == 0 else topo_x
        expert = ModelAwareScheduler(topo)
        # Cycle workloads
        wl_key = WORKLOAD_NAMES[ep % len(WORKLOAD_NAMES)]
        env = _make_env(topo, wl_key, urgency_bonus=TRAIN_URGENCY_BONUS, seed=7777 + ep)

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
    logger.info(f"  Collected {n} transitions from ModelAware over {num_expert_episodes} episodes")

    model = PPOActorCriticRD(
        state_dim=state_dim, action_dim=action_dim, num_gpus=ngpu, hidden_dim=256
    ).to(device)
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

        if epoch % 5 == 0 or epoch == bc_epochs - 1:
            # Evaluate on H topology, W1 workload
            eval_result = evaluate_model(
                model, topo_h, 'W1-LowLoad',
                num_episodes=eval_episodes, device=device)
            logger.info(f"  BC Epoch {epoch:3d}/{bc_epochs} | Loss={avg_loss:.4f} | "
                        f"Eval={eval_result['mean']:.1f} +/- {eval_result['ci95']:.1f}")

            if eval_result['mean'] > best_eval:
                best_eval = eval_result['mean']
                best_epoch = epoch
                if save_dir:
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'eval_reward': best_eval,
                        'epoch': epoch,
                    }, str(save_dir / 'bc_best.pt'))
                    logger.info(f"  ** New best BC: {best_eval:.1f} at epoch {epoch} **")

    # Load best
    if save_dir and (save_dir / 'bc_best.pt').exists():
        ckpt = torch.load(str(save_dir / 'bc_best.pt'), map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        logger.info(f"  Loaded best BC from epoch {best_epoch} (eval={best_eval:.1f})")

    return model, best_eval


def train_ppo(model, ngpu, topo_h, topo_x,
              num_episodes=3000, lr=1e-4, entropy_coeff=0.02,
              clip_epsilon=0.2, kl_coeff=0.005,
              eval_interval=100, eval_episodes=30,
              device='cpu', save_dir=None):
    """PPO phase: RD-PPO + Dual-Clip with topology mixing and workload curriculum."""
    logger.info(f"Phase 2: RD-PPO + Dual-Clip — {num_episodes} episodes")

    bc_ref_model = copy.deepcopy(model)
    for p in bc_ref_model.parameters():
        p.requires_grad_(False)
    bc_ref_model.eval()

    # Differential LR
    shared_lr = lr * 0.1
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

    # Evaluate starting point
    wl_means, best_eval = evaluate_3wl_avg(
        model, topo_h, num_episodes_per_wl=max(eval_episodes // 3, 5),
        device=device, seed_offset=8888)
    logger.info(f"  Starting 3-WL avg={best_eval:.1f} "
                f"[W1={wl_means[0]:.1f} W2={wl_means[1]:.1f} W3={wl_means[2]:.1f}]")

    if save_dir:
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_reward': best_eval,
        }, str(save_dir / 'best_model.pt'))

    rng = np.random.RandomState(42)

    for episode in range(num_episodes):
        # KL schedule
        if episode < 1000:
            effective_kl = kl_coeff
        else:
            kl_progress = (episode - 1000) / max(num_episodes - 1001, 1)
            effective_kl = kl_coeff * max(0.2, 1.0 - 0.8 * kl_progress)

        # Topology: random H or X
        topo = topo_h if rng.random() < 0.5 else topo_x

        # Workload curriculum
        if episode < 1000:
            wl_key = WORKLOAD_NAMES[0]  # W1
        else:
            wl_key = WORKLOAD_NAMES[(episode - 1000) % len(WORKLOAD_NAMES)]

        train_env = _make_env(topo, wl_key, urgency_bonus=TRAIN_URGENCY_BONUS,
                              seed=42 + episode)

        model.train()
        obs, _ = train_env.reset()
        states, action_list, rewards, log_probs, values, dones, mask_list = \
            [], [], [], [], [], [], []
        component_rewards_list = []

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
            component_rewards_list.append(
                info.get('reward_components', np.zeros(NUM_REWARD_COMPONENTS, dtype=np.float32))
            )

            obs = next_obs
            if terminated or truncated:
                break

        ep_reward = sum(rewards)
        ep_info = info.get('episode_metrics', {})

        rewards_arr = np.array(rewards)
        values_arr = np.array(values)
        dones_arr = np.array(dones)
        component_rewards_arr = np.array(component_rewards_list)

        with torch.no_grad():
            state_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
            _, final_val = model(state_t)
            final_value = final_val.item()

        # GAE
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

        # Per-component MC returns
        component_returns = np.zeros_like(component_rewards_arr)
        for c in range(NUM_REWARD_COMPONENTS):
            last_return = 0.0
            for t in reversed(range(len(rewards_arr))):
                if dones_arr[t]:
                    last_return = 0.0
                last_return = component_rewards_arr[t, c] + gamma * last_return
                component_returns[t, c] = last_return

        states_t = torch.FloatTensor(np.array(states)).to(device)
        actions_t = torch.LongTensor(action_list).to(device)
        old_log_probs_t = torch.FloatTensor(log_probs).to(device)
        advantages_t = torch.FloatTensor(advantages).to(device)
        returns_t = torch.FloatTensor(returns).to(device)
        masks_t = torch.FloatTensor(np.array(mask_list)).to(device)
        component_returns_t = torch.FloatTensor(component_returns).to(device)

        total_kl = 0.0
        ppo_epochs = 4 if episode < 1000 else 6
        for _ in range(ppo_epochs):
            with torch.no_grad():
                bc_raw_logits, _ = bc_ref_model(states_t, action_mask=None)

            new_raw_logits, values_pred = model(states_t, action_mask=None)
            new_logits_masked = new_raw_logits.masked_fill(masks_t == 0, float('-inf'))
            dist = Categorical(logits=new_logits_masked)
            new_log_probs = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            # Dual-Clip PPO
            ratio = torch.exp(new_log_probs - old_log_probs_t)
            surr1 = ratio * advantages_t
            surr2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantages_t
            clip_loss = torch.min(surr1, surr2)
            policy_loss = -torch.where(
                advantages_t < 0,
                torch.max(clip_loss, DUAL_CLIP_C * advantages_t),
                clip_loss
            ).mean()

            # Decomposed value loss
            component_values_pred = model.get_component_values(states_t)
            value_loss = nn.functional.mse_loss(component_values_pred, component_returns_t)

            # KL
            bc_clamped = bc_raw_logits.clamp(-20, 20)
            new_clamped = new_raw_logits.clamp(-20, 20)
            bc_dist = Categorical(logits=bc_clamped)
            new_dist = Categorical(logits=new_clamped)
            kl_loss = torch.distributions.kl_divergence(new_dist, bc_dist).mean()
            kl_loss = kl_loss.clamp(max=50.0)
            total_kl += kl_loss.item()

            loss = policy_loss + 0.5 * value_loss - entropy_coeff * entropy + effective_kl * kl_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        avg_kl = total_kl / ppo_epochs

        if episode % 10 == 0:
            logger.info(
                f"Ep {episode:4d}/{num_episodes} [{wl_key[:5]}] | "
                f"R={ep_reward:8.1f} | kl_c={effective_kl:.4f} | KL={avg_kl:.4f} | "
                f"Completed={ep_info.get('completed_tasks', '?')} | "
                f"Cache={ep_info.get('cache_hits', 0)}h/{ep_info.get('cache_misses', 0)}m"
            )

        if (episode + 1) % eval_interval == 0:
            wl_means, avg_eval = evaluate_3wl_avg(
                model, topo_h, num_episodes_per_wl=max(eval_episodes // 3, 5),
                device=device, seed_offset=8888)
            logger.info(f"  Eval 3-WL avg={avg_eval:.1f} "
                        f"[W1={wl_means[0]:.1f} W2={wl_means[1]:.1f} W3={wl_means[2]:.1f}]")

            if avg_eval > best_eval:
                best_eval = avg_eval
                if save_dir:
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_reward': best_eval,
                    }, str(save_dir / 'best_model.pt'))
                    logger.info(f"  ** New best: {best_eval:.1f} **")

        training_log.append({
            'episode': episode, 'workload': wl_key,
            'reward': float(ep_reward), 'avg_kl': float(avg_kl),
        })
        lr_scheduler.step()

    if save_dir:
        with open(str(save_dir / 'training_log.json'), 'w') as f:
            json.dump(training_log, f, indent=2)
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_reward': best_eval,
        }, str(save_dir / 'final_model.pt'))

    return best_eval


def main():
    parser = argparse.ArgumentParser(description='4/5/6-GPU BC→PPO Training')
    parser.add_argument('--ngpu', type=int, required=True, choices=[4, 5, 6],
                        help='Number of GPUs (4, 5, or 6)')
    parser.add_argument('--smoke', action='store_true',
                        help='Smoke test with tiny episode counts')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    ngpu = args.ngpu
    save_dir = BASE_DIR / 'runs' / f'train_{ngpu}gpu'
    os.makedirs(save_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[
            logging.FileHandler(str(save_dir / f'train_{ngpu}gpu.log'), mode='w'),
            logging.StreamHandler(sys.stdout),
        ]
    )

    torch.manual_seed(42)
    np.random.seed(42)

    # Topologies
    h_key, x_key = get_topologies_for_ngpu(ngpu)
    topo_h = TOPOLOGIES[h_key]
    topo_x = TOPOLOGIES[x_key]
    state_dim, action_dim, cache_dim = compute_dims(ngpu)

    if args.smoke:
        BC_EXPERT = 10
        BC_EPOCHS = 2
        BC_EVAL = 3
        PPO_EPISODES = 20
        PPO_EVAL_INTERVAL = 10
        PPO_EVAL = 6
        logger.info("*** SMOKE TEST MODE ***")
    else:
        BC_EXPERT = 300
        BC_EPOCHS = 20
        BC_EVAL = 20
        PPO_EPISODES = 3000
        PPO_EVAL_INTERVAL = 100
        PPO_EVAL = 30

    logger.info("=" * 70)
    logger.info(f"{ngpu}-GPU Scale Simulation Training (RD-PPO + Dual-Clip)")
    logger.info(f"  Topologies: {h_key} (homogeneous), {x_key} (heterogeneous)")
    logger.info(f"  State: {state_dim}D, Actions: {action_dim}, Cache: {cache_dim}D")
    logger.info(f"  Workloads: {WORKLOAD_NAMES}")
    logger.info(f"  BC expert: ModelAware, PPO: {PPO_EPISODES} ep")
    logger.info(f"  Save dir: {save_dir}")
    logger.info("=" * 70)

    # Phase 1: BC
    model, bc_eval = train_bc(
        ngpu, topo_h, topo_x, state_dim, action_dim,
        num_expert_episodes=BC_EXPERT, bc_epochs=BC_EPOCHS,
        bc_lr=1e-3, eval_episodes=BC_EVAL,
        device=args.device, save_dir=save_dir,
    )

    # Phase 2: PPO
    best_ppo = train_ppo(
        model, ngpu, topo_h, topo_x,
        num_episodes=PPO_EPISODES, lr=1e-4, entropy_coeff=0.02,
        clip_epsilon=0.2, kl_coeff=0.005,
        eval_interval=PPO_EVAL_INTERVAL, eval_episodes=PPO_EVAL,
        device=args.device, save_dir=save_dir,
    )

    logger.info(f"\nTraining complete for {ngpu}-GPU")
    logger.info(f"  BC eval: {bc_eval:.1f}, PPO best: {best_ppo:.1f}")
    logger.info(f"  Checkpoints: {save_dir}")


if __name__ == '__main__':
    main()
