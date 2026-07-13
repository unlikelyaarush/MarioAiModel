# Aarush Channur
"""
PPO trainer for Super Mario Bros speedrunning.

Hyperparameters: lr=1e-4, gamma=0.9, tau=1.0, beta=0.01, epsilon=0.2,
batch_size=16, num_epochs=10, num_local_steps=512.
Loss: actor_loss + critic_loss - beta * entropy (critic coeff 1.0).
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

os.environ['OMP_NUM_THREADS'] = '1'
import argparse
import torch
from src.env import MultipleEnvironments
from src.model import PPO
import torch.multiprocessing as mp
from torch.distributions import Categorical
import torch.nn.functional as F
import numpy as np
import shutil
from torch.utils.tensorboard import SummaryWriter


def get_args():
    parser = argparse.ArgumentParser(description="PPO trainer for Super Mario Bros")
    parser.add_argument("--world", type=int, default=5)
    parser.add_argument("--stage", type=int, default=2)
    parser.add_argument("--action_type", type=str, default="speedrun",
                        help="Action set: 'speedrun' (6, no crouch), 'right' (5), 'simple' (7), 'complex' (12)")
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--gamma', type=float, default=0.9)
    parser.add_argument('--tau', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=0.01, help='Entropy coefficient')
    parser.add_argument('--epsilon', type=float, default=0.2, help='PPO clip range')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_epochs', type=int, default=10)
    parser.add_argument("--num_local_steps", type=int, default=512)
    parser.add_argument("--num_global_steps", type=int, default=5e6)
    parser.add_argument("--num_processes", type=int, default=8)
    parser.add_argument("--save_interval", type=int, default=20)
    parser.add_argument("--render", action="store_true", default=False)
    parser.add_argument("--log_path", type=str, default="tensorboard/ppo_mario")
    parser.add_argument("--saved_path", type=str, default="trained_models/baseline")
    parser.add_argument("--load_path", type=str, default=None,
                        help="Full training-state checkpoint to resume from")
    return parser.parse_args()


def train(opt):
    if torch.cuda.is_available():
        torch.cuda.manual_seed(123)
    else:
        torch.manual_seed(123)

    resume_state = None
    if opt.load_path is not None and os.path.isfile(opt.load_path):
        loaded = torch.load(
            opt.load_path,
            map_location="cuda" if torch.cuda.is_available() else "cpu",
            weights_only=False,
        )
        if isinstance(loaded, dict) and "model" in loaded and "optimizer" in loaded:
            resume_state = loaded

    if os.path.isdir(opt.log_path) and resume_state is None:
        shutil.rmtree(opt.log_path)
    os.makedirs(opt.log_path, exist_ok=True)
    os.makedirs(opt.saved_path, exist_ok=True)
    writer = SummaryWriter(opt.log_path)

    envs = MultipleEnvironments(opt.world, opt.stage, opt.action_type, opt.num_processes, render=opt.render)
    model = PPO(envs.num_states, envs.num_actions)
    if resume_state is not None:
        model.load_state_dict(resume_state["model"])
        print("Resuming from {} (episode {})".format(opt.load_path, resume_state.get("episode", "?")))
    if torch.cuda.is_available():
        model.cuda()
    model.share_memory()

    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])

    if envs.use_multiprocessing:
        for conn in envs.agent_conns:
            conn.send(("reset", None))
        curr_states = [conn.recv() for conn in envs.agent_conns]
    else:
        curr_states = envs.reset()
    curr_states = torch.from_numpy(np.concatenate(curr_states, 0)).float()
    if torch.cuda.is_available():
        curr_states = curr_states.cuda()

    curr_episode = resume_state.get("episode", 0) if resume_state else 0
    total_steps = resume_state.get("total_steps", 0) if resume_state else 0
    best_x_pos = resume_state.get("best_x_pos", 0.0) if resume_state else 0.0
    total_completions = resume_state.get("total_completions", 0) if resume_state else 0
    debug_printed = False

    while True:
        max_x_this_episode = 0.0
        completions_this_episode = 0
        episode_reward_sum = 0.0

        if curr_episode % opt.save_interval == 0 and curr_episode > 0:
            torch.save(model.state_dict(),
                       "{}/ppo_super_mario_bros_{}_{}.pth".format(opt.saved_path, opt.world, opt.stage))
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "episode": curr_episode,
                "total_steps": total_steps,
                "best_x_pos": best_x_pos,
                "total_completions": total_completions,
            }, "{}/train_state_{}_{}.pth".format(opt.saved_path, opt.world, opt.stage))
            print("Saved checkpoint at episode {}".format(curr_episode))

        curr_episode += 1
        old_log_policies, actions, values, states, rewards, dones = [], [], [], [], [], []

        for _ in range(opt.num_local_steps):
            states.append(curr_states)
            logits, value = model(curr_states)
            values.append(value.squeeze())
            policy = F.softmax(logits, dim=1)
            old_m = Categorical(policy)
            action = old_m.sample()
            actions.append(action)
            old_log_policies.append(old_m.log_prob(action))

            if envs.use_multiprocessing:
                action_cpu = action.cpu() if torch.cuda.is_available() else action
                for i, conn in enumerate(envs.agent_conns):
                    conn.send(("step", action_cpu[i]))
                results = [conn.recv() for conn in envs.agent_conns]
                next_states, rewards_from_env, dones_from_env, infos = zip(*results)
                next_states = torch.from_numpy(np.concatenate(next_states, 0)).float()
                if torch.cuda.is_available():
                    next_states = next_states.cuda()
                    reward = torch.cuda.FloatTensor(rewards_from_env)
                    done = torch.cuda.FloatTensor(dones_from_env)
                else:
                    reward = torch.FloatTensor(rewards_from_env)
                    done = torch.FloatTensor(dones_from_env)
                info = infos
                curr_states = next_states
            else:
                action_cpu = action.cpu() if torch.cuda.is_available() else action
                state, reward, done, info = envs.step(action_cpu)
                curr_states = torch.from_numpy(np.concatenate(state, 0)).float()
                if torch.cuda.is_available():
                    curr_states = curr_states.cuda()
                    reward = torch.tensor(reward, dtype=torch.float32, device='cuda')
                    done = torch.tensor(done, dtype=torch.float32, device='cuda')
                else:
                    reward = torch.tensor(reward, dtype=torch.float32)
                    done = torch.tensor(done, dtype=torch.float32)

            rewards.append(reward)
            dones.append(done)
            total_steps += opt.num_processes
            episode_reward_sum += reward.sum().item() if torch.is_tensor(reward) else sum(reward)

            try:
                info_list = info if isinstance(info, (tuple, list)) else [info]
                for info_dict in info_list:
                    if not isinstance(info_dict, dict):
                        continue
                    x = info_dict.get("x_pos", None)
                    if x is not None:
                        try:
                            if float(x) > max_x_this_episode:
                                max_x_this_episode = float(x)
                        except (ValueError, TypeError):
                            pass
                    if info_dict.get("flag_get", False):
                        completions_this_episode += 1
                        total_completions += 1
            except Exception as e:
                if not debug_printed and curr_episode <= 3:
                    print("WARNING: Error tracking info: {}".format(e))
                    debug_printed = True

        # Compute GAE advantages (with tau=1.0 this equals Monte Carlo returns)
        with torch.no_grad():
            _, next_value = model(curr_states)
            next_value = next_value.squeeze()

        old_log_policies = torch.cat(old_log_policies).detach()
        actions = torch.cat(actions)
        states = torch.cat(states)
        values = torch.stack(values)
        rewards = torch.stack(rewards)
        dones = torch.stack(dones)
        masks = 1.0 - dones

        values = torch.cat((values, next_value.unsqueeze(0)), dim=0)
        advantages = torch.zeros_like(rewards)
        last_gae_lam = torch.zeros_like(rewards[0])
        for t in reversed(range(opt.num_local_steps)):
            delta = rewards[t] + opt.gamma * values[t + 1] * masks[t] - values[t]
            last_gae_lam = delta + opt.gamma * opt.tau * masks[t] * last_gae_lam
            advantages[t] = last_gae_lam
        returns = advantages + values[:-1]

        values = values[:-1].view(-1).detach()
        returns = returns.view(-1).detach()
        advantages = advantages.view(-1).detach()

        # Save pre-update weights when we hit a new furthest x position
        if max_x_this_episode > best_x_pos:
            pre_update_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            pre_update_state = None

        for i in range(opt.num_epochs):
            indice = torch.randperm(opt.num_local_steps * opt.num_processes)
            for j in range(opt.batch_size):
                batch_indices = indice[
                    int(j * (opt.num_local_steps * opt.num_processes / opt.batch_size)):
                    int((j + 1) * (opt.num_local_steps * opt.num_processes / opt.batch_size))
                ]
                logits, value = model(states[batch_indices])
                new_policy = F.softmax(logits, dim=1)
                new_m = Categorical(new_policy)
                new_log_policy = new_m.log_prob(actions[batch_indices])
                ratio = torch.exp(new_log_policy - old_log_policies[batch_indices])
                actor_loss = -torch.mean(torch.min(
                    ratio * advantages[batch_indices],
                    torch.clamp(ratio, 1.0 - opt.epsilon, 1.0 + opt.epsilon) * advantages[batch_indices]))
                critic_loss = F.smooth_l1_loss(returns[batch_indices], value.squeeze())
                entropy_loss = torch.mean(new_m.entropy())
                total_loss = actor_loss + critic_loss - opt.beta * entropy_loss
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if pre_update_state is not None:
            best_x_pos = float(max_x_this_episode)
            try:
                torch.save(pre_update_state, os.path.join(
                    opt.saved_path, "best_ppo_super_mario_bros_{}_{}.pth".format(opt.world, opt.stage)))
                print("*** New best model | X: {} | episode: {} ***".format(int(best_x_pos), curr_episode))
            except Exception as e:
                print("ERROR saving best model: {}".format(e))

        completion_str = " *** LEVEL COMPLETE x{} ***".format(completions_this_episode) if completions_this_episode > 0 else ""
        print("Episode: {}  Steps: {}  Loss: {:.4f}  BestX: {}  MaxX: {}  Completions: {}{}".format(
            curr_episode, total_steps, total_loss.item(), int(best_x_pos),
            int(max_x_this_episode), total_completions, completion_str))

        writer.add_scalar("Loss/total", total_loss.item(), curr_episode)
        writer.add_scalar("Progress/best_x", best_x_pos, curr_episode)
        writer.add_scalar("Progress/max_x_this_episode", max_x_this_episode, curr_episode)
        writer.add_scalar("Progress/total_completions", total_completions, curr_episode)
        writer.add_scalar("Progress/episode_reward", episode_reward_sum, curr_episode)
        writer.flush()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    opt = get_args()
    train(opt)
