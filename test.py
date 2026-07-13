# Aarush Channur
import os
import time
import warnings
warnings.filterwarnings('ignore')

os.environ['OMP_NUM_THREADS'] = '1'
import argparse
import torch
from src.env import create_train_env, SPEEDRUN_MOVEMENT
from src.model import PPO
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT, COMPLEX_MOVEMENT, RIGHT_ONLY
import torch.nn.functional as F
from torch.distributions import Categorical


def get_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO model on Super Mario Bros")
    parser.add_argument("--world", type=int, default=5)
    parser.add_argument("--stage", type=int, default=2)
    parser.add_argument("--action_type", type=str, default=None,
                        help="Action set override. Auto-detected from model if omitted.")
    parser.add_argument("--saved_path", type=str, default=None,
                        help=".pth file or folder. Auto-finds the finalized model if omitted.")
    parser.add_argument("--output_path", type=str, default="output")
    parser.add_argument("--num_episodes", type=int, default=1)
    parser.add_argument("--stochastic", action="store_true", default=False,
                        help="Sample actions randomly instead of greedy argmax")
    parser.add_argument("--use_latest", action="store_true", default=False,
                        help="Load the latest checkpoint instead of best_ppo")
    parser.add_argument("--fast", action="store_true", default=False,
                        help="Run as fast as possible (default renders at ~60fps human speed)")
    return parser.parse_args()


# Action set used when training each finalized level model.
# Explicit mapping prevents mismatches that count-based detection can miss.
LEVEL_ACTION_TYPES = {
    (1, 1): "speedrun",
    (1, 2): "right",
    (5, 2): "speedrun",
}

# Fallback for unregistered levels: action sets have unique sizes
ACTION_COUNT_TO_TYPE = {5: "right", 6: "speedrun", 7: "simple", 12: "complex"}


def resolve_model_path(opt):
    """Return the .pth file to load: explicit path > finalized model > checkpoints folder."""
    if opt.saved_path and opt.saved_path.endswith(".pth"):
        return opt.saved_path

    if opt.saved_path is None:
        final_path = "trained_models/FINAL_world{}_stage{}.pth".format(opt.world, opt.stage)
        if os.path.exists(final_path) and not opt.use_latest:
            return final_path
        folder = "trained_models/baseline"
    else:
        folder = opt.saved_path

    best_path = "{}/best_ppo_super_mario_bros_{}_{}.pth".format(folder, opt.world, opt.stage)
    live_path = "{}/ppo_super_mario_bros_{}_{}.pth".format(folder, opt.world, opt.stage)
    if opt.use_latest:
        return live_path if os.path.exists(live_path) else best_path
    return best_path if os.path.exists(best_path) else live_path


def resolve_actions(opt, state_dict):
    """Return (action_type_str, action_list): explicit flag > level registry > count-based fallback."""
    num_actions = state_dict["actor_linear.weight"].shape[0]
    if opt.action_type is not None:
        action_type = opt.action_type
    elif (opt.world, opt.stage) in LEVEL_ACTION_TYPES:
        action_type = LEVEL_ACTION_TYPES[(opt.world, opt.stage)]
        print("Action set for {}-{}: {}".format(opt.world, opt.stage, action_type))
    else:
        action_type = ACTION_COUNT_TO_TYPE.get(num_actions)
        if action_type is None:
            raise ValueError("Cannot auto-detect action set from {} outputs".format(num_actions))
        print("Auto-detected action set: {} ({} actions)".format(action_type, num_actions))

    if action_type == "right":
        actions = RIGHT_ONLY
    elif action_type == "simple":
        actions = SIMPLE_MOVEMENT
    elif action_type == "speedrun":
        actions = SPEEDRUN_MOVEMENT
    else:
        actions = COMPLEX_MOVEMENT

    if len(actions) != num_actions:
        print("WARNING: '{}' has {} actions but model expects {}. "
              "Use --action_type to override.".format(action_type, len(actions), num_actions))

    return action_type, actions


def test(opt):
    if opt.stochastic:
        seed = int(time.time() * 1000) % (2**31)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
    else:
        torch.manual_seed(123)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(123)

    model_path = resolve_model_path(opt)
    if not os.path.exists(model_path):
        print("ERROR: No model found at {}".format(model_path))
        return
    print("Loading model: {}".format(model_path))
    state_dict = torch.load(model_path, map_location='cpu', weights_only=True)

    action_type, actions = resolve_actions(opt, state_dict)

    os.makedirs(opt.output_path, exist_ok=True)
    video_path = "{}/video_{}_{}.mp4".format(opt.output_path, opt.world, opt.stage)

    env = create_train_env(opt.world, opt.stage, actions, output_path=video_path)
    if not opt.fast:
        # Render every inner frame for smooth human-speed playback
        env.render_each_frame = True
        env.frame_delay = 1.0 / 60.0
    model = PPO(env.observation_space.shape[0], len(actions))
    model.load_state_dict(state_dict)
    if torch.cuda.is_available():
        model.cuda()
    model.eval()

    completions = 0
    best_x_overall = 0
    best_time_overall = -1

    for episode in range(opt.num_episodes):
        state = torch.from_numpy(env.reset())
        max_x = 0
        step_count = 0
        episode_reward = 0.0
        print("\n--- Episode {}/{} ---".format(episode + 1, opt.num_episodes))

        while True:
            if torch.cuda.is_available():
                state = state.cuda()
            with torch.no_grad():
                logits, value = model(state)
            policy = F.softmax(logits, dim=1)
            action = Categorical(policy).sample().item() if opt.stochastic else torch.argmax(policy).item()
            state, reward, done, info = env.step(action)
            state = torch.from_numpy(state)

            if opt.fast:
                try:
                    env.render()
                except Exception:
                    pass

            step_count += 1
            episode_reward += reward

            if 'x_pos' in info:
                max_x = max(max_x, info['x_pos'])
                best_x_overall = max(best_x_overall, info['x_pos'])

            if step_count % 200 == 0:
                print("  Step {:5d} | X: {:4d} | Max X: {:4d} | Time: {:3d} | Reward: {:.1f}".format(
                    step_count, info.get('x_pos', 0), max_x, info.get('time', 0), episode_reward))

            if info.get("flag_get", False):
                completions += 1
                t = info.get('time', 0)
                if t > best_time_overall:
                    best_time_overall = t
                print("  LEVEL COMPLETE! Steps: {} | Max X: {} | Time remaining: {} | Reward: {:.1f}".format(
                    step_count, max_x, t, episode_reward))
                break

            if done:
                print("  Died | Steps: {} | Max X: {} | Time: {} | Reward: {:.1f}".format(
                    step_count, max_x, info.get('time', 0), episode_reward))
                break

            if step_count > 10000:
                print("  Step limit | Max X: {} | Reward: {:.1f}".format(max_x, episode_reward))
                break

    best_time_str = " | Best time remaining: {}".format(best_time_overall) if best_time_overall >= 0 else ""
    print("\n=== Results: {}/{} completions | Best X: {}{} ===".format(
        completions, opt.num_episodes, best_x_overall, best_time_str))


if __name__ == "__main__":
    opt = get_args()
    test(opt)
