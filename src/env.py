# Aarush Channur
import gym_super_mario_bros
from gym.spaces import Box
from gym import Wrapper
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT, COMPLEX_MOVEMENT, RIGHT_ONLY
import cv2
import numpy as np
import subprocess as sp
import torch.multiprocessing as mp


# 6-action set with no crouch/down input — keeps Mario moving forward
SPEEDRUN_MOVEMENT = [
    ["right"],
    ["right", "A"],
    ["right", "B"],
    ["right", "A", "B"],
    ["A"],
    ["left"],
]

# Tuning constants for the speedrun reward layer
SPEED_REWARD = 1.0   # bonus per unit of rightward velocity each step
TIME_PENALTY = 0.5   # flat penalty per step — wasted frames cost reward


class Monitor:
    def __init__(self, width, height, saved_path):
        self.pipe = None
        self.command = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", "{}X{}".format(width, height), "-pix_fmt", "rgb24",
            "-r", "60", "-i", "-", "-an", "-vcodec", "mpeg4", saved_path,
        ]
        try:
            self.pipe = sp.Popen(self.command, stdin=sp.PIPE, stderr=sp.PIPE)
        except (FileNotFoundError, OSError):
            self.pipe = None

    def record(self, image_array):
        if self.pipe is not None:
            try:
                self.pipe.stdin.write(image_array.tobytes())
            except (BrokenPipeError, OSError):
                self.pipe = None


def process_frame(frame):
    if frame is not None:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (84, 84))[None, :, :] / 255.0
        return frame
    else:
        return np.zeros((1, 84, 84))


class CustomReward(Wrapper):
    def __init__(self, env=None, monitor=None):
        super(CustomReward, self).__init__(env)
        self.observation_space = Box(low=0, high=255, shape=(1, 84, 84))
        self.curr_score = 0
        self.curr_x = 40
        self.monitor = monitor if monitor else None

    def step(self, action):
        result = self.env.step(action)
        if len(result) == 5:
            state, reward, terminated, truncated, info = result
            done = terminated or truncated
        else:
            state, reward, done, info = result
        if self.monitor:
            self.monitor.record(state)
        state = process_frame(state)

        # Base reward: raw game reward (velocity + clock) + score delta
        reward += (info.get("score", 0) - self.curr_score) / 40.0
        self.curr_score = info.get("score", 0)

        # Speedrun reward: bonus for moving right, penalty for each wasted frame
        x = info.get("x_pos", None)
        if x is not None:
            try:
                velocity = float(x) - self.curr_x
                if velocity > 0:
                    reward += velocity * SPEED_REWARD
                self.curr_x = float(x)
            except (ValueError, TypeError):
                pass
        reward -= TIME_PENALTY

        if done:
            reward += 50 if info.get("flag_get", False) else -50

        return state, reward / 10.0, done, info

    def reset(self):
        self.curr_score = 0
        self.curr_x = 40
        return process_frame(self.env.reset())


class CustomSkipFrame(Wrapper):
    """Stacks the last 4 frames so the network can observe motion and velocity."""

    def __init__(self, env, skip=4):
        super(CustomSkipFrame, self).__init__(env)
        self.observation_space = Box(low=0, high=255, shape=(skip, 84, 84))
        self.skip = skip
        self.states = np.zeros((skip, 84, 84), dtype=np.float32)
        # When True, renders every inner frame for smooth ~60fps human-speed playback
        self.render_each_frame = False
        self.frame_delay = 0.0

    def step(self, action):
        total_reward = 0
        for i in range(self.skip):
            result = self.env.step(action)
            if len(result) == 5:
                state, reward, terminated, truncated, info = result
                done = terminated or truncated
            else:
                state, reward, done, info = result
            total_reward += reward
            if self.render_each_frame:
                try:
                    self.env.render()
                except Exception:
                    pass
                if self.frame_delay > 0:
                    import time as _time
                    _time.sleep(self.frame_delay)
            processed_state = np.squeeze(state)
            self.states[:-1] = self.states[1:]
            self.states[-1] = processed_state
            if done:
                self.reset()
                return self.states[None, :, :, :].astype(np.float32), total_reward, done, info
        return self.states[None, :, :, :].astype(np.float32), total_reward, done, info

    def reset(self):
        state = self.env.reset()
        self.states = np.concatenate([state for _ in range(self.skip)], 0)
        return self.states[None, :, :, :].astype(np.float32)


def create_train_env(world, stage, actions, output_path=None):
    env = gym_super_mario_bros.make("SuperMarioBros-{}-{}-v0".format(world, stage))
    monitor = Monitor(256, 240, output_path) if output_path else None
    env = JoypadSpace(env, actions)
    env = CustomReward(env, monitor)
    env = CustomSkipFrame(env, skip=4)
    return env


class MultipleEnvironments:
    """Runs N parallel Mario environments using child processes (Windows-safe)."""

    def __init__(self, world, stage, action_type, num_envs, output_path=None, render=False):
        self.num_envs = num_envs
        self.world = world
        self.stage = stage
        self.output_path = output_path
        self.action_type = action_type
        self.render = render

        if action_type == "right":
            actions = RIGHT_ONLY
        elif action_type == "simple":
            actions = SIMPLE_MOVEMENT
        elif action_type == "speedrun":
            actions = SPEEDRUN_MOVEMENT
        else:
            actions = COMPLEX_MOVEMENT

        self.num_actions = len(actions)
        self.actions = actions
        self.num_states = 4
        self.use_multiprocessing = num_envs > 1

        if not self.use_multiprocessing:
            self.envs = [create_train_env(world, stage, self.actions) for _ in range(num_envs)]
            self.agent_conns = None
            self.env_conns = None
            for env in self.envs:
                env.reset()
            return

        agent_conns, env_conns, processes = [], [], []
        for index in range(num_envs):
            a_conn, e_conn = mp.Pipe()
            agent_conns.append(a_conn)
            env_conns.append(e_conn)
            process = mp.Process(
                target=self.run,
                args=(index, e_conn, world, stage, action_type, output_path, render and index == 0),
            )
            process.daemon = True
            processes.append(process)

        for process in processes:
            process.start()

        import time
        time.sleep(0.1)

        for e_conn in env_conns:
            e_conn.close()

        self.agent_conns = agent_conns
        self.env_conns = env_conns

    def run(self, index, conn, world, stage, action_type, output_path, render=False):
        if action_type == "right":
            from gym_super_mario_bros.actions import RIGHT_ONLY as acts
        elif action_type == "simple":
            from gym_super_mario_bros.actions import SIMPLE_MOVEMENT as acts
        elif action_type == "speedrun":
            acts = SPEEDRUN_MOVEMENT
        else:
            from gym_super_mario_bros.actions import COMPLEX_MOVEMENT as acts

        env = create_train_env(world, stage, acts, output_path=output_path)
        while True:
            request, action = conn.recv()
            if request == "step":
                result = env.step(action.item() if hasattr(action, 'item') else action)
                if render:
                    try:
                        env.render()
                    except Exception:
                        pass
                conn.send(result)
            elif request == "reset":
                conn.send(env.reset())
            else:
                break

    def step(self, actions):
        if not self.use_multiprocessing:
            results = []
            for i, env in enumerate(self.envs):
                action_item = actions[i].item() if hasattr(actions[i], "item") else actions[i]
                results.append(env.step(action_item))
            return zip(*results)
        raise NotImplementedError("Use pipe communication for multiprocessing mode")

    def reset(self):
        if not self.use_multiprocessing:
            return [env.reset() for env in self.envs]
        raise NotImplementedError("Use pipe communication for multiprocessing mode")
