# Super Mario Bros — PPO Speedrun Agent

A deep reinforcement learning agent that learns to speedrun Super Mario Bros levels using **Proximal Policy Optimization (PPO)** in PyTorch.

Built and trained from scratch. Trained models are available for **World 1-1**, **World 1-2**, and **World 5-2** (the hard one).

---

## How it works

The agent observes the game through stacked grayscale frames (4×84×84) processed by a NatureCNN, and outputs an action via an actor-critic policy network.

**Reward shaping for speedrunning:**
- Bonus reward proportional to rightward velocity — the faster Mario runs, the higher the reward
- Flat per-step time penalty — every wasted frame costs reward, so the agent is incentivized to finish fast
- +50 / −50 on level completion or death
- Action set excludes the crouch/down input entirely (`SPEEDRUN_MOVEMENT`), keeping Mario moving

**Key hyperparameters:** `lr=1e-4`, `gamma=0.9`, `tau=1.0`, `beta=0.01`, `epsilon=0.2`, 8 parallel environments

The short discount factor (`gamma=0.9`) keeps value estimates stable on hard levels by limiting the credit assignment horizon, which prevents the runaway reward scaling issues that longer horizons cause.

---

## Project structure

```
train.py          — PPO training loop
test.py           — evaluate / watch a trained model
src/
  env.py          — environment wrappers (reward shaping, frame stacking)
  model.py        — NatureCNN actor-critic network
trained_models/   — saved .pth checkpoints
requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.11+. The `requirements.txt` includes CUDA 11.8 PyTorch — for CPU-only:
```bash
pip install torch==2.7.1 torchvision==0.22.1
```

---

## Training

Train on a level (defaults to World 5-2):
```bash
python train.py --world 5 --stage 2
```

Resume from a saved checkpoint:
```bash
python train.py --world 5 --stage 2 --load_path trained_models/baseline/train_state_5_2.pth
```

Watch training live (renders env 0):
```bash
python train.py --world 5 --stage 2 --render
```

TensorBoard logs go to `tensorboard/ppo_mario/`. Launch with:
```bash
tensorboard --logdir tensorboard/
```

---

## Testing

Watch the finalized model for a level (human speed, 60fps):
```bash
python test.py --world 1 --stage 1
python test.py --world 1 --stage 2
python test.py --world 5 --stage 2
```

Run fast (no frame delay):
```bash
python test.py --world 5 --stage 2 --fast
```

Run multiple stochastic episodes (random action sampling):
```bash
python test.py --world 5 --stage 2 --stochastic --num_episodes 5
```

Test the latest in-progress checkpoint instead of the finalized model:
```bash
python test.py --world 5 --stage 2 --use_latest
```

Gameplay is saved to `output/video_W_S.mp4`.

---

## Results

| Level | Completions (training) | Notes |
|-------|------------------------|-------|
| 1-1 | Consistent | Classic intro level |
| 1-2 | Consistent | Underground section |
| 5-2 | Consistent | Bullet Bills, Lakitus, tight jumps |

---

## Algorithm

**PPO** (Proximal Policy Optimization) — on-policy actor-critic with clipped surrogate objective.
- Paper: [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (Schulman et al., 2017)
- Network: NatureCNN (3 conv layers → 512-unit FC → actor + critic heads)
- Optimization: Adam, gradient clipping at 0.5, GAE advantage estimation
