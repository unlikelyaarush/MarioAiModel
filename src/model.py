# Aarush Channur
import torch.nn as nn
import torch.nn.functional as F


class PPO(nn.Module):
    """NatureCNN actor-critic: 3 conv layers → 512-unit FC → actor/critic heads."""

    def __init__(self, num_inputs, num_actions):
        super(PPO, self).__init__()
        self.conv1 = nn.Conv2d(num_inputs, 32, 8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, 4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, 3, stride=1)
        # 84x84 input → 20x20 → 9x9 → 7x7 after the three conv layers
        self.linear = nn.Linear(64 * 7 * 7, 512)
        self.critic_linear = nn.Linear(512, 1)
        self.actor_linear = nn.Linear(512, num_actions)
        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(module.weight, nn.init.calculate_gain('relu'))
                nn.init.constant_(module.bias, 0)
        # Small gain on actor head → near-uniform starting policy (more exploration)
        nn.init.orthogonal_(self.actor_linear.weight, 0.01)
        nn.init.orthogonal_(self.critic_linear.weight, 1.0)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.linear(x))
        return self.actor_linear(x), self.critic_linear(x)
