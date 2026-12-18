"""Person 3: the Deep Q-Network for CartPole-v1.

Input: 4 state values -> 128 (ReLU) -> 128 (ReLU) -> 2 Q-values (0 = push left, 1 = push right)
"""
import numpy as np
import torch
import torch.nn as nn


class DQN(nn.Module):
    def __init__(self, state_dim=4, action_dim=2, hidden_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),   # input -> hidden 1
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),  # hidden 1 -> hidden 2
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),  # output: one Q-value per action (no activation)
        )

    def forward(self, x):
        """x: float tensor (batch, state_dim) -> Q-values (batch, action_dim)."""
        return self.network(x)

    def act(self, state, epsilon=0.0):
        """Epsilon-greedy action for ONE state. Returns a plain int."""
        if np.random.random() < epsilon:
            # Explore: random action
            return int(np.random.randint(self.network[-1].out_features))
        # Exploit: action with the highest Q-value
        device = next(self.parameters()).device
        with torch.no_grad():
            state_tensor = torch.as_tensor(np.asarray(state), dtype=torch.float32, device=device).unsqueeze(0)
            return int(self.forward(state_tensor).argmax(dim=1).item())
