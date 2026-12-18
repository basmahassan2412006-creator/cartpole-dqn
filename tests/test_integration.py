"""Checks that Persons 1, 2 and 3 fit together: CartPole -> DQN.act -> ReplayBuffer -> DQN.forward.
Put replay_buffer.py (Person 2) next to this file, then:  python test_integration.py
"""
import gymnasium as gym
import torch

from dqn import DQN
from replay_buffer import ReplayBuffer

env = gym.make("CartPole-v1")
net, buffer = DQN(), ReplayBuffer(1000)

state, _ = env.reset(seed=0)
while len(buffer) < 64:
    action = net.act(state, epsilon=0.5)
    next_state, reward, terminated, truncated, _ = env.step(action)
    buffer.push(state, action, reward, next_state, terminated or truncated)
    state = next_state
    if terminated or truncated:
        state, _ = env.reset()

states, actions, *_ = buffer.sample(64)
q = net(torch.from_numpy(states))
chosen = q.gather(1, torch.from_numpy(actions).unsqueeze(1))
assert q.shape == (64, 2) and chosen.shape == (64, 1)
print("Environment + DQN + ReplayBuffer work together: PASS")
env.close()
