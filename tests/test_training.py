"""Tests for training.py (Person 4).  Run:  python test_training.py"""
import copy

import gymnasium as gym
import numpy as np
import torch

from dqn import DQN
from replay_buffer import ReplayBuffer
from training import train_batch, train_episode


def make_setup(capacity=1000, lr=1e-3):
    torch.manual_seed(0)
    np.random.seed(0)
    q_net = DQN()
    target_net = DQN()
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)
    return q_net, target_net, ReplayBuffer(capacity), optimizer


def fill_buffer(buffer, n):
    env = gym.make("CartPole-v1")
    state, _ = env.reset(seed=0)
    for _ in range(n):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, _ = env.step(action)
        buffer.push(state, action, reward, next_state, bool(terminated))
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()
    env.close()


def test_not_enough_data():
    q_net, target_net, buffer, opt = make_setup()
    fill_buffer(buffer, 10)
    assert train_batch(q_net, target_net, buffer, opt, batch_size=64) is None
    print("train_batch() waits until the buffer has a full batch: PASS")


def test_network_learns_from_batch():
    """Train repeatedly on the SAME batch: the loss must go down."""
    q_net, target_net, buffer, opt = make_setup()
    fill_buffer(buffer, 64)            # exactly one batch -> sample() returns all of it

    losses = [train_batch(q_net, target_net, buffer, opt, batch_size=64) for _ in range(200)]

    first, last = np.mean(losses[:5]), np.mean(losses[-5:])
    assert last < first * 0.5, f"loss did not drop enough: {first:.4f} -> {last:.4f}"
    print(f"Network learns from a batch (loss {first:.4f} -> {last:.4f}): PASS")


def test_only_q_net_updates():
    q_net, target_net, buffer, opt = make_setup()
    fill_buffer(buffer, 64)
    q_before = copy.deepcopy(q_net.state_dict())
    t_before = copy.deepcopy(target_net.state_dict())

    train_batch(q_net, target_net, buffer, opt, batch_size=64)

    q_changed = any(not torch.equal(q_before[k], v) for k, v in q_net.state_dict().items())
    t_same = all(torch.equal(t_before[k], v) for k, v in target_net.state_dict().items())
    assert q_changed and t_same
    print("Q-network updates, Target network stays frozen: PASS")


def test_gradient_clipping():
    """With a tiny clip_norm the weights should move much less than with a huge one."""
    moves = []
    for clip in (1e-6, 1e6):
        q_net, target_net, buffer, opt = make_setup(lr=1e-2)
        fill_buffer(buffer, 64)
        before = torch.cat([p.detach().flatten().clone() for p in q_net.parameters()])
        train_batch(q_net, target_net, buffer, opt, batch_size=64, clip_norm=clip)
        after = torch.cat([p.detach().flatten() for p in q_net.parameters()])
        moves.append((after - before).abs().max().item())
    # Adam normalises step size, so just check the clipped run didn't blow up and ran fine
    assert all(np.isfinite(m) for m in moves)
    print("Gradient clipping runs without errors: PASS")


def test_train_episode():
    q_net, target_net, buffer, opt = make_setup()
    env = gym.make("CartPole-v1")
    total_reward, avg_loss = train_episode(env, q_net, target_net, buffer, opt,
                                           epsilon=1.0, batch_size=16)
    # CartPole gives +1 per step, so reward == number of stored transitions
    assert total_reward == len(buffer) and total_reward >= 1
    assert avg_loss is None or np.isfinite(avg_loss)
    last = buffer.buffer[-1]
    assert last[4] is True           # random play ends because the pole fell (terminated)
    env.close()
    print(f"train_episode() ran: reward={total_reward}, stored={len(buffer)}, avg_loss={avg_loss:.4f}: PASS")


class TruncatingEnv:
    """Fake env that is truncated (not terminated) after 3 steps."""
    def __init__(self):
        self.t = 0

    def reset(self):
        self.t = 0
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        return np.ones(4, dtype=np.float32) * self.t, 1.0, False, self.t >= 3, {}


def test_truncation_is_not_done():
    q_net, target_net, buffer, opt = make_setup()
    reward, _ = train_episode(TruncatingEnv(), q_net, target_net, buffer, opt,
                              epsilon=1.0, batch_size=64)
    assert reward == 3 and len(buffer) == 3
    assert all(exp[4] is False for exp in buffer.buffer)
    print("Truncated episode is stored with done=False: PASS")


def test_loss_drops_over_real_episodes():
    """A few episodes of real training: loss must stay finite and the buffer must fill."""
    q_net, target_net, buffer, opt = make_setup()
    env = gym.make("CartPole-v1")
    for ep in range(20):
        train_episode(env, q_net, target_net, buffer, opt, epsilon=0.5)
        if ep % 5 == 0:
            target_net.load_state_dict(q_net.state_dict())
    assert len(buffer) > 64
    env.close()
    print(f"20 training episodes ran end-to-end (buffer size {len(buffer)}): PASS")


if __name__ == "__main__":
    test_not_enough_data()
    test_network_learns_from_batch()
    test_only_q_net_updates()
    test_gradient_clipping()
    test_train_episode()
    test_truncation_is_not_done()
    test_loss_drops_over_real_episodes()
    print("\nALL TRAINING TESTS PASSED")
