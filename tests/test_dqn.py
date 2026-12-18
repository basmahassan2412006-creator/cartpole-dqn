"""Tests for dqn.py.  Run:  python test_dqn.py"""
import numpy as np
import torch
import torch.nn as nn

from dqn import DQN


def test_architecture():
    layers = list(DQN().network)
    assert [type(l) for l in layers] == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
    assert [(l.in_features, l.out_features) for l in layers[::2]] == [(4, 128), (128, 128), (128, 2)]
    print("Architecture 4-128-128-2 with ReLU: PASS")


def test_forward():
    net = DQN()
    assert net(torch.zeros(1, 4)).shape == (1, 2)
    assert net(torch.rand(64, 4)).shape == (64, 2)
    print("forward() returns 2 Q-values per state: PASS")


def test_act_greedy():
    net = DQN()
    for _ in range(50):
        state = np.random.uniform(-0.2, 0.2, 4)      # float64 on purpose
        action = net.act(state, epsilon=0.0)
        expected = net(torch.tensor(state, dtype=torch.float32).unsqueeze(0)).argmax().item()
        assert isinstance(action, int) and action == expected
    print("act(epsilon=0) picks the best Q-value: PASS")


def test_act_random():
    np.random.seed(0)
    net = DQN()
    actions = [net.act(np.zeros(4), epsilon=1.0) for _ in range(1000)]
    assert set(actions) == {0, 1} and 400 < sum(actions) < 600
    print(f"act(epsilon=1) explores both actions (left={1000 - sum(actions)}, right={sum(actions)}): PASS")


def test_other_sizes():
    for hidden in (64, 128, 256):
        assert DQN(4, 2, hidden)(torch.zeros(1, 4)).shape == (1, 2)
    print("hidden_dim 64 / 128 / 256 work: PASS")


if __name__ == "__main__":
    test_architecture()
    test_forward()
    test_act_greedy()
    test_act_random()
    test_other_sizes()
    print("\nALL DQN TESTS PASSED")
