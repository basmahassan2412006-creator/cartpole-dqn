"""Task 7: hyperparameter sweep + architecture comparison for DQN on CartPole-v1.

Run:  python experiments.py --quick   (fast check that everything works)
      python experiments.py           (the real experiments)
"""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Team code: keep these files in the same folder
from dqn import DQN                      # Person 3
from train_dqn import TEST_SEED, train_dqn, validate_agent   # Person 5

BASE = {"lr": 0.001, "hidden": (128, 128), "buffer": 10000}

# Change ONE thing at a time, everything else stays at BASE
SWEEP = {
    "Learning Rate": [("lr", v, {"lr": v}) for v in (0.01, 0.001, 0.0001)],
    "Hidden Dimensions": [("hidden", v, {"hidden": (v, v)}) for v in (64, 128, 256)],
    "Buffer Size": [("buffer", v, {"buffer": v}) for v in (1000, 10000, 50000)],
}
ARCHITECTURES = {
    "Baseline (128,128)": (128, 128),
    "Deep (256,128,64)": (256, 128, 64),
    "Wide (512)": (512,),
}


class CustomDQN(DQN):
    """Person 3's DQN with any list of hidden layers (needed for Deep / Wide)."""

    def __init__(self, hidden):
        super().__init__()
        layers, size = [], 4
        for h in hidden:
            layers += [nn.Linear(size, h), nn.ReLU()]
            size = h
        layers.append(nn.Linear(size, 2))
        self.network = nn.Sequential(*layers)


def train(config, episodes, seed):
    """One training run using Person 5's train_dqn(), with all his settings."""
    env = gym.make("CartPole-v1")
    net, rewards, _, _ = train_dqn(
        env, episodes=episodes, lr=config["lr"], buffer_capacity=config["buffer"],
        network_fn=lambda: CustomDQN(config["hidden"]), seed=seed, verbose=False,
    )
    best_val = net.history["best_val_reward"]
    test = validate_agent(env, net, episodes=10, seed=TEST_SEED)
    env.close()
    converged = next((i + 1 for i in range(99, len(rewards))
                      if np.mean(rewards[i - 99:i + 1]) >= 475), None)
    return rewards, best_val, converged, test


def run(config, episodes, seeds, cache):
    """Train one configuration (once), averaging over several seeds."""
    key = (config["lr"], config["hidden"], config["buffer"])
    saved = Path("runs") / f"lr{key[0]}_h{'-'.join(map(str, key[1]))}_b{key[2]}_e{episodes}_s{seeds}.json"
    if key not in cache and saved.exists():
        cache[key] = json.loads(saved.read_text())
    if key not in cache:
        print("Training", config, flush=True)
        results = [train(config, episodes, 42 + s) for s in range(seeds)]
        conv = [c for _, _, c, _ in results if c is not None]
        cache[key] = {
            "curve": np.mean([r for r, _, _, _ in results], axis=0).tolist(),
            "Best Validation Reward": round(float(np.mean([b for _, b, _, _ in results])), 1),
            "Final Training Average": round(float(np.mean([np.mean(r[-100:]) for r, _, _, _ in results])), 1),
            "Test Reward": round(float(np.mean([t for *_, t in results])), 1),
            "Convergence Episode": round(float(np.mean(conv))) if len(conv) == seeds else "Not converged",
        }
        saved.parent.mkdir(exist_ok=True)
        saved.write_text(json.dumps(cache[key]))
    return cache[key]


def report(name, rows):
    """Save one comparison table (CSV) and one learning-curve plot (PNG)."""
    table = pd.DataFrame(
        [{"Setting": label, **{k: v for k, v in res.items() if k != "curve"}} for label, res in rows]
    )
    filename = name.lower().replace(" ", "_")
    table.to_csv(f"{filename}.csv", index=False)
    print(f"\n=== {name} ===\n{table.to_string(index=False)}\n")

    plt.figure(figsize=(9, 5))
    for label, res in rows:
        smooth = pd.Series(res["curve"]).rolling(20, min_periods=1).mean()
        plt.plot(smooth, label=label)
    plt.title(name)
    plt.xlabel("Episode")
    plt.ylabel("Reward (moving average, 20)")
    plt.legend()
    plt.savefig(f"{filename}.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    episodes = 30 if args.quick else args.episodes
    torch.set_num_threads(1)

    cache = {}
    for name, variants in SWEEP.items():
        rows = [(f"{key}={value}", run({**BASE, **change}, episodes, args.seeds, cache))
                for key, value, change in variants]
        report(name, rows)

    rows = [(label, run({**BASE, "hidden": hidden}, episodes, args.seeds, cache))
            for label, hidden in ARCHITECTURES.items()]
    report("Architecture Comparison", rows)
