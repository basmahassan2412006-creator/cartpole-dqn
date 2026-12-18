
import argparse
import copy
import csv
import json
import os
import random

import gymnasium as gym
import numpy as np
import torch
import torch.optim as optim

from dqn import DQN
from replay_buffer import ReplayBuffer
from training import train_episode

# Validation and final test use fixed seeds that differ from each other, so the
# final score is not measured on the same episodes used to pick the best model.
VALIDATION_SEED = 1000
TEST_SEED = 2000


def set_seed(seed):
    """Make runs repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate_agent(env, q_network, episodes=10, render=False, seed=None):
    """Evaluate the agent without exploration (epsilon = 0).

    Returns the average reward over `episodes`. No learning happens here.
    To watch the agent, pass an env created with render_mode='human' and render=True.
    """
    total_rewards = []

    for episode in range(episodes):
        state, _ = env.reset(seed=None if seed is None else seed + episode)
        episode_reward = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            action = q_network.act(state, epsilon=0.0)  # no exploration
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward

            if render and episode == 0:  # render the first episode only
                env.render()

        total_rewards.append(episode_reward)

    return float(np.mean(total_rewards))


def train_dqn(env, episodes=500, hidden_dim=128, lr=1e-3,
              buffer_capacity=10000, batch_size=64, gamma=0.99,
              target_update_freq=10, epsilon_start=1.0, epsilon_end=0.01,
              epsilon_decay=200, clip_norm=1.0, val_freq=50, val_episodes=5,
              seed=42, network_fn=None, verbose=True):
    """Full DQN training loop.

    network_fn: optional function with no arguments that returns a new network
                (used by Person 7 to compare architectures). Default: DQN.

    Returns:
        q_network          network with the BEST validation weights
        training_rewards   list, one value per episode
        validation_rewards list of (episode, average reward)
        losses             list of average loss per episode (episodes with learning)

    Extra details are stored on q_network.history (used when saving).
    """
    set_seed(seed)
    env.action_space.seed(seed)
    env.reset(seed=seed)  # seeds the env once; later resets continue from it

    state_dim = env.observation_space.shape[0]
    action_dim = int(env.action_space.n)

    if network_fn is None:
        def network_fn():
            return DQN(state_dim, action_dim, hidden_dim)

    # Q-Network, Target Network (same initial weights), optimizer, replay buffer
    q_network = network_fn()
    target_network = network_fn()
    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()

    optimizer = optim.Adam(q_network.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(buffer_capacity)

    # Separate environment so validation never disturbs training
    val_env = gym.make(env.spec.id)

    training_rewards = []
    validation_rewards = []
    losses = []
    epsilons = []
    episode_losses = []  # one entry per episode, None before learning starts

    best_val = float("-inf")
    best_episode = 0
    best_weights = copy.deepcopy(q_network.state_dict())

    for episode in range(episodes):
        # Exponential epsilon decay
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(-episode / epsilon_decay)

        reward, avg_loss = train_episode(
            env, q_network, target_network, replay_buffer, optimizer,
            float(epsilon), batch_size=batch_size, gamma=gamma, clip_norm=clip_norm,
        )

        # Periodic Target Network update
        if episode % target_update_freq == 0:
            target_network.load_state_dict(q_network.state_dict())

        training_rewards.append(float(reward))
        epsilons.append(float(epsilon))
        episode_losses.append(avg_loss)
        if avg_loss is not None:
            losses.append(avg_loss)

        # Validation every val_freq episodes, and after the last episode
        if episode % val_freq == 0 or episode == episodes - 1:
            val_reward = validate_agent(val_env, q_network, val_episodes,
                                        seed=VALIDATION_SEED)
            validation_rewards.append((episode, val_reward))

            if val_reward >= best_val:  # ties: keep the more trained model
                best_val = val_reward
                best_episode = episode
                best_weights = copy.deepcopy(q_network.state_dict())

            if verbose:
                loss_text = "n/a" if avg_loss is None else f"{avg_loss:.4f}"
                print(f"Episode {episode:3d} | Train Reward = {reward:5.1f} | "
                      f"Val Reward = {val_reward:5.1f} | Loss = {loss_text} | "
                      f"Epsilon = {epsilon:.3f}")

    val_env.close()

    final_weights = copy.deepcopy(q_network.state_dict())
    q_network.load_state_dict(best_weights)
    q_network.history = {
        "epsilons": epsilons,
        "episode_losses": episode_losses,
        "best_val_reward": best_val,
        "best_episode": best_episode,
        "final_weights": final_weights,
    }

    return q_network, training_rewards, validation_rewards, losses


def save_results(out_dir, q_network, training_rewards, validation_rewards,
                 losses, hidden_dim):
    """Save both models and the reward / loss logs."""
    os.makedirs(out_dir, exist_ok=True)
    history = q_network.history

    checkpoint = {
        "hidden_dim": hidden_dim,
        "training_rewards": training_rewards,
        "validation_rewards": validation_rewards,
        "losses": losses,
    }
    torch.save({**checkpoint, "model_state_dict": q_network.state_dict()},
               os.path.join(out_dir, "cartpole_dqn.pth"))
    torch.save({**checkpoint, "model_state_dict": history["final_weights"]},
               os.path.join(out_dir, "cartpole_dqn_final.pth"))

    with open(os.path.join(out_dir, "training_log.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "training_reward", "epsilon", "loss"])
        rows = zip(training_rewards, history["epsilons"], history["episode_losses"])
        for episode, (reward, epsilon, loss) in enumerate(rows):
            writer.writerow([episode, reward, round(epsilon, 4),
                             "" if loss is None else loss])

    with open(os.path.join(out_dir, "validation_log.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "validation_reward"])
        writer.writerows(validation_rewards)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate DQN on CartPole-v1")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    hidden_dim = 128
    env = gym.make("CartPole-v1")  # no rendering during training (much faster)

    q_network, training_rewards, validation_rewards, losses = train_dqn(
        env, episodes=args.episodes, hidden_dim=hidden_dim, seed=args.seed)

    # Final evaluation of the best model on new episodes, epsilon = 0
    test_reward = validate_agent(env, q_network, episodes=10, seed=TEST_SEED)
    env.close()

    save_results(args.out_dir, q_network, training_rewards, validation_rewards,
                 losses, hidden_dim)

    summary = {
        "episodes": args.episodes,
        "seed": args.seed,
        "best_validation_reward": q_network.history["best_val_reward"],
        "best_model_episode": q_network.history["best_episode"],
        "final_training_average_last_20": float(np.mean(training_rewards[-20:])),
        "test_average_reward_10_episodes": test_reward,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"\nAll files saved in: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
