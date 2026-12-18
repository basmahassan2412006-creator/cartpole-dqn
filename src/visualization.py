"""
visualization.py - Person 6: Visualization, policy heatmap, GIF, save/load model.

Functions
---------
plot_training_progress(training_rewards, validation_rewards, losses)
visualize_policy(q_network)
demo_policy(q_network)          -> prints how the trained agent controls the cart
record_gif(q_network)
save_model(q_network, training_rewards, validation_rewards, ...)
load_model(path)
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")  # works without a display; figures are saved to PNG
import matplotlib.pyplot as plt
import torch
import gymnasium as gym
from PIL import Image

from dqn import DQN


# ---------------------------------------------------------------------------
# 1) Learning curves
# ---------------------------------------------------------------------------
def plot_training_progress(training_rewards, validation_rewards, losses,
                           save_path="training_progress.png", window=20):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Training rewards
    axes[0, 0].plot(training_rewards, alpha=0.6)
    axes[0, 0].set_title("Training Rewards per Episode")
    axes[0, 0].set_xlabel("Episode")
    axes[0, 0].set_ylabel("Reward")

    # Moving average
    if len(training_rewards) >= window:
        moving_avg = np.convolve(training_rewards, np.ones(window) / window, mode="valid")
        # x starts at window-1 so the average lines up with the right episode
        axes[0, 1].plot(np.arange(window - 1, len(training_rewards)), moving_avg,
                        "r-", linewidth=2)
    axes[0, 1].set_title(f"Moving Average (window={window})")
    axes[0, 1].set_xlabel("Episode")
    axes[0, 1].set_ylabel("Average Reward")

    # Validation rewards
    val_episodes, val_rewards = zip(*validation_rewards)
    axes[1, 0].plot(val_episodes, val_rewards, "go-", linewidth=2)
    axes[1, 0].axhline(y=195, color="r", linestyle="--", label="Solved Threshold (195)")
    axes[1, 0].set_title("Validation Performance")
    axes[1, 0].set_xlabel("Training Episode")
    axes[1, 0].set_ylabel("Average Validation Reward")
    axes[1, 0].legend()

    # Loss (one value per episode = mean of that episode's batch losses)
    axes[1, 1].plot(losses)
    axes[1, 1].set_title("Training Loss")
    axes[1, 1].set_xlabel("Episode")
    axes[1, 1].set_ylabel("Loss (MSE)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved {save_path}")


# ---------------------------------------------------------------------------
# 2) Policy heatmap
# ---------------------------------------------------------------------------
def visualize_policy(q_network, save_path="policy_heatmap.png", resolution=60):
    """Heatmap of the greedy action over (cart position, pole angle).
    Cart velocity and pole angular velocity are fixed at 0."""
    positions = np.linspace(-2.4, 2.4, resolution)
    angles = np.linspace(-0.2, 0.2, resolution)

    # Build every state at once and evaluate the network in one forward pass
    pos_grid, ang_grid = np.meshgrid(positions, angles, indexing="ij")
    states = np.zeros((resolution * resolution, 4), dtype=np.float32)
    states[:, 0] = pos_grid.ravel()
    states[:, 2] = ang_grid.ravel()

    with torch.no_grad():
        actions = q_network(torch.from_numpy(states)).argmax(dim=1).numpy()
    policy_grid = actions.reshape(resolution, resolution)

    fig = plt.figure(figsize=(8, 6))
    plt.imshow(policy_grid.T, origin="lower", cmap="coolwarm", vmin=0, vmax=1,
               extent=[-2.4, 2.4, -0.2, 0.2], aspect="auto")
    cbar = plt.colorbar(ticks=[0.25, 0.75])
    cbar.ax.set_yticklabels(["0 = Move Left", "1 = Move Right"])
    plt.xlabel("Cart Position")
    plt.ylabel("Pole Angle (rad)")
    plt.title("Learned Policy in State Space\n(velocities fixed at 0)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved {save_path}")
    return policy_grid


# ---------------------------------------------------------------------------
# 3) Demonstrate how the trained agent controls the cart and pole
# ---------------------------------------------------------------------------
def demo_policy(q_network, save_path="control_behavior.png", max_steps=500, seed=0):
    """Run one greedy episode (epsilon = 0) and plot the cart position,
    pole angle and chosen action over time."""
    env = gym.make("CartPole-v1")
    state, _ = env.reset(seed=seed)
    positions, angles, actions = [state[0]], [state[2]], []
    total = 0.0
    for _ in range(max_steps):
        action = q_network.act(state, epsilon=0.0)
        state, reward, terminated, truncated, _ = env.step(action)
        actions.append(action)
        positions.append(state[0])
        angles.append(state[2])
        total += reward
        if terminated or truncated:
            break
    env.close()

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(positions)
    axes[0].axhline(0, color="gray", lw=0.5)
    axes[0].set_ylabel("Cart Position")
    axes[1].plot(angles, color="tab:orange")
    axes[1].axhline(0, color="gray", lw=0.5)
    axes[1].set_ylabel("Pole Angle (rad)")
    axes[2].step(range(len(actions)), actions, where="post", color="tab:green")
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(["Left", "Right"])
    axes[2].set_ylabel("Action")
    axes[2].set_xlabel("Time step")
    fig.suptitle(f"Trained agent control behaviour (episode reward = {total:.0f})")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved {save_path}  (episode reward = {total:.0f})")
    return total


# ---------------------------------------------------------------------------
# 4) GIF of the trained agent
# ---------------------------------------------------------------------------
def record_gif(q_network, path="cartpole_trained.gif", max_steps=500,
               frame_skip=2, seed=0):
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    state, _ = env.reset(seed=seed)
    frames = []
    for t in range(max_steps):
        if t % frame_skip == 0:  # keep the GIF small
            frames.append(Image.fromarray(env.render()))
        action = q_network.act(state, epsilon=0.0)
        state, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    env.close()
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=20 * frame_skip, loop=0)
    print(f"GIF saved to {path} ({len(frames)} frames)")


# ---------------------------------------------------------------------------
# 5) Save / load
# ---------------------------------------------------------------------------
def save_model(q_network, training_rewards, validation_rewards,
               path="cartpole_dqn.pth", hidden_dim=128, losses=None):
    torch.save({
        "model_state_dict": q_network.state_dict(),
        "training_rewards": training_rewards,
        "validation_rewards": validation_rewards,
        "hidden_dim": hidden_dim,
        "losses": losses,
    }, path)
    print(f"Model saved to {path}")


def load_model(path="cartpole_dqn.pth", state_dim=4, action_dim=2):
    # weights_only=False because the checkpoint also stores Python lists
    checkpoint = torch.load(path, weights_only=False)
    hidden_dim = checkpoint.get("hidden_dim", 128)
    q_network = DQN(state_dim, action_dim, hidden_dim)
    q_network.load_state_dict(checkpoint["model_state_dict"])
    q_network.eval()
    return q_network, checkpoint["training_rewards"], checkpoint["validation_rewards"]


# ---------------------------------------------------------------------------
# 6) Run everything:  python visualization.py
# ---------------------------------------------------------------------------
def main(episodes=500, model_path="cartpole_dqn.pth"):
    if os.path.exists(model_path):
        print(f"Loading saved model from {model_path}")
        q_network, training_rewards, validation_rewards = load_model(model_path)
        losses = torch.load(model_path, weights_only=False).get("losses")
    else:
        from train_dqn import train_dqn  # Person 5's training file
        env = gym.make("CartPole-v1")
        q_network, training_rewards, validation_rewards, losses = train_dqn(
            env, episodes=episodes)
        env.close()
        save_model(q_network, training_rewards, validation_rewards, model_path,
                   losses=losses)

    if losses is not None:
        plot_training_progress(training_rewards, validation_rewards, losses)
    else:
        print("Skipping learning curves: losses are not stored in a saved model "
              "(delete the .pth to retrain).")
    visualize_policy(q_network)
    demo_policy(q_network)
    record_gif(q_network)
    print("Done. Check the folder for the PNG files and the GIF.")


if __name__ == "__main__":
    main()