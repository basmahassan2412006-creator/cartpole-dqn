"""Person 4: Training Logic for DQN on CartPole-v1.

Provides:
    train_batch()   -> one gradient step on a random batch from the Replay Buffer
    train_episode() -> play one episode, store experiences, learn after every step

Used by Person 5 (train_dqn), who creates the networks / buffer / optimizer,
chooses epsilon, and updates the target network periodically.
"""
import numpy as np
import torch
import torch.nn as nn


def train_batch(q_net, target_net, buffer, optimizer,
                batch_size=64, gamma=0.99, clip_norm=10.0, device="cpu"):
    """One learning step. Returns the loss as a float, or None if the buffer
    does not have enough experiences yet."""
    if len(buffer) < batch_size:
        return None

    # 1) Sample a random batch (numpy arrays from Person 2's ReplayBuffer)
    states, actions, rewards, next_states, dones = buffer.sample(batch_size)

    states = torch.as_tensor(states, dtype=torch.float32, device=device)
    actions = torch.as_tensor(actions, dtype=torch.int64, device=device).unsqueeze(1)
    rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)
    next_states = torch.as_tensor(next_states, dtype=torch.float32, device=device)
    dones = torch.as_tensor(dones, dtype=torch.float32, device=device)

    # 2) Current Q-values: Q(s, a) for the action that was actually taken
    current_q = q_net(states).gather(1, actions).squeeze(1)

    # 3) Target Q-values from the Target Network (no gradients):
    #    target = r + gamma * max_a' Q_target(s', a') * (1 - done)
    with torch.no_grad():
        next_q = target_net(next_states).max(dim=1).values
        target_q = rewards + gamma * next_q * (1.0 - dones)

    # 4) MSE loss between current Q and target Q
    loss = nn.functional.mse_loss(current_q, target_q)

    # 5) Backpropagation
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=clip_norm)  # gradient clipping
    optimizer.step()

    return loss.item()


def train_episode(env, q_net, target_net, buffer, optimizer, epsilon,
                  batch_size=64, gamma=0.99, clip_norm=10.0, device="cpu",
                  max_steps=500):
    """Play ONE episode, storing every transition and learning after each step.

    Returns:
        total_reward (float): sum of rewards in the episode
        avg_loss (float or None): mean loss over the learning steps
                                  (None if the buffer was still too small)
    """
    state, _ = env.reset()                                   # gymnasium: (obs, info)
    total_reward = 0.0
    losses = []

    for _ in range(max_steps):
        # Epsilon-greedy action from the network (Person 3's act() returns an int)
        action = q_net.act(state, epsilon)

        # gymnasium step() returns 5 values
        next_state, reward, terminated, truncated, _ = env.step(action)

        # Store done = terminated ONLY. If the episode was merely truncated
        # (reached 500 steps) the pole did not fall, so the future value still counts.
        buffer.push(state, action, reward, next_state, bool(terminated))

        total_reward += reward
        state = next_state

        loss = train_batch(q_net, target_net, buffer, optimizer,
                           batch_size, gamma, clip_norm, device)
        if loss is not None:
            losses.append(loss)

        if terminated or truncated:
            break

    avg_loss = float(np.mean(losses)) if losses else None
    return total_reward, avg_loss
