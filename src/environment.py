
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# Task 1.1: Environment Initialization

env = gym.make('CartPole-v1')  # no render: works on Colab/servers and is faster

observation, info = env.reset()

print("State space shape:", env.observation_space.shape)
print("Action space size:", env.action_space.n)
print("Initial observation:", observation)
# Display State Variables
print("\nState Variables:")

print("Cart Position:", observation[0])
print("Cart Velocity:", observation[1])
print("Pole Angle:", observation[2])
print("Pole Angular Velocity:", observation[3])

# Display State Variable Ranges
print("\nState Variable Ranges:")

print("Lower Bounds:", env.observation_space.low)
print("Upper Bounds:", env.observation_space.high)
print("Maximum episode steps:", env.spec.max_episode_steps)




def run_random_agent(episodes=5):

    total_rewards = []

    for episode in range(episodes):

        obs, info = env.reset()

        episode_reward = 0

        terminated = False
        truncated = False

        while not (terminated or truncated):

            # Choose a random action
            action = env.action_space.sample()

            # Execute the action
            obs, reward, terminated, truncated, info = env.step(action)

            episode_reward += reward

        total_rewards.append(episode_reward)

        print(f"Episode {episode + 1}: Reward = {episode_reward}")

    return total_rewards


# Run Random Agent
random_rewards = run_random_agent(5)

# Calculate Average Reward
average_reward = np.mean(random_rewards)

print("Random Agent Rewards:", random_rewards)
print("Average Random Reward:", average_reward)

# Plot Histogram
plt.hist(random_rewards, bins=5, edgecolor='black')

plt.title("Random Agent Rewards")
plt.xlabel("Episode Reward")
plt.ylabel("Frequency")

plt.savefig('random_agent_histogram.png', dpi=150, bbox_inches='tight')
plt.show()

# Close Environment
env.close()
