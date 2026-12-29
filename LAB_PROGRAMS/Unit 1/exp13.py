# 13. Set up an environment using OpenAI Gym and implement a policy to solve the MountainCar
# problem. Utilize Python libraries like Keras or TensorFlow to build and train the policy.

import gymnasium as gym
import numpy as np


def discretize(obs, low, bins, bin_size):
    ratios = (obs - low) / bin_size
    idx = np.floor(ratios).astype(int)
    return tuple(np.clip(idx, 0, bins - 1))


def main():
    env = gym.make("MountainCar-v0")
    bins = np.array([20, 20])
    low = env.observation_space.low
    high = env.observation_space.high
    bin_size = (high - low) / bins

    q_table = np.zeros((*bins, env.action_space.n))
    alpha = 0.2
    gamma = 0.99
    epsilon = 1.0
    epsilon_decay = 0.997
    min_epsilon = 0.05
    episodes = 1500
    rng = np.random.default_rng(42)

    recent_rewards = []
    solved = 0

    for ep in range(1, episodes + 1):
        obs, _ = env.reset(seed=ep)
        state = discretize(obs, low, bins, bin_size)
        total_reward = 0.0
        done = False

        while not done:
            if rng.random() < epsilon:
                action = int(rng.integers(env.action_space.n))
            else:
                action = int(np.argmax(q_table[state]))

            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_state = discretize(next_obs, low, bins, bin_size)
            done = terminated or truncated

            if terminated:
                solved += 1
                target = reward
            else:
                target = reward + gamma * np.max(q_table[next_state])

            q_table[state][action] += alpha * (target - q_table[state][action])
            state = next_state
            total_reward += reward

        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        recent_rewards.append(total_reward)

        if ep % 150 == 0:
            avg_r = float(np.mean(recent_rewards[-150:]))
            print(f"Episode {ep:>3} | Avg Reward (last 150): {avg_r:>7.2f} | Epsilon: {epsilon:.3f}")

    eval_rewards = []
    eval_success = 0
    for ep in range(20):
        obs, _ = env.reset(seed=1000 + ep)
        state = discretize(obs, low, bins, bin_size)
        total_reward = 0.0
        done = False
        while not done:
            action = int(np.argmax(q_table[state]))
            obs, reward, terminated, truncated, _ = env.step(action)
            state = discretize(obs, low, bins, bin_size)
            total_reward += reward
            done = terminated or truncated
            if terminated:
                eval_success += 1
        eval_rewards.append(total_reward)

    env.close()
    print(f"\nTraining goals reached: {solved}/{episodes}")
    print(f"Evaluation (20 episodes): Avg Reward = {np.mean(eval_rewards):.2f}, Success = {eval_success}/20")


if __name__ == "__main__":
    main()
