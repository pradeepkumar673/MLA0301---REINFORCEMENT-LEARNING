import random
import numpy as np
import matplotlib.pyplot as plt
from warehouse_env import WarehouseEnv


ALPHA = 0.1
GAMMA = 0.9
EPSILON = 0.2
EPISODES = 500
MAX_STEPS = 200


def train_q_learning(env, episodes=EPISODES, max_steps=MAX_STEPS):
    q_table = np.zeros((env.num_states, env.num_actions))
    rewards = []
    steps_list = []
    successes = []

    for _ in range(episodes):
        state = env.reset()
        s_idx = env.state_to_index(state)
        total_reward = 0
        steps = 0
        done = False

        for _ in range(max_steps):
            if random.random() < EPSILON:
                action = random.randint(0, env.num_actions - 1)
            else:
                action = int(np.argmax(q_table[s_idx]))

            next_state, reward, done = env.step(action)
            ns_idx = env.state_to_index(next_state)

            best_next = 0 if done else np.max(q_table[ns_idx])
            q_table[s_idx, action] += ALPHA * (
                reward + GAMMA * best_next - q_table[s_idx, action]
            )

            s_idx = ns_idx
            total_reward += reward
            steps += 1

            if done:
                break

        rewards.append(total_reward)
        steps_list.append(steps)
        successes.append(1 if done else 0)

    return q_table, rewards, steps_list, successes


def run_random_walk(env, episodes=EPISODES, max_steps=MAX_STEPS):
    rewards = []
    steps_list = []
    successes = []

    for _ in range(episodes):
        env.reset()
        total_reward = 0
        steps = 0
        done = False

        for _ in range(max_steps):
            action = random.randint(0, env.num_actions - 1)
            _, reward, done = env.step(action)
            total_reward += reward
            steps += 1
            if done:
                break

        rewards.append(total_reward)
        steps_list.append(steps)
        successes.append(1 if done else 0)

    return rewards, steps_list, successes


def moving_average(values, window=20):
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_results(q_rewards, q_steps, r_rewards, r_steps):
    episodes = np.arange(1, len(q_rewards) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(episodes, q_rewards, alpha=0.35, label="Q-Learning (raw)")
    ma_q = moving_average(q_rewards)
    plt.plot(
        np.arange(len(q_rewards) - len(ma_q) + 1, len(q_rewards) + 1),
        ma_q,
        linewidth=2,
        label="Q-Learning (20-ep avg)",
    )
    plt.plot(episodes, r_rewards, alpha=0.25, label="Random Walk (raw)")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Total Reward per Episode")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("reward_per_episode.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(episodes, q_steps, alpha=0.35, label="Q-Learning (raw)")
    ma_s = moving_average(q_steps)
    plt.plot(
        np.arange(len(q_steps) - len(ma_s) + 1, len(q_steps) + 1),
        ma_s,
        linewidth=2,
        label="Q-Learning (20-ep avg)",
    )
    plt.plot(episodes, r_steps, alpha=0.25, label="Random Walk (raw)")
    plt.xlabel("Episode")
    plt.ylabel("Steps")
    plt.title("Steps per Episode")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("steps_per_episode.png", dpi=150)
    plt.close()


def print_comparison_table(q_rewards, q_steps, q_success, r_rewards, r_steps, r_success):
    q_avg_r = float(np.mean(q_rewards))
    q_avg_s = float(np.mean(q_steps))
    q_sr = float(np.mean(q_success)) * 100

    r_avg_r = float(np.mean(r_rewards))
    r_avg_s = float(np.mean(r_steps))
    r_sr = float(np.mean(r_success)) * 100

    line = "+" + "-" * 18 + "+" + "-" * 16 + "+" + "-" * 15 + "+" + "-" * 14 + "+"
    print(line)
    print(f"| {'Method':<16} | {'Average Reward':>14} | {'Average Steps':>13} | {'Success Rate':>12} |")
    print(line)
    print(f"| {'Q-Learning':<16} | {q_avg_r:>14.2f} | {q_avg_s:>13.2f} | {q_sr:>11.2f}% |")
    print(f"| {'Random Walk':<16} | {r_avg_r:>14.2f} | {r_avg_s:>13.2f} | {r_sr:>11.2f}% |")
    print(line)


def main():
    random.seed(42)
    np.random.seed(42)

    env = WarehouseEnv()
    _, q_rewards, q_steps, q_success = train_q_learning(env)
    r_rewards, r_steps, r_success = run_random_walk(env)

    print_comparison_table(q_rewards, q_steps, q_success, r_rewards, r_steps, r_success)
    plot_results(q_rewards, q_steps, r_rewards, r_steps)


if __name__ == "__main__":
    main()
