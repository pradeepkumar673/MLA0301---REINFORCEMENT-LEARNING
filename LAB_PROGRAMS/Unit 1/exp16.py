# 16. Implement an epsilon-greedy strategy to optimize content recommendations on an online
# learning platform. Write a Python script to simulate and analyze its performance over multiple
# runs.

import numpy as np


def simulate_epsilon_greedy(true_rates, steps, epsilon, runs=20, seed=42):
    rng = np.random.default_rng(seed)
    k = len(true_rates)
    avg_rewards = np.zeros(runs)
    optimal_pct = np.zeros(runs)
    best_arm = int(np.argmax(true_rates))

    for run in range(runs):
        counts = np.zeros(k)
        est = np.zeros(k)
        total = 0.0
        best_count = 0
        for _ in range(steps):
            arm = rng.integers(k) if rng.random() < epsilon else int(np.argmax(est))
            reward = 1.0 if rng.random() < true_rates[arm] else 0.0
            counts[arm] += 1
            est[arm] += (reward - est[arm]) / counts[arm]
            total += reward
            if arm == best_arm:
                best_count += 1
        avg_rewards[run] = total / steps
        optimal_pct[run] = best_count / steps * 100

    return float(np.mean(avg_rewards)), float(np.mean(optimal_pct))


def main():
    courses = ["Python Basics", "ML Intro", "Data Viz", "RL Theory", "Web Dev"]
    completion_rates = np.array([0.45, 0.72, 0.58, 0.65, 0.40])
    steps = 1000
    print(f"Best course: {courses[int(np.argmax(completion_rates))]} ({completion_rates.max():.2f})\n")

    print(f"{'Epsilon':<10} {'Avg Reward':>12} {'Optimal Choice %':>18}")
    print("-" * 42)
    for eps in [0.0, 0.05, 0.1, 0.2, 0.4]:
        avg_r, opt = simulate_epsilon_greedy(completion_rates, steps, eps)
        print(f"{eps:<10.2f} {avg_r:>12.4f} {opt:>17.2f}%")


if __name__ == "__main__":
    main()
