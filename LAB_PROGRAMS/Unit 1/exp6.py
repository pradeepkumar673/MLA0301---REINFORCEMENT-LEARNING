# 6. An online platform uses bandit algorithms to decide which advertisements to show to users.
# Implement epsilon-greedy, UCB, and Thompson Sampling algorithms. Use a Python script to
# determine which algorithm results in the highest click-through rate over time.

import numpy as np


def run_epsilon_greedy(true_ctrs, rounds, epsilon=0.1, seed=0):
    rng = np.random.default_rng(seed)
    k = len(true_ctrs)
    counts = np.zeros(k)
    est = np.zeros(k)
    clicks = 0
    for _ in range(rounds):
        arm = rng.integers(k) if rng.random() < epsilon else int(np.argmax(est))
        reward = 1 if rng.random() < true_ctrs[arm] else 0
        counts[arm] += 1
        est[arm] += (reward - est[arm]) / counts[arm]
        clicks += reward
    return clicks, clicks / rounds, counts


def run_ucb(true_ctrs, rounds, c=1.5, seed=0):
    rng = np.random.default_rng(seed)
    k = len(true_ctrs)
    counts = np.zeros(k)
    est = np.zeros(k)
    clicks = 0
    for t in range(1, rounds + 1):
        if t <= k:
            arm = t - 1
        else:
            arm = int(np.argmax(est + c * np.sqrt(np.log(t) / counts)))
        reward = 1 if rng.random() < true_ctrs[arm] else 0
        counts[arm] += 1
        est[arm] += (reward - est[arm]) / counts[arm]
        clicks += reward
    return clicks, clicks / rounds, counts


def run_thompson(true_ctrs, rounds, seed=0):
    rng = np.random.default_rng(seed)
    k = len(true_ctrs)
    alpha = np.ones(k)
    beta = np.ones(k)
    counts = np.zeros(k)
    clicks = 0
    for _ in range(rounds):
        arm = int(np.argmax(rng.beta(alpha, beta)))
        reward = 1 if rng.random() < true_ctrs[arm] else 0
        alpha[arm] += reward
        beta[arm] += 1 - reward
        counts[arm] += 1
        clicks += reward
    return clicks, clicks / rounds, counts


def main():
    true_ctrs = np.array([0.04, 0.09, 0.14, 0.07, 0.11])
    rounds = 5000
    print(f"True ad CTRs: {true_ctrs}")
    print(f"Optimal ad index: {np.argmax(true_ctrs)} (CTR={true_ctrs.max():.2f})\n")

    algos = {
        "Epsilon-Greedy": run_epsilon_greedy(true_ctrs, rounds),
        "UCB": run_ucb(true_ctrs, rounds),
        "Thompson Sampling": run_thompson(true_ctrs, rounds),
    }

    print(f"{'Algorithm':<20} {'Total Clicks':>14} {'CTR':>10} {'Best Ad Index':>15}")
    print("-" * 62)
    for name, (clicks, ctr, counts) in algos.items():
        print(f"{name:<20} {clicks:>14} {ctr * 100:>9.2f}% {int(np.argmax(counts)):>15}")


if __name__ == "__main__":
    main()
