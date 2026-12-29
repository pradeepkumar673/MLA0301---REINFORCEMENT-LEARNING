# 18. Simulate a k-armed bandit problem to optimize marketing campaign choices. Implement
# epsilon-greedy, UCB, and Thompson Sampling algorithms in Python and evaluate their performance.

import numpy as np


def epsilon_greedy(probs, steps, epsilon=0.1, seed=7):
    rng = np.random.default_rng(seed)
    k = len(probs)
    counts = np.zeros(k)
    est = np.zeros(k)
    total = 0
    for _ in range(steps):
        arm = rng.integers(k) if rng.random() < epsilon else int(np.argmax(est))
        r = 1 if rng.random() < probs[arm] else 0
        counts[arm] += 1
        est[arm] += (r - est[arm]) / counts[arm]
        total += r
    return total, counts


def ucb(probs, steps, c=1.5, seed=7):
    rng = np.random.default_rng(seed)
    k = len(probs)
    counts = np.zeros(k)
    est = np.zeros(k)
    total = 0
    for t in range(1, steps + 1):
        arm = t - 1 if t <= k else int(np.argmax(est + c * np.sqrt(np.log(t) / counts)))
        r = 1 if rng.random() < probs[arm] else 0
        counts[arm] += 1
        est[arm] += (r - est[arm]) / counts[arm]
        total += r
    return total, counts


def thompson_sampling(probs, steps, seed=7):
    rng = np.random.default_rng(seed)
    k = len(probs)
    alpha = np.ones(k)
    beta = np.ones(k)
    counts = np.zeros(k)
    total = 0
    for _ in range(steps):
        arm = int(np.argmax(rng.beta(alpha, beta)))
        r = 1 if rng.random() < probs[arm] else 0
        alpha[arm] += r
        beta[arm] += 1 - r
        counts[arm] += 1
        total += r
    return total, counts


def main():
    campaigns = ["Email", "Social Ads", "Search Ads", "Influencer", "Referral"]
    conversion_rates = np.array([0.08, 0.12, 0.18, 0.15, 0.10])
    steps = 3000

    print(f"Best marketing campaign: {campaigns[int(np.argmax(conversion_rates))]} ({conversion_rates.max():.2f})\n")
    print(f"{'Algorithm':<20} {'Conversions':>13} {'Rate':>10} {'Most Chosen':>14}")
    print("-" * 60)
    for name, fn in [
        ("Epsilon-Greedy", epsilon_greedy),
        ("UCB", ucb),
        ("Thompson Sampling", thompson_sampling),
    ]:
        total, counts = fn(conversion_rates, steps)
        print(f"{name:<20} {total:>13} {total / steps * 100:>9.2f}% {campaigns[int(np.argmax(counts))]:>14}")


if __name__ == "__main__":
    main()
