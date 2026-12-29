# 17. Use the Upper Confidence Bound (UCB) algorithm to dynamically select content for users on a
# streaming platform. Implement the UCB algorithm in Python and compare its effectiveness against
# other strategies.

import numpy as np


def run_random(probs, rounds, seed=42):
    rng = np.random.default_rng(seed)
    rewards = [1 if rng.random() < probs[rng.integers(len(probs))] else 0 for _ in range(rounds)]
    return sum(rewards), sum(rewards) / rounds


def run_epsilon_greedy(probs, rounds, epsilon=0.1, seed=42):
    rng = np.random.default_rng(seed)
    k = len(probs)
    counts = np.zeros(k)
    est = np.zeros(k)
    total = 0
    for _ in range(rounds):
        arm = rng.integers(k) if rng.random() < epsilon else int(np.argmax(est))
        r = 1 if rng.random() < probs[arm] else 0
        counts[arm] += 1
        est[arm] += (r - est[arm]) / counts[arm]
        total += r
    return total, total / rounds


def run_ucb(probs, rounds, c=1.5, seed=42):
    rng = np.random.default_rng(seed)
    k = len(probs)
    counts = np.zeros(k)
    est = np.zeros(k)
    total = 0
    for t in range(1, rounds + 1):
        arm = t - 1 if t <= k else int(np.argmax(est + c * np.sqrt(np.log(t) / counts)))
        r = 1 if rng.random() < probs[arm] else 0
        counts[arm] += 1
        est[arm] += (r - est[arm]) / counts[arm]
        total += r
    return total, total / rounds


def main():
    engagement_probs = np.array([0.25, 0.55, 0.40, 0.78, 0.35])
    rounds = 3000
    print(f"Streaming content engagement probs: {engagement_probs}\n")
    print(f"{'Strategy':<18} {'Total Engagements':>18} {'Avg Rate':>12}")
    print("-" * 50)
    for name, fn in [
        ("Random", run_random),
        ("Epsilon-Greedy", run_epsilon_greedy),
        ("UCB", run_ucb),
    ]:
        total, rate = fn(engagement_probs, rounds)
        print(f"{name:<18} {total:>18} {rate * 100:>11.2f}%")


if __name__ == "__main__":
    main()
