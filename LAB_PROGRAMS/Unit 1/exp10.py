# 10. A financial institution wants to optimize its investment strategy. Use a basic policy
# gradient method to simulate and optimize the investment policy for maximum returns. Implement
# this in Python.

import numpy as np


def softmax(logits):
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def main():
    rng = np.random.default_rng(42)
    assets = ["Bonds", "Index Fund", "Tech Stocks"]
    mean_returns = np.array([0.04, 0.09, 0.14])
    std_returns = np.array([0.02, 0.08, 0.18])

    theta = np.zeros(len(assets))
    lr = 0.25
    baseline = 0.0
    episodes = 1500
    history = []

    for ep in range(1, episodes + 1):
        probs = softmax(theta)
        action = rng.choice(len(assets), p=probs)
        ret = rng.normal(mean_returns[action], std_returns[action])
        reward = ret - 0.1 * (ret - mean_returns[action]) ** 2

        baseline += 0.05 * (reward - baseline)
        advantage = reward - baseline
        grad = -probs
        grad[action] += 1.0
        theta += lr * advantage * grad
        history.append(ret)

        if ep in (1, 500, 1000, 1500):
            print(f"Episode {ep:>4} | Probs: {np.round(probs, 3)} | Avg last 100 ret: {np.mean(history[-100:]):.4f}")

    final_probs = softmax(theta)
    best_idx = int(np.argmax(final_probs))
    print(f"\nLearned optimal investment: {assets[best_idx]} (probability={final_probs[best_idx]:.3f})")


if __name__ == "__main__":
    main()
