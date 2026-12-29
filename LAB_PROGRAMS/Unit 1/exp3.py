# 3. An online retailer uses a multi-armed bandit approach to set prices dynamically. Simulate
# different pricing strategies using epsilon-greedy, UCB, and Thompson Sampling. Write a Python
# script to compare which strategy maximizes revenue over a series of pricing decisions.

import numpy as np


def simulate_revenue(price, demand_prob, rng):
    return price if rng.random() < demand_prob else 0.0


def epsilon_greedy(prices, probs, steps, epsilon=0.1, seed=42):
    rng = np.random.default_rng(seed)
    k = len(prices)
    counts = np.zeros(k)
    values = np.zeros(k)
    total_revenue = 0.0
    for _ in range(steps):
        if rng.random() < epsilon:
            arm = rng.integers(k)
        else:
            arm = int(np.argmax(values))
        reward = simulate_revenue(prices[arm], probs[arm], rng)
        counts[arm] += 1
        values[arm] += (reward - values[arm]) / counts[arm]
        total_revenue += reward
    return total_revenue, values, counts


def ucb(prices, probs, steps, c=2.0, seed=42):
    rng = np.random.default_rng(seed)
    k = len(prices)
    counts = np.zeros(k)
    values = np.zeros(k)
    total_revenue = 0.0
    for t in range(1, steps + 1):
        if t <= k:
            arm = t - 1
        else:
            bonus = c * np.sqrt(np.log(t) / counts)
            arm = int(np.argmax(values + bonus))
        reward = simulate_revenue(prices[arm], probs[arm], rng)
        counts[arm] += 1
        values[arm] += (reward - values[arm]) / counts[arm]
        total_revenue += reward
    return total_revenue, values, counts


def thompson_sampling(prices, probs, steps, seed=42):
    rng = np.random.default_rng(seed)
    k = len(prices)
    alpha = np.ones(k)
    beta = np.ones(k)
    total_revenue = 0.0
    counts = np.zeros(k)
    for _ in range(steps):
        sampled_probs = rng.beta(alpha, beta)
        expected_rev = sampled_probs * prices
        arm = int(np.argmax(expected_rev))
        sold = 1 if rng.random() < probs[arm] else 0
        reward = sold * prices[arm]
        alpha[arm] += sold
        beta[arm] += 1 - sold
        counts[arm] += 1
        total_revenue += reward
    est_values = (alpha / (alpha + beta)) * prices
    return total_revenue, est_values, counts


def main():
    prices = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    demand_probs = np.array([0.85, 0.65, 0.50, 0.30, 0.15])
    steps = 2000

    print("True expected revenues:", np.round(prices * demand_probs, 2))
    print(f"Best price arm: ${prices[np.argmax(prices * demand_probs)]:.0f}\n")

    results = {
        "Epsilon-Greedy": epsilon_greedy(prices, demand_probs, steps),
        "UCB": ucb(prices, demand_probs, steps, c=15.0),
        "Thompson Sampling": thompson_sampling(prices, demand_probs, steps),
    }

    print(f"{'Strategy':<20} {'Total Revenue':>15} {'Avg/Decision':>14} {'Best Price Chosen':>20}")
    print("-" * 72)
    for name, (rev, vals, counts) in results.items():
        best_p = prices[int(np.argmax(counts))]
        print(f"{name:<20} ${rev:>14.2f} ${rev / steps:>13.2f} ${best_p:>19.0f}")


if __name__ == "__main__":
    main()
