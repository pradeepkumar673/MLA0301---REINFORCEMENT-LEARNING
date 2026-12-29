# 15. Use Monte Carlo methods to evaluate a policy for predicting customer churn in a
# subscription-based service. Implement this policy evaluation in Python and analyze the results.

import random
import numpy as np


def simulate_customer_episode(policy_fn, max_months=12):
    states = ["engaged", "at_risk", "churned"]
    trajectory = []
    state = "engaged"
    for _ in range(max_months):
        if state == "churned":
            break
        action = policy_fn(state)
        if state == "engaged":
            churn_prob = 0.08 if action == "none" else 0.04
            reward = 20.0 if action == "none" else 15.0
            next_state = "at_risk" if random.random() < churn_prob + 0.2 else "engaged"
        else:
            if action == "offer_discount":
                reward = 10.0
                next_state = "engaged" if random.random() < 0.6 else "churned"
            else:
                reward = 20.0
                next_state = "churned" if random.random() < 0.75 else "at_risk"
        if next_state == "churned":
            reward -= 50.0
        trajectory.append((state, reward))
        state = next_state
    return trajectory


def mc_evaluate(policy_fn, episodes=2000, gamma=0.9):
    sums = {"engaged": 0.0, "at_risk": 0.0}
    counts = {"engaged": 0, "at_risk": 0}
    for _ in range(episodes):
        ep = simulate_customer_episode(policy_fn)
        g = 0.0
        seen = set()
        for t in range(len(ep) - 1, -1, -1):
            s, r = ep[t]
            g = gamma * g + r
            if s not in seen:
                seen.add(s)
                sums[s] += g
                counts[s] += 1
    return {s: sums[s] / max(1, counts[s]) for s in ["engaged", "at_risk"]}


def main():
    random.seed(42)
    policies = {
        "No Intervention": lambda s: "none",
        "Proactive Retention": lambda s: "offer_discount" if s == "at_risk" else "none",
        "Always Discount": lambda s: "offer_discount",
    }
    print(f"{'Policy':<24} {'V(engaged)':>12} {'V(at_risk)':>12}")
    print("-" * 50)
    for name, fn in policies.items():
        vals = mc_evaluate(fn)
        print(f"{name:<24} {vals['engaged']:>12.2f} {vals['at_risk']:>12.2f}")


if __name__ == "__main__":
    main()
