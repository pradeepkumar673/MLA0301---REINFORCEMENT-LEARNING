# 14. Simulate an RL framework to optimize a manufacturing process, where actions represent
# different machine settings and rewards are based on product quality. Implement the environment,
# policy, and value function in Python.

import random
import numpy as np


class ManufacturingEnv:
    def __init__(self):
        self.states = ["low_temp", "optimal_temp", "high_temp"]
        self.actions = ["decrease_temp", "hold", "increase_temp"]

    def step(self, state, action):
        idx = self.states.index(state)
        if action == "decrease_temp":
            next_idx = max(0, idx - 1)
        elif action == "increase_temp":
            next_idx = min(2, idx + 1)
        else:
            next_idx = idx
        next_state = self.states[next_idx]
        if next_state == "optimal_temp":
            reward = 10.0
        elif next_state == "low_temp":
            reward = 2.0
        else:
            reward = -3.0
        return next_state, reward


def evaluate_policy(env, policy, gamma=0.9, theta=1e-6):
    values = {s: 0.0 for s in env.states}
    while True:
        delta = 0.0
        for s in env.states:
            a = policy[s]
            ns, r = env.step(s, a)
            new_v = r + gamma * values[ns]
            delta = max(delta, abs(new_v - values[s]))
            values[s] = new_v
        if delta < theta:
            break
    return values


def main():
    random.seed(42)
    env = ManufacturingEnv()
    naive_policy = {s: "hold" for s in env.states}
    optimal_policy = {
        "low_temp": "increase_temp",
        "optimal_temp": "hold",
        "high_temp": "decrease_temp",
    }

    v_naive = evaluate_policy(env, naive_policy)
    v_opt = evaluate_policy(env, optimal_policy)

    print("Manufacturing Process Value Functions\n")
    print(f"{'State':<15} {'Naive V(s)':>12} {'Optimal V(s)':>14} {'Best Action':>15}")
    print("-" * 60)
    for s in env.states:
        print(f"{s:<15} {v_naive[s]:>12.2f} {v_opt[s]:>14.2f} {optimal_policy[s]:>15}")


if __name__ == "__main__":
    main()
