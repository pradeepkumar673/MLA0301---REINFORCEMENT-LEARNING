# 9. A call center wants to optimize the assignment of customer service representatives to
# incoming calls. Implement a Monte Carlo simulation to estimate the value function for different
# assignment policies in Python.

import random
import numpy as np


def simulate_call_episode(policy_fn, num_calls=15):
    reps = ["junior", "mid", "senior"]
    handle_times = {
        ("simple", "junior"): 4, ("simple", "mid"): 3, ("simple", "senior"): 2,
        ("complex", "junior"): 12, ("complex", "mid"): 7, ("complex", "senior"): 4,
    }
    trajectory = []
    for _ in range(num_calls):
        call_type = random.choices(["simple", "complex"], weights=[0.6, 0.4])[0]
        rep = policy_fn(call_type, reps)
        reward = -handle_times[(call_type, rep)]
        trajectory.append((call_type, reward))
    return trajectory


def mc_policy_evaluation(policy_fn, episodes=1000, gamma=0.9):
    returns_sum = {"simple": 0.0, "complex": 0.0}
    returns_count = {"simple": 0, "complex": 0}
    for _ in range(episodes):
        episode = simulate_call_episode(policy_fn)
        g = 0.0
        visited = set()
        for t in range(len(episode) - 1, -1, -1):
            state, reward = episode[t]
            g = gamma * g + reward
            if state not in visited:
                visited.add(state)
                returns_sum[state] += g
                returns_count[state] += 1
    return {
        s: returns_sum[s] / max(1, returns_count[s]) for s in ["simple", "complex"]
    }


def random_assignment(call_type, reps):
    return random.choice(reps)


def skill_based_assignment(call_type, reps):
    return "senior" if call_type == "complex" else "junior"


def senior_only_assignment(call_type, reps):
    return "senior"


def main():
    random.seed(42)
    policies = {
        "Random Assignment": random_assignment,
        "Skill-Based Assignment": skill_based_assignment,
        "Senior-Only Assignment": senior_only_assignment,
    }
    print(f"{'Policy':<26} {'V(simple)':>12} {'V(complex)':>12}")
    print("-" * 52)
    for name, fn in policies.items():
        values = mc_policy_evaluation(fn)
        print(f"{name:<26} {values['simple']:>12.2f} {values['complex']:>12.2f}")


if __name__ == "__main__":
    main()
