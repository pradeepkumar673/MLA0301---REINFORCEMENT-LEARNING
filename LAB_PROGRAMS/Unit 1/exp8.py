# 8. Simulate an autonomous car navigating a simple road network with intersections. Design
# policies for the car to follow traffic rules and reach the destination safely. Implement these
# policies in Python and evaluate their effectiveness.

import random
import numpy as np


class RoadNetworkEnv:
    def __init__(self, road_length=6):
        self.road_length = road_length
        self.intersections = {2, 4}
        self.reset()

    def reset(self):
        self.pos = 0
        self.lights = {i: random.choice(["G", "R"]) for i in self.intersections}
        return self.pos, dict(self.lights)

    def step(self, action):
        reward = -0.5
        violation = False

        if action == "GO":
            if self.pos in self.intersections and self.lights[self.pos] == "R":
                reward = -10.0
                violation = True
            else:
                self.pos = min(self.road_length, self.pos + 1)
                reward = 1.0
        elif action == "STOP":
            reward = -0.5

        for i in self.intersections:
            if random.random() < 0.5:
                self.lights[i] = "R" if self.lights[i] == "G" else "G"

        done = self.pos >= self.road_length
        if done:
            reward += 10.0
        return (self.pos, dict(self.lights)), reward, done, violation


def safe_policy(state):
    pos, lights = state
    if pos in lights and lights[pos] == "R":
        return "STOP"
    return "GO"


def aggressive_policy(state):
    return "GO"


def cautious_policy(state):
    pos, lights = state
    if pos in lights and lights[pos] == "R":
        return "STOP"
    return "GO" if random.random() < 0.7 else "STOP"


def evaluate(policy_fn, episodes=200, max_steps=50):
    env = RoadNetworkEnv()
    rewards, steps_list, violations_list = [], [], []
    for _ in range(episodes):
        state = env.reset()
        total_r, steps, violations = 0.0, 0, 0
        for _ in range(max_steps):
            action = policy_fn(state)
            state, r, done, v = env.step(action)
            total_r += r
            steps += 1
            violations += int(v)
            if done:
                break
        rewards.append(total_r)
        steps_list.append(steps)
        violations_list.append(violations)
    return float(np.mean(rewards)), float(np.mean(steps_list)), float(np.mean(violations_list))


def main():
    random.seed(42)
    policies = {
        "Safe Traffic-Rule Policy": safe_policy,
        "Aggressive Always-Go": aggressive_policy,
        "Cautious Policy": cautious_policy,
    }
    print(f"{'Policy':<26} {'Avg Reward':>12} {'Avg Steps':>12} {'Avg Violations':>16}")
    print("-" * 70)
    for name, fn in policies.items():
        r, s, v = evaluate(fn)
        print(f"{name:<26} {r:>12.2f} {s:>12.2f} {v:>16.2f}")


if __name__ == "__main__":
    main()
