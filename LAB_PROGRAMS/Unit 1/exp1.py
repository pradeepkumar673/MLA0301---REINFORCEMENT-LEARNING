# 1. An autonomous cleaning robot navigates a 5x5 grid where certain cells contain dirt (reward:
# +1) and obstacles (penalty: -1). The robot starts at the top-left corner and must find an
# optimal policy to clean the entire grid efficiently. Implement the grid environment as an MDP
# and write a Python program to simulate the robot’s navigation using different policies.

from collections import deque
import random
import numpy as np

GRID_SIZE = 5
ACTIONS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


class CleaningRobotEnv:
    def __init__(self):
        self.dirt_cells = {(0, 2), (1, 1), (1, 4), (2, 3), (3, 0), (3, 2), (4, 1), (4, 4)}
        self.obstacles = {(0, 3), (2, 1), (2, 2), (3, 3)}
        self.reset()

    def reset(self):
        self.pos = (0, 0)
        self.remaining_dirt = set(self.dirt_cells)
        return self.pos, frozenset(self.remaining_dirt)

    def step(self, action):
        dr, dc = ACTIONS[action]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        reward = -0.1

        if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE) or (nr, nc) in self.obstacles:
            reward = -1.0
        else:
            self.pos = (nr, nc)
            if self.pos in self.remaining_dirt:
                self.remaining_dirt.remove(self.pos)
                reward = 1.0

        done = len(self.remaining_dirt) == 0
        return (self.pos, frozenset(self.remaining_dirt)), reward, done


def random_policy(env):
    return random.choice(list(ACTIONS.keys()))


def greedy_policy(env):
    if not env.remaining_dirt:
        return "U"
    queue = deque([(env.pos, None)])
    visited = {env.pos}
    while queue:
        pos, first_action = queue.popleft()
        if pos in env.remaining_dirt and first_action is not None:
            return first_action
        for act, (dr, dc) in ACTIONS.items():
            nr, nc = pos[0] + dr, pos[1] + dc
            nxt = (nr, nc)
            if (
                0 <= nr < GRID_SIZE
                and 0 <= nc < GRID_SIZE
                and nxt not in env.obstacles
                and nxt not in visited
            ):
                visited.add(nxt)
                queue.append((nxt, act if first_action is None else first_action))
    return "U"


def sweep_policy(env):
    r, c = env.pos
    preferred = "R" if r % 2 == 0 else "L"
    dr, dc = ACTIONS[preferred]
    nr, nc = r + dr, c + dc
    if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and (nr, nc) not in env.obstacles:
        return preferred
    for act in ["D", "U", "L", "R"]:
        dr, dc = ACTIONS[act]
        nr, nc = r + dr, c + dc
        if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and (nr, nc) not in env.obstacles:
            return act
    return "U"


def simulate(policy_fn, episodes=100, max_steps=100):
    env = CleaningRobotEnv()
    rewards, steps_list, cleaned_rates = [], [], []
    for _ in range(episodes):
        env.reset()
        total_reward = 0.0
        steps = 0
        for _ in range(max_steps):
            action = policy_fn(env)
            _, reward, done = env.step(action)
            total_reward += reward
            steps += 1
            if done:
                break
        rewards.append(total_reward)
        steps_list.append(steps)
        cleaned_rates.append(1.0 if len(env.remaining_dirt) == 0 else 0.0)
    return float(np.mean(rewards)), float(np.mean(steps_list)), float(np.mean(cleaned_rates)) * 100


def main():
    random.seed(42)
    policies = {
        "Random Policy": random_policy,
        "Greedy Nearest-Dirt Policy": greedy_policy,
        "Row-Sweep Policy": sweep_policy,
    }
    print(f"{'Policy':<28} {'Avg Reward':>12} {'Avg Steps':>12} {'Success Rate':>14}")
    print("-" * 70)
    for name, fn in policies.items():
        avg_r, avg_s, sr = simulate(fn)
        print(f"{name:<28} {avg_r:>12.2f} {avg_s:>12.2f} {sr:>13.1f}%")


if __name__ == "__main__":
    main()
