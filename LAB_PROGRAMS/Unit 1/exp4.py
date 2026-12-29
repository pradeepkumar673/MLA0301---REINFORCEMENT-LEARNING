# 4. A delivery drone needs to find the shortest path from a warehouse to multiple delivery
# points in a city represented as a grid. Implement a policy iteration algorithm using dynamic
# programming to find the optimal route policy in Python.

import numpy as np

ROWS, COLS = 5, 5
ACTIONS = ["U", "D", "L", "R"]
MOVES = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
NO_FLY = {(1, 2), (2, 2), (3, 1)}
WAREHOUSE = (0, 0)
DELIVERY_POINTS = [(0, 4), (4, 0), (4, 4)]


def transition(state, action, goal):
    if state == goal:
        return state, 0.0
    dr, dc = MOVES[action]
    nr, nc = state[0] + dr, state[1] + dc
    if not (0 <= nr < ROWS and 0 <= nc < COLS) or (nr, nc) in NO_FLY:
        return state, -5.0
    if (nr, nc) == goal:
        return (nr, nc), 20.0
    return (nr, nc), -1.0


def policy_evaluation(policy, goal, gamma=0.9, theta=1e-6):
    values = np.zeros((ROWS, COLS))
    while True:
        delta = 0.0
        for r in range(ROWS):
            for c in range(COLS):
                state = (r, c)
                if state in NO_FLY or state == goal:
                    continue
                action = policy[state]
                ns, reward = transition(state, action, goal)
                new_v = reward + gamma * values[ns]
                delta = max(delta, abs(new_v - values[state]))
                values[state] = new_v
        if delta < theta:
            break
    return values


def policy_iteration(goal, gamma=0.9):
    policy = {(r, c): "R" for r in range(ROWS) for c in range(COLS)}
    iterations = 0
    while True:
        iterations += 1
        values = policy_evaluation(policy, goal, gamma)
        stable = True
        for r in range(ROWS):
            for c in range(COLS):
                state = (r, c)
                if state in NO_FLY or state == goal:
                    continue
                old_action = policy[state]
                best_action = max(
                    ACTIONS,
                    key=lambda a: (
                        transition(state, a, goal)[1]
                        + gamma * values[transition(state, a, goal)[0]]
                    ),
                )
                policy[state] = best_action
                if best_action != old_action:
                    stable = False
        if stable:
            break
    return policy, values, iterations


def extract_path(policy, start, goal, max_steps=30):
    path = [start]
    curr = start
    for _ in range(max_steps):
        if curr == goal:
            break
        curr, _ = transition(curr, policy[curr], goal)
        path.append(curr)
    return path


def main():
    current = WAREHOUSE
    print("Drone Route Optimization via Policy Iteration\n")
    for goal in DELIVERY_POINTS:
        policy, values, iters = policy_iteration(goal)
        path = extract_path(policy, current, goal)
        print(f"From {current} to {goal} (converged in {iters} iterations):")
        print(f"  Path ({len(path) - 1} steps): {path}")
        current = goal


if __name__ == "__main__":
    main()
