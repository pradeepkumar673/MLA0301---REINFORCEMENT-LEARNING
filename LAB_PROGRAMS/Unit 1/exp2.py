# 2. A robot navigates a warehouse to pick and place items. Define states (locations in the
# warehouse), actions (move in four directions), and rewards (picking an item: +2, reaching the
# goal: +5, hitting an obstacle: -2). Implement a policy evaluation algorithm to determine the
# value function for a given policy in Python.

import numpy as np

ROWS, COLS = 4, 4
ACTIONS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
ITEMS = {(0, 2), (2, 1)}
OBSTACLES = {(1, 1), (2, 2)}
GOAL = (3, 3)


def step(state, action):
    if state == GOAL:
        return state, 0.0
    dr, dc = ACTIONS[action]
    nr, nc = state[0] + dr, state[1] + dc
    if not (0 <= nr < ROWS and 0 <= nc < COLS) or (nr, nc) in OBSTACLES:
        return state, -2.0
    next_state = (nr, nc)
    if next_state == GOAL:
        return next_state, 5.0
    if next_state in ITEMS:
        return next_state, 2.0
    return next_state, -0.1


def policy_evaluation(policy, gamma=0.9, theta=1e-6):
    values = np.zeros((ROWS, COLS))
    iteration = 0
    while True:
        delta = 0.0
        new_values = values.copy()
        for r in range(ROWS):
            for c in range(COLS):
                state = (r, c)
                if state in OBSTACLES or state == GOAL:
                    continue
                v = 0.0
                for action, prob in policy[state].items():
                    next_state, reward = step(state, action)
                    v += prob * (reward + gamma * values[next_state])
                new_values[state] = v
                delta = max(delta, abs(v - values[state]))
        values = new_values
        iteration += 1
        if delta < theta:
            break
    return values, iteration


def main():
    uniform_policy = {
        (r, c): {a: 0.25 for a in ACTIONS}
        for r in range(ROWS)
        for c in range(COLS)
    }
    directed_policy = {}
    for r in range(ROWS):
        for c in range(COLS):
            if c < COLS - 1 and (r, c + 1) not in OBSTACLES:
                directed_policy[(r, c)] = {"R": 0.7, "D": 0.3}
            else:
                directed_policy[(r, c)] = {"D": 0.7, "R": 0.3}

    v_uniform, it_u = policy_evaluation(uniform_policy)
    v_directed, it_d = policy_evaluation(directed_policy)

    print(f"Uniform Policy Value Function (converged in {it_u} iterations):")
    print(np.round(v_uniform, 2))
    print(f"\nDirected Policy Value Function (converged in {it_d} iterations):")
    print(np.round(v_directed, 2))


if __name__ == "__main__":
    main()
