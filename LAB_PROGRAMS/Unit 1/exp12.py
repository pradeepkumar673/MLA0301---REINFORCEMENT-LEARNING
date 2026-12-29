# 12. A robot navigates a grid to perform tasks. Use Bellman’s optimality equation to compute the
# optimal state-value function for the robot’s navigation tasks. Implement this in Python and
# demonstrate the optimal path.

import numpy as np

ROWS, COLS = 5, 5
ACTIONS = ["U", "D", "L", "R"]
MOVES = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
OBSTACLES = {(1, 1), (1, 3), (3, 1), (3, 2)}
START = (0, 0)
GOAL = (4, 4)


def transition(state, action):
    if state == GOAL:
        return state, 0.0
    dr, dc = MOVES[action]
    nr, nc = state[0] + dr, state[1] + dc
    if not (0 <= nr < ROWS and 0 <= nc < COLS) or (nr, nc) in OBSTACLES:
        return state, -3.0
    if (nr, nc) == GOAL:
        return (nr, nc), 20.0
    return (nr, nc), -1.0


def bellman_optimality(gamma=0.9, theta=1e-6):
    values = np.zeros((ROWS, COLS))
    while True:
        delta = 0.0
        new_values = values.copy()
        for r in range(ROWS):
            for c in range(COLS):
                state = (r, c)
                if state in OBSTACLES or state == GOAL:
                    continue
                best = max(
                    transition(state, a)[1] + gamma * values[transition(state, a)[0]]
                    for a in ACTIONS
                )
                delta = max(delta, abs(best - values[state]))
                new_values[state] = best
        values = new_values
        if delta < theta:
            break

    policy = {}
    for r in range(ROWS):
        for c in range(COLS):
            state = (r, c)
            if state in OBSTACLES or state == GOAL:
                continue
            policy[state] = max(
                ACTIONS,
                key=lambda a: transition(state, a)[1] + gamma * values[transition(state, a)[0]],
            )
    return values, policy


def main():
    values, policy = bellman_optimality()
    print("Optimal State-Value Function V*(s):")
    print(np.round(values, 2))

    path = [START]
    curr = START
    for _ in range(30):
        if curr == GOAL:
            break
        curr, _ = transition(curr, policy[curr])
        path.append(curr)

    print(f"\nOptimal Path from {START} to {GOAL} ({len(path) - 1} steps):")
    print(" -> ".join(str(p) for p in path))


if __name__ == "__main__":
    main()
