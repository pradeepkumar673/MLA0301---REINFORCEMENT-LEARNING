# 5. In a taxi dispatching system, define an MDP where states are locations, actions are move
# directions, and rewards are based on reaching pick-up points quickly. Write a Python program to
# use value iteration to find the optimal dispatch policy.

import numpy as np

ROWS, COLS = 5, 5
ACTIONS = ["U", "D", "L", "R"]
MOVES = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
ROAD_BLOCKS = {(1, 1), (3, 3)}
PICKUP_POINT = (4, 4)


def transition(state, action):
    if state == PICKUP_POINT:
        return state, 0.0
    dr, dc = MOVES[action]
    nr, nc = state[0] + dr, state[1] + dc
    if not (0 <= nr < ROWS and 0 <= nc < COLS) or (nr, nc) in ROAD_BLOCKS:
        return state, -3.0
    if (nr, nc) == PICKUP_POINT:
        return (nr, nc), 15.0
    return (nr, nc), -1.0


def value_iteration(gamma=0.9, theta=1e-6):
    values = np.zeros((ROWS, COLS))
    iterations = 0
    while True:
        delta = 0.0
        new_values = values.copy()
        for r in range(ROWS):
            for c in range(COLS):
                state = (r, c)
                if state in ROAD_BLOCKS or state == PICKUP_POINT:
                    continue
                q_vals = []
                for a in ACTIONS:
                    ns, reward = transition(state, a)
                    q_vals.append(reward + gamma * values[ns])
                best_v = max(q_vals)
                delta = max(delta, abs(best_v - values[state]))
                new_values[state] = best_v
        values = new_values
        iterations += 1
        if delta < theta:
            break

    policy = {}
    for r in range(ROWS):
        for c in range(COLS):
            state = (r, c)
            if state in ROAD_BLOCKS:
                policy[state] = "X"
            elif state == PICKUP_POINT:
                policy[state] = "P"
            else:
                policy[state] = max(
                    ACTIONS,
                    key=lambda a: (
                        transition(state, a)[1]
                        + gamma * values[transition(state, a)[0]]
                    ),
                )
    return values, policy, iterations


def main():
    values, policy, iters = value_iteration()
    print(f"Value Iteration converged in {iters} iterations.\n")
    print("Optimal State Values:")
    print(np.round(values, 2))
    print("\nOptimal Dispatch Policy:")
    for r in range(ROWS):
        print(" ".join(f"{policy[(r, c)]:>3}" for c in range(COLS)))


if __name__ == "__main__":
    main()
