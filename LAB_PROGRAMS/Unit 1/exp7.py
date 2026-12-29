# 7. A delivery robot operates in a warehouse with predefined delivery points. Using Bellman
# equations, compute the state-value function for navigating to each delivery point. Implement
# this in Python and visualize the value function for different policies.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS, COLS = 5, 5
ACTIONS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
DELIVERY_POINTS = {(0, 4): 10.0, (4, 4): 15.0}
OBSTACLES = {(2, 1), (2, 2)}


def transition(state, action):
    if state in DELIVERY_POINTS:
        return state, 0.0
    dr, dc = ACTIONS[action]
    nr, nc = state[0] + dr, state[1] + dc
    if not (0 <= nr < ROWS and 0 <= nc < COLS) or (nr, nc) in OBSTACLES:
        return state, -2.0
    if (nr, nc) in DELIVERY_POINTS:
        return (nr, nc), DELIVERY_POINTS[(nr, nc)]
    return (nr, nc), -0.5


def evaluate_bellman(policy, gamma=0.9, theta=1e-6):
    values = np.zeros((ROWS, COLS))
    while True:
        delta = 0.0
        new_v = values.copy()
        for r in range(ROWS):
            for c in range(COLS):
                state = (r, c)
                if state in OBSTACLES or state in DELIVERY_POINTS:
                    continue
                v = 0.0
                for a, prob in policy[state].items():
                    ns, reward = transition(state, a)
                    v += prob * (reward + gamma * values[ns])
                new_v[state] = v
                delta = max(delta, abs(v - values[state]))
        values = new_v
        if delta < theta:
            break
    return values


def main():
    uniform_policy = {
        (r, c): {a: 0.25 for a in ACTIONS}
        for r in range(ROWS)
        for c in range(COLS)
    }
    east_policy = {
        (r, c): {"R": 0.6, "D": 0.2, "U": 0.15, "L": 0.05}
        for r in range(ROWS)
        for c in range(COLS)
    }

    v_uniform = evaluate_bellman(uniform_policy)
    v_east = evaluate_bellman(east_policy)

    print("Uniform Policy V(s):")
    print(np.round(v_uniform, 2))
    print("\nEast-Biased Policy V(s):")
    print(np.round(v_east, 2))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, vals, title in [
        (axes[0], v_uniform, "Uniform Policy V(s)"),
        (axes[1], v_east, "East-Biased Policy V(s)"),
    ]:
        im = ax.imshow(vals, cmap="viridis")
        ax.set_title(title)
        for r in range(ROWS):
            for c in range(COLS):
                ax.text(c, r, f"{vals[r, c]:.1f}", ha="center", va="center", color="white")
        fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig("exp7_value_functions.png", dpi=150)
    plt.close()
    print("\nSaved visualization to exp7_value_functions.png")


if __name__ == "__main__":
    main()
