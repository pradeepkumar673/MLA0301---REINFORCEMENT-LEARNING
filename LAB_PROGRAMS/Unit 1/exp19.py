# 19. Explain the relationship between policy and value functions using a practical gridworld
# example. Implement this relationship in Python and visualize how different policies affect the
# value function.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS, COLS = 4, 4
ACTIONS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
GOAL = (3, 3)


def step(state, action):
    if state == GOAL:
        return state, 0.0
    dr, dc = ACTIONS[action]
    nr = min(max(state[0] + dr, 0), ROWS - 1)
    nc = min(max(state[1] + dc, 0), COLS - 1)
    ns = (nr, nc)
    return ns, (10.0 if ns == GOAL else -1.0)


def evaluate(policy, gamma=0.9, theta=1e-6):
    v = np.zeros((ROWS, COLS))
    while True:
        delta = 0.0
        new_v = v.copy()
        for r in range(ROWS):
            for c in range(COLS):
                s = (r, c)
                if s == GOAL:
                    continue
                val = sum(
                    prob * (step(s, a)[1] + gamma * v[step(s, a)[0]])
                    for a, prob in policy[s].items()
                )
                delta = max(delta, abs(val - v[s]))
                new_v[s] = val
        v = new_v
        if delta < theta:
            break
    return v


def main():
    random_policy = {
        (r, c): {a: 0.25 for a in ACTIONS}
        for r in range(ROWS)
        for c in range(COLS)
    }
    goal_policy = {
        (r, c): {"R": 0.5, "D": 0.5} if r < 3 and c < 3 else ({"R": 1.0} if r == 3 else {"D": 1.0})
        for r in range(ROWS)
        for c in range(COLS)
    }
    poor_policy = {
        (r, c): {"U": 0.45, "L": 0.45, "D": 0.05, "R": 0.05}
        for r in range(ROWS)
        for c in range(COLS)
    }

    results = [
        ("Random Policy", evaluate(random_policy)),
        ("Goal-Directed Policy", evaluate(goal_policy)),
        ("Away-From-Goal Policy", evaluate(poor_policy)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (title, vals) in zip(axes, results):
        print(f"{title} V(s):")
        print(np.round(vals, 2), "\n")
        im = ax.imshow(vals, cmap="coolwarm")
        ax.set_title(title)
        for r in range(ROWS):
            for c in range(COLS):
                ax.text(c, r, f"{vals[r, c]:.1f}", ha="center", va="center", color="black")
        fig.colorbar(im, ax=ax, shrink=0.75)

    plt.tight_layout()
    plt.savefig("exp19_policy_vs_value.png", dpi=150)
    plt.close()
    print("Saved visualization to exp19_policy_vs_value.png")


if __name__ == "__main__":
    main()
