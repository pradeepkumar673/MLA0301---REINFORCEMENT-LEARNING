# 20. In an inventory management system, use Bellman’s equation to find the optimal policy for
# ordering stock. Implement this in Python and demonstrate how the optimal policy minimizes costs

import numpy as np


def main():
    max_stock = 10
    order_cost = 2.0
    holding_cost = 1.0
    shortage_cost = 5.0
    demand_values = [0, 1, 2, 3, 4]
    demand_probs = [0.1, 0.25, 0.35, 0.2, 0.1]
    gamma = 0.9
    theta = 1e-6

    values = np.zeros(max_stock + 1)
    policy = np.zeros(max_stock + 1, dtype=int)

    while True:
        delta = 0.0
        for s in range(max_stock + 1):
            action_values = []
            max_order = max_stock - s
            for a in range(max_order + 1):
                inv = s + a
                expected_val = 0.0
                for d, p in zip(demand_values, demand_probs):
                    next_s = max(0, inv - d)
                    shortage = max(0, d - inv)
                    cost = order_cost * a + holding_cost * next_s + shortage_cost * shortage
                    reward = -cost
                    expected_val += p * (reward + gamma * values[next_s])
                action_values.append(expected_val)
            best_a = int(np.argmax(action_values))
            best_v = action_values[best_a]
            delta = max(delta, abs(best_v - values[s]))
            values[s] = best_v
            policy[s] = best_a
        if delta < theta:
            break

    print("Optimal Inventory Ordering Policy (Bellman Equation)\n")
    print(f"{'Stock Level':>12} {'Order Qty':>12} {'Expected Value':>16}")
    print("-" * 44)
    for s in range(max_stock + 1):
        print(f"{s:>12} {policy[s]:>12} {values[s]:>16.2f}")


if __name__ == "__main__":
    main()
