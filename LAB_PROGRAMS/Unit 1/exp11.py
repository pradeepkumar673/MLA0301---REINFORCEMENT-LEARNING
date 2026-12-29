# 11. Implement epsilon-greedy and softmax exploration strategies for an AI agent playing a
# simple game (e.g., Tic-Tac-Toe). Compare the performance of these strategies in terms of win
# rates and computational steps in Python.

import random
import time
import numpy as np


class TicTacToe:
    def __init__(self):
        self.reset()

    def reset(self):
        self.board = [" "] * 9
        return self.state()

    def state(self):
        return "".join(self.board)

    def available_actions(self):
        return [i for i, v in enumerate(self.board) if v == " "]

    def winner(self):
        lines = [
            (0, 1, 2), (3, 4, 5), (6, 7, 8),
            (0, 3, 6), (1, 4, 7), (2, 5, 8),
            (0, 4, 8), (2, 4, 6),
        ]
        for a, b, c in lines:
            if self.board[a] != " " and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]
        return None

    def step(self, action, player):
        self.board[action] = player
        w = self.winner()
        if w == player:
            return self.state(), 1.0, True
        if not self.available_actions():
            return self.state(), 0.2, True
        return self.state(), 0.0, False


def choose_epsilon_greedy(q_vals, actions, epsilon=0.2):
    if random.random() < epsilon:
        return random.choice(actions)
    return max(actions, key=lambda a: q_vals.get(a, 0.0))


def choose_softmax(q_vals, actions, temperature=0.5):
    scores = np.array([q_vals.get(a, 0.0) for a in actions], dtype=float)
    scores = (scores - np.max(scores)) / max(temperature, 1e-6)
    probs = np.exp(scores)
    probs /= np.sum(probs)
    return int(np.random.choice(actions, p=probs))


def train_and_evaluate(strategy, episodes=2000):
    env = TicTacToe()
    q_table = {}
    alpha, gamma = 0.2, 0.9
    wins = 0
    total_steps = 0
    start = time.perf_counter()

    for _ in range(episodes):
        state = env.reset()
        done = False
        while not done:
            actions = env.available_actions()
            q_vals = q_table.setdefault(state, {})
            if strategy == "epsilon_greedy":
                action = choose_epsilon_greedy(q_vals, actions)
            else:
                action = choose_softmax(q_vals, actions)

            next_state, reward, done = env.step(action, "X")
            total_steps += 1
            if done:
                if env.winner() == "X":
                    wins += 1
                q_vals[action] = q_vals.get(action, 0.0) + alpha * (reward - q_vals.get(action, 0.0))
                break

            opp_action = random.choice(env.available_actions())
            next_state, opp_reward, done = env.step(opp_action, "O")
            if done and env.winner() == "O":
                reward = -1.0
                next_max = 0.0
            elif done:
                reward = 0.2
                next_max = 0.0
            else:
                next_q = q_table.setdefault(next_state, {})
                next_max = max((next_q.get(a, 0.0) for a in env.available_actions()), default=0.0)

            old = q_vals.get(action, 0.0)
            q_vals[action] = old + alpha * (reward + gamma * next_max - old)
            state = next_state

    elapsed = time.perf_counter() - start
    return wins / episodes * 100, total_steps, elapsed


def main():
    random.seed(42)
    np.random.seed(42)

    print(f"{'Strategy':<18} {'Win Rate':>10} {'Total Steps':>14} {'Time (s)':>10}")
    print("-" * 55)
    for name in ["epsilon_greedy", "softmax"]:
        wr, steps, elapsed = train_and_evaluate(name)
        print(f"{name:<18} {wr:>9.2f}% {steps:>14} {elapsed:>10.3f}")


if __name__ == "__main__":
    main()
