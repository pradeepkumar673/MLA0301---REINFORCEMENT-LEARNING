import numpy as np

ACTIONS = ["Up", "Down", "Left", "Right", "Wait"]
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]


class WarehouseEnv:
    def __init__(self):
        self.rows = 10
        self.cols = 10
        self.start = (0, 0)
        self.goods = (2, 1)
        self.destination = (6, 6)
        self.charger = (4, 4)
        self.max_battery = 30
        self.low_battery_threshold = 8

        self.walls = {
            (0, 4), (1, 4), (2, 4),
            (5, 0), (5, 1),
            (7, 3), (7, 4), (7, 5),
            (3, 8), (4, 8), (5, 8),
        }
        self.shelves = {
            (1, 2), (2, 2),
            (3, 2), (3, 3),
            (1, 6), (2, 6), (3, 6),
            (5, 6), (5, 7),
            (8, 1), (8, 2),
            (8, 7), (8, 8),
        }
        self.restricted = {
            (4, 1), (4, 2),
            (2, 7), (2, 8),
            (6, 2), (6, 3),
            (7, 7), (7, 8),
        }

        self.reset()

    def reset(self):
        self.pos = self.start
        self.has_goods = 0
        self.battery = self.max_battery
        return self.get_state()

    def get_state(self):
        low_bat = 1 if self.battery <= self.low_battery_threshold else 0
        return (self.pos[0], self.pos[1], self.has_goods, low_bat)

    def state_to_index(self, state):
        r, c, g, b = state
        return ((r * self.cols + c) * 2 + g) * 2 + b

    @property
    def num_states(self):
        return self.rows * self.cols * 2 * 2

    @property
    def num_actions(self):
        return len(ACTIONS)

    def step(self, action):
        dr, dc = MOVES[action]
        r, c = self.pos
        nr, nc = r + dr, c + dc
        reward = -2 if action == 4 else -1
        done = False

        if not (0 <= nr < self.rows and 0 <= nc < self.cols):
            reward += -50
        elif (nr, nc) in self.walls or (nr, nc) in self.shelves:
            reward += -50
        else:
            self.pos = (nr, nc)
            if self.pos in self.restricted:
                reward += -20

        self.battery = max(0, self.battery - 1)
        if self.pos == self.charger:
            self.battery = self.max_battery
        elif self.battery <= self.low_battery_threshold:
            reward += -5

        if self.pos == self.goods:
            self.has_goods = 1

        if self.pos == self.destination and self.has_goods == 1:
            reward += 100
            done = True

        return self.get_state(), reward, done
