"""A camera picture plus numbers, in one observation: catch the falling ball."""
import os

import numpy as np

from rlhook import RLHook

SIZE = 24


class Catch:
    actions = ["left", "stay", "right"]

    def __init__(self):
        self.reset()

    def reset(self):
        self.ball, self.height, self.paddle = np.random.randint(SIZE), 0, SIZE // 2

    def observe(self):
        picture = np.zeros((SIZE, SIZE, 3), np.uint8)
        picture[min(self.height, SIZE - 1), self.ball] = (255, 80, 80)
        picture[-1, max(0, self.paddle - 2) : self.paddle + 3] = (80, 255, 80)
        return {"camera": picture, "paddle": self.paddle / SIZE, "time_left": 1 - self.height / SIZE}

    def fall(self, step):
        self.paddle = int(np.clip(self.paddle + step, 0, SIZE - 1))
        self.height += 1

    def left(self):
        self.fall(-1)

    def stay(self):
        self.fall(0)

    def right(self):
        self.fall(1)

    def done(self):
        return self.height >= SIZE - 1

    def reward(self):
        return (1.0 if abs(self.ball - self.paddle) <= 2 else -1.0) if self.done() else 0.0


ai = RLHook.from_class(Catch, model_path="catch")

if __name__ == "__main__":
    ai.train(steps=int(os.environ.get("STEPS", 60_000)), cores=int(os.environ.get("CORES", 4)))
    print("Result:", ai.evaluate(episodes=50))
