"""Numerical optimization: learn to walk downhill on bowls it has never seen."""
import os

import numpy as np

from rlhook import RLHook

s = {}


def bowl(p):
    return float(((p - s["center"]) ** 2 * s["steep"]).sum())


def reset():
    s.update(center=np.random.uniform(-2, 2, 2), steep=np.random.uniform(0.5, 2, 2), p=np.zeros(2))


def slope():
    return 2 * s["steep"] * (s["p"] - s["center"])


ai = RLHook(slope, reset, lambda: -bowl(s["p"]), time_limit=15, brain_size=(64, 64), model_path="optimizer")
ai.control("dx", -1, 1).control("dy", -1, 1)
ai.on_step(lambda c: s.update(p=s["p"] + [c["dx"], c["dy"]]))

if __name__ == "__main__":
    ai.train(steps=int(os.environ.get("STEPS", 6_000)))
    print("Result:", ai.evaluate(episodes=50))
