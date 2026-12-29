"""Buttons that combine: run and jump are separate, so the AI can do both at once."""
import os

import numpy as np

from rlhook import RLHook

LENGTH = 60
g = {}


def reset():
    g.update(x=0.0, last=0.0, y=0.0, vy=0.0, pits=np.sort(np.random.choice(np.arange(8, LENGTH - 4, 8), 4, replace=False)))


def over_pit():
    return any(p <= g["x"] < p + 2 for p in g["pits"])


def step(buttons):
    g["x"] = max(0.0, g["x"] + 0.5 * (buttons["right"] - buttons["left"]))
    if buttons["jump"] and g["y"] == 0:
        g["vy"] = 1.0
    g["y"] += g["vy"]
    g["vy"] -= 0.25
    if g["y"] <= 0 and not over_pit():
        g["y"] = g["vy"] = 0.0


def see():
    ahead = [p - g["x"] for p in g["pits"] if p + 2 > g["x"]]
    return [min(ahead, default=20) / 10, g["y"], g["vy"]]


def reward():
    moved, g["last"] = g["x"] - g["last"], g["x"]
    if g["y"] < 0:
        return -3.0
    return 10.0 if g["x"] >= LENGTH else 0.5 * moved - 0.05


ai = RLHook(see, reset, reward, lambda: g["y"] < 0 or g["x"] >= LENGTH, time_limit=300, model_path="platformer")
ai.toggle("left").toggle("right").toggle("jump").on_step(step)

if __name__ == "__main__":
    ai.train(steps=int(os.environ.get("STEPS", 60_000)))
    print("Result:", ai.evaluate(episodes=20))
