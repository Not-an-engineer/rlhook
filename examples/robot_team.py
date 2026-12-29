"""Several robots at once, sharing one brain: each must reach its own flag without bumping."""
import os

import numpy as np

from rlhook import MultiAgent

ROBOTS = ["r1", "r2", "r3"]
pos, flag, last = {}, {}, {}


def far(r):
    return float(np.linalg.norm(flag[r] - pos[r]))


def reset():
    for r in ROBOTS:
        pos[r], flag[r] = np.random.uniform(-5, 5, 2), np.random.uniform(-5, 5, 2)
        last[r] = far(r)


def bumped(r):
    return any(np.linalg.norm(pos[r] - pos[o]) < 0.5 for o in ROBOTS if o != r)


def see(r):
    others = sorted((pos[o] - pos[r] for o in ROBOTS if o != r), key=np.linalg.norm)
    return np.concatenate([flag[r] - pos[r], *others])


def reward(r):
    closer, last[r] = last[r] - far(r), far(r)
    return closer - 1.0 * bumped(r) + 5.0 * (far(r) < 0.5)


def move(actions):
    for r, c in actions.items():
        pos[r] = pos[r] + [c["x"], c["y"]]


team = MultiAgent(ROBOTS, see, reset, reward, lambda r: far(r) < 0.5, time_limit=60, model_path="robots", algorithm="ppo", brain_size=(64, 64))
team.control("x", -0.5, 0.5).control("y", -0.5, 0.5)
team.on_step(move)

if __name__ == "__main__":
    team.train(steps=int(os.environ.get("STEPS", 100_000)))
    for robot, result in team.evaluate(episodes=30).items():
        print(robot, result)
