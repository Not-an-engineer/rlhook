"""Robotics: move a two-joint arm's hand to a random point."""
import math
import os

import numpy as np

from rlhook import RLHook, Shaping

joints = np.zeros(2)
goal = np.zeros(2)


def hand():
    a, b = joints[0], joints.sum()
    return np.array([math.cos(a) + math.cos(b), math.sin(a) + math.sin(b)])


def distance():
    return float(np.linalg.norm(hand() - goal))


def reset():
    joints[:] = np.random.uniform(-math.pi, math.pi, 2)
    angle, reach = np.random.uniform(-math.pi, math.pi), np.random.uniform(0.4, 1.8)
    goal[:] = reach * math.cos(angle), reach * math.sin(angle)


def turn(c):
    joints[0] += c["shoulder"]
    joints[1] += c["elbow"]


ai = RLHook(
    obs_fn=lambda: {"joints": np.concatenate([np.sin(joints), np.cos(joints)]), "to_goal": goal - hand(), "goal": goal},
    reset_fn=reset,
    reward_fn={"closer": Shaping(lambda: -distance(), gamma=1, weight=5), "time": lambda: -0.05, "there": lambda: 5.0 * (distance() < 0.15)},
    done_fn=lambda: distance() < 0.15,
    time_limit=80,
    brain_size=(64, 64),
    model_path="robot_arm",
)
ai.control("shoulder", -0.2, 0.2).control("elbow", -0.2, 0.2)
ai.on_step(turn)

if __name__ == "__main__":
    ai.train(steps=int(os.environ.get("STEPS", 20_000)))
    print("Result:", ai.evaluate(episodes=50))
