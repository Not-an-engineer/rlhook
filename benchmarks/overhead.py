"""How much slower is RLHook than a hand-written Gymnasium environment?"""
import time

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from rlhook import RLHook


class ByHand(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (4,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.x = 0
        return np.array([self.x, 1, 2, 3], np.float32), {}

    def step(self, a):
        self.x += 2 * int(a) - 1
        return np.array([self.x, 1, 2, 3], np.float32), float(self.x), abs(self.x) > 20, False, {}


def hooked():
    s = {"x": 0}

    def move(d):
        s["x"] += d

    ai = RLHook(lambda: [s["x"], 1, 2, 3], lambda: s.update(x=0), lambda: float(s["x"]), lambda: abs(s["x"]) > 20, verbose=0)
    return ai.action("L", lambda: move(-1)).action("R", lambda: move(1))


def rate(env, n=100_000):
    env.reset(seed=0)
    actions = np.random.default_rng(0).integers(0, 2, n)
    start = time.perf_counter()
    for a in actions:
        if env.step(a)[2]:
            env.reset()
    return n / (time.perf_counter() - start)


def train(env, n=20_480):
    model = PPO("MlpPolicy", env, device="cpu", policy_kwargs={"net_arch": [256, 256]}, seed=0)
    model.learn(2048)
    start = time.perf_counter()
    model.learn(n)
    return n / (time.perf_counter() - start)


if __name__ == "__main__":
    for name, fn in (("game steps/s", rate), ("PPO training steps/s", train)):
        a, b = fn(ByHand()), fn(hooked())
        print(f"{name}: by hand {a:,.0f}, RLHook {b:,.0f} ({b / a:.0%})")
