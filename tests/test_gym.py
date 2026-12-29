import gymnasium as gym
import numpy as np
import pytest
from games import line, target
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env as sb3_check

from rlhook import RLHook

SMALL = {"n_steps": 32, "batch_size": 32, "n_epochs": 1}


def test_rlhook_is_a_gym_env():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ai in (line(), target()):
            sb3_check(ai)
        check_env(line(), skip_render_check=True)
    PPO("MlpPolicy", line(), n_steps=32, batch_size=32).learn(32)


class Everything(gym.Env):
    """Dict/Tuple actions with every supported space inside."""

    observation_space = spaces.Dict({"n": spaces.Discrete(4), "v": spaces.Box(-1, 1, (3,), np.float64)})

    def __init__(self, space=None):
        self.action_space = space or spaces.Dict({
            "steer": spaces.Box(-2, 2, (2,)), "free": spaces.Box(-np.inf, np.inf, (1,)), "gear": spaces.Discrete(3, start=-1),
            "more": spaces.Tuple([spaces.MultiBinary(2), spaces.MultiDiscrete([2, 4]), spaces.Box(0, 9, (1,), np.int64)]),
        })  # fmt: skip

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.observation_space.sample(), {}

    def step(self, action):
        assert self.action_space.contains(action), action
        self.t += 1
        return self.observation_space.sample(), 1.0, False, self.t >= 10, {}


@pytest.mark.parametrize("space", [
    None, spaces.Discrete(3), spaces.Discrete(3, start=5), spaces.Box(-1, 3, (2,)), spaces.MultiDiscrete([2, 3]), spaces.MultiBinary(3),
    spaces.Tuple([spaces.Discrete(2), spaces.Discrete(3)]), spaces.MultiDiscrete([[2, 3], [4, 5]]), spaces.Dict({"a": spaces.Discrete(2, start=1)}),
])  # fmt: skip
def test_all_action_spaces(space):
    ai = RLHook.from_env(lambda: Everything(space), algorithm="ppo", algorithm_params=SMALL, verbose=0)
    ai.train(steps=32, progress_bar=False)
    assert ai.evaluate(1).mean_reward == 10
    ai.reset()
    assert (space or Everything().action_space).contains(ai.act())


def test_real_envs_by_id():
    ai = RLHook.from_env("CartPole-v1", seed=0, verbose=0, algorithm_params={"n_steps": 512})
    ai.train(steps=12_000, progress_bar=False)
    assert ai.evaluate(5).mean_reward > 100
    ai = RLHook.from_env("Pendulum-v1", verbose=0, frame_stack=2, algorithm_params={"learning_starts": 10, "batch_size": 8})
    assert ai.explain_algorithm().startswith("SAC")
    ai.train(steps=50, progress_bar=False)


def test_env_multicore_and_reward_override():
    ai = RLHook.from_env("CartPole-v1", reward_fn=lambda: 2.0, verbose=0, algorithm_params=SMALL)
    ai.train(steps=128, cores=2, progress_bar=False)
    assert ai.stats.rewards[0] == 2 * ai.stats.lengths[0]


def test_seeded_reset():
    ai = RLHook.from_env("CartPole-v1", verbose=0)
    assert np.array_equal(ai.reset(seed=4)[0], ai.reset(seed=4)[0])


def test_old_style_env():
    class Old:
        action_space = spaces.Discrete(2)

        def reset(self):
            return [0.0]

        def step(self, a):
            return [1.0], 1, True, {}

    ai = RLHook.from_env(Old(), verbose=0)
    ai.check()
    assert ai.observation_space.shape == (1,)


class Walk:
    actions = ["left", "right"]

    def __init__(self):
        self.x = 0

    def observe(self):
        return [self.x]

    def reset(self):
        self.x = 0

    def reward(self):
        return self.x

    def done(self):
        return abs(self.x) > 3

    def left(self):
        self.x -= 1

    def right(self):
        self.x += 1


def test_from_class_multicore():
    ai = RLHook.from_class(Walk, verbose=0, algorithm_params=SMALL)
    ai.train(steps=128, cores=2, progress_bar=False)
    assert ai.act() in ("left", "right")


def test_from_config():
    s, seen = {"x": 0.0}, []
    fns = {
        "see": lambda: [s["x"]], "restart": lambda: s.update(x=0.0), "score": lambda: 1.0, "drive": seen.append,
    }  # fmt: skip
    cfg = {"obs_fn": "see", "reset_fn": "restart", "reward_fn": {"alive": "score"}, "controls": {"steering": [-1, 1], "gas": {"low": 0, "high": 1}},
           "toggles": ["horn"], "on_step": "drive", "time_limit": 5, "verbose": 0}  # fmt: skip
    ai = RLHook.from_config(cfg, fns)
    ai.check()
    assert set(seen[0]) == {"steering", "gas", "horn"}
    with pytest.raises(Exception, match="nope"):
        RLHook.from_config({**cfg, "obs_fn": "nope"}, fns)
    with pytest.raises(Exception, match="bad config"):
        RLHook.from_config({**cfg, "typo": 1}, fns)
