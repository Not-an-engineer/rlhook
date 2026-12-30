"""An exported brain plays exactly like the real one, without PyTorch."""
import importlib.util
import os
import subprocess
import sys

import games
import gymnasium as gym
import numpy as np
import pytest
import torch

import rlhook
from rlhook import RLHook, RLHookError

PPO = {"n_steps": 64, "batch_size": 32}
OFF = {"learning_starts": 20, "batch_size": 16, "buffer_size": 1000}


def brain_from(ai, name="brain_out"):
    files = ai.export(name)
    assert [os.path.exists(f) for f in files] == [True] * len(files)
    spec = importlib.util.spec_from_file_location(name, files[1])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Brain()


def same(a, b):
    if isinstance(a, dict):
        assert list(a) == list(b)
        for k in a:
            assert type(b[k]) is type(a[k]) and (b[k] == pytest.approx(a[k], abs=2e-3) if isinstance(a[k], float) else a[k] == b[k])
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and np.allclose(a, b, atol=2e-3)
    else:
        assert a == b


def compare(ai, see, steps=60, legal=None):
    """Play random situations through both, in the same order."""
    ai.train(steps=128, progress_bar=False, save_every=None)
    if hasattr(ai.model.policy, "action_net") and ai._scheme.space.__class__.__name__ != "Box":
        torch.manual_seed(5)  # strong opinions, so that different situations get different moves
        ai.model.policy.action_net.weight.data.normal_(0, 3)
        ai.model.policy.action_net.bias.data.zero_()
    brain = brain_from(ai)
    seen = set()
    for i in range(steps):
        if i % 20 == 0:
            ai.begin_episode()
            brain.begin_episode()
        obs = see()
        ai.obs_fn = lambda obs=obs: obs
        moves = legal() if legal else None
        if legal:
            ai.legal_fn = lambda moves=moves: moves
        a = ai.act(execute=False)
        if ai.frame_stack == 1 and not legal and ai.algorithm in ("ppo", "a2c"):  # the network's own numbers too, not just the winner
            with torch.no_grad():
                seen_now = ai.model.policy.obs_to_tensor(ai._pipe.encode(obs))[0]
                pi = ai.model.policy.mlp_extractor.forward_actor(ai.model.policy.extract_features(seen_now, ai.model.policy.pi_features_extractor))
                assert np.allclose(ai.model.policy.action_net(pi)[0].cpu().numpy(), brain.output(obs), rtol=0.01, atol=0.03)
        same(a, brain.act(obs, moves) if legal else brain.act(obs))
        seen.add(str(a))
    return seen


def make(see, algorithm="ppo", **kw):
    params = PPO if algorithm in ("ppo", "auto") else {} if algorithm == "a2c" else OFF
    return RLHook(see, lambda: None, lambda: float(np.random.rand()), lambda: False,
                  **{"time_limit": 9, "verbose": 0, "algorithm": algorithm, "algorithm_params": params, "brain_size": (16, 16), "seed": 1, **kw})  # fmt: skip


rng = np.random.default_rng(0)
numbers = lambda: rng.normal(size=6) * 3


@pytest.mark.parametrize("kw", [{}, {"activation": "relu"}, {"activation": "elu"}, {"activation": "gelu"}, {"activation": "silu"}, {"activation": "leaky_relu"},
                                {"normalize": True}, {"frame_stack": 3}, {"action_repeat": 3}, {"algorithm": "a2c"}, {"algorithm": "dqn"}])  # fmt: skip
def test_numbers_and_actions(kw):
    ai = make(numbers, **kw)
    for name in ("Left", "Right", "Jump"):
        ai.action(name)
    assert len(compare(ai, numbers)) > 1


@pytest.mark.parametrize("algorithm", ["ppo", "a2c", "sac", "td3"])
def test_controls(algorithm):
    ai = make(numbers, algorithm)
    ai.control("steer").control("gas", 0, 10, every=3).control("far", None, None, scale=5).control("up", 2, None).control("down", None, 2)
    ai.toggle("horn").choice("gear", ["R", "N", 1, (2, 3)])
    compare(ai, numbers)


def test_choices_and_toggles():
    compare(make(numbers).choice("a", 5).choice("b", ["x", "y"]).toggle("c"), numbers)
    compare(make(numbers).toggle("a").toggle("b"), numbers)
    compare(make(numbers).choice("only", ["x", "y", "z"]), numbers)


def test_legal_moves():
    ai = make(numbers, legal_fn=lambda: ["Left"]).action("Left").action("Right").action("Jump")
    compare(ai, numbers, legal=lambda: list(rng.permutation(["Left", "Right", "Jump"])[: rng.integers(1, 4)]))
    with pytest.raises(ValueError, match="legal"):
        brain_from(ai).act(numbers())


def pixels(*shape):
    return lambda: rng.integers(0, 256, shape, dtype=np.uint8)


@pytest.mark.parametrize("see,kw", [
    (pixels(48, 48, 3), {}),
    (pixels(20, 24, 3), {}),
    (pixels(12, 12, 3), {"frame_stack": 2}),
    (pixels(90, 70, 3), {"image_size": 40, "grayscale": True}),
    (pixels(30, 30, 3), {"image_size": (44, 50)}),
    (pixels(3, 40, 40), {}),
    (lambda: rng.random((40, 40)), {"observation": rlhook.Image()}),
    (pixels(3, 24, 24, 3), {"observation": rlhook.Video(size=16, grayscale=True)}),
    (lambda: rng.integers(-1, 2, (6, 7)), {"observation": rlhook.Grid()}),
    (lambda: rng.random((8, 8, 5)).astype(np.float32), {}),
    (lambda: rng.normal(size=1000), {"observation": rlhook.Audio()}),
    (lambda: rng.integers(-3000, 3000, (800, 2)).astype(np.int16), {"observation": rlhook.Audio(bins=16)}),
    (lambda: [rng.random() * 100, 5], {"observation": rlhook.Numbers(low=0, high=[100, 10])}),
    (lambda: 3.0 * rng.random(), {}),
    (lambda: {"speed": rng.random(), "map": rng.random((3, 9, 9)), "cam": pixels(16, 16, 3)(), "in": {"b": [1, 2, rng.random()]}}, {"normalize": True}),
    (lambda: {"b": rng.random(3), "a": rng.random()}, {}),
])  # fmt: skip
def test_every_kind_of_observation(see, kw):
    compare(make(see, **kw).action("Left").action("Right"), see, steps=25)


@pytest.mark.parametrize("env", ["CartPole-v1", "Pendulum-v1", "Taxi-v3", "Taxi-v4"])
def test_gym(env):
    if env not in gym.registry or (env == "Taxi-v3" and "Taxi-v4" in gym.registry):
        pytest.skip("not in this Gymnasium")
    ai = RLHook.from_env(env, verbose=0, algorithm="ppo", algorithm_params=PPO, legal_fn=None)
    ai.train(steps=64)
    brain = brain_from(ai)
    ai.reset_fn()
    for _ in range(20):
        same(ai.act(execute=False), brain.act(ai.obs_fn()))
        ai.act()


def test_two_players():
    ai = games.nim(self_play="separate", algorithm_params=PPO, brain_size=(8,))
    ai.train(steps=128)
    files = ai.export("nim_brain")
    assert files == ["nim_brain_player0.npz", "nim_brain_player0.py", "nim_brain_player1.npz", "nim_brain_player1.py"]


def test_needs_nothing_but_numpy():
    ai = games.line(algorithm_params=PPO)
    ai.train(steps=64)
    ai.export("share/my_brain")
    ai.s["pos"] = 7
    code = ("import sys; sys.path.insert(0, 'share')\nfrom my_brain import Brain\nprint(Brain().act([7]))\n"
            "bad = {'torch', 'gymnasium', 'stable_baselines3', 'rlhook', 'cloudpickle'} & set(sys.modules)\nassert not bad, bad")  # fmt: skip
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == ai.act(execute=False), out.stderr
    assert os.path.getsize("share/my_brain.npz") < 700_000


def test_clear_errors():
    ai = games.line(algorithm_params=PPO, memory=True)
    ai.train(steps=64)
    with pytest.raises(RLHookError, match="memory"):
        ai.export("x")
    ai = games.line(algorithm_params=PPO, features_extractor=games.TinyNet)
    ai.train(steps=64)
    with pytest.raises(RLHookError, match="features extractor"):
        ai.export("x")
    with pytest.raises(RLHookError, match="my_brain"):
        ai.export("my-brain!")
    with open("game.py", "w") as f:
        f.write("print('my game')")
    ai = games.line(algorithm_params=PPO, model_path="b2")
    ai.train(steps=64)
    with pytest.raises(RLHookError, match="already exists"):
        ai.export("game.py")
    brain = brain_from(ai)
    with pytest.raises(ValueError, match="shape"):
        brain.act([1, 2])
