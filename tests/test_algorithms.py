import numpy as np
import pytest
from games import TinyNet, line, nim, target
from stable_baselines3 import PPO

import rlhook
from rlhook import IncompatibleAlgorithmError, RLHook

FAST = {
    "ppo": {"n_steps": 32, "batch_size": 32, "n_epochs": 1}, "a2c": {}, "recurrent_ppo": {"n_steps": 32, "batch_size": 32, "n_epochs": 1},
    "maskable_ppo": {"n_steps": 32, "batch_size": 32, "n_epochs": 1}, "dqn": {"learning_starts": 10},
    "sac": {"learning_starts": 10, "batch_size": 8}, "td3": {"learning_starts": 10, "batch_size": 8},
}  # fmt: skip


@pytest.mark.parametrize("make,algo", [(line, a) for a in ("ppo", "a2c", "dqn")] + [(target, a) for a in ("ppo", "a2c", "sac", "td3")])
@pytest.mark.parametrize("normalize", [False, True])
def test_every_algorithm_trains_saves_loads(make, algo, normalize):
    kw = {"algorithm": algo, "brain_size": (16, 16), "normalize": normalize}
    ai = make(algorithm_params=FAST[algo], **kw)
    ai.train(steps=80, progress_bar=False)
    assert type(ai.model).__name__.lower() == algo
    s = dict(ai.s)
    first = ai.act(execute=False)
    again = make(model_path="rlhook_brain", brain_size=(16, 16), normalize=normalize)  # auto: the file knows
    again.s.update(s)
    assert again.act(execute=False) == (pytest.approx(first) if isinstance(first, dict) else first)
    assert type(again.model) is type(ai.model)
    assert ai.raw_output()
    ai.train(steps=40, resume=True, progress_bar=False)
    assert ai.model.num_timesteps >= 120


def test_selection():
    assert "PPO" in line().explain_algorithm()
    assert target().explain_algorithm().startswith("SAC")
    assert target().explain_algorithm(cores=4).startswith("PPO")
    assert line(memory=True).explain_algorithm().startswith("RECURRENT")
    assert nim().explain_algorithm().startswith("MASKABLE")
    assert nim(algorithm="ppo").explain_algorithm().startswith("MASKABLE")


def test_incompatible():
    with pytest.raises(IncompatibleAlgorithmError, match="SAC can't be used"):
        line(algorithm="sac").train(steps=1)
    with pytest.raises(IncompatibleAlgorithmError, match="DQN can't be used"):
        target(algorithm="dqn").explain_algorithm()
    with pytest.raises(IncompatibleAlgorithmError, match="unknown algorithm"):
        line(algorithm="magic").explain_algorithm()
    with pytest.raises(IncompatibleAlgorithmError, match="memory"):
        target(algorithm="sac", memory=True).explain_algorithm()


class MyPPO(PPO):
    pass


def test_custom_algorithm_class_and_name():
    ai = line(algorithm=MyPPO, algorithm_params=FAST["ppo"])
    ai.train(steps=32, progress_bar=False)
    assert isinstance(line(algorithm=MyPPO).load().model, MyPPO)
    with pytest.raises(rlhook.ModelMismatchError, match="register_algorithm"):
        line().load()
    rlhook.register_algorithm("mine", MyPPO, ["discrete"])
    try:
        line(algorithm="mine", algorithm_params=FAST["ppo"]).train(steps=32, progress_bar=False)
        assert isinstance(line().load().model, MyPPO)
        with pytest.raises(IncompatibleAlgorithmError):
            target(algorithm="mine").explain_algorithm()
    finally:
        rlhook.ALGORITHMS.pop("mine")
        rlhook.algorithms._BY_CLASS.clear()


def test_network_options():
    import torch

    ai = line(brain_size=(12, 7), activation="elu", algorithm_params=FAST["ppo"])
    ai.train(steps=32, progress_bar=False)
    assert ai.model.policy.net_arch == [12, 7]
    assert any(isinstance(m, torch.nn.ELU) for m in ai.model.policy.modules())
    ai = line(features_extractor=TinyNet, features_params={"size": 5}, algorithm_params=FAST["ppo"])
    ai.train(steps=32, progress_bar=False)
    assert ai.model.policy.features_dim == 5
    ai = line(policy_params={"net_arch": {"pi": [4], "vf": [9]}}, algorithm_params=FAST["ppo"])
    ai.train(steps=32, progress_bar=False)
    assert ai.inspect_model()["parameters"] == (1 * 4 + 4 + 4 * 2 + 2) + (1 * 9 + 9 + 9 + 1)
    with pytest.raises(ValueError, match="activation"):
        line(activation="zap").train(steps=1)


def test_normalize_learns_statistics():
    ai = line(obs=lambda: [1000.0 + np.random.rand(), -5.0], normalize=True, algorithm_params=FAST["ppo"])
    ai.train(steps=200, progress_bar=False)
    norm = next(m for m in ai.model.policy.modules() if isinstance(m, rlhook.networks.RunningNorm))
    assert norm.running_mean.tolist() == pytest.approx([1000.5, -5], abs=0.2)


def test_memory_solves_a_memory_task():
    """The answer is shown only on the first step, and needed on the third."""
    s = {}

    def reset():
        s.update(t=0, cue=int(np.random.randint(2)), hit=0.0)

    def press(x):
        s["t"] += 1
        s["hit"] = float(x == s["cue"]) if s["t"] == 3 else 0.0

    ai = RLHook(lambda: [s["cue"] * 2 - 1, 1] if s["t"] == 0 else [0, 0], reset, lambda: s["hit"], lambda: s["t"] >= 3,
                memory=True, verbose=0, seed=1, brain_size=(32,), algorithm_params={"n_steps": 256, "batch_size": 256, "n_epochs": 20, "learning_rate": 3e-3})  # fmt: skip
    ai.choice("x", 2, press)
    ai.train(steps=8000, progress_bar=False)
    assert ai.evaluate(40).mean_reward > 0.9


def test_buffer_sizes_stay_reasonable():
    from rlhook.algorithms import ALGORITHMS, default_params

    big = default_params(ALGORITHMS["sac"], space=target().action_space, obs_bytes=84 * 84 * 12, steps=10**6, envs=1)
    assert big["buffer_size"] * 84 * 84 * 12 * 2 <= 1e9
