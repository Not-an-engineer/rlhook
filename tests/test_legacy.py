"""Code and brains written for RLHook 0.2.2 keep working."""
import os
import shutil

import numpy as np
import pytest
from games import line

import rlhook
from rlhook import EasyTrainer, RLHook

BRAIN = os.path.join(os.path.dirname(__file__), "data", "legacy_brain.zip")


def legacy(**kw):
    if int(np.__version__.split(".")[0]) < 2:
        pytest.skip("the stored brain was saved with NumPy 2, which NumPy 1 can't read")
    return line(brain_size=(16, 16), model_path="legacy_brain", **kw)


def test_old_brain_plays():
    shutil.copy(BRAIN, "legacy_brain.zip")
    ai = legacy()
    assert ai.act() in ("Left", "Right")
    assert ai.evaluate(3).mean_reward > 9


def test_old_brain_resumes():
    shutil.copy(BRAIN, "legacy_brain.zip")
    ai = legacy()
    ai.train(steps=100, resume=True)
    assert ai.model.num_timesteps > 6000
    assert ai.model.policy.net_arch == [16, 16]


def test_old_positional_and_names():
    assert EasyTrainer is RLHook
    ai = RLHook(lambda: 1, lambda: None, lambda: 1, lambda: True, "cpu", (8, 8), 1e-3, "x", None)
    assert (ai.device, ai.brain_size, ai.learning_rate, ai.model_path) == ("cpu", [8, 8], 1e-3, "x")
    assert ai.action("A", lambda: None) is ai
    ai.check()
    assert ai.observation_space.shape == (1,)
    assert ai.action_space.n == 1
    assert ai.policy_type == "MlpPolicy"


def test_old_spaces_are_identical():
    """The space is part of a saved brain, so it must not drift."""
    for value, shape in ((3, (1,)), ([1, 2], (2,)), (np.zeros((4, 5), np.uint8), (4, 5)), ([True, False], (2,))):
        ai = line(obs=lambda v=value: v)
        box = ai.observation_space
        assert box.shape == shape and box.dtype == np.float32 and np.isinf(box.low).all()


def test_call_order_is_unchanged():
    log = []
    ai = RLHook(lambda: log.append("obs") or [0], lambda: log.append("reset"), lambda: log.append("reward") or 0.0, lambda: log.append("done") or False)
    ai.action("a", lambda: log.append("act"))
    ai.reset()
    log.clear()
    ai.step(0)
    assert log == ["act", "obs", "reward", "done"]


def test_act_without_executing():
    shutil.copy(BRAIN, "legacy_brain.zip")
    ai = legacy()
    assert ai.act(execute=False) == "Right"
    assert ai.s["pos"] == 5
    ai.act()
    assert ai.s["pos"] == 6


def test_watch_and_render():
    shutil.copy(BRAIN, "legacy_brain.zip")
    frames = []
    legacy().watch(render_fn=lambda: frames.append(1), episodes=2)
    assert len(frames) == 10


def test_checkpoint_names():
    ai = line(model_path="b")
    ai.train(steps=2048, save_every=1000, progress_bar=False)
    assert sorted(os.listdir("checkpoints")) == ["b_1000_steps.zip", "b_2000_steps.zip"]
    ai.train(steps=2048, save_every=1000, resume=True, progress_bar=False)
    assert "b_4048_steps.zip" in os.listdir("checkpoints")  # numbering continues


def test_cuda_without_gpu_falls_back():
    import torch

    if torch.cuda.is_available():
        assert line(device="cuda").device == "cuda"
    else:
        with pytest.warns(rlhook.RLHookWarning):
            assert line(device="cuda").device == "cpu"
