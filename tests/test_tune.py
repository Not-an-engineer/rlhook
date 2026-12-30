import json
import os
import time

import games
import pytest

import rlhook
from rlhook import RLHook, RLHookError


def test_tune_finds_something_better_than_bad_settings():
    ai = games.line(seed=3, model_path="mine", algorithm_params={"clip_range": 0.2})
    ai.train(steps=64)
    mine, size = ai.model, os.path.getmtime("mine.zip")
    ai.learning_rate = 1e-9  # hopeless, but not asked for, so tune may change it
    start = time.time()
    found = ai.tune(minutes=0.4, tries=6)
    assert time.time() - start < 60
    assert found.settings and found.score > found.baseline and "learning_rate" in str(found) and "Best:" in str(found)
    assert ai.learning_rate == found.settings["learning_rate"] and ai.algorithm_params["clip_range"] == 0.2
    assert ai.algorithm_params["n_steps"] == found.settings["n_steps"]
    assert ai.model is mine and os.path.getmtime("mine.zip") == size  # untouched
    tuned = games.line(model_path="mine").load("mine_tuned")
    assert tuned.evaluate(10).mean_reward == pytest.approx(found.score, abs=0.5)
    with open("mine_tuned.json") as f:
        assert json.load(f)["rlhook_tuned"] == found.settings
    again = eval(f"games.line({found.code()})", {"games": games})
    assert again.learning_rate == ai.learning_rate
    ai.train(steps=512)


def test_tune_leaves_your_choices_alone():
    ai = games.line(learning_rate=5e-4, algorithm_params={"gamma": 0.9, "n_steps": 128, "batch_size": 64})
    found = ai.tune(minutes=0.05, tries=4)
    assert all(not {"learning_rate", "gamma", "n_steps", "batch_size"} & set(t.settings) for t in found.trials)
    assert ai.learning_rate == 5e-4 and any(not t.settings for t in found.trials)


@pytest.mark.parametrize("algorithm", ["a2c", "dqn"])
def test_tune_other_algorithms(algorithm):
    assert len(games.line(algorithm=algorithm).tune(minutes=0.05, tries=3).trials) == 3


def make():
    return games.line()


def test_tune_on_cores_and_continuous():
    assert RLHook.parallel(make).tune(minutes=0.1, tries=2, cores=2).trials
    assert games.target().tune(minutes=0.1, tries=2).trials  # SAC


def test_tune_errors():
    with pytest.raises(RLHookError, match="self_play"):
        games.nim().tune()
    with pytest.raises(RLHookError, match="parallel"):
        games.line().tune(cores=2)
    with pytest.raises(RLHookError, match="minutes"):
        games.line().tune(minutes=0)
    assert rlhook.tuning
