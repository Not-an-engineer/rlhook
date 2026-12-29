import csv
import gc
import json
import os
import threading
import warnings

import numpy as np
import pytest
from games import line, target

import rlhook
from rlhook import RewardError, RLHook, RLHookError, Shaping

SMALL = {"n_steps": 32, "batch_size": 32, "n_epochs": 1}


def test_learns_the_readme_game():
    ai = line(seed=0)
    ai.train(steps=8000, progress_bar=False)
    assert ai.evaluate(5).mean_reward == pytest.approx(9.6)
    assert ai.stats.episodes > 100 and ai.stats.updates


def test_learns_continuous():
    ai = target(seed=0, brain_size=(32, 32))
    ai.train(steps=3000, progress_bar=False)
    np.random.seed(0)
    assert ai.evaluate(20).mean_reward > -2.5


def test_seed_repeats():
    out = []
    for _ in range(2):
        ai = line(seed=3, algorithm_params=SMALL)
        ai.train(steps=64, progress_bar=False)
        out.append(ai.raw_output()["value"])
    assert out[0] == out[1]


def make_line():
    return line(brain_size=(8, 8), algorithm_params=SMALL)


def test_multicore_twice_and_best():
    ai = RLHook.parallel(make_line, model_path="par", time_limit=30)
    ai.train(steps=128, cores=2, progress_bar=False, eval_every=64)
    assert ai.stats.evaluations and os.path.exists("par_best.zip")
    ai.train(steps=128, cores=2, resume=True, progress_bar=False)
    assert ai.model.num_timesteps >= 256
    assert ai.stats.episodes > 0


def broken():
    n = {"i": 0}

    def reward():
        n["i"] += 1
        if n["i"] > 10:
            raise RuntimeError("boom")
        return 0.0

    return RLHook(lambda: [0], lambda: None, reward, lambda: False, verbose=0).action("a")


def test_worker_crash_is_explained():
    with pytest.raises(RLHookError, match="worker process crashed"):
        RLHook.parallel(broken).train(steps=100, cores=2, progress_bar=False)


def test_cores_needs_parallel():
    with pytest.raises(ValueError, match="parallel"):
        line().train(steps=1, cores=2)


def test_stop_episodes_and_conditions():
    ai = line(algorithm_params=SMALL)
    assert ai.train(episodes=7, progress_bar=False).episodes == 7
    ai.train(steps=100_000, stop_when=lambda h: h.stats.total_steps >= 50, progress_bar=False)
    assert ai.stats.total_steps == 50


def test_pause_and_stop_from_thread():
    ai = line(algorithm_params=SMALL)
    seen = {}

    def control():
        while ai.stats.total_steps < 20:
            pass
        ai.pause()
        threading.Event().wait(0.3)
        a = ai.stats.total_steps
        threading.Event().wait(0.3)
        seen["paused"] = a == ai.stats.total_steps
        ai.unpause()
        ai.stop()

    t = threading.Thread(target=control)
    t.start()
    ai.train(steps=10_000_000, progress_bar=False)
    t.join()
    assert seen["paused"] and os.path.exists("rlhook_brain.zip")


def test_time_limit_is_truncation():
    ai = target(time_limit=3)
    ai.reset()
    ai.step([0]), ai.step([0])
    _, _, done, cut, _ = ai.step([0])
    assert cut and not done
    ai = line(truncated_fn=lambda: True)
    ai.reset()
    assert ai.step(1)[2:4] == (False, True)


def test_reward_components_and_export():
    s = {"n": 0}
    ai = RLHook(lambda: [s["n"]], lambda: s.update(n=0), {"alive": lambda: 1.0, "far": (lambda: s["n"], 0.5)}, lambda: s["n"] >= 4,
                verbose=0, algorithm_params=SMALL).action("go", lambda: s.update(n=s["n"] + 1))  # fmt: skip
    ai.reset()
    assert ai.step(0)[1] == 1.5
    assert ai.last_reward_components == {"alive": 1.0, "far": 0.5}
    ai.train(steps=32, progress_bar=False)
    assert ai.stats.components[0] == {"alive": 4.0, "far": 5.0}
    ai.stats.to_csv("s.csv")
    ai.stats.to_json("s.json")
    rows = list(csv.DictReader(open("s.csv")))
    assert float(rows[0]["far"]) == 5 and float(rows[0]["reward"]) == 9
    assert json.load(open("s.json"))["rewards"][0] == 9


def test_bad_rewards():
    for value, match in ((float("nan"), "nan"), (None, "number"), ("x", "number")):
        ai = RLHook(lambda: [0], lambda: None, lambda v=value: v, lambda: False, verbose=0).action("a")
        with pytest.raises(RewardError, match=match):
            ai.check()


def test_shaping():
    s = {"d": 5}
    ai = RLHook(lambda: [s["d"]], lambda: s.update(d=5), Shaping(lambda: -s["d"], gamma=1), lambda: False, verbose=0)
    ai.action("closer", lambda: s.update(d=s["d"] - 1)).action("farther", lambda: s.update(d=s["d"] + 1))
    ai.reset()
    assert [ai.step(0)[1], ai.step(1)[1], ai.step(1)[1]] == [1, -1, -1]


def test_reward_report():
    text = str(RLHook(lambda: [0], lambda: None, lambda: 1.0, lambda: False, time_limit=5, verbose=0).action("a").debug_rewards(2))
    assert "always 1" in text and "No episode ever ended" in text
    ai = RLHook(lambda: [0], lambda: None, {"a": lambda: 0.0, "b": lambda: float(np.random.rand())}, time_limit=5, verbose=0).action("a")
    text = str(ai.debug_rewards(2))
    assert "'a' was always 0" in text and "'b' is over 95%" in text


def test_evaluate_other_levels():
    ai = line(algorithm_params=SMALL)
    ai.train(steps=32, progress_bar=False)
    out = ai.evaluate(2, envs={"one": line(time_limit=50), "two": line(time_limit=50)})
    assert set(out) == {"one", "two"}


def test_inspection(capsys):
    ai = line(algorithm_params=SMALL)
    assert ai.config()["algorithm"] == "ppo" and "Left" in ai.summary()
    assert len(ai.debug_steps(3)) == 3 and "reward" in capsys.readouterr().out
    assert ai.recommend()["algorithm"] == "ppo"
    with pytest.raises(FileNotFoundError, match="Run train"):
        ai.act()


def test_configuration_errors():
    with pytest.raises(RLHookError, match="must be a function"):
        RLHook([1], lambda: 0, lambda: 0, lambda: 0)
    with pytest.raises(RLHookError, match="need an end"):
        RLHook(lambda: [0], lambda: 0, lambda: 0).action("a").check()
    with pytest.raises(RLHookError, match="time_limit"):
        line(time_limit=0).check()
    with pytest.raises(rlhook.RLHookError, match="eval_every"):
        line().train(steps=1, eval_every=1)
    with pytest.warns(rlhook.RLHookWarning, match="before it first learns"), warnings.catch_warnings():
        line().train(steps=5, progress_bar=False)


def test_model_path_with_zip_and_folder():
    ai = line(model_path="models/a.zip", algorithm_params=SMALL)
    ai.train(steps=32, progress_bar=False)
    assert os.listdir("models") == ["a.zip"]
    ai.train(steps=32, resume=True, progress_bar=False)
    assert ai.model.num_timesteps == 64


def test_replay_buffer_resumes():
    kw = {"algorithm_params": {"learning_starts": 5, "batch_size": 8}, "brain_size": (8,)}
    target(**kw).train(steps=30, save_buffer=True, progress_bar=False)
    ai = target(**kw)
    ai.train(steps=10, resume=True, progress_bar=False)
    assert ai.model.replay_buffer.size() == 40


def test_renamed_actions_warn():
    line(algorithm_params=SMALL).train(steps=32, progress_bar=False)
    ai = RLHook(lambda: [0], lambda: None, lambda: 0, lambda: False, verbose=0).action("Right").action("Left")
    with pytest.warns(rlhook.RLHookWarning, match="reordered"):
        ai.load()


def test_no_memory_growth():
    import tracemalloc

    ai = target()
    ai.reset()

    def run(n):
        for _ in range(n):
            if any(ai.step([0.1])[2:4]):
                ai.reset()

    run(500)
    gc.collect()
    tracemalloc.start()
    run(5000)
    gc.collect()
    grown = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    assert grown < 20_000


@pytest.mark.skipif(not rlhook.core.torch.cuda.is_available(), reason="no GPU")
def test_gpu():
    ai = target(device="cuda", algorithm_params={"learning_starts": 5, "batch_size": 8})
    ai.train(steps=30, progress_bar=False)
    assert ai.inspect_model()["device"].startswith("cuda")
