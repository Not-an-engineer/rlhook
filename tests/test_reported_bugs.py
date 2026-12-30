"""Five bugs found in 1.1.0 and 1.2.0, fixed in 1.2.1."""
import os
import threading
import time
import warnings

import numpy as np
import pytest
from games import line, nim
from test_agents import race

from rlhook import ModelMismatchError, MultiAgent, RLHook

SMALL = {"n_steps": 32, "batch_size": 32, "n_epochs": 1}


# ------------------------------------------------------------------ 1. act() and held decisions
def drifting(**kw):
    """A game whose best control changes all the time, so holding a decision is visible."""
    s = {"t": 0, "log": []}

    def step(c):
        s["log"].append((s["t"], round(c["a"], 5), round(c["b"], 5)))
        s["t"] += 1

    ai = RLHook(
        lambda: [np.sin(s["t"]), np.cos(s["t"] * 0.7)], lambda: s.update(t=0), lambda: 0.0, lambda: s["t"] >= 24,
        **{"verbose": 0, "algorithm": "ppo", "algorithm_params": SMALL, "seed": 0, **kw},
    )  # fmt: skip
    ai.control("a", every=2).control("b")
    ai.on_step(step)
    ai.s = s
    return ai


@pytest.mark.parametrize("kw", [{"action_repeat": 4}, {}, {"action_repeat": 3, "frame_stack": 3}, {"action_repeat": 2, "memory": True}])
def test_act_plays_the_game_it_was_trained_on(kw):
    ai = drifting(**kw)
    ai.train(steps=64, progress_bar=False)
    ai.s["log"].clear()
    ai.watch(episodes=1)
    trained_way = list(ai.s["log"])
    for execute in (True, False):
        ai.s["log"].clear()
        ai.s["t"] = 0
        ai.begin_episode()
        while ai.s["t"] < 24:  # one act() per game step
            move = ai.act(execute=execute)
            if not execute:
                ai._step_fns[0](move)
        assert ai.s["log"] == trained_way
    assert len({b for _, _, b in trained_way}) == 24 // kw.get("action_repeat", 1)


def test_a_new_round_starts_with_a_new_decision():
    ai = drifting(action_repeat=5)
    ai.train(steps=32, progress_bar=False)
    ai.s["t"] = 0
    ai.begin_episode()
    first = ai.act()
    ai.act()
    ai.s["t"] = 0
    ai.begin_episode()
    assert ai.act() == first and ai.s["log"][-1][0] == 0
    ai.override(b=0.5)  # taking over works in the middle of a held decision
    assert ai.act()["b"] == 0.5


# ------------------------------------------------------------------ 2. resume=True and new settings
def train(ai, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ai.train(**{"steps": 64, "progress_bar": False, **kw})
    return ai


def optimizer_rate(model):
    return model.policy.optimizer.param_groups[0]["lr"]


def test_resume_applies_a_new_learning_rate():
    train(line(algorithm_params=SMALL, learning_rate=1e-3))
    ai = train(line(algorithm_params=SMALL, learning_rate=1e-5), resume=True)
    assert ai.model.learning_rate == 1e-5 and optimizer_rate(ai.model) == pytest.approx(1e-5)
    # It is saved with the brain, and not mentioning it keeps it.
    ai = train(line(), resume=True)
    assert optimizer_rate(ai.model) == pytest.approx(1e-5)
    # The other ways to set it work too.
    ai = line()
    ai.learning_rate = 2e-4
    assert optimizer_rate(train(ai, resume=True).model) == pytest.approx(2e-4)
    ai = train(line(algorithm_params={**SMALL, "learning_rate": 5e-4}), resume=True)
    assert optimizer_rate(ai.model) == pytest.approx(5e-4)
    ai = train(line(learning_rate=3e-4), resume=True)  # the default, but asked for
    assert optimizer_rate(ai.model) == pytest.approx(3e-4)
    ai = train(line(learning_rate=lambda left: 1e-4 * left), resume=True)
    assert optimizer_rate(ai.model) <= 1e-4


@pytest.mark.parametrize("first,then,match", [
    ({}, {"brain_size": (32, 32)}, r"brain_size.*\[256, 256\].*\[32, 32\]"),
    ({"brain_size": (16,)}, {"brain_size": (256, 256)}, r"\[16\]"),
    ({}, {"policy_params": {"net_arch": [8]}}, r"\[8\]"),
    ({}, {"algorithm": "dqn", "algorithm_params": {}}, "PPO.*DQN"),
    ({"algorithm": "a2c", "algorithm_params": {}}, {"algorithm": "ppo"}, "A2C.*PPO"),
])  # fmt: skip
def test_resume_refuses_a_different_brain(first, then, match):
    train(line(**{"algorithm_params": SMALL, **first}))
    before = open("rlhook_brain.zip", "rb").read()
    ai = line(**{"algorithm_params": SMALL, **then})
    with pytest.raises(ModelMismatchError, match=f"(?s){match}"):
        ai.train(steps=32, resume=True, progress_bar=False)
    assert open("rlhook_brain.zip", "rb").read() == before


def test_resume_without_mentioning_settings_keeps_them(capsys):
    train(line(algorithm="a2c", brain_size=(16, 8)))
    ai = train(line(verbose=1), resume=True)
    assert type(ai.model).__name__ == "A2C" and ai.model.policy.net_arch == [16, 8]
    said = capsys.readouterr().out
    assert "Algorithm: A2C" in said and "Algorithm: PPO" not in said
    train(line(algorithm="a2c", brain_size=[16, 8]), resume=True)


def test_resume_two_brains_and_teams():
    def two(**kw):
        return nim(self_play="separate", algorithm_params=SMALL, **kw)

    train(two(brain_size=(8,), second_brain={"brain_size": (12,)}), rounds=1)
    before = [open(f"rlhook_brain_player{i}.zip", "rb").read() for i in (0, 1)]
    with pytest.raises(ModelMismatchError, match="player1"):
        two(brain_size=(8,), second_brain={"brain_size": (9,)}).train(steps=32, resume=True)
    assert before == [open(f"rlhook_brain_player{i}.zip", "rb").read() for i in (0, 1)]
    ai = train(two(second_brain={"learning_rate": 1e-5}), resume=True, rounds=1)
    assert optimizer_rate(ai.model) == pytest.approx(3e-4) and optimizer_rate(ai.second.model) == pytest.approx(1e-5)

    race(algorithm="ppo", algorithm_params=SMALL, brain_size=(8,)).train(steps=100)
    with pytest.raises(ModelMismatchError, match="brain_size"):
        race(algorithm="ppo", algorithm_params=SMALL, brain_size=(9,)).train(steps=100, resume=True)
    game = race(algorithm="ppo", algorithm_params=SMALL, learning_rate=1e-5)
    game.train(steps=100, resume=True)
    assert optimizer_rate(game.brains["shared"].model) == pytest.approx(1e-5)


# ------------------------------------------------------------------ 3. raw_output() in self-play
def mirrored(**kw):
    """Nim where each player sees who they are, so using the wrong view changes the answer."""
    ai = nim(algorithm_params=SMALL, **kw)
    g = ai.g
    ai.obs_fn = lambda player: np.concatenate([np.eye(11)[g.stones] * (3 if player else -3), [player * 5.0]])
    return ai


@pytest.mark.parametrize("mode", [True, "separate"])
def test_raw_output_uses_the_side_that_moves(mode):
    ai = train(mirrored(self_play=mode), steps=256)
    for seat in (0, 1):
        ai._player = seat if mode is True else 0
        for stones in range(1, 11):
            for turn in (0, 1):
                ai.g.stones, ai.g.turn, ai.g.winner = stones, turn, None
                brain = ai.second if mode == "separate" and turn else ai
                with_mask = brain._mask_for(turn)
                obs, _ = brain.model.policy.obs_to_tensor(brain._pipe.encode(ai.obs_fn(turn)))
                real = brain.model.policy.get_distribution(obs, action_masks=with_mask).distribution.probs[0].detach().numpy()
                assert np.allclose(ai.raw_output()["probabilities"], real, atol=1e-6)
                best = ai.raw_output(player=turn)["probabilities"].argmax() + 1
                assert ai.act(execute=False) == {"take": best}
                if mode == "separate" and turn == 1:
                    assert np.allclose(ai.second.raw_output()["probabilities"], real, atol=1e-6)


def test_network_window_starts_with_the_side_that_moves(monkeypatch):
    from rlhook import viewer

    ai = train(mirrored(), steps=64)
    seen = []
    ai._net = viewer.Feed(seen.append, fps=None)
    ai._net.flush = lambda: None
    ai._player, ai.g.turn, ai.g.stones = 0, 1, 7
    ai.show_network()
    assert [m for m in seen if m["type"] == "frame"][-1]["acts"][0][-1] == 5


# ------------------------------------------------------------------ 4. MultiAgent reward parts
@pytest.mark.parametrize("policies", ["shared", "separate"])
def test_teams_keep_named_reward_parts(policies):
    x = {}
    game = MultiAgent(
        ["a", "b"], lambda n: [x[n]], lambda: x.update(a=0.0, b=0.0),
        {"moved": lambda n: 1.0 if n == "a" else 2.0, "time": (lambda n: -1.0, 0.5)}, time_limit=5, policies=policies,
        verbose=0, algorithm="ppo", algorithm_params=SMALL,
    )  # fmt: skip
    game.control("go", 0, 1, lambda n, v: x.update({n: x[n] + v}))
    stats = game.train(steps=64, rounds=1)
    found = [c for s in stats.values() for c in s.components]
    assert found and {tuple(sorted(c.items())) for c in found} == {(("moved", 5.0), ("time", -2.5)), (("moved", 10.0), ("time", -2.5))}
    for s in stats.values():
        assert all(sum(c.values()) == pytest.approx(r) for c, r in zip(s.components, s.rewards))
    result = game.evaluate(3)
    assert result["a"].components == {"moved": 5.0, "time": -2.5} and result["b"].components == {"moved": 10.0, "time": -2.5}
    assert result["a"].mean_reward == 2.5


def test_teams_with_plain_rewards_have_no_parts():
    game = race(algorithm="ppo", algorithm_params=SMALL)
    assert not any(game.train(steps=100)["shared"].components)
    assert game.evaluate(1)["a"].components == {}


# ------------------------------------------------------------------ 5. stop() before training started
def games(which):
    if which == "team":
        return race(algorithm="ppo", algorithm_params=SMALL)
    return line(algorithm_params=SMALL) if which == "one" else nim(self_play="separate", algorithm_params=SMALL)


@pytest.mark.parametrize("which", ["one", "separate", "team"])
def test_stop_just_before_training(which):
    game = games(which)
    game.train(steps=64)
    files = {f: open(f, "rb").read() for f in os.listdir() if f.endswith(".zip")}
    assert files

    def slow_start():
        time.sleep(0.3)
        game.train(steps=5_000_000)

    t = threading.Thread(target=slow_start, daemon=True)
    t.start()
    game.stop()  # the second click, before train() has begun
    t.join(20)
    assert not t.is_alive()
    # A training that never began must not replace the trained brain.
    assert files == {f: open(f, "rb").read() for f in files}
    # It only counts once.
    game.train(steps=64)
    stats = game.stats["shared"] if which == "team" else game.stats
    assert stats.total_steps >= 64


@pytest.mark.parametrize("which", ["one", "separate", "team"])
def test_stop_while_getting_ready(which):
    game = games(which)
    game.train(steps=64)
    files = {f: open(f, "rb").read() for f in os.listdir() if f.endswith(".zip")}
    brain = game.brains["shared"] if which == "team" else game
    original, old = brain._new_model, brain.model

    def slow(*args):
        game.stop()
        return original(*args)

    brain._new_model = slow
    game.train(steps=5_000_000)
    assert files == {f: open(f, "rb").read() for f in files} and brain.model is old


def test_an_old_stop_does_not_block_a_later_training(monkeypatch):
    ai = line(algorithm_params=SMALL)
    ai.train(steps=64, progress_bar=False)
    ai.stop()  # nothing is running
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now + 60)
    ai.train(steps=64, progress_bar=False)
    assert ai.stats.total_steps >= 64


def test_stop_during_training_then_train_again():
    ai = line(algorithm_params=SMALL)
    ai.train(steps=5_000_000, stop_when=lambda h: h.stats.total_steps == 40 and h.stop(), progress_bar=False)
    assert ai.stats.total_steps in (40, 41)
    ai.train(steps=64, progress_bar=False)
    assert ai.stats.total_steps >= 64


# ------------------------------------------------------------------ raw_output() names every control
def controls_game(algorithm="ppo", **kw):
    ai = RLHook(lambda: [0.3, -0.7], lambda: None, lambda: 0.0, lambda: False, time_limit=8, verbose=0, algorithm=algorithm, **kw)
    return ai.control("steering", -1, 1).control("throttle", 0, 10).control("force", None, None)


@pytest.mark.parametrize("algorithm", ["ppo", "a2c", "sac", "td3"])
def test_raw_output_names_continuous_controls(algorithm):
    params = SMALL if algorithm == "ppo" else {} if algorithm == "a2c" else {"learning_starts": 5, "batch_size": 8}
    ai = train(controls_game(algorithm, algorithm_params=params, brain_size=(8,)))
    out, did = ai.raw_output(), ai.act(execute=False)
    assert list(out["controls"]) == ["steering", "throttle", "force"]
    for name, info in out["controls"].items():  # in the control's own units
        assert info["mean"] == pytest.approx(did[name], abs=1e-4)
    if algorithm in ("ppo", "a2c"):
        assert out["controls"]["throttle"]["spread"] == pytest.approx(out["spread"][1] * 5) and "spread" not in out["controls"]["force"]
        assert out["mean"].shape == (3,)  # the old keys are still there
    else:
        assert out["output"].shape == (3,)


def test_raw_output_names_buttons_and_choices():
    def game(**kw):
        return RLHook(lambda: [0.0], lambda: None, lambda: 0.0, lambda: False, time_limit=8, verbose=0, algorithm="ppo", algorithm_params=SMALL, **kw)

    ai = train(line(algorithm_params=SMALL))
    out = ai.raw_output()
    assert out["controls"] == {"action": out["probabilities"]} and set(out["probabilities"]) == {"Left", "Right"}

    ai = train(game().choice("gear", ["R", "N", "D"]))
    out = ai.raw_output()
    assert list(out["controls"]["gear"]) == ["R", "N", "D"] and list(out["controls"]["gear"].values()) == pytest.approx(out["probabilities"].tolist())

    ai = train(game().choice("gear", ["R", "N", "D"]).toggle("horn"))
    out = ai.raw_output()["controls"]
    assert list(out["horn"]) == [False, True] and sum(out["horn"].values()) == pytest.approx(1) and sum(out["gear"].values()) == pytest.approx(1)

    ai = train(game().toggle("horn").toggle("lights"))
    out, did = ai.raw_output(), ai.act(execute=False)
    assert out["probabilities"].shape == (2,)
    assert {k: v[True] > 0.5 for k, v in out["controls"].items()} == did

    ai = train(game().control("steer").toggle("horn").choice("gear", ["R", "N", "D"]))
    out, did = ai.raw_output()["controls"], ai.act(execute=False)
    assert out["steer"]["mean"] == pytest.approx(did["steer"], abs=1e-4)
    assert (out["horn"]["score"] > 0) == did["horn"]  # with a dial present, buttons are thresholds
    assert max(out["gear"], key=out["gear"].get) == did["gear"]

    ai = train(line(algorithm="dqn"))
    out = ai.raw_output()
    assert out["controls"] == {"action": out["scores"]}

    ai = train(RLHook.from_env("CartPole-v1", verbose=0, algorithm_params=SMALL, output_names=["left", "right"]))
    assert list(ai.raw_output()["controls"]["action"]) == ["left", "right"]
    ai = train(RLHook.from_env("Pendulum-v1", verbose=0, algorithm="ppo", algorithm_params=SMALL))
    assert set(ai.raw_output()["controls"]) == {"action 0"}
