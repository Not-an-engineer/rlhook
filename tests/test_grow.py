"""resume="grow": a brain keeps what it learned when the game gains inputs or actions."""
import os
import shutil

import games
import numpy as np
import pytest

import rlhook
from rlhook import ModelMismatchError, MultiAgent, RLHook, RLHookError

PPO = {"n_steps": 128, "batch_size": 64}


def make(see, setup, **kw):
    ai = RLHook(see, lambda: None, lambda: float(np.random.rand()), lambda: False,
                **{"time_limit": 9, "verbose": 0, "algorithm": "ppo", "algorithm_params": PPO, "brain_size": (16, 16), "seed": 3, **kw})  # fmt: skip
    setup(ai)
    return ai


def moves(ai, see, situations):
    out = []
    for s in situations:
        ai.obs_fn = lambda s=s: see(s)
        ai.begin_episode()
        out.append(ai.act(execute=False))
    return out


def scale(ai, size=6.0):
    """Give an untrained brain strong opinions, so every situation has a clear favorite."""
    ai.model.policy.action_net.weight.data.normal_(0, size)
    ai.save()


def grown(first, then, see_old, see_new, extra=None, **kw):
    """Train the old game, grow into the new one. Returns both AIs and their moves in the same situations."""
    rng = np.random.default_rng(1)
    situations = [rng.normal(size=8) for _ in range(60)]
    old = make(lambda: see_old(situations[0]), first, **{**kw, **(extra or {}).get("old", {})})
    old.train(steps=128)
    scale(old, 0.15 if old._scheme.continuous else 6.0)
    before = moves(old, see_old, situations)
    new = make(lambda: see_new(situations[0]), then, **{**kw, **(extra or {}).get("new", {})})
    with pytest.raises(ModelMismatchError, match="grow"):
        new.load()
    new.obs_fn = lambda: see_new(np.random.normal(size=8))
    assert rlhook.grow.grow(new, "rlhook_brain") and os.path.exists("rlhook_brain_before_growing.zip")
    new.load()
    after = moves(new, see_new, situations)
    assert not rlhook.grow.grow(new, "rlhook_brain")  # nothing left to do
    new.obs_fn = lambda: see_new(np.random.normal(size=8))
    steps = new.model.num_timesteps
    new.train(steps=128, resume="grow")
    assert new.model.num_timesteps == steps + (130 if kw.get("algorithm") == "a2c" else 128) and steps >= 128
    return old, new, before, after


def buttons(*names):
    return lambda ai: [ai.action(n) for n in names]


@pytest.mark.parametrize("kw", [{}, {"normalize": True}, {"frame_stack": 3}, {"algorithm": "a2c", "algorithm_params": {}}])
def test_new_inputs_at_the_end(kw):
    _, new, before, after = grown(buttons("L", "R", "J"), buttons("L", "R", "J"), lambda s: s[:3].tolist(), lambda s: [*s[:3], 50 * s[3], s[4]], **kw)
    assert before == after and len(set(before)) == 3
    first = new.model.policy.mlp_extractor.policy_net[0].weight.detach().numpy()
    assert np.abs(first[:, 3:5]).max() > 0  # and it does learn to use them
    if kw.get("normalize"):
        norm = next(m for m in new.model.policy.modules() if isinstance(m, rlhook.networks.RunningNorm))
        assert 1000 < float(norm.running_var[3]) < 5000


def test_new_inputs_anywhere_with_names():
    extra = {"old": {"input_names": ["a", "b", "c"]}, "new": {"input_names": ["new", "c", "a", "b"]}}
    _, _, before, after = grown(buttons("L", "R", "J"), buttons("L", "R", "J"), lambda s: s[:3].tolist(), lambda s: [s[5], s[2], s[0], s[1]], extra)
    assert before == after


@pytest.mark.parametrize("normalize", [False, True])
def test_new_keys_and_pictures(normalize):
    old = lambda s: {"speed": s[0], "walls": s[1:4]}
    _, _, before, after = grown(buttons("L", "R"), buttons("L", "R"), old, lambda s: {"ammo": s[5], **old(s), "zoom": s[6:8]}, normalize=normalize)
    assert before == after
    pic = lambda s: (np.outer(np.arange(16), np.ones(16)) * abs(s[7])).astype(np.uint8)[..., None].repeat(3, 2)
    _, _, before, after = grown(buttons("L", "R"), buttons("L", "R"), old, lambda s: {"cam": pic(s), **old(s)}, normalize=normalize)
    assert before == after
    _, _, before, after = grown(buttons("L", "R"), buttons("L", "R"), lambda s: {"cam": pic(s), "x": s[0]}, lambda s: {"cam": pic(s), "x": [s[0], s[1]], "y": s[2]},
                                normalize=normalize)  # fmt: skip
    assert before == after


def test_new_actions():
    see = lambda s: s[:3].tolist()
    _, new, before, after = grown(buttons("L", "R", "J"), buttons("Dash", "J", "L", "R"), see, see)  # anywhere in the list
    assert before == after and len(set(before)) == 3
    shutil.copy("rlhook_brain_before_growing.zip", "rlhook_brain.zip")
    rlhook.grow.grow(new, "rlhook_brain")
    new.load()
    new.model.policy.action_net.weight.data *= 0.02
    new.begin_episode()
    tried = set()
    for _ in range(100):
        new.begin_episode()
        tried.add(new.act(execute=False, deterministic=False))
    assert "Dash" in tried


def picks(*parts):
    def setup(ai):
        for kind, *args in parts:
            getattr(ai, kind)(*args)

    return setup


@pytest.mark.parametrize("first,then", [
    ([("action", "L"), ("action", "R")], [("action", "L"), ("action", "R"), ("toggle", "fire")]),
    ([("choice", "gear", 3)], [("toggle", "fire"), ("choice", "gear", 5), ("choice", "gun", ["none", "big"])]),
    ([("toggle", "a"), ("toggle", "b")], [("toggle", "a"), ("toggle", "new"), ("toggle", "b")]),
    ([("toggle", "a"), ("toggle", "b")], [("toggle", "a"), ("toggle", "b"), ("choice", "gun", ["none", "big"])]),
    ([("choice", "gear", ["R", "N"]), ("toggle", "a")], [("choice", "gear", ["P", "R", "N"]), ("toggle", "a")]),
    ([("control", "steer")], [("control", "gas", 0, 10), ("control", "steer"), ("toggle", "horn"), ("choice", "gun", ["none", "big"])]),
    ([("control", "steer"), ("toggle", "horn"), ("choice", "g", ["x", "y"])], [("control", "steer"), ("choice", "g", ["z", "y", "x"]), ("toggle", "horn"), ("control", "far", None, None)]),
])  # fmt: skip
def test_new_controls(first, then):
    see = lambda s: s[:3].tolist()
    _, new, before, after = grown(picks(*first), picks(*then), see, lambda s: [*see(s), s[5]])
    names = [p[1] for p in first if p[0] != "action"] or ["action"]
    for a, b in zip(before, after):
        a = a if isinstance(a, dict) else {"action": a}
        for name in names:
            assert b[name] == (pytest.approx(a[name], abs=1e-4) if isinstance(a[name], float) else a[name])
        for part in new._scheme.parts:  # new controls start at neutral
            if part.name not in names:
                assert b[part.name] == (pytest.approx(part.neutral, abs=0.6) if isinstance(b[part.name], float) else part.neutral)


def test_brains_from_before_1_3():
    spec = os.path.join(os.path.dirname(__file__), "data", "brain_1_0_0.zip")
    if np.__version__ < "2":
        pytest.skip("saved with NumPy 2")
    shutil.copy(spec, "brain.zip")
    s = {"pos": 5}
    ai = RLHook(lambda: [s["pos"], 7], lambda: s.update(pos=5), lambda: 0.0, lambda: s["pos"] in (0, 10), verbose=0, model_path="brain", algorithm_params=PPO)
    ai.action("Left", lambda: s.update(pos=s["pos"] - 1)).action("Wait", lambda: None).action("Right", lambda: s.update(pos=s["pos"] + 1))
    rlhook.grow.grow(ai, "brain")
    ai.load()
    for pos in range(1, 10):
        s["pos"] = pos
        assert ai.act(execute=False) == "Right"


def test_what_cannot_grow():
    see = lambda s: s[:3].tolist()
    cases = [
        ((buttons("L", "R"), see), (buttons("L", "R"), lambda s: [1.0]), "3 numbers to 1"),
        ((buttons("L", "R"), see), (buttons("L"), see), "lost the options"),
        ((buttons("L", "R"), see), (picks(("control", "x")), see), "continuous"),
        ((buttons("L", "R"), see), (buttons("L", "R"), lambda s: {"a": 1.0}), "a dict"),
        ((buttons("L", "R"), lambda s: {"a": 1.0, "b": 2.0}), (buttons("L", "R"), lambda s: {"a": 1.0, "c": 2.0}), "gone"),
        ((picks(("control", "x"), ("control", "y")), see), (picks(("control", "x"), ("control", "z")), see), "gone"),
    ]
    zero = np.zeros(8)
    for (first, a), (then, b), message in cases:
        make(lambda a=a: a(zero), first).train(steps=128)
        size = os.path.getsize("rlhook_brain.zip")
        with pytest.raises(ModelMismatchError, match=message):
            make(lambda b=b: b(zero), then).train(steps=128, resume="grow")
        assert os.path.getsize("rlhook_brain.zip") == size
    make(lambda: [0.0], picks(("control", "x")), algorithm="sac", algorithm_params={"learning_starts": 10}).train(steps=20)
    with pytest.raises(ModelMismatchError, match="only PPO and A2C"):
        make(lambda: [0.0, 1.0], picks(("control", "x")), algorithm="sac", algorithm_params={}).train(steps=20, resume="grow")
    with pytest.raises(RLHookError, match="'grow'"):
        games.line().train(steps=20, resume="groww")


def test_no_worse_after_learning_a_real_game():
    ai = games.line(algorithm_params={"n_steps": 256}, seed=0)
    ai.train(steps=8000)
    score = ai.evaluate(20).mean_reward
    assert score > 9
    s = {"pos": 5}
    new = RLHook(lambda: [s["pos"], np.random.rand()], lambda: s.update(pos=5), lambda: 10.0 if s["pos"] == 10 else -0.1, lambda: s["pos"] <= 0 or s["pos"] >= 10,
                 verbose=0, algorithm_params={"n_steps": 256}, seed=0)  # fmt: skip
    new.action("Left", lambda: s.update(pos=s["pos"] - 1)).action("Wait").action("Right", lambda: s.update(pos=s["pos"] + 1))
    rlhook.grow.grow(new, "rlhook_brain")
    new.load()
    assert new.evaluate(20).mean_reward == pytest.approx(score)
    new.train(steps=2000, resume="grow")
    assert new.evaluate(20).mean_reward >= score - 0.5


def test_two_players_and_teams():
    ai = games.nim(self_play="separate", algorithm_params=PPO, brain_size=(8,))
    ai.train(steps=128)
    big = games.nim(self_play="separate", algorithm_params=PPO, brain_size=(8,))
    big.obs_fn = lambda: np.append(np.eye(11)[big.g.stones], 1.0)
    big.train(steps=128, resume="grow")
    assert big.model.num_timesteps == big.second.model.num_timesteps == 256

    def team(size):
        x = {"a": 0.0, "b": 0.0}
        game = MultiAgent(["a", "b"], lambda n: [x[n]] * size, lambda: x.update(a=0.0, b=0.0), lambda n: x[n], time_limit=10, verbose=0, algorithm_params=PPO)
        return game.action("up", lambda n: x.update({n: x[n] + 1})).action("down", lambda n: x.update({n: x[n] - 1}))

    team(2).train(steps=256)
    game = team(4)
    game.train(steps=256, resume="grow")
    assert game.brains["shared"].model.num_timesteps == 512


def test_growing_in_the_background():
    import bg_game

    RLHook.parallel(bg_game.make_game, model_path="brain").train(steps=512)
    ai = RLHook.parallel(bigger, model_path="brain")
    run = ai.start_training(steps=512, cores=1, resume="grow")
    assert ai.act() in ("Left", "Right", "Wait")  # the grown brain, at once
    assert run.wait(90) and run.stats.total_steps == 1024
    run.stop()
    assert ai.model.num_timesteps == 1024


def bigger():
    import bg_game

    ai = bg_game.make_game()
    ai.obs_fn = lambda: [ai.g.pos / 10, 1.0]
    return ai.action("Wait")
