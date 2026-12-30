"""The live network window."""
import os
import time

import numpy as np
import pytest
import torch
from games import TinyNet, line, nim, target
from test_agents import race
from test_algorithms import FAST

from rlhook import RLHook, RLHookError, viewer

pygame = pytest.importorskip("pygame")
from rlhook._window import BACK, NetworkPanel  # noqa: E402

os.environ["SDL_VIDEODRIVER"] = "dummy"


class Sink:
    """Collects messages the way a window would, and draws them."""

    def __init__(self):
        self.got, self.panels = [], {}

    def __call__(self, message):
        self.got.append(message)
        self.panels.setdefault(message["panel"], NetworkPanel()).feed(message)

    def last(self, kind, panel=0):
        return [m for m in self.got if m["type"] == kind and m["panel"] == panel][-1]

    def picture(self, panel=0, size=(900, 600), everything=False):
        pygame.font.init()
        surface = pygame.Surface(size)
        surface.fill(BACK)
        p = self.panels[panel]
        p.all, p.shown = everything, []
        for _ in range(500):
            p.draw(surface, (0, 0, *size))
            if p.job is None:
                break
        p.draw(surface, (0, 0, *size))
        return pygame.surfarray.array3d(surface)


def attach(hook):
    sink = Sink()
    hook._net = viewer.Feed(sink, fps=None)
    return sink


def trained(make, algo, **kw):
    ai = make(algorithm=algo, algorithm_params=FAST[algo], brain_size=(20, 6), **kw)
    ai.train(steps=40, progress_bar=False)
    return ai


@pytest.mark.parametrize("make,algo", [(line, a) for a in ("ppo", "a2c", "dqn")] + [(target, a) for a in ("ppo", "sac", "td3")])
@pytest.mark.parametrize("normalize", [False, True])
def test_shows_what_the_network_really_computes(make, algo, normalize):
    ai = trained(make, algo, normalize=normalize)
    sink = attach(ai)
    did = ai.act(execute=False)
    acts = [a.astype(np.float32) for a in sink.last("frame")["acts"]]
    ws = [w.astype(np.float32) for w in sink.last("weights")["weights"]]
    obs = ai._pipe.encode(ai.obs_fn())
    exact = viewer.activations(ai.model, obs)
    assert [len(a) for a in exact] == [1, 20, 6, ai.action_space.n if make is line else 1] == [w.shape[1] for w in ws] + [ws[-1].shape[0]]
    policy = ai.model.policy
    with torch.no_grad():
        t, _ = policy.obs_to_tensor(obs)
        if algo == "dqn":
            real = policy.q_net(t)[0]
        elif algo == "sac":
            real = policy.actor(t, deterministic=True)[0]
        elif algo == "td3":
            real = policy.actor(t)[0]
        elif make is line:
            real = torch.softmax(torch.as_tensor(exact[-1]), 0)
            assert torch.allclose(real, policy.get_distribution(t).distribution.probs[0], atol=1e-5)
            real = policy.get_distribution(t).distribution.logits[0]
            exact[-1] = exact[-1] - np.log(np.exp(exact[-1]).sum())
        else:
            real = policy.get_distribution(t).distribution.mean[0]
    mine = np.tanh(exact[-1]) if algo == "sac" else exact[-1]
    assert np.allclose(mine, real.numpy(), atol=1e-4)
    assert np.allclose(acts[1], exact[1], atol=1e-2)
    # The highlighted output is what the AI does.
    frame, spec = sink.last("frame"), sink.last("spec")
    if make is line:
        assert [n for n, c in zip(spec["outputs"], frame["chosen"]) if c] == [did]
    else:
        assert spec["outputs"] == ["push"] and float(frame["texts"][0]) == pytest.approx(did["push"], abs=0.006)
    assert np.ptp(sink.picture()) > 50


def test_a_resting_control_is_dark():
    ai = RLHook(lambda: [0], lambda: None, lambda: 0, lambda: False).control("brake", 0, 1).control("steer", -1, 1)
    ai._build_spaces()
    ai.model = object()
    texts, strength, _ = viewer.read_outputs(ai, np.array([-1.0, 1.0]))
    assert texts == ["0.00", "1.00"] and strength.tolist() == [0, 1]


def test_names():
    ai = trained(line, "ppo", obs=None, input_names=["position"])
    sink = attach(ai)
    ai.s["pos"] = 5
    ai.act()
    assert sink.last("spec")["inputs"] == ["position"] and sink.last("spec")["outputs"] == ["Left", "Right"]
    assert sink.last("frame")["values"] == ["5.00"]
    seen = {"speed": 3.0, "joints": [1, 2], "eye": np.zeros((40, 40, 3), np.uint8)}
    ai = line(obs=lambda: seen, input_names={"joints": ["shoulder", "elbow"]}, algorithm_params=FAST["ppo"])
    ai.train(steps=32, progress_bar=False)
    sink = attach(ai)
    ai.act()
    names = [n for n in sink.last("spec")["inputs"] if n]
    assert sorted(names) == ["elbow", "shoulder", "speed"]
    shown = dict(zip(sink.last("spec")["inputs"], sink.last("frame")["values"]))
    assert (shown["speed"], shown["shoulder"], shown["elbow"]) == ("3.00", "1.00", "2.00")
    assert sink.last("frame")["pictures"]["eye"].shape == (40, 40, 3)
    sink.picture()
    ai = trained(line, "ppo", input_names=["position"], frame_stack=3)
    sink = attach(ai)
    ai.act()
    assert sink.last("spec")["inputs"] == ["position (2 ago)", "position (1 ago)", "position"]
    ai = trained(line, "ppo", input_names=["a", "b"])
    attach(ai)
    with pytest.raises(RLHookError, match="input_names"):
        ai.act()


def test_names_line_up_with_the_right_inputs():
    """Change one number at a time, and check that the dot with its name is the one that moves."""
    seen = {"speed": 0.0, "arm": [0.0, 0.0], "goal": [0.0]}
    ai = line(obs=lambda: seen, input_names={"arm": ["shoulder", "elbow"]}, algorithm_params=FAST["ppo"])
    ai.train(steps=32, progress_bar=False)
    sink = attach(ai)
    for name, change in (("speed", {"speed": 9.0}), ("shoulder", {"arm": [9.0, 0.0]}), ("elbow", {"arm": [0.0, 9.0]}), ("goal", {"goal": [9.0]})):
        before = dict(seen)
        seen.update(change)
        ai.act()
        frame = sink.last("frame")
        assert [n for n, a in zip(sink.last("spec")["inputs"], frame["acts"][0]) if a == 9] == [name]
        assert frame["values"][frame["acts"][0].tolist().index(9)] == "9.00"
        seen.update(before)


def test_mixed_controls_and_other_choices():
    ai = RLHook(lambda: [0.0, 1.0], lambda: None, lambda: 0.0, lambda: False, time_limit=5, verbose=0, algorithm="ppo", algorithm_params=FAST["ppo"])
    ai.control("steer").toggle("horn").choice("gear", ["R", "N", "D"])
    ai.train(steps=32, progress_bar=False)
    sink = attach(ai)
    did = ai.act()
    spec, frame = sink.last("spec"), sink.last("frame")
    assert spec["outputs"] == ["steer", "horn", "gear: R", "gear: N", "gear: D"]
    assert frame["texts"][1] == ("on" if did["horn"] else "off")
    assert frame["chosen"][2:] == [g == did["gear"] for g in "RND"]


def test_illegal_moves_and_memory():
    ai = nim(algorithm_params=FAST["ppo"])
    ai.train(steps=32, progress_bar=False)
    sink = attach(ai)
    ai.g.stones = 1
    ai.act(execute=False)
    assert sink.last("spec")["outputs"] == ["take 1", "take 2", "take 3"] and sink.last("frame")["texts"] == ["100%", "0%", "0%"]
    ai = line(memory=True, brain_size=(8,), algorithm_params=FAST["ppo"])
    ai.train(steps=32, progress_bar=False)
    sink = attach(ai)
    ai.act()
    assert sink.last("spec")["kinds"][1] == "memory"
    assert np.allclose(sink.last("frame")["acts"][1], ai._lstm[0][-1, 0], atol=1e-2)
    logits = torch.as_tensor(sink.last("frame")["acts"][-1].astype(np.float32))
    state = tuple(torch.as_tensor(s) for s in (np.zeros_like(ai._lstm[0]), np.zeros_like(ai._lstm[1])))
    ai.reset()
    obs, _ = ai.model.policy.obs_to_tensor(np.array([5.0], np.float32))
    dist, _ = ai.model.policy.get_distribution(obs, state, torch.ones(1))
    assert torch.allclose(torch.softmax(logits, 0), dist.distribution.probs[0], atol=1e-2)


def test_gym_and_too_strange_networks():
    ai = RLHook.from_env("CartPole-v1", verbose=0, algorithm_params=FAST["ppo"], output_names=["left", "right"], input_names=["x", "v", "angle", "spin"])
    ai.train(steps=32, progress_bar=False)
    sink = attach(ai)
    ai.act()
    assert sink.last("spec")["outputs"] == ["left", "right"] and sink.last("spec")["inputs"][2] == "angle"
    ai = trained(line, "ppo", features_extractor=TinyNet)
    sink = attach(ai)
    ai.act()
    assert sink.last("spec")["sizes"][0] == 8 and not any(sink.last("spec")["inputs"])


def test_short_and_full_view():
    ai = trained(line, "ppo")
    sink = attach(ai)
    ai.act()
    panel = sink.panels[0]
    short = sink.picture()
    assert [len(s) for s in panel.shown] == [1, 12, 6, 2] and panel.hidden_dots == 8
    full = sink.picture(everything=True)
    assert [len(s) for s in panel.shown] == [1, 20, 6, 2] and panel.cache is not None
    assert not np.array_equal(short, full)
    # Shown dots stay put from one moment to the next.
    panel.all, panel.shown = False, []
    first = [s.tolist() for s in (panel.choose(0), panel.shown)[1]]
    for i in range(20):
        ai.act()
        panel.choose(i * 3.0)
    assert sum(a != s.tolist() for a, s in zip(first, panel.shown)) <= 1


def test_updates_while_training_with_two_brains_and_teams():
    ai = nim(self_play="separate", algorithm_params=FAST["ppo"])
    ai.train(steps=32, rounds=1)
    sink = Sink()
    ai._net = ai.second._net = viewer.Feed(sink, fps=None)
    ai.train(steps=64, rounds=1)
    ai.watch(episodes=1)
    assert set(sink.panels) == {0, 1} and "steps" in sink.last("frame", 1)["head"]
    game = race("separate", algorithm="ppo", algorithm_params=FAST["ppo"], brain_size=(8,))
    game.train(steps=64, rounds=1)
    sink = Sink()
    for brain in game.brains.values():
        brain._net = viewer.Feed(sink, fps=None)
    game.train(steps=32, rounds=1)
    game.evaluate(1)
    assert set(sink.panels) == {"a", "b", "c"} and sink.last("spec", "b")["title"] == "b"


def test_real_window_opens_and_closing_it_is_harmless():
    ai = line(algorithm_params=FAST["ppo"])
    ai.train(steps=64, progress_bar=False, show_network=5)
    window = ai._net
    ai.show_network()
    assert ai._net is window
    time.sleep(2)
    assert window._process.poll() is None and not window.closed
    window._process.kill()
    window._process.wait()
    for _ in range(100):
        ai.act()
        time.sleep(0.01)
    assert window.closed
    ai.show_network("all")
    assert ai._net is not window
    process = ai._net._process
    ai.hide_network()
    assert process.poll() is not None and ai._net is None


def test_errors(monkeypatch):
    ai = trained(line, "ppo")
    with pytest.raises(RLHookError, match="'all'"):
        ai.show_network("everything")
    monkeypatch.setattr(viewer.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RLHookError, match="pygame"):
        ai.show_network()
