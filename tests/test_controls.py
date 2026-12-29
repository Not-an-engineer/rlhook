import numpy as np
import pytest
from games import line, target
from gymnasium import spaces

from rlhook import ActionError, RLHook


def bare(**kw):
    return RLHook(lambda: [0.0], lambda: None, lambda: 0.0, lambda: False, **{"verbose": 0, **kw})


def test_racing_controls_together():
    seen = []
    ai = bare().control("steering", -1, 1).control("throttle", 0, 1).control("brake", 0, 1)

    @ai.on_step
    def drive(c):
        seen.append(c)

    assert ai.action_space == spaces.Box(-1, 1, (3,), np.float32)
    ai.reset()
    ai.step(np.array([0.35, 0.6, -1.0], np.float32))
    assert seen[0] == pytest.approx({"steering": 0.35, "throttle": 0.8, "brake": 0.0})
    assert ai.last_action == seen[0]


def test_unlimited_ranges():
    ai = bare().control("a", None, None, scale=10).control("b", 0, None).control("c", None, 5)
    ai._build_spaces()
    mid = ai._scheme.decode([0, 0, 0])
    assert mid["a"] == 0 and mid["b"] > 0 and mid["c"] < 5
    top = ai._scheme.decode([1, 1, 1])
    assert top["a"] > 5000 and top["b"] > 500 and top["c"] == 5
    assert ai._scheme.decode([-1, -1, -1])["b"] == 0


def test_mixed_discrete_and_continuous():
    got = {}
    ai = bare().control("steer", -1, 1).toggle("horn", lambda on: got.update(horn=on)).choice("gear", ["R", "N", "D"], lambda g: got.update(gear=g))
    ai.action("Jump", lambda: got.update(jump=True)).noop()
    assert ai.action_space.shape == (1 + 1 + 3 + 2,)
    ai.reset()
    ai.step(np.array([0, 0.5, -1, 0, 1, 1, -1], np.float32))
    assert got == {"horn": True, "gear": "D", "jump": True}
    assert ai.last_action == {"steer": 0.0, "horn": True, "gear": "D", "action": "Jump"}


def test_independent_discrete():
    ai = bare().toggle("a").toggle("b")
    assert isinstance(ai.action_space, spaces.MultiBinary)
    ai = bare().toggle("a").choice("c", 5)
    assert isinstance(ai.action_space, spaces.MultiDiscrete)
    ai.reset()
    ai.step(np.array([1, 3]))
    assert ai.last_action == {"a": True, "c": 3}


def test_noop_combo_and_results():
    log = []
    ai = bare().action("Jump", lambda: log.append("j") or 7).action("Right", lambda: log.append("r")).combo("Both", "Jump", "Right").noop()
    ai.reset()
    ai.step(3)
    assert log == [] and ai.last_action == "Nothing"
    ai.step(0)
    assert ai.last_results == {"action": 7}
    ai.step(2)
    assert log == ["j", "j", "r"]


def test_hold_and_repeat():
    seen = []
    ai = bare(action_repeat=3).control("a", every=2).control("b")
    ai.on_step(lambda c: seen.append((c["a"], c["b"])))
    ai.reset()
    ai.step([0.1, 0.1])
    ai.step([0.9, 0.9])
    ai.step([0.5, 0.5])
    assert np.allclose(seen, [(0.1, 0.1)] * 3 + [(0.1, 0.9)] * 3 + [(0.5, 0.5)] * 3)


def test_repeat_sums_reward_and_stops_when_done():
    ai = line(action_repeat=4)
    ai.reset()
    _, reward, done, _, _ = ai.step(1)
    assert reward == pytest.approx(-0.4) and not done
    _, reward, done, _, _ = ai.step(1)
    assert reward == pytest.approx(10) and done and ai.s["pos"] == 10


def test_override_and_stop():
    ai = bare().control("steer").control("brake", 0, 1)
    ai.reset()
    ai.override(brake=5)
    ai.step([1, -1])
    assert ai.last_action == {"steer": 1.0, "brake": 1.0}
    ai.release("brake")
    ai.step([1, -1])
    assert ai.last_action["brake"] == 0
    ai.stop_controls()
    ai.step([1, 1])
    assert ai.last_action == {"steer": 0.0, "brake": 0.0}
    ai = line()
    ai.reset()
    ai.override("Left")
    ai.step(1)
    assert ai.last_action == "Left" and ai.s["pos"] == 4


def test_errors():
    with pytest.raises(ActionError, match="No actions"):
        bare().check()
    with pytest.raises(ActionError, match="already"):
        bare().control("a").control("a")
    with pytest.raises(ActionError, match="less than"):
        bare().control("a", 1, 0)
    with pytest.raises(ActionError, match="needs a function"):
        bare().action("a", 5)
    with pytest.raises(ActionError, match="no control named"):
        target().override(nope=1)
    with pytest.raises(ActionError, match="unknown actions"):
        bare().combo("x", "y")


def test_duplicate_actions_both_run():
    log = []
    with pytest.warns(UserWarning, match="two actions"):
        ai = bare().action("a", lambda: log.append(1)).action("a", lambda: log.append(2))
    ai.reset()
    ai.step(0)
    ai.step(1)
    assert log == [1, 2]


def test_legal_masks():
    ai = line(legal_fn=lambda: ["Right"])
    assert ai.action_masks().tolist() == [False, True]
    ai.reset()
    ai.step(0)  # illegal, so replaced
    assert ai.last_action == "Right"
    ai = bare(legal_fn=lambda: {"c": [0, 2]}).toggle("t").choice("c", 3)
    assert ai.action_masks().tolist() == [True, True, True, False, True]
    with pytest.raises(ActionError, match="no legal option"):
        line(legal_fn=lambda: []).action_masks()
    with pytest.raises(ActionError, match="outside"):
        bare(legal_fn=lambda: [9]).choice("c", 3).action_masks()
