import numpy as np
import pytest
from games import nim

from rlhook import MultiAgent, RLHook, RLHookError

SMALL = {"n_steps": 64, "batch_size": 64, "n_epochs": 2}


def test_self_play_never_moves_illegally_and_learns():
    ai = nim(seed=0, algorithm_params={"n_steps": 512, "batch_size": 128, "ent_coef": 0.02, "learning_rate": 1e-3})
    ai.train(steps=20_000, progress_bar=False, self_play_every=2000)
    assert len(ai._pool) > 3
    assert ai.evaluate(200).mean_reward > 0.8  # against random play
    # From 10 stones the winning move is 2, leaving a multiple of 4.
    ai.g.reset()
    ai.begin_episode()
    assert ai.act(execute=False) == {"take": 2}


def test_self_play_rewards_from_both_seats():
    ai = nim()
    wins = {1.0: 0, -1.0: 0}
    for i in range(200):
        ai.reset(seed=i)
        while True:
            _, r, done, _, _ = ai.step(ai._legal_sample())
            if done:
                assert r == (1.0 if ai.g.winner == ai._player else -1.0)
                wins[r] += 1
                break
            assert ai.g.turn == ai._player and r == 0
    assert min(wins.values()) > 50


def test_external_engine_and_multicore():
    ai = nim(opponent=lambda legal: legal[0], algorithm_params=SMALL)
    ai.train(steps=64, progress_bar=False)
    par = RLHook.parallel(lambda: nim(algorithm_params=SMALL))
    par.train(steps=256, cores=2, progress_bar=False, self_play_every=64)
    par.watch(episodes=1)
    par.train(steps=128, cores=2, progress_bar=False, resume=True, self_play_every=64)


def test_self_play_needs_player():
    with pytest.raises(RLHookError, match="reward_fn"):
        RLHook(lambda: [0], lambda: None, lambda: 0, lambda: False, self_play=True).action("a").check()


def race(policies="shared", per_agent=False, **kw):
    names = ["a", "b", "c"]
    x = {}

    def drive(actions):
        for name, c in actions.items():
            x[name] += c["gas"]

    game = MultiAgent(
        names, lambda a: [x[a]], lambda: x.update(dict.fromkeys(names, 0.0)), lambda a: x[a] / 10,
        (lambda a: x[a] > 3) if per_agent else (lambda: max(x.values()) > 3), policies=policies, time_limit=20, verbose=0, **kw,
    )  # fmt: skip
    game.control("gas", 0, 1).on_step(drive)
    return game


@pytest.mark.parametrize("policies,brains", [("shared", 1), ("separate", 3), ({"a": "x", "b": "x", "c": "y"}, 2)])
@pytest.mark.parametrize("per_agent", [False, True])
def test_multi_agent(policies, brains, per_agent):
    game = race(policies, per_agent, algorithm_params=SMALL, brain_size=(8,), algorithm="ppo")
    stats = game.train(steps=600, rounds=2)
    assert len(stats) == brains and all(s.episodes for s in stats.values())
    again = race(policies, per_agent, brain_size=(8,)).load()
    out = again.evaluate(2)
    assert set(out) == {"a", "b", "c"}
    again.reset()
    assert 0 <= again.act()["a"]["gas"] <= 1
    game.train(steps=200, resume=True)
    again.watch(episodes=1)


def test_agent_that_finishes_waits():
    game = race(per_agent=True, algorithm="ppo")
    game._build()
    from rlhook.multiagent import _AgentsVecEnv

    vec = _AgentsVecEnv(game, "shared")
    vec.reset()
    episodes = {0: 0, 1: 0, 2: 0}
    for _ in range(9):
        _, r, d, infos = vec.step(np.array([[1.0], [0.0], [-0.5]]))
        for i, info in enumerate(infos):
            episodes[i] += "episode" in info
    assert episodes[0] == 1 and d[0] and r[0] == 0 and not d[2]


def test_multi_agent_legal_and_different_controls():
    pos = {"cop": 0, "thief": 5}

    def move(agent, d):
        assert not (agent == "cop" and d == -1)
        pos[agent] += d

    game = MultiAgent(
        ["cop", "thief"], lambda a: [pos["cop"], pos["thief"]], lambda: pos.update(cop=0, thief=5),
        lambda a: (1 if a == "thief" else -1) * abs(pos["cop"] - pos["thief"]), lambda: pos["cop"] == pos["thief"], policies="separate",
        legal_fn=lambda a: [0, 1] if a == "cop" else [-1, 0, 1], time_limit=30, verbose=0, algorithm_params=SMALL,
    )  # fmt: skip
    game.choice("go", [-1, 0, 1], move)
    game.train(steps=256, rounds=2)


def test_random_opponents_only_while_training():
    ai = nim(algorithm_params=SMALL)
    ai.train(steps=64, progress_bar=False, self_play_every=32)
    ai._random_games = 1.0
    ai.reset()
    assert ai._rival is None
    seen = []
    original = ai._pick_rival
    ai._pick_rival = lambda: (original(), seen.append(ai._rival))
    ai.evaluate(3, opponent="rlhook_brain")
    ai.watch(episodes=2)
    assert len(seen) >= 5 and None not in seen and ai._random_games == 1.0


# ------------------------------------------------------------------ 1.3.0
def tag(legal=False, **kw):
    """A cat chases a mouse on a line of 9 squares."""
    s = {"cat": 0, "mouse": 8, "time": 0}

    def move(who, d):
        s[who] = min(8, max(0, s[who] + d))

    game = MultiAgent(
        ["cat", "mouse"], lambda a: [s["cat"] / 8, s["mouse"] / 8], lambda: s.update(cat=int(np.random.randint(4)), mouse=8),
        lambda a: {"caught": (1.0 if a == "cat" else -1.0) * (s["cat"] == s["mouse"]), "time": -0.01 if a == "cat" else 0.01},
        lambda: s["cat"] == s["mouse"], policies="separate", time_limit=20, verbose=0,
        legal_fn=(lambda a: ["left", "right"] if 0 < s[a] < 8 else ["right"] if s[a] == 0 else ["left"]) if legal else None,
        algorithm_params=SMALL, **kw,
    )  # fmt: skip
    return game.action("left", lambda a: move(a, -1)).action("right", lambda a: move(a, 1))


def tag_legal():
    return tag(True)


def crashing():
    game = tag()
    game.reset_fn = lambda: 1 / 0
    return game


def test_check_summary_and_debug_rewards(capsys):
    game = tag()
    game.brains["cat"].verbose = 1
    game.check()
    assert "Sanity check passed for 'cat'" in capsys.readouterr().out
    text = game.summary()
    assert "2 brains" in text and "Brain 'mouse' controls mouse" in text and "algorithm: ppo" in text and "pick 1 of 2" in text
    report = game.debug_rewards(episodes=8)
    assert set(report) == {"cat", "mouse"} and set(report["cat"].components) == {"caught", "time"}
    assert len(report["cat"].rewards) == 8 and "time" in str(report["cat"])
    assert sum(map(sum, report["cat"].rewards)) == pytest.approx(sum(sum(v) for v in report["cat"].components.values()))
    game.train(steps=128)
    assert game.debug_rewards(2, policy="trained")["mouse"].policy == "trained"
    game.done_fn = lambda: "yes"
    with pytest.raises(RLHookError, match="True or False"):
        game.check()


@pytest.mark.parametrize("make", [tag, tag_legal])
def test_team_on_several_cores(make):
    game = MultiAgent.parallel(make)
    stats = game.train(steps=1024, rounds=2, cores=2)
    for name in ("cat", "mouse"):
        assert game.brains[name].model.num_timesteps == 1024 and stats[name].episodes > 5
        assert set(stats[name].components[0]) == {"caught", "time"}
    game.train(steps=256, cores=2, resume=True, rounds=1)
    assert game.brains["cat"].model.num_timesteps == 1280
    game.evaluate(3)


def test_team_shared_brain_on_cores_learns_the_same_way():
    game = MultiAgent.parallel(shared)
    game.train(steps=4096, cores=2)
    assert game.brains["shared"].model.n_envs == 4
    assert game.evaluate(5)["a"].mean_reward > 5


def shared():
    x = {"a": 0.0, "b": 0.0}
    game = MultiAgent(["a", "b"], lambda n: [x[n] / 10], lambda: x.update(a=0.0, b=0.0), lambda n: 1.0 if n in x and x["moved", n] > 0 else 0.0, time_limit=10, verbose=0,
                      algorithm_params={"n_steps": 64, "batch_size": 64, "learning_rate": 1e-3})  # fmt: skip
    x["moved", "a"] = x["moved", "b"] = 0
    return game.action("up", lambda n: x.update({("moved", n): 1})).action("down", lambda n: x.update({("moved", n): -1}))


def test_team_core_errors():
    with pytest.raises(RLHookError, match="MultiAgent.parallel"):
        tag().train(steps=10, cores=2)
    with pytest.raises(RLHookError, match="must return a MultiAgent"):
        MultiAgent.parallel(lambda: 3)
    game = tag()
    game._make_fn = crashing
    with pytest.raises(RLHookError, match="worker process crashed"):
        game.train(steps=128, cores=2)


def test_pausing_a_team():
    import threading
    import time

    game = tag()
    thread = threading.Thread(target=game.train, kwargs={"steps": 10**6})
    thread.start()
    while not game.stats["cat"].total_steps:
        time.sleep(0.01)
    game.pause()
    time.sleep(0.3)
    then = [s.total_steps for s in game.stats.values()]
    time.sleep(0.4)
    assert [s.total_steps for s in game.stats.values()] == then
    game.unpause()
    time.sleep(0.4)
    game.stop()
    thread.join(30)
    assert sum(s.total_steps for s in game.stats.values()) > sum(then)
