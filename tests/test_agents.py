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
