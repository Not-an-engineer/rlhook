"""self_play="separate": one brain per player in a turn-based game."""
import os

import numpy as np
import pytest
from games import nim

import rlhook
from rlhook import RLHook, RLHookError

SMALL = {"n_steps": 64, "batch_size": 64, "n_epochs": 2}


def two(**kw):
    return nim(**{"self_play": "separate", "algorithm_params": SMALL, **kw})


def weights(hook):
    return np.concatenate([p.detach().numpy().ravel() for p in hook.model.policy.parameters()])


def test_both_brains_learn_their_own_side():
    ai = two(seed=1, learning_rate=1e-3, algorithm_params={"n_steps": 512, "batch_size": 128, "ent_coef": 0.02})
    ai.train(steps=12_000, rounds=6)
    # From 10 stones the first player can always win, so player 0 should beat even a trained player 1.
    result = ai.evaluate(100)
    assert set(result) == {0, 1}
    assert result[0].mean_reward > 0.75 and result[1].mean_reward > 0.3
    assert ai.evaluate(50, opponent="each other")[0].mean_reward > 0.75
    ai.g.reset()
    ai.begin_episode()
    assert ai.act(execute=False) == {"take": 2}
    ai.g.stones, ai.g.turn = 7, 1  # now it's player 1's move, and leaving 4 wins
    assert ai.act() == {"take": 3} and ai.g.stones == 4


def test_each_player_only_plays_its_seat_and_learns_separately():
    ai = two()
    ai.train(steps=128, rounds=2)
    assert ai.stats.episodes and ai.second.stats.episodes and ai.stats is not ai.second.stats
    assert not np.array_equal(weights(ai), weights(ai.second))
    for hook, seat in ((ai, 0), (ai.second, 1)):
        for i in range(20):
            hook.reset(seed=i)
            assert hook._player == seat and ai.g.turn == seat


def test_one_stands_still_while_the_other_learns():
    ai, seen = two(), []

    def watch(hook):
        seen.append((weights(ai).sum(), weights(ai.second).sum()))
        return False

    ai.train(steps=128, rounds=1, stop_when=watch)
    first, second = np.array(seen[:128]), np.array(seen[128:])
    assert np.ptp(first[:, 1]) == 0 and np.ptp(second[:, 0]) == 0
    assert np.ptp(first[:, 0]) > 0 and np.ptp(second[:, 1]) > 0


def test_save_load_resume_and_checkpoints():
    ai = two(model_path="duo")
    ai.train(steps=128, rounds=2, save_every=64)
    assert {"duo_player0.zip", "duo_player1.zip"} <= set(os.listdir())
    assert "duo_player1_64_steps.zip" in os.listdir("checkpoints")
    again = two(model_path="duo").load()
    assert np.array_equal(weights(again), weights(ai)) and np.array_equal(weights(again.second), weights(ai.second))
    again.train(steps=64, resume=True, rounds=1)
    assert again.model.num_timesteps == again.second.model.num_timesteps == 192
    assert ai.save("copy.zip") == "copy_player0.zip" and os.path.exists("copy_player1.zip")
    assert two(model_path="copy").act()["take"] in (1, 2, 3)  # loads both by itself
    with pytest.raises(FileNotFoundError):
        two(model_path="nothing").act()


def test_different_settings_per_player():
    ai = two(brain_size=(8,), second_brain={"brain_size": (24, 24), "algorithm": "dqn", "algorithm_params": {"learning_starts": 10}})
    with pytest.warns(rlhook.RLHookWarning, match="can't see which moves"):
        ai.train(steps=128, rounds=2)
    assert type(ai.model).__name__ == "MaskablePPO" and type(ai.second.model).__name__ == "DQN"
    assert ai.model.policy.net_arch == [8] and ai.second.model.policy.net_arch == [24, 24]
    fresh = two(brain_size=(8,), second_brain={"brain_size": (24, 24)}).load()
    fresh.watch(episodes=2)
    assert type(fresh.second.model).__name__ == "DQN"


def test_players_can_see_different_things():
    ai = two()
    game = ai.g
    ai.obs_fn = lambda player: [game.stones] if player == 0 else np.eye(11)[game.stones]
    ai.train(steps=128, rounds=2)
    assert ai.observation_space.shape == (1,) and ai.second.observation_space.shape == (11,)
    ai.watch(episodes=1)
    assert ai.evaluate(2, opponent="each other")[1].episodes == 2


def make():
    return two()


def test_multicore():
    ai = RLHook.parallel(make, model_path="cores")
    ai.train(steps=256, cores=2, rounds=2)
    assert ai.stats.episodes and ai.second.stats.episodes
    ai.train(steps=128, cores=2, rounds=1, resume=True)
    assert ai.second.model.num_timesteps == 384


def test_eval_every_keeps_the_best_pair():
    ai = RLHook.parallel(make, model_path="duo", learning_rate=1e-3)
    ai.train(steps=2000, rounds=3, eval_every=250, eval_episodes=20)
    for side in (ai, ai.second):
        scores = [e["mean_reward"] for e in side.stats.evaluations]
        assert len(scores) >= 5 and max(scores) >= scores[0]
    best = two(model_path="duo").load("duo_best")  # both brains, in one go
    top = max(e["mean_reward"] for e in ai.stats.evaluations)
    assert best.evaluate(200)[0].mean_reward > top - 0.5
    ai = two()
    ai.train(steps=256, rounds=1, eval_every=64, eval_env=two())
    assert os.path.exists("rlhook_brain_best_player1.zip")


def test_stop_ends_both():
    ai = two()
    ai.train(steps=10_000, stop_when=lambda h: h.stats.total_steps >= 50)
    assert ai.stats.total_steps == 50 and ai.second.stats.total_steps == 0


def test_strictly_alternating_without_turn_fn():
    ai = two()
    ai.turn_fn = None
    ai.train(steps=64, rounds=1)
    ai.g.reset()
    ai.begin_episode()
    ai._turn = 0
    ai.act()
    assert ai._whose_turn() == 1
    ai.act()
    assert ai.g.turn == 0 or ai.g.winner is not None


def test_errors():
    with pytest.raises(RLHookError, match="True, False or 'separate'"):
        nim(self_play="both")
    with pytest.raises(RLHookError, match="only applies"):
        nim(second_brain={"brain_size": (8,)})
    with pytest.raises(RLHookError, match="can't change"):
        two(second_brain={"time_limit": 3})
    with pytest.raises(RLHookError, match="other brain"):
        two(opponent=lambda: 1).check()
    with pytest.raises(RLHookError, match="only one brain"):
        _ = nim().second
    with pytest.raises(RLHookError, match="second copy"):
        two().train(steps=1, eval_every=5)
    with pytest.raises(RLHookError, match="train both"):
        two().second.train(steps=1)


@pytest.mark.parametrize("mode", [True, "separate"])
def test_games_won_on_the_first_move_are_dealt_again(mode):
    ai = nim(self_play=mode, algorithm_params=SMALL)
    game = ai.g
    ai.reset_fn = lambda: (game.reset(), setattr(game, "stones", int(np.random.choice([2, 10]))))  # 2 can end at once
    ai.train(steps=300)


def test_a_game_that_is_always_over_is_explained():
    ai = two()
    ai.done_fn = lambda: True
    with pytest.raises(RLHookError, match="100 times"):
        ai.second.reset()
