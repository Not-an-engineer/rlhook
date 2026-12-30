"""Training in the background while a game runs."""
import json
import os
import signal
import subprocess
import sys
import time

import games
import pytest

from rlhook import RLHook, RLHookError, RLHookWarning

GAME = os.path.join(os.path.dirname(__file__), "bg_game.py")


def alive(pid):
    if os.name == "nt":
        return str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[1].split()[0] != "Z"
    except OSError:
        return False


def play(how, kill=False):
    game = subprocess.Popen([sys.executable, GAME, how], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if kill:
        lines = []
        for line in game.stdout:
            lines.append(line)
            if line.startswith("{"):
                break
        game.kill()
        game.wait()
        out = "".join(lines)
    else:
        out = game.communicate(timeout=150)[0]
    return [json.loads(x) for x in out.splitlines() if x.startswith("{")], out


def status():
    with open("brain_training/status.json") as f:
        return json.load(f)


@pytest.mark.parametrize("how", ["stop", "end", "error", "crash", "hang"])
def test_it_saves_and_ends_however_the_game_ends(how):
    rows, out = play(how, kill=how == "hang")
    now = rows[0]
    assert now["start"] < 5 and now["changes"] >= 3 and now["state"] == "training" and now["first"] in ("Left", "Right")
    assert now["episodes"] >= 50 and set(now["parts"]) == {"goal", "time"}
    until = time.time() + 40
    while alive(now["pid"]) and time.time() < until:
        time.sleep(0.2)
    assert not alive(now["pid"])
    end = status()
    assert end["state"] == "stopped" and end["error"] is None
    ai = make()
    ai.load()
    assert ai.model.num_timesteps == end["steps"] >= now["steps"]
    if how == "stop":
        assert rows[1]["brain"] == rows[1]["steps"] == end["steps"]
    assert not [f for f in os.listdir(".") if f.endswith(".part")]


def make(**kw):
    import bg_game

    return RLHook.parallel(bg_game.make_game, model_path="brain", **kw)


def finish(run, ai=None):
    assert run.wait(90)
    return run.stats


def test_stats_carry_on_after_a_resume():
    ai = make()
    first = finish(ai.start_training(steps=2048, cores=1))
    assert first.state == "finished" and first.total_steps == 2048 and first.episodes > 10
    assert ai.refresh(wait=True) and ai.model.num_timesteps == 2048 and not ai.refresh(wait=True)
    ai = make()
    run = ai.start_training(steps=1024, cores=1)
    assert run.stats.episodes == first.episodes  # there before the first new result
    second = finish(run)
    assert second.total_steps == 3072 and second.episodes > first.episodes
    steps = [r["step"] for r in second.history]
    assert steps == sorted(steps) and second.history[: len(first.history)] == first.history
    # Results from steps that were never saved are dropped, and so is a line cut short by a crash.
    with open("brain_training/history.jsonl", "ab") as f:
        f.write(json.dumps({**second.history[-1], "step": 99_999}).encode() + b'\n{"step": 5, "epis')
    third = finish(make().start_training(steps=512, cores=1))
    assert third.total_steps == 3584 and max(r["step"] for r in third.history) <= 3584
    fresh = finish(make().start_training(steps=512, cores=1, resume=False))
    assert fresh.total_steps == 512 and fresh.episodes < first.episodes


def test_pause_and_unpause():
    ai = make()
    run = ai.start_training(cores=1)
    until = time.time() + 60
    while run.stats.total_steps < 500 and time.time() < until:
        time.sleep(0.1)
    run.pause()
    while run.stats.state != "paused" and time.time() < until:
        time.sleep(0.1)
    time.sleep(1.5)
    then = run.stats.total_steps
    time.sleep(1.5)
    assert run.stats.total_steps == then and run.stats.state == "paused"
    run.unpause()
    while run.stats.total_steps == then and time.time() < until:
        time.sleep(0.1)
    assert run.stats.total_steps > then
    run.pause()
    assert run.stop().state == "stopped" and not run.running


def broken():
    import bg_game

    ai = bg_game.make_game()
    ai.time_limit = None
    ai.done_fn = lambda: 1 / 0
    return ai


def test_problems_are_reported():
    with pytest.raises(RLHookError, match="parallel"):
        games.line().start_training()
    ai = RLHook.parallel(broken, model_path="brain")
    run = ai.start_training(cores=1)
    s = finish(run)
    assert s.state == "failed" and "division by zero" in s.error and "ZeroDivisionError" in open("brain_training/log.txt").read()
    with pytest.warns(RLHookWarning, match="division by zero"):
        ai.refresh()
    ai = make()
    run = ai.start_training(cores=1)
    with pytest.raises(RLHookError, match="already training"):
        ai.start_training()
    run.stop()
    with pytest.raises(RLHookError, match="render_fn"):
        ai.start_training(render_fn=print)
    make().train(steps=256)
    with pytest.raises(RLHookError, match="different brain_size"):  # right away, not from the other process
        make(brain_size=(8, 8)).start_training()


def test_two_trainings_of_one_brain_dont_mix():
    one = make().start_training(cores=1)
    until = time.time() + 60
    while one.stats.state != "training" and time.time() < until:
        time.sleep(0.1)
    two = make().start_training(steps=512, cores=1)  # e.g. the game was closed and opened again quickly
    time.sleep(4)
    assert two.running and one.stats.state == "training"
    steps = one.stop().total_steps
    assert finish(two).total_steps >= steps + 512


def test_two_brains_in_the_background():
    ai = RLHook.parallel(nim, model_path="brain", algorithm_params={"n_steps": 128, "batch_size": 64}, brain_size=(16,))
    run = ai.start_training(cores=1, save_seconds=0.5)
    until = time.time() + 80
    while not (os.path.exists("brain_player1.zip") and ai.refresh()) and time.time() < until:
        time.sleep(0.05)
    assert run.stop().state == "stopped"
    assert ai.model is not None and ai.second.model is not None
    ai.g.reset()
    assert ai.act()["take"] in (1, 2, 3)


def nim():
    return games.nim(self_play="separate")


@pytest.mark.skipif(os.name == "nt", reason="Windows sends Ctrl+C to whole consoles")
def test_ctrl_c_in_the_terminal():
    signal.signal(signal.SIGINT, signal.default_int_handler)  # "ignored" would be inherited, as when tests run in the background
    game = subprocess.Popen([sys.executable, GAME, "hang"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    line = ""
    while not line.startswith("{"):
        line = game.stdout.readline()
    os.killpg(game.pid, signal.SIGINT)  # reaches the game, the trainer and its workers, like a terminal does
    game.communicate(timeout=60)
    assert status()["state"] == "stopped" and not alive(json.loads(line)["pid"])
