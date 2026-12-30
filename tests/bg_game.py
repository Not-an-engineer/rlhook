"""A small game with a window, as a user would write it. Run by test_background.py."""
import json
import os
import sys
import time

from rlhook import RLHook

print("window opened by", "a training process" if __name__ == "__mp_main__" else "the game", flush=True)


class Game:
    def __init__(self):
        self.reset()

    def reset(self):
        self.pos, self.time = 5, 0

    def see(self):
        return [self.pos / 10]

    def reward(self):
        return {"goal": 1.0 if self.pos == 10 else 0.0, "time": -0.01}

    def over(self):
        return self.pos <= 0 or self.pos >= 10

    def go(self, d):
        self.pos += d


def make_game():
    g = Game()
    ai = RLHook(g.see, g.reset, g.reward, g.over, time_limit=60, brain_size=(16, 16), algorithm_params={"n_steps": 256}, verbose=0)
    ai.action("Left", lambda: g.go(-1)).action("Right", lambda: g.go(1))
    ai.g = g
    return ai


if __name__ == "__main__":
    how = sys.argv[1]
    ai = RLHook.parallel(make_game, model_path="brain")
    start = time.perf_counter()
    run = ai.start_training(cores=2, save_seconds=1)
    took, slowest, changes, first, until = time.perf_counter() - start, 0.0, 0, None, time.time() + 60
    while time.time() < until and (changes < 3 or run.stats.episodes < 50):
        frame = time.perf_counter()
        changes += ai.refresh()
        move = ai.act()
        first = first or move
        if ai.g.over():
            ai.g.reset()
            ai.begin_episode()
        slowest = max(slowest, time.perf_counter() - frame)
        time.sleep(0.005)
    s = run.stats
    print(json.dumps({"start": took, "slowest": slowest, "changes": changes, "first": first, "state": s.state, "steps": s.total_steps,
                      "episodes": s.episodes, "pid": run._process.pid, "parts": s.history[-1].get("components")}), flush=True)  # fmt: skip
    if how == "crash":
        os._exit(1)
    if how == "error":
        raise ValueError("a bug in the game")
    if how == "hang":  # killed from outside
        while True:  # one long sleep could miss a Ctrl+C that comes just as it starts
            time.sleep(0.05)
    if how == "stop":
        s = run.stop()
        print(json.dumps({"state": s.state, "steps": s.total_steps, "brain": int(ai.model.num_timesteps)}), flush=True)
