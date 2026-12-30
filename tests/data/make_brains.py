"""How the brains in this folder were made. Run once per release, with that release installed:

    python make_brains.py 1.2.0

Don't remake old ones: their point is that they really come from that release.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SMALL = {"n_steps": 128, "batch_size": 64}


def line(path, **kw):
    """Two buttons and plain numbers."""
    from rlhook import RLHook

    s = {"pos": 5}
    ai = RLHook(lambda: [s["pos"]], lambda: s.update(pos=5), lambda: 10.0 if s["pos"] == 10 else -0.1, lambda: s["pos"] <= 0 or s["pos"] >= 10,
                verbose=0, model_path=path, algorithm_params=SMALL, **kw)  # fmt: skip
    ai.action("Left", lambda: s.update(pos=s["pos"] - 1)).action("Right", lambda: s.update(pos=s["pos"] + 1))
    return ai, s, [{"pos": p} for p in range(1, 10)]


def pile(path, **kw):
    """Turn-based with legal moves and two brains (since 1.1.0)."""
    from rlhook import RLHook

    s = {"left": 7, "turn": 0}
    ai = RLHook(lambda: [s["left"]], lambda: s.update(left=7, turn=0), lambda p: 0 if s["left"] else 1 if s["turn"] != p else -1,
                lambda: s["left"] == 0, legal_fn=lambda: [n for n in (1, 2) if n <= s["left"]], turn_fn=lambda: s["turn"], self_play="separate",
                verbose=0, model_path=path, algorithm_params=SMALL, **kw)  # fmt: skip
    ai.choice("take", [1, 2], lambda n: s.update(left=s["left"] - n, turn=1 - s["turn"]))
    return ai, s, [{"left": n, "turn": t} for n in range(1, 8) for t in (0, 1)]


def dials(path, **kw):
    """Continuous controls and named inputs (since 1.2.0)."""
    from rlhook import RLHook

    s = {"x": 0.0}
    ai = RLHook(lambda: {"x": s["x"], "square": s["x"] ** 2}, lambda: s.update(x=0.0), lambda: -abs(s["x"] - 0.5), time_limit=20,
                verbose=0, model_path=path, algorithm="ppo", algorithm_params=SMALL, normalize=True, **kw)  # fmt: skip
    ai.control("push", -0.3, 0.3, lambda v: s.update(x=s["x"] + v)).toggle("horn")
    return ai, s, [{"x": x / 4} for x in range(-4, 5)]


GAMES = {"1.0.0": line, "1.1.0": pile, "1.2.0": dials}


def moves(ai, state, situations):
    out = []
    for situation in situations:
        state.update(situation)
        ai.begin_episode()
        move = ai.act(execute=False)
        out.append({k: round(float(v), 4) for k, v in move.items()} if isinstance(move, dict) else move)
    return out


if __name__ == "__main__":
    release = sys.argv[1]
    import torch

    import rlhook

    os.chdir(HERE)
    np.random.seed(0)
    torch.manual_seed(0)
    path = f"brain_{release.replace('.', '_')}"
    ai, state, situations = GAMES[release](path, brain_size=(8,))
    ai.train(steps=512, save_every=None)
    with open(f"{path}.json", "w") as f:
        json.dump(moves(ai, state, situations), f)
    print(rlhook.__file__)
