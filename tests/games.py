"""Tiny games shared by the tests."""
import numpy as np

import rlhook
from rlhook import RLHook


def line(obs=None, **kw):
    """The README game: walk from 5 to 10."""
    s = {"pos": 5}
    ai = RLHook(
        obs or (lambda: [s["pos"]]), lambda: s.update(pos=5),
        lambda: 10.0 if s["pos"] == 10 else -0.1, lambda: s["pos"] <= 0 or s["pos"] >= 10, **{"verbose": 0, **kw},
    )  # fmt: skip
    ai.action("Left", lambda: s.update(pos=s["pos"] - 1)).action("Right", lambda: s.update(pos=s["pos"] + 1))
    ai.s = s
    return ai


def target(**kw):
    """Continuous: move x to 0.5."""
    s = {"x": 0.0}
    ai = RLHook(
        lambda: [s["x"]], lambda: s.update(x=float(np.random.uniform(-1, 1))), lambda: -abs(s["x"] - 0.5),
        **{"verbose": 0, "time_limit": 20, **kw},
    )  # fmt: skip
    ai.control("push", -0.3, 0.3, lambda v: s.update(x=s["x"] + v))
    ai.s = s
    return ai


class Nim:
    """Take 1-3 stones; whoever takes the last one wins. Multiples of 4 lose."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.stones, self.turn, self.winner = 10, 0, None

    def take(self, n):
        assert 1 <= n <= min(3, self.stones), "illegal move"
        self.stones -= n
        if self.stones == 0:
            self.winner = self.turn
        self.turn = 1 - self.turn


def nim(**kw):
    g = Nim()
    ai = RLHook(
        lambda: np.eye(11)[g.stones], g.reset,
        lambda player: 0.0 if g.winner is None else (1.0 if g.winner == player else -1.0),
        lambda: g.winner is not None,
        legal_fn=lambda: [n for n in (1, 2, 3) if n <= g.stones],
        turn_fn=lambda: g.turn, **{"self_play": True, "verbose": 0, **kw},
    )  # fmt: skip
    ai.choice("take", [1, 2, 3], g.take)
    ai.g = g
    return ai


class TinyNet(rlhook.networks.BaseFeaturesExtractor):
    def __init__(self, space, size=8):
        import torch

        super().__init__(space, size)
        self.net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(int(np.prod(space.shape)), size))

    def forward(self, x):
        return self.net(x)
