"""Two different brains in one turn-based game: a mouse after cheese, and a cat after the mouse."""
import os

import numpy as np

from rlhook import RLHook

SIZE = 6
MOVES = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0), "wait": (0, 0)}
MOUSE, CAT = 0, 1
g = {}


def reset():
    spots = np.random.permutation(SIZE * SIZE)[:3]
    mouse, cat, cheese = [np.array(divmod(int(s), SIZE)) for s in spots]
    g.update({MOUSE: mouse, CAT: cat, "cheese": cheese, "turn": MOUSE})


def see(player):
    me, other = g[player], g[1 - player]
    return np.concatenate([me, other - me, g["cheese"] - me]) / SIZE


def legal(player):
    # Only the mouse may wait. Neither may leave the board.
    return [m for m, step in MOVES.items() if (player == MOUSE or m != "wait") and np.all((g[player] + step >= 0) & (g[player] + step < SIZE))]


def play(move):
    g[g["turn"]] = g[g["turn"]] + MOVES[move]
    g["turn"] = 1 - g["turn"]


def caught():
    return np.array_equal(g[MOUSE], g[CAT])


def fed():
    return np.array_equal(g[MOUSE], g["cheese"]) and not caught()


def reward(player):
    result = 1.0 if fed() else -1.0 if caught() else 0.0
    return result if player == MOUSE else -result


ai = RLHook(
    see, reset, reward, lambda: fed() or caught(), legal_fn=legal, turn_fn=lambda: g["turn"],
    self_play="separate", second_brain={"brain_size": (128, 128)}, brain_size=(64, 64),
    learning_rate=1e-3, time_limit=30, model_path="cat_and_mouse",
)  # fmt: skip
ai.choice("move", list(MOVES), play)

if __name__ == "__main__":
    ai.train(steps=int(os.environ.get("STEPS", 60_000)))
    for name, rival in (("a random player", "random"), ("each other", "each other")):
        result = ai.evaluate(episodes=200, opponent=rival)
        print(f"Against {name}: mouse {result[MOUSE].mean_reward:.2f}, cat {result[CAT].mean_reward:.2f}")
