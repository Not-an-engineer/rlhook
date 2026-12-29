"""Two-player game learned only by playing itself. chess_self_play.py has the same shape."""
import os

import numpy as np

from rlhook import RLHook

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
board = np.zeros(9, int)  # +1 is player 0, -1 is player 1


def winner():
    for line in LINES:
        if abs(board[list(line)].sum()) == 3:
            return 0 if board[line[0]] == 1 else 1
    return None


def turn():
    return int(board.sum())  # 0 when level, 1 when player 0 is one ahead


def play(square):
    board[square] = 1 if turn() == 0 else -1


def see(player):
    mine = 1 if player == 0 else -1
    return np.concatenate([board == mine, board == -mine])  # always from the mover's side


def reward(player):
    won = winner()
    return 0.0 if won is None else 1.0 if won == player else -1.0


ai = RLHook(
    see, lambda: board.fill(0), reward, lambda: winner() is not None or board.all(),
    legal_fn=lambda: np.flatnonzero(board == 0), turn_fn=turn, self_play=True, learning_rate=1e-3, model_path="tictactoe",
)  # fmt: skip
ai.choice("square", 9, play)

if __name__ == "__main__":
    ai.train(steps=int(os.environ.get("STEPS", 100_000)))
    print("Against random moves:", ai.evaluate(episodes=200))
