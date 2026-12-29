"""Chess through the python-chess library: pip install python-chess

This learns legal, purposeful chess, but not strong chess. To train against an
engine instead of itself, pass opponent=a_function_that_returns_a_move_number.
"""
import os

import chess
import numpy as np

from rlhook import RLHook

board = chess.Board()


def mirror(square, player):
    return square if player == 0 else chess.square_mirror(square)


def player_now():
    return 0 if board.turn == chess.WHITE else 1


def see(player):
    """12 layers of 8x8, one per piece type and side, from the player's point of view."""
    planes = np.zeros((12, 8, 8), np.float32)
    for square, piece in board.piece_map().items():
        side = 0 if piece.color == (player == 0) else 6
        row, col = divmod(mirror(square, player), 8)
        planes[side + piece.piece_type - 1, row, col] = 1
    return planes


def legal(player):
    """Moves are numbered from * 64 + to. Pawns always promote to a queen."""
    return list({mirror(m.from_square, player) * 64 + mirror(m.to_square, player) for m in board.legal_moves})


def play(number):
    a, b = (mirror(s, player_now()) for s in divmod(int(number), 64))
    move = chess.Move(a, b)
    board.push(move if move in board.legal_moves else chess.Move(a, b, promotion=chess.QUEEN))


def reward(player):
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == (player == 0) else -1.0


ai = RLHook(
    see, board.reset, reward, lambda: board.is_game_over(claim_draw=True),
    legal_fn=legal, turn_fn=player_now, self_play=True, time_limit=150, model_path="chess",
)  # fmt: skip
ai.choice("move", 64 * 64, play)

if __name__ == "__main__":
    ai.train(steps=int(os.environ.get("STEPS", 1_000_000)))
    print("Against random moves:", ai.evaluate(episodes=20))
