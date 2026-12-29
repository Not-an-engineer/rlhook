"""The smallest useful example: walk to a target."""
import os

from rlhook import RLHook

pos = 5


def move(step):
    global pos
    pos += step


def reset():
    global pos
    pos = 5


ai = RLHook(
    obs_fn=lambda: [pos],
    reset_fn=reset,
    reward_fn=lambda: 10.0 if pos == 10 else -0.1,
    done_fn=lambda: pos <= 0 or pos >= 10,
    model_path="quickstart",
)
ai.action("Left", lambda: move(-1)).action("Right", lambda: move(1))

if __name__ == "__main__":
    ai.train(steps=int(os.environ.get("STEPS", 10_000)))
    ai.watch(episodes=1, render_fn=lambda: print("Position:", pos))
