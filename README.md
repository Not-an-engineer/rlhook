# rlhook

**Plug-and-play Reinforcement Learning for any Python game, emulator, or custom simulation.**

Stop wrestling with Gymnasium boilerplate, observation spaces, and policy configs. Just hook four simple functions (`obs`, `reset`, `reward`, `done`) into `RLHook`, register your actions, and call `.train()`.

---

## Features
* **Zero Boilerplate:** No custom `gym.Env` subclasses or space definitions required.
* **Smart Auto-Configuration:** Automatically selects `CnnPolicy` (for images) or `MlpPolicy` (for numbers/grids) and routes to **GPU (`cuda`)** or **CPU** based on your hardware.
* **Built-In Safety Nets:** Runs a pre-flight sanity check before training, saves periodic checkpoints, and catches `Ctrl + C` so you never lose progress.
* **Live Preview & Single-Step Inference:** Watch your AI play in real time during or after training, or call `ai.act()` inside your own game loop.

---

## Installation

```bash
pip install rlhook
```

### Enabling NVIDIA GPU Acceleration (Windows)
By default, `pip` installs the CPU version of PyTorch on Windows. To unlock NVIDIA GPU acceleration (including RTX 40-series and 50-series cards), install CUDA-enabled PyTorch first:

```bash
pip uninstall torch -y
pip install torch torchvision --index-url https://pytorch.org
pip install rlhook
```
*(You can also generate a custom install command for older CUDA versions at [pytorch.org](https://pytorch.org)).*

---

## Quick Start

Here is a complete, working example that teaches an AI to walk to a target in ~5 seconds:

```python
from rlhook import RLHook

# 1. Define your game state and controls
pos = 5

def move_left():
    global pos
    pos -= 1

def move_right():
    global pos
    pos += 1

def reset_game():
    global pos
    pos = 5

# 2. Hook your game into RLHook
ai = (
    RLHook(
        obs_fn=lambda: [pos],                          # What the AI sees
        reset_fn=reset_game,                           # How to restart a round
        reward_fn=lambda: 10.0 if pos == 10 else -0.1, # Score / feedback
        done_fn=lambda: pos <= 0 or pos >= 10,         # Game over condition
    )
    .action("Left", move_left)
    .action("Right", move_right)
)

# 3. Train & watch
ai.train(steps=10_000)
ai.watch(episodes=3, render_fn=lambda: print("Position:", pos))
```

---

## API Reference

### `RLHook(...)`

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `obs_fn` | *Required* | Function returning a number, list, or NumPy array representing what the AI sees. |
| `reset_fn` | *Required* | Function that resets your game to its starting state. |
| `reward_fn` | *Required* | Function returning a `float` score for the latest step. |
| `done_fn` | *Required* | Function returning `True` when the round ends, `False` otherwise. |
| `device` | `"auto"` | `"auto"`, `"cuda"` (NVIDIA GPU), or `"cpu"`. |
| `brain_size` | `(256, 256)` | Hidden layer sizes for the neural network. |
| `learning_rate` | `3e-4` | Step size for PPO weight updates. |
| `model_path` | `"rlhook_brain"` | Filename prefix used when saving/loading `.zip` models. |

### Methods
* **`.action(name, fn)`** — Registers a button or move. Supports method chaining.
* **`.train(steps=50_000, save_every=25_000, resume=False, render_fn=None, render_every=1)`** — Validates your functions, trains the AI with a live progress bar, saves backups to `./checkpoints/`, and saves the final model on completion or `Ctrl + C`.
* **`.watch(render_fn=None, episodes=None)`** — Runs the trained AI indefinitely (or for `episodes` rounds).
* **`.act(execute=True)`** — Picks and optionally executes a single move. Ideal for plugging into an existing game loop.
* **`.check()`** — Runs a 1-step sanity test on your functions without training.
