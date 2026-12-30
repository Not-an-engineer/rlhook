# rlhook

**Plug-and-play reinforcement learning for any Python game, simulation or Gymnasium environment.**

Give RLHook four functions (what the AI sees, how to restart, the score, when it's over) and what the AI can do. It picks the algorithm and neural network, trains, saves, and plays.

```bash
pip install rlhook
```

## Quick start

```python
from rlhook import RLHook

pos = 5

def move(step):
    global pos
    pos += step

def reset():
    global pos
    pos = 5

ai = RLHook(
    obs_fn=lambda: [pos],                           # what the AI sees
    reset_fn=reset,                                 # how to restart
    reward_fn=lambda: 10.0 if pos == 10 else -0.1,  # score for the last step
    done_fn=lambda: pos <= 0 or pos >= 10,          # is the round over?
)
ai.action("Left", lambda: move(-1)).action("Right", lambda: move(1))

ai.train(steps=10_000)
ai.watch(episodes=3, render_fn=lambda: print("Position:", pos))
```

Every step runs one action, then calls `obs_fn`, `reward_fn` and `done_fn`, in that order.

**Contents:** [Actions](#actions) · [Observations](#observations) · [Rewards](#rewards-and-episodes) · [Training](#training) · [Using a trained AI](#using-a-trained-ai) · [Algorithms](#algorithms) · [Networks](#neural-networks) · [Gymnasium](#gymnasium-and-stable-baselines3) · [Racing](#recipe-racing) · [Chess and self-play](#recipe-chess-and-other-two-player-games) · [Many agents](#many-agents-at-once) · [Watching the network](#watching-the-network) · [Debugging](#debugging) · [Limits](#limits) · [GPU](#gpu)

## Actions

**Discrete** actions are buttons: the AI presses exactly one per step.
**Continuous** controls are dials: the AI sets each one to a number, all at the same time.

| Call | The AI does | Your function gets |
| :--- | :--- | :--- |
| `ai.action("Jump", jump)` | presses one of all the `action`s | nothing |
| `ai.noop()` | may choose to do nothing | - |
| `ai.combo("Jump right", "Jump", "Right")` | presses several actions as one | - |
| `ai.control("steering", -1, 1)` | sets a number in a range | the number |
| `ai.toggle("horn", honk)` | turns a button on or off, independently | `True` / `False` |
| `ai.choice("gear", ["R", "N", "D"], shift)` | picks one option | the option |

Functions are optional for the last three. Usually it's easier to receive everything at once:

```python
ai.control("steering", -1, 1).control("throttle", 0, 1).control("brake", 0, 1).toggle("horn")

@ai.on_step
def drive(c):      # {"steering": 0.35, "throttle": 0.8, "brake": 0.0, "horn": False}
    car.update(c["steering"], c["throttle"], c["brake"])
```

* **No limit:** use `None`, as in `ai.control("force", None, None, scale=10)`, where `scale` is a typical size.
* **Hold a decision:** `RLHook(..., action_repeat=4)` repeats each decision for 4 game steps. `ai.control(..., every=5)` changes only that control every 5 decisions.
* **Take over:** `ai.override(brake=1.0)`, `ai.release("brake")`, and `ai.stop_controls()` for everything at neutral.
* **Inspect:** `ai.last_action` is what ran; `ai.last_results` is what your functions returned.

You can mix all of these. With any continuous control present, on/off buttons become a threshold on a number, and choices become "highest score wins".

## Observations

`obs_fn` can return any of these. The type is detected from the first observation, and the size must stay the same.

| You return | Treated as |
| :--- | :--- |
| a number, list, or array of ints, floats or bools | numbers |
| `uint8` array `(H, W, 3)`, `(H, W, 1)`, `(H, W, 4)` or channels first | image |
| `uint8` array `(H, W)`, at least 36x36 | grayscale image |
| `uint8` array `(T, H, W, C)` | video: frames stacked together |
| other 3D arrays, such as `(12, 8, 8)` | grid (boards, feature maps) |
| a dict or tuple of the above, nested if you like | mixed: each part gets a suitable network |

```python
RLHook(lambda: {"camera": screen(), "speed": car.speed}, ..., image_size=84, grayscale=True, frame_stack=4)
```

* `image_size` is `(height, width)` or one number. Smaller is much faster; 84 is typical.
* `frame_stack=4` shows the last 4 observations, so the AI can see movement.
* `normalize=True` rescales numbers automatically. Use it when values are much larger than about 10.

When detection isn't enough, say what it is:

```python
from rlhook import Audio, Grid, Image, Numbers, Video

RLHook(..., observation={
    "camera": Image(size=84),            # also accepts floats from 0 to 1
    "speed": Numbers(low=0, high=300),   # rescaled to -1..1
    "sound": Audio(bins=32),             # a chunk of samples becomes a spectrogram
})
```

RLHook works on arrays, not files. Read audio and video files with a library such as `soundfile` or `imageio`, and return the pieces from `obs_fn`.

## Rewards and episodes

`reward_fn` returns a number. To see where points come from, use named parts:

```python
reward_fn={
    "progress": lambda: car.gained,
    "crash": lambda: -5.0 if car.crashed() else 0.0,
    "smooth": (lambda: -abs(car.steering), 0.1),   # (function, weight)
}
```

A function that returns a dict of numbers works too. Totals per part appear in `ai.stats`.

* `rlhook.Shaping(lambda: -distance())` rewards getting closer, without the classic trap of paying the AI to hang around near the goal.
* `done_fn` is a real ending (win, crash). `time_limit=500` or `truncated_fn` only cuts the episode short. The difference matters: after a cut, the AI still assumes the future had value.

## Training

```python
stats = ai.train(steps=200_000)
```

| Option | Does |
| :--- | :--- |
| `steps` / `episodes` / `stop_when=lambda ai: ...` | how long to train |
| `resume=True` | continue from the saved brain. A new `learning_rate` is applied; a different `brain_size` or `algorithm` gives an error, since those need a new brain |
| `resume="grow"` | the same, but the game may have gained inputs or actions (see [below](#changing-the-game)) |
| `save_every=25_000` | checkpoints in `./checkpoints` |
| `cores=8` or `"auto"` | many games in parallel (see below) |
| `eval_every=20_000` | test regularly and keep the best as `<model_path>_best.zip` (both brains with `self_play="separate"`) |
| `render_fn`, `render_every` | draw while training; without it training is headless |
| `save_buffer=True` | also save SAC/TD3/DQN memories, for a smoother resume |
| `callback`, `tensorboard` | Stable-Baselines3 callbacks and logs |

Ctrl+C stops early and saves. From another thread or a callback, use `ai.pause()`, `ai.unpause()` and `ai.stop()`. A `stop()` up to 5 seconds before training starts counts too, and leaves the saved brain alone.

`ai.stats` has rewards, lengths, reward parts, evaluations and algorithm losses, with `mean_reward()`, `to_csv(path)` and `to_json(path)`.

### Many cores

Each worker needs its own game, so put the setup in a function:

```python
def build():
    game = MyGame()
    return RLHook(game.see, game.reset, game.score, game.over).action("Jump", game.jump)

if __name__ == "__main__":        # required on Windows and macOS
    ai = RLHook.parallel(build)
    ai.train(steps=1_000_000, cores=8)
```

### While the game is open

`start_training()` trains in its own process, so your window stays smooth, and `refresh()` swaps in the newest brain:

```python
def build():                      # no window in here: training makes its own copies of the game
    game = MyGame()
    return RLHook(game.see, game.reset, game.score, game.over).action("Jump", game.jump)

if __name__ == "__main__":        # required, or training would open your game again
    ai = RLHook.parallel(build)
    run = ai.start_training()     # all cores but one; continues from the saved brain
    while playing:
        ai.refresh()              # cheap: call it every frame
        ai.act()                  # random moves until there is a first brain
        show(run.stats.mean_reward(), run.stats.total_steps)
    run.stop()                    # saves, and loads the final brain
```

* `run.stats` has `state`, `total_steps`, `steps_per_second`, `episodes`, `mean_reward()`, `best_reward` and `history` (for a graph). It carries on after a resume.
* `run.pause()`, `run.unpause()`, `run.running`, `run.wait()`. For a button that doesn't freeze the window, use `run.stop(wait=False)`.
* The brain is saved every 10 seconds (`save_seconds=10`). If the game closes or crashes, training notices, saves and ends.
* Everything about it is in the folder `<model_path>_training`, with `log.txt` if something went wrong.

[`examples/train_while_playing.py`](https://github.com/Not-an-engineer/rlhook/blob/main/examples/train_while_playing.py) is a complete game.

### Changing the game

A brain only fits the inputs and actions it was trained with. When you add some, keep what it learned:

```python
ai.train(steps=200_000, resume="grow")      # also start_training(resume="grow")
```

* **New inputs** have no influence at first, so it plays exactly as before. Add them at the end of the list. With a dict, or with `input_names`, they can go anywhere.
* **New actions, options and controls** can go anywhere. The AI's favorite moves stay the same at first, but it does try the new ones while training.
* Taking something out isn't possible. Keep sending 0 for an input you don't need, and use `legal_fn` for a move that's gone.
* It works for PPO and A2C brains. The old brain is kept as `<model_path>_before_growing.zip`.

### Finding better settings

```python
print(ai.tune(minutes=20))       # a table of what it tried, and the code to keep the winner
ai.train(steps=500_000)          # uses the winner
```

Your current settings are always among the candidates and stay unless something clearly beats them. Your saved brain isn't touched. Scores from short trainings are a hint, not proof: more minutes make it more reliable.

## Using a trained AI

```python
ai.act()                    # one move in your own game loop; returns "Jump" or {"steering": 0.35, ...}
ai.act(execute=False)       # just ask, run nothing
ai.begin_episode()          # call at the start of each round (needed for frame_stack, memory, action_repeat, every=)
ai.watch(episodes=3, fps=30)
ai.evaluate(episodes=20)                                   # average score
ai.evaluate(20, envs={"city": city_ai, "forest": forest_ai})  # on other levels
ai.save("good.zip"); ai.load("good.zip")
ai.raw_output()["controls"]  # by name: {"Jump": 0.8, ...}, or {"mean": 0.35, "spread": 0.1} per dial
```

Call `act()` once per game step. With `action_repeat=4` it decides on every 4th call and repeats that decision in between, just like in training.

The brain loads by itself from `model_path` when needed. The file remembers its algorithm. Only load brains from people you trust: like most PyTorch model files, they can contain code.

### Sharing a game without PyTorch

PyTorch is a huge download for someone who only wants to play. Export the brain instead:

```python
ai.export("neon_brain")          # writes neon_brain.npz and neon_brain.py
```

Put both files next to your game. The player needs only NumPy:

```python
from neon_brain import Brain

brain = Brain()
move = brain.act(see())          # what obs_fn returns -> "Jump", or {"steering": 0.35, ...}
```

It makes the same moves as `ai.act(execute=False)`, and follows the same rules: once per game step, and `brain.begin_episode()` when a round starts. With legal moves, pass them: `brain.act(see(), legal=[...])`. It covers PPO, A2C, DQN, SAC and TD3 with every kind of observation, but not `memory=True` or your own network classes. An exported file contains only numbers and settings, never code.

## Algorithms

`algorithm="auto"` chooses, and training prints the reason. `ai.explain_algorithm()` shows it any time.

| Situation | Choice |
| :--- | :--- |
| buttons, choices, toggles | PPO |
| `legal_fn` is set | maskable PPO |
| `memory=True` | recurrent PPO |
| continuous controls, one core, no images | SAC |
| continuous controls, many cores or images | PPO |

Choose yourself with `algorithm="ppo"`, `"a2c"`, `"dqn"`, `"sac"`, `"td3"`, `"maskable_ppo"` or `"recurrent_ppo"`. DQN needs a single choice per step; SAC and TD3 need continuous controls. A bad match gives an error that says what fits.

```python
RLHook(..., algorithm="sac", learning_rate=1e-3, algorithm_params={"batch_size": 512, "gamma": 0.98})
```

The implementations are [Stable-Baselines3](https://stable-baselines3.readthedocs.io) and sb3-contrib, so their parameters apply. For your own, pass a class with the same interface, or `rlhook.register_algorithm("mine", MyAlgorithm, actions=["discrete"])`.

## Neural networks

Numbers use a plain network (MLP), images and grids a CNN, mixed observations both. `memory=True` adds an LSTM.

```python
RLHook(..., brain_size=(128, 128, 64), activation="tanh")
RLHook(..., features_extractor=MyExtractor, features_params={"size": 128})  # an SB3 BaseFeaturesExtractor
RLHook(..., policy_params={"net_arch": {"pi": [64], "vf": [256]}})          # any SB3 policy_kwargs
```

## Gymnasium and Stable-Baselines3

```python
ai = RLHook.from_env("CartPole-v1")          # an id, an environment, or a function that makes one
ai.train(steps=50_000, cores=4)
```

`Discrete`, `Box`, `MultiDiscrete`, `MultiBinary`, `Dict` and `Tuple` work for observations and actions, nested too. All other settings still apply, including your own `reward_fn`.

It works the other way as well. An `RLHook` **is** a Gymnasium environment:

```python
from stable_baselines3 import PPO
PPO("MlpPolicy", ai).learn(10_000)
```

**From a class:** `RLHook.from_class(MyGame)` uses the methods `observe`, `reset`, `reward`, `done`, and an `actions` list or `controls` dict.
**From a dict or JSON:** `RLHook.from_config({...}, functions=globals())`.

## Recipe: racing

```python
def build():
    car = Car()
    ai = RLHook(
        obs_fn=lambda: [car.offset, car.angle, car.speed, *car.road_ahead()],
        reset_fn=car.restart,             # pick a random track here to train on many
        reward_fn={
            "progress": lambda: car.gained,      # negative when driving backwards
            "crash": lambda: -5.0 if car.crashed() else 0.0,
            "lap": lambda: 20.0 if car.lap_done() else 0.0,
        },
        done_fn=lambda: car.crashed() or car.lap_done(),
        time_limit=600,
    )
    ai.control("steering", -1, 1).control("throttle", 0, 1).control("brake", 0, 1)
    ai.on_step(car.drive)
    return ai

if __name__ == "__main__":
    ai = RLHook.parallel(build)
    ai.train(steps=300_000, cores="auto")
```

## Recipe: chess and other two-player games

Three extras: `self_play=True`, `legal_fn`, and functions that take the `player` (0 or 1).

```python
ai = RLHook(
    obs_fn=lambda player: planes(board, player),     # from that player's side, e.g. (12, 8, 8)
    reset_fn=board.reset,
    reward_fn=lambda player: result(board, player),  # 1 win, -1 loss, 0 otherwise
    done_fn=board.is_game_over,
    legal_fn=lambda player: legal_numbers(board),    # moves allowed right now
    turn_fn=lambda: 0 if board.turn else 1,          # leave out if turns simply alternate
    self_play=True,
)
ai.choice("move", 64 * 64, play)                     # play(number) makes the move

ai.train(steps=1_000_000)
ai.evaluate(100)                     # against random moves
ai.evaluate(100, opponent="old.zip") # against another brain
```

It trains against copies of itself from different moments, plus a random player in a fifth of the games, so surprising moves don't throw it off. If it learns slowly, try `learning_rate=1e-3`. To use an engine instead, pass `opponent=`, a function that returns a move. In your own game against a human, call `ai.act()` when it's the AI's turn.

### A brain for each player

`self_play=True` trains one brain that plays both sides. That's usually best when both sides are alike, as in chess. When they have different jobs, or you want two AIs to compete, give each player its own:

```python
ai = RLHook(..., self_play="separate", second_brain={"brain_size": (128, 128)})

ai.train(steps=60_000, rounds=10)          # steps are per brain
ai.evaluate(100)                           # {0: ..., 1: ...}, each against random moves
ai.evaluate(100, opponent="each other")
ai.act()                                   # the brain whose turn it is makes the move
ai.second.stats                            # player 1's side: stats, inspect_model(), raw_output()...
```

The brains take turns learning: one learns while the other plays without changing, then they swap, `rounds` times. They are saved as `<model_path>_player0.zip` and `<model_path>_player1.zip`.

`second_brain` holds the settings that differ for player 1, such as the algorithm, `brain_size` or `learning_rate`; leave it out to use the same ones. `obs_fn(player)` may return something different for each player, and `legal_fn(player)` can limit what each may do. `examples/cat_and_mouse.py` shows all of this.

## Many agents at once

For agents that move simultaneously, such as a grid of racing cars or a robot team:

```python
from rlhook import MultiAgent

game = MultiAgent(
    ["red", "blue"],
    obs_fn=lambda name: cars[name].see(), reset_fn=restart,
    reward_fn=lambda name: cars[name].score(), done_fn=lambda name: cars[name].out,
    policies="shared",     # one brain; or "separate"; or {"red": "A", "blue": "B"}
)
game.control("steering", -1, 1)
game.on_step(drive)        # drive({"red": {...}, "blue": {...}})
game.train(steps=500_000)
```

Give teammates the same reward to make them cooperate. Separate brains learn in turns while the others hold still.

To play several games at once, put the setup in a function: `MultiAgent.parallel(build).train(steps=500_000, cores="auto")`. `game.check()`, `print(game.summary())` and `game.debug_rewards()` work as for a single AI.

## Watching the network

See the brain think, live, in its own window (`pip install pygame-ce`, or `pip install rlhook[viewer]`):

```python
ai.train(steps=100_000, show_network=True)   # while it learns
ai.watch(show_network=True)                  # while it plays
ai.show_network()                            # a saved brain; it also reacts to ai.act()
```

* **Dots** are what goes in (left), brain cells (middle) and what the AI does (right). Brighter means more active.
* **Lines** are the weights, which is what training changes. Thicker means stronger; they light up when used. Green pushes up, orange pushes down.
* Large layers show their 12 busiest dots. The button in the window switches to **every dot**, as does `show_network="all"`; a number sets how many.
* Pictures are shown next to the dots the CNN makes of them. With `memory=True` you see the memory too, and with several brains you get them side by side.

Output names come from your actions and controls, and input names from the keys if `obs_fn` returns a dict. For a plain list, name them yourself:

```python
RLHook(..., input_names=["offset", "angle", "speed"])
RLHook(..., input_names={"joints": ["shoulder", "elbow"]})   # for lists inside a dict
```

The window runs as its own program. It costs some speed: about 15 to 25% on a small 2-core machine with a very quick game, and less with more cores or a slower game. It can draw the built-in networks and any `brain_size`, but not custom policies with other layer types.

## Debugging

```python
ai.check()                      # catches most mistakes in your functions
print(ai.debug_rewards())       # what each reward part does, and likely problems
ai.debug_steps(5)               # what it sees, does and earns
print(ai.summary())             # every setting, including automatic ones
ai.recommend()                  # suggested steps, cores and more for this game
ai.inspect_model()              # algorithm, size and layers of the brain
```

**It isn't learning?** Usually one of: the reward has a loophole (`debug_rewards(policy="trained")` shows it), `obs_fn` leaves out something the AI needs, numbers are huge (`normalize=True`), or it needs more steps.

## Limits

* Self-play is for two players taking turns, and can't be combined with `memory`, `frame_stack` or `action_repeat`.
* With `self_play="separate"`, `episodes` and `save_buffer` aren't available in `train`, and both players share one list of controls.
* `legal_fn` works with actions, choices and toggles, not continuous controls or `memory`.
* `MultiAgent` doesn't support `memory`, `action_repeat`, `start_training` or `export`.
* `tune` doesn't work with self-play.
* Chess is learnable, but general algorithms like PPO won't get near a real engine, which also searches ahead.
* The number and size of observations and actions are part of a brain. You can add some with `resume="grow"`; other changes need a new brain.
* Gymnasium's `Text`, `Sequence` and `Graph` spaces aren't supported.
* SAC, TD3 and DQN don't save their memories unless you use `save_buffer=True`.

## GPU

On Windows, `pip` installs the CPU version of PyTorch. For an NVIDIA GPU:

```bash
pip uninstall torch -y
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Pick the right command for your system at [pytorch.org](https://pytorch.org/get-started/locally/). `device="auto"` then uses the GPU where it helps: images and large SAC, TD3 and DQN networks. Small PPO networks are faster on the CPU, so they stay there unless you say `device="cuda"`.

## Upgrading from 0.2

Existing code and brains keep working. See the changelog below for the few differences.

## Changelog

### 1.3.0

**New**

* `ai.start_training()` trains in the background while your game stays open, and `ai.refresh()` picks up the newest brain. If the game closes or crashes, training saves and ends by itself.
* `ai.export("my_brain")` writes a brain that plays with only NumPy installed
* `train(resume="grow")` keeps a trained brain when you add inputs or actions to the game
* `ai.tune(minutes=20)` tries settings on your game and keeps the best
* `eval_every` works with `self_play="separate"`
* `MultiAgent` has `check()`, `summary()`, `debug_rewards()`, `pause()`, `unpause()` and, with `MultiAgent.parallel(...)`, `train(cores=...)`
* `raw_output()["controls"]` gives every control by name, in its own units. The other keys are as before.

**Fixed**

* `act()` ignored `action_repeat` and `every=`, so the AI played a different game from the one it learned. Call it once per game step; it holds each decision as long as in training.
* `resume=True` ignored a new `learning_rate`, which is now applied. A different `brain_size` or `algorithm` was ignored too, and is now a clear error. Settings you leave out still continue as saved.
* `raw_output()` could look from the wrong side in self-play. It now uses the player whose turn it is, or `raw_output(player=...)`. The network window opens on the right side too.
* `MultiAgent` lost named reward parts in `stats` and `evaluate()`
* `stop()` was lost if it came just before training started, and one that came during setup replaced the saved brain with an untrained one. Now training doesn't start and the brain stays as it was.

### 1.2.0

* `show_network()`: a window with the live neural network, also as `train(show_network=True)` and `watch(show_network=True)`, for one brain or several side by side
* `input_names` and `output_names` to label it

### 1.1.0

* `self_play="separate"`: two-player turn-based games with a brain for each player, and `second_brain` for giving player 1 different settings
* `train(rounds=...)`, `ai.second`, and `evaluate(opponent="each other")` to go with it
* Fixed: self-play stopped with an error if a game was over before the AI's first turn. It now starts a new game.

### 1.0.0

**New**

* Continuous controls, on/off toggles, choices, combos and no-ops, all usable together
* SAC, TD3, DQN, A2C, maskable PPO, recurrent PPO and custom algorithms, with automatic selection
* Images, video, grids, audio and mixed observations; frame stacking and normalization
* Named reward parts, `Shaping`, `time_limit`, `truncated_fn` and a reward report
* `from_env`, `from_class` and `from_config`; an RLHook is a valid Gymnasium environment
* Self-play with legal moves, and `MultiAgent` for simultaneous agents
* `evaluate`, `save`, `load`, `pause`, `stop`, `stats`, `raw_output` and more inspection tools

**Fixed**

* Training on images crashed every time
* Calling `train(cores=...)` twice on the same object crashed
* Games that create their state in `reset_fn` crashed
* `model_path` ending in `.zip` could not be resumed
* A program reading the newest brain could see a half-written file

**Changed since 0.2**

* `device="cuda"` is now obeyed for small networks too, where the CPU is usually faster. Use `"auto"`.
* After `resume=True`, step counts and checkpoint names continue instead of starting at 0.
* `check()` plays up to 3 random steps through the normal game loop, instead of running the first action once.
* `uint8` arrays of 36x36 or more are now treated as images. For a brain trained on them with 0.2, add `observation=rlhook.Numbers()`.
* Mistakes in your functions raise `RLHookError` types instead of `AssertionError`.
