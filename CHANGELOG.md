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
