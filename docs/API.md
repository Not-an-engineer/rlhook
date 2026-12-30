# API reference

Generated from the docstrings by `tools/make_api_docs.py`. The README explains how it fits together.

## `RLHook(obs_fn: Callable, reset_fn: Callable, reward_fn: Union[Callable, Mapping], done_fn: Optional[Callable] = None, device: str = auto, brain_size: Sequence[int] = (256, 256), learning_rate: Any = 0.0003, model_path: str = rlhook_brain, _make_fn: Optional[Callable] = None, *, algorithm: Any = auto, algorithm_params: Optional[Dict[str, Any]] = None, observation: Any = None, image_size: Size = None, grayscale: bool = False, frame_stack: int = 1, normalize: bool = False, policy: Any = auto, policy_params: Optional[Dict[str, Any]] = None, activation: Any = None, features_extractor: Any = None, features_params: Optional[Dict[str, Any]] = None, memory: bool = False, legal_fn: Optional[Callable] = None, truncated_fn: Optional[Callable] = None, time_limit: Optional[int] = None, action_repeat: int = 1, self_play: Union[bool, str] = False, second_brain: Optional[Dict[str, Any]] = None, turn_fn: Optional[Callable[[], int]] = None, opponent: Optional[Callable] = None, seed: Optional[int] = None, input_names: Any = None, output_names: Optional[Sequence[str]] = None, verbose: int = 1)`

```text
Connects any Python game or simulation to reinforcement learning.

Four functions are enough::

    ai = RLHook(obs_fn, reset_fn, reward_fn, done_fn)
    ai.action("Left", go_left).action("Right", go_right)
    ai.train(steps=50_000)
    ai.watch()

An RLHook object is itself a Gymnasium environment, so it can also be passed
straight to Stable-Baselines3 or any other Gymnasium-based library.

Args:
    obs_fn: Returns what the AI sees: a number, list, array, image, or a dict of those.
    reset_fn: Puts the game back to its start.
    reward_fn: Returns a number, a dict of named numbers, or is itself a dict
        ``{name: fn}`` / ``{name: (fn, weight)}``.
    done_fn: Returns True when the episode is over.
    device: "auto", "cpu" or "cuda". Auto uses the GPU only where it helps.
    brain_size: Neurons in each hidden layer.
    learning_rate: How fast the AI learns.
    model_path: Where the brain is saved, without ``.zip``.
    algorithm: "auto", a name such as "ppo" or "sac", or a class with the
        Stable-Baselines3 interface.
    algorithm_params: Extra settings for the algorithm. These win over every default.
    observation: Describes observations when auto-detection isn't enough:
        ``Numbers``, ``Image``, ``Video``, ``Grid``, ``Audio``, a Gymnasium
        space, or a dict of those.
    image_size: Resize images to (height, width), or an int for a square.
    grayscale: Convert images to grayscale.
    frame_stack: Show the AI this many recent observations at once.
    normalize: Rescale number observations automatically while training.
    policy: "auto", or a policy name/class for the algorithm.
    policy_params: Extra ``policy_kwargs``. These win over every default.
    activation: "relu", "tanh", "elu", "gelu", "silu", "leaky_relu" or a torch class.
    features_extractor: Your own ``BaseFeaturesExtractor`` class.
    features_params: Arguments for the features extractor.
    memory: Give the AI a recurrent network (LSTM), so it can remember.
    legal_fn: Returns the options allowed right now.
    truncated_fn: Returns True to cut an episode short without calling it a real ending.
    time_limit: Cut episodes off after this many decisions.
    action_repeat: Hold each decision for this many game steps.
    self_play: For two-player turn-based games. True trains one brain against copies
        of itself. "separate" trains a brain for each player; they learn in turns.
    second_brain: With ``self_play="separate"``: settings for player 1 that differ from
        player 0's, such as ``{"brain_size": (64, 64), "algorithm": "a2c"}``.
    turn_fn: For self-play: returns whose turn it is, 0 or 1. Default: they alternate.
    opponent: For self-play: a function that picks the opponent's move instead.
    seed: Makes training repeatable (on the same machine and versions).
    input_names: Names for the numbers in ``obs_fn``, shown by ``show_network``. A list, or
        ``{key: list}`` when ``obs_fn`` returns a dict.
    output_names: Names for the network's outputs, if the automatic ones don't fit.
    verbose: 0 for silence, 1 for progress.
```

### `parallel(make_env_fn: "Callable[[], RLHook]", **kwargs: Any) -> "RLHook"`

```text
Create a multi-core trainer from a function that returns a fresh RLHook.

Extra keyword arguments override that RLHook's settings, in every worker too.
```

### `from_env(env: Any, *, env_kwargs: Optional[Dict[str, Any]] = None, **settings: Any) -> "RLHook"`

```text
Use a Gymnasium environment: an id, an environment, or a function that makes one.

Ids and functions also allow ``train(cores=...)``. Any RLHook setting can be
added; ``reward_fn`` replaces the environment's own reward.
```

### `from_class(game: Any, **settings: Any) -> "RLHook"`

```text
Use a game class (or object) with these members:

* ``observe()``, ``reset()``, ``reward()``, ``done()``
* ``actions``: ``{"Left": method}`` or a list of method names, and/or
* ``controls``: ``{"steering": (-1, 1)}``, with ``step(controls)``
* optional: ``legal()``, ``truncated()``, ``turn()``

Passing the class itself also allows ``train(cores=...)``.
```

### `from_config(config: Mapping[str, Any], functions: Optional[Mapping[str, Callable]] = None) -> "RLHook"`

```text
Build from a dict, which may come from a JSON or TOML file.

Functions are given directly, or as names looked up in ``functions``::

    RLHook.from_config({
        "obs_fn": "see", "reset_fn": "restart", "reward_fn": "score", "done_fn": "over",
        "controls": {"steering": [-1, 1], "throttle": {"low": 0, "high": 1}},
        "on_step": "drive", "time_limit": 500,
    }, functions=globals())
```

### `action(name: str, fn: Optional[Callable] = None) -> "RLHook"`

```text
Register a button/move. Exactly one of these runs per step.

Can be chained: ``ai.action("L", left).action("R", right)``. ``fn=None`` does nothing.
```

### `noop(name: str = Nothing) -> "RLHook"`

```text
Let the AI choose to do nothing.
```

### `combo(name: str, *names: str) -> "RLHook"`

```text
Register an action that runs several existing actions together.
```

### `control(name: str, low: Optional[float] = -1.0, high: Optional[float] = 1.0, fn: Optional[Callable] = None, *, every: int = 1, scale: float = 1.0, neutral: Optional[float] = None) -> "RLHook"`

```text
Register a continuous control such as steering. All controls act at the same time.

Args:
    low, high: The range. ``None`` means no limit on that side.
    fn: Called with the value each step. Or use ``on_step`` for all controls at once.
    every: Only change this control every N decisions, holding it in between.
    scale: Typical size of the value, for controls without limits.
    neutral: The value used by ``stop_controls``. Default: 0, or the nearest allowed.
```

### `toggle(name: str, fn: Optional[Callable] = None) -> "RLHook"`

```text
Register an independent on/off button. ``fn`` receives True or False every step.
```

### `choice(name: str, options: Union[int, Sequence[Any]], fn: Optional[Callable] = None) -> "RLHook"`

```text
Register a pick-one control. ``options`` is a list, or N for 0..N-1. ``fn`` receives the pick.
```

### `on_step(fn: Callable) -> Callable`

```text
Call ``fn(controls)`` on every game step with a dict of all values. Works as a decorator.
```

### `override(action: Any = None, **controls: Any) -> None`

```text
Force some controls until ``release()``, whatever the AI decides.

``ai.override(brake=1.0)`` or, for plain actions, ``ai.override("Left")``.
```

### `release(*names: str) -> None`

```text
Give overridden controls back to the AI (all of them if none are named).
```

### `stop_controls() -> None`

```text
Hold every control at its neutral value until ``release()``.
```

### `device (property)`

```text
The device this machine offers for the ``device`` setting.
```

### `observation_space (property)`

```text

```

### `action_space (property)`

```text

```

### `reset(*, seed: Optional[int] = None, options: Optional[dict] = None)`

```text
Start an episode. Returns ``(observation, info)``.
```

### `begin_episode() -> None`

```text
Tell the AI a new episode started, when you run your own loop with ``act``.

Clears stacked frames, memory, held controls and reward totals.
```

### `step(action: Any)`

```text
Apply one decision. Returns ``(observation, reward, terminated, truncated, info)``.
```

### `action_masks() -> np.ndarray`

```text
Which options are allowed right now, as booleans.
```

### `close() -> None`

```text
Close the wrapped Gymnasium environment, if there is one.
```

### `second (property)`

```text
Player 1's side in ``self_play="separate"``: an RLHook with its own brain, ``stats`` and settings.
```

### `add_opponent(path: str) -> None`

```text
Add a saved brain to the opponents met in self-play (the last 10 are kept).
```

### `check() -> None`

```text
Play a few steps to catch mistakes in your functions before training.
```

### `debug_rewards(episodes: int = 10, policy: str = random, max_steps: int = 2000) -> rewards.RewardReport`

```text
Play test episodes and report what the reward function does. ``print()`` the result.

``policy`` is "random", or "trained" to use the current brain.
```

### `debug_steps(steps: int = 5, policy: str = random) -> List[Dict[str, Any]]`

```text
Print what the AI sees, does and earns for a few steps. Also returns it.
```

### `config() -> Dict[str, Any]`

```text
Every current setting, including what was chosen automatically.
```

### `summary() -> str`

```text
The current configuration as readable text.
```

### `inspect_model() -> Dict[str, Any]`

```text
Facts about the current brain: algorithm, size, training steps and layers.
```

### `recommend(cores: int = 1) -> Dict[str, Any]`

```text
Suggested settings for this game, with the reasons. Rough rules of thumb, not a guarantee.
```

### `explain_algorithm(cores: int = 1) -> str`

```text
Which algorithm will be used, and why.
```

### `train(steps: Optional[int] = None, cores: Union[int, str] = 1, save_every: Optional[int] = 25000, resume: bool = False, render_fn: Optional[Callable] = None, render_every: int = 1, *, episodes: Optional[int] = None, stop_when: "Optional[Callable[[RLHook], bool]]" = None, eval_every: Optional[int] = None, eval_episodes: int = 5, eval_env: "Optional[RLHook]" = None, self_play_every: int = 10000, rounds: int = 10, save_buffer: bool = False, callback: Any = None, progress_bar: bool = True, tensorboard: Optional[str] = None, show_network: Any = False) -> TrainingStats`

```text
Train, then save the brain. Ctrl+C stops early and still saves.

Args:
    steps: Decisions to train for. Default 50,000. With ``resume``, this many more.
    cores: Worker processes, or "auto". Above 1 needs ``RLHook.parallel`` (or
        ``from_env``/``from_class`` with an id, function or class).
    save_every: Steps between checkpoints in ``./checkpoints``. None turns them off.
    resume: Continue from the saved brain, if there is one.
    render_fn, render_every: Draw the game while training (cores=1 only).
    episodes: Stop after this many episodes instead.
    stop_when: Checked every step with this RLHook; return True to stop.
    eval_every: Test the AI this often, and keep the best as ``<model_path>_best``.
    eval_env: A separate RLHook to test on. Made automatically when possible.
    self_play_every: Steps between new self-play opponents.
    rounds: With ``self_play="separate"``: how often the two brains take turns learning.
        ``steps`` then counts for each brain.
    save_buffer: Also save SAC/TD3/DQN memories, so resuming continues smoothly.
    callback: Stable-Baselines3 callback(s).
    tensorboard: Folder for TensorBoard logs (needs ``pip install tensorboard``).
    show_network: Open a window with the live network. See ``show_network()``.

Returns:
    The training statistics, also available as ``ai.stats``.
```

### `pause() -> None`

```text
Pause training from another thread or a callback, until ``unpause()``.
```

### `unpause() -> None`

```text
Continue after ``pause()``.
```

### `stop() -> None`

```text
Stop training after the current step and save. Safe to call from another thread.
```

### `save(path: Optional[Any] = None) -> str`

```text
Save the brain (to ``model_path`` by default). Returns the file name.

With ``self_play="separate"`` this saves both, as ``<path>_player0.zip`` and ``<path>_player1.zip``.
```

### `load(path: Optional[Any] = None) -> "RLHook"`

```text
Load a brain (from ``model_path`` by default), or both with ``self_play="separate"``.

Only load files you trust.
```

### `show_network(dots: Any = 12) -> None`

```text
Open a window that shows the neural network live: dots, connections and names.

It reacts whenever the AI decides something, through ``act``, ``watch`` or
``train``, and stays open until you close it. Needs ``pip install pygame-ce``.

``dots`` is how many dots to show per layer (the busiest ones), or "all" for the
whole network. The button in the window switches between the two.
```

### `hide_network() -> None`

```text
Close the network window.
```

### `act(execute: bool = True, deterministic: bool = True, player: Optional[int] = None) -> Any`

```text
Ask the AI for one move, for use inside your own game loop.

Returns the action's name if you only used ``action``. Otherwise returns a dict
with every control, such as ``{"steering": 0.35, "brake": 0.0}``. With
``execute=False`` nothing is run, so you can apply the move yourself.
``player`` is only for self-play games (default: whoever's turn it is).
```

### `raw_output() -> Dict[str, Any]`

```text
What the network says about the current state, before a move is picked.

Depending on the algorithm: probabilities per option, mean and spread per
control, or a predicted score per action, plus the expected future reward.
```

### `watch(render_fn: Optional[Callable] = None, episodes: Optional[int] = None, *, fps: Optional[float] = None, deterministic: bool = True, show_network: Any = False) -> None`

```text
Watch the trained AI play. Press Ctrl+C to stop, or set ``episodes=5``.

``show_network`` also opens a window with the live network. See ``show_network()``.
```

### `evaluate(episodes: int = 10, deterministic: bool = True, envs: "Optional[Mapping[str, RLHook]]" = None, opponent: Any = None, max_steps: Optional[int] = None) -> Union[EvalResult, Dict[str, EvalResult]]`

```text
Measure how well the brain plays. Nothing is learned.

Args:
    envs: Other RLHooks with the same observations and actions, such as other
        tracks: ``{"city": city_ai, "forest": forest_ai}``. Returns one result each.
    opponent: For self-play: "random" (default), a brain file, or a function. With
        ``self_play="separate"`` also "each other". You then get one result per
        player: ``{0: ..., 1: ...}``.
    max_steps: Give up on an episode after this many decisions.
```

## `MultiAgent(agents: Sequence[str], obs_fn: Callable, reset_fn: Callable, reward_fn: Callable, done_fn: Optional[Callable] = None, *, policies: Union[str, Mapping[str, str]] = shared, legal_fn: Optional[Callable] = None, time_limit: Optional[int] = None, model_path: str = rlhook_brain, **settings: Any)`

```text
Train many agents that act at the same time: cars in a race, robots in a team.

Your functions receive the agent's name::

    game = MultiAgent(["red", "blue"], obs_fn=see, reset_fn=restart, reward_fn=score, done_fn=over)
    game.control("steering", -1, 1).control("throttle", 0, 1)
    game.on_step(drive)      # drive({"red": {...}, "blue": {...}})
    game.train(steps=200_000)

For two players who take turns (chess, tic-tac-toe), use ``RLHook(self_play=True)``.

Args:
    agents: Agent names.
    obs_fn: ``obs_fn(agent)`` returns what that agent sees.
    reset_fn: ``reset_fn()`` restarts the whole game.
    reward_fn: ``reward_fn(agent)``. Return the same value to teammates for cooperation.
    done_fn: ``done_fn()`` ends the game for everyone, or ``done_fn(agent)`` for one
        agent at a time; then the game ends when all are done.
    policies: "shared" (one brain controls every agent), "separate" (one each), or a
        dict such as ``{"cop1": "cops", "cop2": "cops", "thief": "thief"}``.
    legal_fn: ``legal_fn(agent)`` returns the options allowed right now.
    time_limit: Cut episodes off after this many steps.
    model_path: Brains are saved as ``<model_path>_<policy>.zip``.
    settings: Any other ``RLHook`` setting, used for every brain.
```

### `members(policy: str) -> List[str]`

```text
The agents controlled by one brain.
```

### `action(name: str, fn: Optional[Callable] = None, *, policy: Optional[str] = None) -> "MultiAgent"`

```text
Register a move, run as ``fn(agent)``. ``policy`` limits it to one brain.
```

### `control(name: str, low: Any = -1.0, high: Any = 1.0, fn: Optional[Callable] = None, *, policy: Optional[str] = None, **options: Any) -> "MultiAgent"`

```text
Register a continuous control, run as ``fn(agent, value)``.
```

### `toggle(name: str, fn: Optional[Callable] = None, *, policy: Optional[str] = None) -> "MultiAgent"`

```text
Register an on/off button, run as ``fn(agent, on)``.
```

### `choice(name: str, options: Any, fn: Optional[Callable] = None, *, policy: Optional[str] = None) -> "MultiAgent"`

```text
Register a pick-one control, run as ``fn(agent, pick)``.
```

### `on_step(fn: Callable) -> Callable`

```text
Call ``fn({agent: action})`` once per step with every active agent's action.
```

### `reset() -> Dict[str, Any]`

```text
Start an episode. Returns ``{agent: observation}``.
```

### `train(steps: int = 100000, *, rounds: int = 10, resume: bool = False, save_every: Optional[int] = 25000, callback: Any = None, progress_bar: bool = False, show_network: Any = False) -> Dict[str, TrainingStats]`

```text
Train every brain, then save them all.

With several brains they take turns: one learns while the others play without
learning, ``rounds`` times over. ``steps`` is per brain, counting every agent it
controls. Returns ``{policy: statistics}``. ``show_network`` opens a window with the
live networks, as in ``RLHook.show_network``.
```

### `show_network(dots: Any = 12) -> None`

```text
Open a window with every brain's network, side by side. It reacts to ``act``, ``watch`` and ``train``.
```

### `stats (property)`

```text
Training statistics of every brain.
```

### `stop() -> None`

```text
Stop training after the current step and save.
```

### `save() -> List[str]`

```text
Save every brain. Returns the file names.
```

### `load() -> "MultiAgent"`

```text
Load every brain.
```

### `act(deterministic: bool = True) -> Dict[str, Any]`

```text
One decision per agent for the current state, without running anything.
```

### `watch(render_fn: Optional[Callable] = None, episodes: Optional[int] = None, *, fps: Optional[float] = None, deterministic: bool = True, show_network: Any = False) -> None`

```text
Watch the trained agents play. Ctrl+C stops. ``show_network`` opens the network window.
```

### `evaluate(episodes: int = 10, deterministic: bool = True) -> Dict[str, EvalResult]`

```text
Average reward per agent.
```

## `TrainingStats() -> None`

```text
Everything recorded while training: one row per finished episode.
```

### `add(step, reward, length, seconds, components=None) -> None`

```text
Record one finished episode.
```

### `episodes (property)`

```text

```

### `best_reward (property)`

```text

```

### `mean_reward(last: int = 100) -> float`

```text
Average episode reward over the ``last`` episodes.
```

### `mean_length(last: int = 100) -> float`

```text
Average episode length over the ``last`` episodes.
```

### `to_csv(path: Any) -> None`

```text
Write one row per episode, including reward components.
```

### `to_json(path: Any) -> None`

```text
Write everything, including evaluations and algorithm losses.
```

## `EvalResult(rewards: List[float], lengths: List[int], components: Dict[str, float] = <factory>) -> None`

```text
Scores from ``evaluate``. ``mean_reward`` is the headline number.
```

### `episodes (property)`

```text

```

### `mean_reward (property)`

```text

```

### `std_reward (property)`

```text

```

### `mean_length (property)`

```text

```

## `RewardReport(rewards, components, lengths, endings, policy)`

```text
What the reward function did over some test episodes. Print it.
```

## `Shaping(potential: Callable[[], float], gamma: float = 0.99, weight: float = 1.0)`

```text
Potential-based shaping: rewards progress without changing the best strategy.

``potential`` returns a number that is higher in better states, such as
``lambda: -distance_to_goal``. Use it as (part of) ``reward_fn``.
```

### `reset() -> None`

```text
Called by RLHook when an episode starts.
```

## `Numbers(low: Any = None, high: Any = None) -> None`

```text
Plain numbers. Give ``low`` and ``high`` to rescale them to -1..1.
```

## `Image(size: Size = None, grayscale: bool = False) -> None`

```text
An image: (H, W), (H, W, C) or (C, H, W). Floats must be in 0..1.

``size`` is ``(height, width)`` or one int for a square.
```

## `Video(size: Size = None, grayscale: bool = False) -> None`

```text
A clip: (T, H, W) or (T, H, W, C). Frames are stacked as channels.
```

## `Grid(channels_last: Optional[bool] = None) -> None`

```text
A 2D/3D array with spatial meaning that is not a picture, e.g. a board.
```

## `Audio(bins: int = 32, window: int = 256, hop: int = 128) -> None`

```text
A chunk of samples, (N,) or (N, channels), turned into a spectrogram.
```

## `register_algorithm(name: str, cls: type, actions: Iterable[str] = frozenset({discrete, continuous, multi}), off_policy: Optional[bool] = None) -> None`

```text
Make a custom algorithm available as ``RLHook(algorithm=name)``.

``cls`` must follow the Stable-Baselines3 interface: ``cls(policy, env, **params)``
with ``learn``, ``predict``, ``save`` and ``load``. ``actions`` lists what it can
handle: "discrete", "multi" and/or "continuous".
```
