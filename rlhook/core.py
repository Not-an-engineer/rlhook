"""The RLHook class."""
from __future__ import annotations

import copy
import multiprocessing
import os
import random
import tempfile
import time
import warnings
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from . import algorithms, background, grow, networks, rewards, tuning, viewer
from .controls import ACTION, ActionGroup, Choice, Control, ControlScheme, GymScheme, Toggle
from .errors import ActionError, IncompatibleAlgorithmError, ModelMismatchError, ObservationError, RLHookError, RLHookWarning
from .observations import ObservationPipeline, Size
from .training import EvalResult, HookCallback, SelfPlayCallback, TrainingStats, checkpoint_path, read_meta, save_model, zip_path


class _Factory:
    """Builds one game inside a worker process."""

    def __init__(self, make: Callable[[], "RLHook"], settings: Dict[str, Any]):
        self.make, self.settings = make, settings

    def __call__(self) -> "RLHook":
        torch.set_num_threads(1)
        if multiprocessing.current_process().name != "MainProcess":
            background.ignore_ctrl_c()  # the training process decides when to stop
        hook = self.make()
        for key, value in self.settings.items():
            setattr(hook, key, value)
        hook._worker = True
        return hook._init_worker()


class _Workers(SubprocVecEnv):
    """Worker processes. Older SB3 versions test for legal-move support by fetching the
    method itself, which would send the whole game between processes."""

    def get_attr(self, attr_name: str, indices: Any = None) -> List[Any]:
        if attr_name == "action_masks":
            return [True] * len(list(self._get_indices(indices)))
        return super().get_attr(attr_name, indices)


class RLHook(gym.Env):
    """Connects any Python game or simulation to reinforcement learning.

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
        brain_size: Neurons in each hidden layer. Default: (256, 256).
        learning_rate: How fast the AI learns. Default: 0.0003.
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
    """

    metadata: Dict[str, Any] = {"render_modes": []}

    # Settings that must match between the main process and worker processes.
    _SHARED = ("observation", "image_size", "grayscale", "frame_stack", "legal_fn", "truncated_fn", "time_limit",
               "action_repeat", "self_play", "turn_fn", "opponent", "reward_fn", "obs_fn", "reset_fn", "done_fn")  # fmt: skip
    _SECOND = {"algorithm", "algorithm_params", "brain_size", "learning_rate", "policy", "policy_params", "activation",
               "features_extractor", "features_params", "normalize", "device"}  # fmt: skip

    def __init__(
        self,
        obs_fn: Callable,
        reset_fn: Callable,
        reward_fn: Union[Callable, Mapping],
        done_fn: Optional[Callable] = None,
        device: str = "auto",
        brain_size: Optional[Sequence[int]] = None,
        learning_rate: Any = None,
        model_path: str = "rlhook_brain",
        _make_fn: Optional[Callable] = None,
        *,
        algorithm: Any = "auto",
        algorithm_params: Optional[Dict[str, Any]] = None,
        observation: Any = None,
        image_size: Size = None,
        grayscale: bool = False,
        frame_stack: int = 1,
        normalize: bool = False,
        policy: Any = "auto",
        policy_params: Optional[Dict[str, Any]] = None,
        activation: Any = None,
        features_extractor: Any = None,
        features_params: Optional[Dict[str, Any]] = None,
        memory: bool = False,
        legal_fn: Optional[Callable] = None,
        truncated_fn: Optional[Callable] = None,
        time_limit: Optional[int] = None,
        action_repeat: int = 1,
        self_play: Union[bool, str] = False,
        second_brain: Optional[Dict[str, Any]] = None,
        turn_fn: Optional[Callable[[], int]] = None,
        opponent: Optional[Callable] = None,
        seed: Optional[int] = None,
        input_names: Any = None,
        output_names: Optional[Sequence[str]] = None,
        verbose: int = 1,
    ):
        super().__init__()
        for name, fn in (("obs_fn", obs_fn), ("reset_fn", reset_fn)):
            if not callable(fn):
                raise RLHookError(f"[rlhook] {name} must be a function, got {type(fn).__name__}. Pass it without calling it: {name}=my_function.")
        for name, fn in (("done_fn", done_fn), ("legal_fn", legal_fn), ("truncated_fn", truncated_fn), ("turn_fn", turn_fn)):
            if fn is not None and not callable(fn):
                raise RLHookError(f"[rlhook] {name} must be a function, got {type(fn).__name__}.")
        rewards.compile_reward(reward_fn)  # fail early
        if self_play not in (True, False, "separate"):
            raise RLHookError(f"[rlhook] self_play must be True, False or 'separate', got {self_play!r}.")
        if second_brain and self_play != "separate":
            raise RLHookError("[rlhook] second_brain only applies with self_play='separate'.")
        unknown = set(second_brain or ()) - self._SECOND
        if unknown:
            raise RLHookError(f"[rlhook] second_brain can't change {sorted(unknown)}. It can change {sorted(self._SECOND)}.")
        self.obs_fn, self.reset_fn, self.reward_fn, self.done_fn = obs_fn, reset_fn, reward_fn, done_fn
        self.device = device
        # Settings that were asked for, not just left at their default. Resuming respects these.
        self._asked = {k for k, v in (("brain_size", brain_size), ("learning_rate", learning_rate)) if v is not None}
        self.brain_size = list(brain_size) if brain_size is not None else [256, 256]
        self.learning_rate = learning_rate if learning_rate is not None else 3e-4
        self.model_path = model_path
        self._make_fn = _make_fn
        self.algorithm, self.algorithm_params = algorithm, dict(algorithm_params or {})
        self.observation, self.image_size, self.grayscale = observation, image_size, grayscale
        self.frame_stack, self.normalize = frame_stack, normalize
        self.policy, self.policy_params, self.activation = policy, dict(policy_params or {}), activation
        self.features_extractor, self.features_params = features_extractor, dict(features_params or {})
        self.memory = memory
        self.legal_fn, self.truncated_fn, self.time_limit = legal_fn, truncated_fn, time_limit
        self.action_repeat = action_repeat
        self.self_play, self.turn_fn, self.opponent = self_play, turn_fn, opponent
        self.second_brain = dict(second_brain or {})
        self.seed_value, self.verbose = seed, verbose

        self.actions: List[Tuple[str, Optional[Callable]]] = []
        self._parts: List[Any] = []
        self._step_fns: List[Callable] = []
        self._env_scheme: Any = None
        self._env: Any = None
        self.model: Any = None
        self.stats = TrainingStats()
        self.algorithm_reason = ""
        self.last_action: Any = None
        self.last_results: Dict[str, Any] = {}
        self.last_reward: Optional[float] = None
        self.last_reward_components: Dict[str, float] = {}
        self.episode_reward = 0.0
        self.episode_length = 0
        self.render_fn: Optional[Callable] = None
        self.render_every = 1
        self._step_count = 0
        self._built = False
        self._overrides: Dict[str, Any] = {}
        self._held: Dict[str, Any] = {}
        self._acting: Dict[int, Dict[str, Any]] = {}  # act()'s current decision, per player
        self._totals: Dict[str, float] = {}
        self._mask: Any = None  # kept until the game moves on, since legal_fn can be slow
        self._worker = False
        self._paused = self._stop = False
        self._stop_time = 0.0
        self._lstm: Any = None
        self._episode_start = True
        self._player = self._turn = 0
        self._pool: List[Any] = []
        self._rival: Any = None
        self._random_games = 0.2
        # self_play="separate": which player this object's brain is, and the object for the other one.
        self._seat = 0
        self._other: Any = None
        self.input_names, self.output_names = input_names, output_names
        self._net: Any = None  # a viewer.Feed while the network is being shown
        self.run: Any = None  # the background training, if start_training() was used
        self._fresh: Any = None
        self._told_failure = False

    # ------------------------------------------------------------------
    # Other ways to build one
    # ------------------------------------------------------------------
    @classmethod
    def parallel(cls, make_env_fn: Callable[[], "RLHook"], **kwargs: Any) -> "RLHook":
        """Create a multi-core trainer from a function that returns a fresh RLHook.

        Extra keyword arguments override that RLHook's settings, in every worker too.
        """
        hook = make_env_fn()
        if not isinstance(hook, RLHook):
            raise RLHookError(f"[rlhook] the function given to parallel() must return an RLHook, got {type(hook).__name__}.")
        hook._make_fn = make_env_fn
        shared = {}
        for key, value in kwargs.items():
            key = "seed_value" if key == "seed" else key
            if not hasattr(hook, key):
                warnings.warn(f"[rlhook] parallel() got an unknown setting '{key}'.", RLHookWarning, stacklevel=2)
            setattr(hook, key, value)
            hook._asked.add(key)
            if key in cls._SHARED:
                shared[key] = value
        hook._built = False
        hook._worker_settings = shared
        return hook

    @classmethod
    def from_env(cls, env: Any, *, env_kwargs: Optional[Dict[str, Any]] = None, **settings: Any) -> "RLHook":
        """Use a Gymnasium environment: an id, an environment, or a function that makes one.

        Ids and functions also allow ``train(cores=...)``. Any RLHook setting can be
        added; ``reward_fn`` replaces the environment's own reward.
        """
        if isinstance(env, str):
            name, options = env, env_kwargs or {}
            make: Optional[Callable] = lambda: gym.make(name, **options)  # noqa: E731
        elif callable(env) and not hasattr(env, "step"):
            factory, options = env, env_kwargs or {}
            make = lambda: factory(**options)  # noqa: E731
        elif isinstance(env, type):
            factory, options = env, env_kwargs or {}
            make = lambda: factory(**options)  # noqa: E731
        else:
            make = None
        game = make() if make else env
        for need in ("reset", "step", "action_space"):
            if not hasattr(game, need):
                raise RLHookError(f"[rlhook] this environment has no '{need}'. For a plain Python game use RLHook(...) or RLHook.from_class(...).")
        state: Dict[str, Any] = {"obs": None, "reward": 0.0, "done": False, "cut": False, "info": {}}

        def reset() -> None:
            seed, hook._reset_seed = hook._reset_seed, None
            try:
                out = game.reset(seed=seed)
            except TypeError:  # an older or hand-made environment
                out = game.reset()
            obs, info = out if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict) else (out, {})
            state.update(obs=obs, reward=0.0, done=False, cut=False, info=info)

        def step(action: Any) -> Dict[str, Any]:
            out = game.step(action)
            if len(out) == 5:
                obs, reward, done, cut, info = out
            elif len(out) == 4:
                obs, reward, done, info = out
                cut = bool(info.get("TimeLimit.truncated", False))
                done = bool(done) and not cut
            else:
                raise RLHookError(f"[rlhook] step() must return 5 values (obs, reward, terminated, truncated, info), got {len(out)}.")
            state.update(obs=obs, reward=reward, done=done, cut=cut, info=info)
            return info

        def observe() -> Any:
            if state["obs"] is None:
                reset()
            return state["obs"]

        obs_space = getattr(game, "observation_space", None)
        settings.setdefault("observation", obs_space)
        settings.setdefault("reward_fn", lambda: state["reward"])
        settings.setdefault("done_fn", lambda: state["done"])
        settings.setdefault("truncated_fn", lambda: state["cut"])
        inner = getattr(game, "unwrapped", game)
        if "legal_fn" not in settings and callable(getattr(inner, "action_masks", None)):
            settings["legal_fn"] = inner.action_masks
        hook = cls(observe, reset, **settings)
        hook._reset_seed = None
        hook._env = game
        hook._env_scheme = GymScheme(game.action_space, step)
        if make:
            given = set(settings) - {"reward_fn", "done_fn", "truncated_fn", "legal_fn", "observation"}
            # Only pass on functions the user wrote; the others belong to this copy of the game.
            hook._make_fn = _EnvMaker(cls, make, {k: settings[k] for k in given} | hook._user_settings(settings, state, inner, obs_space))
        return hook

    @staticmethod
    def _user_settings(settings, state, inner, obs_space) -> Dict[str, Any]:
        out = {}
        for key in ("reward_fn", "done_fn", "truncated_fn", "legal_fn"):
            fn = settings.get(key)
            cells = getattr(fn, "__closure__", None) or ()
            ours = any(c.cell_contents is state for c in cells) or getattr(fn, "__self__", None) is inner
            if fn is not None and not ours:
                out[key] = fn
        if settings["observation"] is not obs_space:
            out["observation"] = settings["observation"]
        return out

    @classmethod
    def from_class(cls, game: Any, **settings: Any) -> "RLHook":
        """Use a game class (or object) with these members:

        * ``observe()``, ``reset()``, ``reward()``, ``done()``
        * ``actions``: ``{"Left": method}`` or a list of method names, and/or
        * ``controls``: ``{"steering": (-1, 1)}``, with ``step(controls)``
        * optional: ``legal()``, ``truncated()``, ``turn()``

        Passing the class itself also allows ``train(cores=...)``.
        """
        obj = game() if isinstance(game, type) else game
        missing = [n for n in ("observe", "reset", "reward", "done") if not callable(getattr(obj, n, None))]
        if missing:
            raise RLHookError(f"[rlhook] {type(obj).__name__} is missing the method(s) {missing}.")
        for key, name in (("legal_fn", "legal"), ("truncated_fn", "truncated"), ("turn_fn", "turn")):
            if callable(getattr(obj, name, None)):
                settings.setdefault(key, getattr(obj, name))
        given = {k: v for k, v in settings.items() if getattr(v, "__self__", None) is not obj}
        hook = cls(obj.observe, obj.reset, obj.reward, obj.done, **settings)
        actions = getattr(obj, "actions", None) or {}
        if not isinstance(actions, Mapping):
            actions = {name: getattr(obj, name) for name in actions}
        for name, fn in actions.items():
            hook.action(name, getattr(obj, fn) if isinstance(fn, str) else fn)
        for name, limits in (getattr(obj, "controls", None) or {}).items():
            hook.control(name, *limits)
        if callable(getattr(obj, "step", None)):
            hook.on_step(obj.step)
        if isinstance(game, type):
            hook._make_fn = lambda: cls.from_class(game, **given)
        return hook

    @classmethod
    def from_config(cls, config: Mapping[str, Any], functions: Optional[Mapping[str, Callable]] = None) -> "RLHook":
        """Build from a dict, which may come from a JSON or TOML file.

        Functions are given directly, or as names looked up in ``functions``::

            RLHook.from_config({
                "obs_fn": "see", "reset_fn": "restart", "reward_fn": "score", "done_fn": "over",
                "controls": {"steering": [-1, 1], "throttle": {"low": 0, "high": 1}},
                "on_step": "drive", "time_limit": 500,
            }, functions=globals())
        """
        config, functions = dict(config), functions or {}

        def find(value: Any) -> Any:
            if isinstance(value, str):
                if value not in functions:
                    raise RLHookError(f"[rlhook] the config names a function '{value}', which isn't in functions=.")
                return functions[value]
            return value

        actions, controls = config.pop("actions", {}), config.pop("controls", {})
        choices, toggles, on_step = config.pop("choices", {}), config.pop("toggles", {}), config.pop("on_step", None)
        for key in list(config):
            if key.endswith("_fn") or key == "opponent":
                config[key] = {k: find(v) for k, v in config[key].items()} if isinstance(config[key], Mapping) else find(config[key])
        try:
            hook = cls(**config)
        except TypeError as exc:
            raise RLHookError(f"[rlhook] bad config: {exc}") from exc
        for name, fn in actions.items():
            hook.action(name, find(fn))
        for name, spec in controls.items():
            spec = {"low": spec[0], "high": spec[1]} if isinstance(spec, (list, tuple)) else dict(spec)
            spec["fn"] = find(spec.get("fn"))
            hook.control(name, **spec)
        for name, options in choices.items():
            hook.choice(name, options)
        for name, fn in (toggles.items() if isinstance(toggles, Mapping) else ((t, None) for t in toggles)):
            hook.toggle(name, find(fn))
        if on_step is not None:
            hook.on_step(find(on_step))
        return hook

    # ------------------------------------------------------------------
    # Actions and controls
    # ------------------------------------------------------------------
    def action(self, name: str, fn: Optional[Callable] = None) -> "RLHook":
        """Register a button/move. Exactly one of these runs per step.

        Can be chained: ``ai.action("L", left).action("R", right)``. ``fn=None`` does nothing.
        """
        if fn is not None and not callable(fn):
            raise ActionError(f"[rlhook] action '{name}' needs a function, got {type(fn).__name__}. Write move, not move().")
        taken = {n for n, _ in self.actions}
        if name in taken:
            new = next(f"{name} ({i})" for i in range(2, 10_000) if f"{name} ({i})" not in taken)
            warnings.warn(f"[rlhook] there are two actions named '{name}'; the second is now '{new}'.", RLHookWarning, stacklevel=2)
            name = new
        self._no_env("action")
        if not self.actions:
            self._check_name(ACTION)
            self._parts.append(ActionGroup(self.actions))
        self.actions.append((name, fn))
        self._built, self._other = False, None
        return self

    def noop(self, name: str = "Nothing") -> "RLHook":
        """Let the AI choose to do nothing."""
        return self.action(name, None)

    def combo(self, name: str, *names: str) -> "RLHook":
        """Register an action that runs several existing actions together."""
        lookup = dict(self.actions)
        missing = [n for n in names if n not in lookup]
        if missing or not names:
            raise ActionError(f"[rlhook] combo '{name}' uses unknown actions {missing}. Register those first.")
        fns = [lookup[n] for n in names if lookup[n]]
        return self.action(name, lambda *args: [fn(*args) for fn in fns])

    def control(
        self, name: str, low: Optional[float] = -1.0, high: Optional[float] = 1.0, fn: Optional[Callable] = None, *,
        every: int = 1, scale: float = 1.0, neutral: Optional[float] = None,
    ) -> "RLHook":  # fmt: skip
        """Register a continuous control such as steering. All controls act at the same time.

        Args:
            low, high: The range. ``None`` means no limit on that side.
            fn: Called with the value each step. Or use ``on_step`` for all controls at once.
            every: Only change this control every N decisions, holding it in between.
            scale: Typical size of the value, for controls without limits.
            neutral: The value used by ``stop_controls``. Default: 0, or the nearest allowed.
        """
        return self._add(Control(name, low, high, fn, every, scale, neutral))

    def toggle(self, name: str, fn: Optional[Callable] = None) -> "RLHook":
        """Register an independent on/off button. ``fn`` receives True or False every step."""
        return self._add(Toggle(name, fn))

    def choice(self, name: str, options: Union[int, Sequence[Any]], fn: Optional[Callable] = None) -> "RLHook":
        """Register a pick-one control. ``options`` is a list, or N for 0..N-1. ``fn`` receives the pick."""
        return self._add(Choice(name, options, fn))

    def on_step(self, fn: Callable) -> Callable:
        """Call ``fn(controls)`` on every game step with a dict of all values. Works as a decorator."""
        if not callable(fn):
            raise ActionError("[rlhook] on_step needs a function.")
        self._step_fns.append(fn)
        return fn

    def _add(self, part: Any) -> "RLHook":
        self._no_env("control")
        self._check_name(part.name)
        if part.fn is not None and not callable(part.fn):
            raise ActionError(f"[rlhook] '{part.name}' needs a function, got {type(part.fn).__name__}.")
        self._parts.append(part)
        self._built, self._other = False, None
        return self

    def _check_name(self, name: str) -> None:
        if any(p.name == name for p in self._parts):
            raise ActionError(f"[rlhook] there is already a control named '{name}'.")

    def _no_env(self, what: str) -> None:
        if self._env_scheme is not None:
            raise ActionError(f"[rlhook] this RLHook uses a Gymnasium environment, which defines its own actions; {what}() can't add more.")

    def override(self, action: Any = None, **controls: Any) -> None:
        """Force some controls until ``release()``, whatever the AI decides.

        ``ai.override(brake=1.0)`` or, for plain actions, ``ai.override("Left")``.
        """
        self._build_spaces()
        if action is not None:
            controls[ACTION] = action
        self._overrides.update(self._scheme.validate(controls))

    def release(self, *names: str) -> None:
        """Give overridden controls back to the AI (all of them if none are named)."""
        for name in names or list(self._overrides):
            self._overrides.pop(name, None)

    def stop_controls(self) -> None:
        """Hold every control at its neutral value until ``release()``."""
        self._build_spaces()
        self._overrides = self._scheme.neutral()

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------
    @property
    def device(self) -> str:
        """The device this machine offers for the ``device`` setting."""
        if self._device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self._device

    @device.setter
    def device(self, value: Any) -> None:
        value = str(value)
        if value.startswith("cuda") and not torch.cuda.is_available():
            warnings.warn("[rlhook] device='cuda' was asked for, but this PyTorch can't use a GPU, so the CPU is used. "
                          "See the README for installing PyTorch with CUDA.", RLHookWarning, stacklevel=3)  # fmt: skip
            value = "cpu"
        self._device = value

    @property
    def observation_space(self) -> spaces.Space:  # type: ignore[override]
        self._build_spaces()
        return self._observation_space

    @observation_space.setter
    def observation_space(self, space: spaces.Space) -> None:
        self._observation_space = space

    @property
    def action_space(self) -> spaces.Space:  # type: ignore[override]
        self._build_spaces()
        return self._action_space

    @action_space.setter
    def action_space(self, space: spaces.Space) -> None:
        self._action_space = space

    def _build_spaces(self) -> None:
        if self._built:
            return
        self._scheme = self._env_scheme or ControlScheme(self._parts)
        self._reward, self._resettable = rewards.compile_reward(self.reward_fn)
        if self.done_fn is None and not self.time_limit and self.truncated_fn is None:
            raise RLHookError("[rlhook] episodes need an end: give done_fn, truncated_fn or time_limit.")
        for name in ("time_limit", "action_repeat"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, (int, np.integer)) or value < 1):
                raise RLHookError(f"[rlhook] {name} must be a whole number above 0, got {value!r}.")
        if self._separate:
            self._player = self._seat
            if self.opponent is not None:
                raise RLHookError("[rlhook] self_play='separate' already has an opponent: the other brain. Use self_play=True with opponent=.")
        needs = {n: rewards.required_args(f) for n, f in (("obs", self.obs_fn), ("legal", self.legal_fn), ("reward", self._reward)) if f}
        if self.self_play:
            if self.memory or self.frame_stack > 1 or self.action_repeat > 1:
                raise RLHookError("[rlhook] self_play can't be combined with memory, frame_stack or action_repeat.")
            if isinstance(self.reward_fn, Mapping):
                needs["reward"] = max(rewards.required_args(f[0] if isinstance(f, tuple) else f) for f in self.reward_fn.values())
            if needs["reward"] < 1:
                raise RLHookError("[rlhook] with self_play=True, reward_fn must take the player: def reward_fn(player): ...")
        self._takes_player = {k: self.self_play and v > 0 for k, v in needs.items()}
        try:
            sample = self._see(self._player)
        except ObservationError:
            raise
        except Exception:
            # Games that create their state in reset_fn can't be observed before it.
            self.reset_fn()
            sample = self._see(self._player)
        self._pipe = ObservationPipeline(sample, self.observation, self.image_size, self.grayscale, self.frame_stack)
        self._observation_space, self._action_space = self._pipe.space, self._scheme.space
        self._holds = [p for p in self._scheme.parts if isinstance(p, Control) and p.every > 1]
        if self.legal_fn is not None and self._scheme.continuous:
            raise IncompatibleAlgorithmError("[rlhook] legal_fn needs actions, choices or toggles; it can't limit continuous controls.")
        kinds = set(self._pipe.kinds.values())
        if self._pipe.is_dict:
            self.policy_type = "MultiInputPolicy"
        else:
            self.policy_type = "MlpPolicy" if kinds == {"numbers"} else "CnnPolicy"
        self._built = True

    def _init_worker(self) -> "RLHook":
        self._build_spaces()
        return self

    def _see(self, player: int) -> Any:
        return self.obs_fn(player) if self._takes_player["obs"] else self.obs_fn()

    # ------------------------------------------------------------------
    # The Gymnasium interface
    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        """Start an episode. Returns ``(observation, info)``."""
        super().reset(seed=seed)
        self._build_spaces()
        if seed is not None and self._worker:
            random.seed(seed)
            np.random.seed(seed % 2**32)
        if self._env_scheme is not None:
            self._reset_seed = seed
        for _ in range(100):
            self.reset_fn()
            self.begin_episode()
            if not self.self_play or self._opening():
                break
        else:
            raise RLHookError("[rlhook] the game ended before the AI could move, 100 times in a row. Check done_fn after reset_fn.")
        return self._pipe.push(self._see(self._player)), {}

    def _opening(self) -> bool:
        """Seat the players and play up to the AI's first turn. False if the game is over by then."""
        self._turn = 0
        self._player = self._seat if self._separate else int(self.np_random.integers(2))
        self._pick_rival()
        while self._whose_turn() != self._player:
            reward, _, _, ended = self._opponent_ply()
            if ended:
                return False
            self.episode_reward += reward
        return True

    def begin_episode(self) -> None:
        """Tell the AI a new episode started, when you run your own loop with ``act``.

        Clears stacked frames, memory, held decisions and controls, and reward totals.
        """
        self._build_spaces()
        self._pipe.begin()
        self._lstm, self._episode_start = None, True
        self._held, self._acting, self._mask = {}, {}, None
        self._totals = {}
        self.episode_reward, self.episode_length = 0.0, 0
        for part in self._resettable:
            part.reset()

    def step(self, action: Any):
        """Apply one decision. Returns ``(observation, reward, terminated, truncated, info)``."""
        self._build_spaces()
        if self.legal_fn is not None:
            mask = self._mask if self._mask is not None else self.action_masks()
            if not self._scheme.allowed(action, mask):
                action = self._scheme.sample(self.np_random, mask)
        reward, done, cut = self._advance(self._scheme.decode(action))
        obs = self._next_obs
        info: Dict[str, Any] = {}
        if self._totals and (done or cut):
            info["rlhook_components"] = dict(self._totals)
        return obs, reward, done, cut, info

    def _advance(self, values: Dict[str, Any]) -> Tuple[float, bool, bool]:
        self._hold(values, self._held, self.episode_length)
        reward, done, cut, obs = 0.0, False, False, None
        repeat = self.action_repeat
        for _ in range(repeat):
            self._execute(values)
            if repeat == 1 and not self.self_play:
                obs = self._pipe.push(self._see(0))  # before reward_fn, as RLHook always did
            r, done = self._score()
            reward += r
            if self.self_play:
                self._turn = 1 - self._turn
            cut = bool(self.truncated_fn()) if self.truncated_fn else False
            if done or cut:
                break
        if self.self_play:
            while not (done or cut) and self._whose_turn() != self._player:
                r, done, cut, _ = self._opponent_ply()
                reward += r
        if obs is None:
            obs = self._pipe.push(self._see(self._player))
        self._next_obs = obs
        self.episode_length += 1
        self.episode_reward += reward
        self.last_reward = reward
        if self.time_limit and self.episode_length >= self.time_limit and not done:
            cut = True
        return reward, done, cut

    def _hold(self, values: Dict[str, Any], held: Dict[str, Any], decision: int) -> None:
        """Keep controls with ``every=`` at their last value until it's their turn to change."""
        for part in self._holds:
            if decision % part.every and part.name in held:
                values[part.name] = held[part.name]
            else:
                held[part.name] = values[part.name]

    def _execute(self, values: Dict[str, Any], args: tuple = ()) -> None:
        if self._overrides:
            values = {**values, **self._overrides}
        self._mask = None
        self.last_action = self._scheme.public(values)
        self.last_results = self._scheme.execute(values)
        if self._step_fns:
            shared = dict(values)
            for fn in self._step_fns:
                fn(shared)
        self._step_count += 1
        if self.render_fn and self._step_count % self.render_every == 0:
            self.render_fn()

    def _score(self) -> Tuple[float, bool]:
        raw = self._reward(self._player) if self._takes_player["reward"] else self._reward()
        value, parts = rewards.total(raw)
        self.last_reward_components = parts or {}
        if parts:
            for name, part in parts.items():
                self._totals[name] = self._totals.get(name, 0.0) + part
        return value, bool(self.done_fn()) if self.done_fn else False

    def action_masks(self) -> np.ndarray:
        """Which options are allowed right now, as booleans."""
        self._build_spaces()
        self._mask = self._mask_for(self._player)
        return self._mask

    def _mask_for(self, player: int) -> np.ndarray:
        if self.legal_fn is None:
            raise RLHookError("[rlhook] there is no legal_fn.")
        return self._scheme.mask(self.legal_fn(player) if self._takes_player["legal"] else self.legal_fn())

    def close(self) -> None:
        """Close the wrapped Gymnasium environment, if there is one."""
        if self._env is not None and hasattr(self._env, "close"):
            self._env.close()

    # ------------------------------------------------------------------
    # Self-play
    # ------------------------------------------------------------------
    def _whose_turn(self) -> int:
        turn = int(self.turn_fn()) if self.turn_fn else self._turn
        if turn not in (0, 1):
            raise RLHookError(f"[rlhook] turn_fn must return 0 or 1, got {turn}.")
        return turn

    @property
    def _separate(self) -> bool:
        return self.self_play == "separate"

    @property
    def second(self) -> "RLHook":
        """Player 1's side in ``self_play="separate"``: an RLHook with its own brain, ``stats`` and settings."""
        if not self._separate:
            raise RLHookError("[rlhook] there is only one brain. Use self_play='separate' for two.")
        return self._partner() if self._seat == 0 else self

    def _partner(self) -> "RLHook":
        """The object for the other player. It shares the game but has its own brain."""
        if self._other is None:
            other = copy.copy(self)
            other._seat, other._other = 1 - self._seat, self
            other.stats, other.model, other._pool, other._rival = TrainingStats(), None, [], None
            other._totals, other._overrides, other._held, other._built = {}, {}, {}, False
            other._np_random = None
            other._asked, other._acting = set(self._asked), {}
            if self.seed_value is not None:
                other.seed_value = self.seed_value + 1
            if other._seat == 1:
                for key, value in self.second_brain.items():
                    setattr(other, key, list(value) if key == "brain_size" else value)
                    other._asked.add(key)
            self._other = other
        self._other._build_spaces()
        return self._other

    def _both(self) -> "List[RLHook]":
        """Both players' objects, or just this one with a single brain."""
        return [self, self._partner()] if self._separate and self._seat == 0 else [self]

    def add_opponent(self, path: str) -> None:
        """Add a saved brain to the opponents met in self-play (the last 10 are kept)."""
        reader = self._partner() if self._separate else self
        self._pool.append(reader._load_file(path, device="cpu"))
        del self._pool[:-10]

    def _pick_rival(self) -> None:
        if not self._pool or self.np_random.random() < self._random_games:
            self._rival = None  # a random player: keeps the AI ready for moves its copies never make
        elif len(self._pool) == 1 or self.np_random.random() < 0.5:
            self._rival = self._pool[-1]  # half the games against the newest copy
        else:
            self._rival = self._pool[int(self.np_random.integers(len(self._pool) - 1))]

    def _opponent_ply(self) -> Tuple[float, bool, bool, bool]:
        """One move by the other player. Returns (reward for the AI, done, truncated, ended)."""
        seat = 1 - self._player
        if self.opponent is not None:
            pick = self.opponent(self.legal_fn(seat) if self._takes_player.get("legal") else self.legal_fn()) if (
                self.legal_fn and rewards.required_args(self.opponent)) else self.opponent()  # fmt: skip
            values = self._scheme.validate(pick if isinstance(pick, dict) else {self._scheme.names[0]: pick})
        else:
            mask = self._mask_for(seat) if self.legal_fn else None
            if self._rival is None:
                raw = self._scheme.sample(self.np_random, mask)
            else:
                reader = self._partner() if self._separate else self  # each brain reads its own player's view
                seen = reader._pipe.encode(self._see(seat))
                raw = self._ask(self._rival, seen, mask, deterministic=False)
                if self._separate and self._rival is reader.model:
                    reader._show(seen, mask)
            values = self._scheme.decode(raw)
        overrides, self._overrides = self._overrides, {}
        self._execute(values)
        self._overrides = overrides
        reward, done = self._score()
        self._turn = 1 - self._turn
        cut = bool(self.truncated_fn()) if self.truncated_fn else False
        return reward, done, cut, done or cut

    # ------------------------------------------------------------------
    # Checking and debugging
    # ------------------------------------------------------------------
    def _say(self, text: str) -> None:
        if self.verbose:
            print(f"[rlhook] {text}")

    def _legal_sample(self) -> Any:
        return self._scheme.sample(self.np_random, self.action_masks() if self.legal_fn else None)

    def check(self) -> None:
        """Play a few steps to catch mistakes in your functions before training."""
        self._build_spaces()
        if len(self._both()) == 2:
            self.second.check()
        self.reset()
        for _ in range(3):
            _, _, done, cut, _ = self.step(self._legal_sample())
            if done or cut:
                self.reset()
        if self.done_fn:
            done = self.done_fn()
            if not isinstance(done, (bool, np.bool_, int, np.integer)):
                raise RLHookError(f"[rlhook] done_fn must return True or False, got {type(done).__name__}.")
        shape = self._pipe.space.shape if not self._pipe.is_dict else self._pipe.describe()
        names = [a[0] for a in self.actions] if self._scheme.only_actions else self._scheme.describe()
        self._say(f"Sanity check passed! Obs shape: {shape} | Actions: {names}")

    def debug_rewards(self, episodes: int = 10, policy: str = "random", max_steps: int = 2_000) -> rewards.RewardReport:
        """Play test episodes and report what the reward function does. ``print()`` the result.

        ``policy`` is "random", or "trained" to use the current brain.
        """
        if policy not in ("random", "trained"):
            raise RLHookError("[rlhook] policy must be 'random' or 'trained'.")
        self._build_spaces()
        if policy == "trained":
            self._need_model()
        all_rewards, parts, lengths = [], {}, []
        endings = {"finished": 0, "cut off": 0}
        for _ in range(episodes):
            obs, _ = self.reset()
            episode: List[float] = []
            while True:
                obs, reward, done, cut, _ = self.step(self._legal_sample() if policy == "random" else self._decide(obs))
                episode.append(reward)
                for name, value in self.last_reward_components.items():
                    parts.setdefault(name, []).append(value)
                if done or cut or len(episode) >= max_steps:
                    break
            endings["finished" if done else "cut off"] += 1
            all_rewards.append(episode)
            lengths.append(len(episode))
        return rewards.RewardReport(all_rewards, parts, lengths, endings, policy)

    def debug_steps(self, steps: int = 5, policy: str = "random") -> List[Dict[str, Any]]:
        """Print what the AI sees, does and earns for a few steps. Also returns it."""
        self._build_spaces()
        if policy == "trained":
            self._need_model()
        rows, (obs, _) = [], self.reset()
        for i in range(steps):
            before = obs
            obs, reward, done, cut, _ = self.step(self._legal_sample() if policy == "random" else self._decide(obs))
            rows.append({"obs": before, "action": self.last_action, "reward": reward, "components": dict(self.last_reward_components), "done": done, "truncated": cut})
            print(f"step {i + 1}: saw {_short(before)} | did {_short(self.last_action)} | reward {reward:.4g}"
                  + (f" {self.last_reward_components}" if self.last_reward_components else "")
                  + (" | episode over" if done or cut else ""))  # fmt: skip
            if done or cut:
                obs, _ = self.reset()
        return rows

    def config(self) -> Dict[str, Any]:
        """Every current setting, including what was chosen automatically."""
        self._build_spaces()
        algo, reason = self._choose(1)
        keys = ("model_path", "learning_rate", "algorithm_params", "frame_stack", "normalize", "memory", "time_limit",
                "action_repeat", "self_play", "policy_params", "seed_value", "verbose")  # fmt: skip
        out = {"observations": self._pipe.describe(), "controls": self._scheme.describe(), "algorithm": algo.name,
               "algorithm_reason": reason, "policy": self._policy_name(algo), "brain_size": list(self.brain_size),
               "device": self._pick_device(algo)}  # fmt: skip
        out.update({k.replace("seed_value", "seed"): getattr(self, k) for k in keys})
        return out

    def summary(self) -> str:
        """The current configuration as readable text."""
        lines = ["RLHook configuration"]
        for key, value in self.config().items():
            if isinstance(value, dict) and value:
                lines.append(f"  {key}:")
                lines += [f"    {k}: {v}" for k, v in value.items()]
            else:
                lines.append(f"  {key}: {value}")
        return "\n".join(lines)

    def inspect_model(self) -> Dict[str, Any]:
        """Facts about the current brain: algorithm, size, training steps and layers."""
        self._need_model()
        policy = self.model.policy
        return {
            "algorithm": type(self.model).__name__,
            "trained_steps": int(self.model.num_timesteps),
            "parameters": int(sum(p.numel() for p in policy.parameters())),
            "device": str(self.model.device),
            "layers": str(policy),
        }

    def recommend(self, cores: int = 1) -> Dict[str, Any]:
        """Suggested settings for this game, with the reasons. Rough rules of thumb, not a guarantee."""
        self._build_spaces()
        algo, reason = self._choose(cores)
        images = "image" in self._pipe.kinds.values()
        size = self._action_space.n if isinstance(self._action_space, spaces.Discrete) else int(np.prod(self._action_space.shape)) * 4
        steps = 1_000_000 if images else min(2_000_000, max(50_000, 10_000 * int(size)))
        self.reset()
        start, n = time.perf_counter(), 0
        while time.perf_counter() - start < 0.2:
            _, _, done, cut, _ = self.step(self._legal_sample())
            n += 1
            if done or cut:
                self.reset()
        per_second = n / (time.perf_counter() - start)
        notes = [f"{algo.name.upper()}: {reason}."]
        if per_second < 2_000:
            notes.append(f"Your game runs at about {per_second:.0f} steps per second, so more cores will help a lot.")
        numbers = [leaf for leaf in self._pipe.leaves.values() if leaf.kind == "numbers" and getattr(leaf, "scale", None) is None]
        obs = self._pipe.encode(self._see(self._player))
        big = max((float(np.abs(v).max()) for k, v in (obs.items() if isinstance(obs, dict) else [("", obs)]) if self._pipe.leaves[k] in numbers), default=0)
        if big > 10 and not self.normalize:
            notes.append(f"Some observations reach {big:.0f}. Use normalize=True, or scale them to about -1..1.")
        return {"algorithm": algo.name, "steps": steps, "cores": max(1, (os.cpu_count() or 2) - 1) if per_second < 20_000 else 1,
                "normalize": self.normalize or big > 10, "device": self._pick_device(algo), "game_steps_per_second": round(per_second), "notes": notes}  # fmt: skip

    # ------------------------------------------------------------------
    # Algorithm and network
    # ------------------------------------------------------------------
    def _choose(self, envs: int):
        return algorithms.choose(
            self.algorithm, self._action_space, masked=self.legal_fn is not None, memory=self.memory,
            images="image" in self._pipe.kinds.values(), envs=envs,
        )  # fmt: skip

    def explain_algorithm(self, cores: int = 1) -> str:
        """Which algorithm will be used, and why."""
        self._build_spaces()
        algo, reason = self._choose(cores)
        return f"{algo.name.upper()}, because {reason}."

    def _policy_name(self, algo) -> Any:
        if self.policy != "auto":
            return self.policy
        return self.policy_type.replace("Policy", "LstmPolicy") if algo.memory else self.policy_type

    def _pick_device(self, algo) -> str:
        if self._device != "auto":
            return self._device
        if self.device == "cpu" or "image" in self._pipe.kinds.values():
            return self.device
        # Small networks: moving data to the GPU costs more than it saves in PPO/A2C.
        return self.device if algo.off_policy and max(self.brain_size, default=0) >= 256 else "cpu"

    def _policy_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        numbers_only = set(self._pipe.kinds.values()) == {"numbers"}
        if self.policy == "auto":
            if numbers_only or self.brain_size != [256, 256]:
                kwargs["net_arch"] = list(self.brain_size)
            if self.features_extractor is not None:
                kwargs["features_extractor_class"] = self.features_extractor
                kwargs["features_extractor_kwargs"] = self.features_params
            elif not numbers_only or self.normalize:
                kwargs["features_extractor_class"] = networks.AutoExtractor
                kwargs["features_extractor_kwargs"] = {"normalize": self.normalize, **self.features_params}
            if self.activation is not None:
                kwargs["activation_fn"] = networks.activation(self.activation)
        kwargs.update(self.policy_params)
        return kwargs

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(
        self,
        steps: Optional[int] = None,
        cores: Union[int, str] = 1,
        save_every: Optional[int] = 25_000,
        resume: Union[bool, str] = False,
        render_fn: Optional[Callable] = None,
        render_every: int = 1,
        *,
        episodes: Optional[int] = None,
        stop_when: Optional[Callable[["RLHook"], bool]] = None,
        eval_every: Optional[int] = None,
        eval_episodes: int = 5,
        eval_env: Optional["RLHook"] = None,
        self_play_every: int = 10_000,
        rounds: int = 10,
        save_buffer: bool = False,
        callback: Any = None,
        progress_bar: bool = True,
        tensorboard: Optional[str] = None,
        show_network: Any = False,
    ) -> TrainingStats:
        """Train, then save the brain. Ctrl+C stops early and still saves.

        Args:
            steps: Decisions to train for. Default 50,000. With ``resume``, this many more.
            cores: Worker processes, or "auto". Above 1 needs ``RLHook.parallel`` (or
                ``from_env``/``from_class`` with an id, function or class).
            save_every: Steps between checkpoints in ``./checkpoints``. None turns them off.
            resume: Continue from the saved brain, if there is one. A new ``learning_rate`` is
                applied; asking for a different ``brain_size`` or ``algorithm`` is an error.
                ``"grow"`` also accepts a brain from before you added inputs or actions. New
                inputs go at the end of the list (or anywhere, with ``input_names`` or a dict).
            render_fn, render_every: Draw the game while training (cores=1 only).
            episodes: Stop after this many episodes instead.
            stop_when: Checked every step with this RLHook; return True to stop.
            eval_every: Test the AI this often, and keep the best as ``<model_path>_best``. With
                ``self_play="separate"``, each brain is tested against random moves, and
                ``ai.load("<model_path>_best")`` loads the best pair.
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
        """
        if cores == "auto":
            cores = max(1, (os.cpu_count() or 2) - 1) if self._make_fn else 1
        if not isinstance(cores, (int, np.integer)) or cores < 1:
            raise RLHookError(f"[rlhook] cores must be a whole number above 0, or 'auto', got {cores!r}.")
        if steps is not None and steps < 1:
            raise RLHookError(f"[rlhook] steps must be above 0, got {steps}.")
        if cores > 1 and self._make_fn is None:
            raise ValueError(
                "[rlhook] To use cores > 1, create your trainer with RLHook.parallel(make_game_fn) "
                "and put training inside `if __name__ == '__main__':`."
            )
        if cores > 1 and render_fn is not None:
            warnings.warn("[rlhook] render_fn is ignored with cores > 1: the games run in other processes.", RLHookWarning, stacklevel=2)
        self.render_fn = None
        self._step_count = 0
        if show_network:
            self._open_network(show_network)
        if self._separate:
            if self._seat == 1:
                raise RLHookError("[rlhook] train both brains together, with ai.train(). ai.second is for looking at player 1's brain.")
            for name, value in (("episodes", episodes), ("save_buffer", save_buffer)):
                if value:
                    raise RLHookError(f"[rlhook] {name} isn't available with self_play='separate'.")
        try:
            if self._separate:
                return self._train_both(steps or 50_000, cores, save_every, resume, render_fn, render_every, stop_when, rounds, callback, tensorboard,
                                        eval_every, eval_episodes, eval_env)  # fmt: skip
            return self._train_one(steps, cores, save_every, resume, render_fn, render_every, episodes, stop_when, eval_every, eval_episodes,
                                   eval_env, self_play_every, save_buffer, callback, progress_bar, tensorboard)  # fmt: skip
        finally:
            for side in (self, self._other):
                if side is not None:
                    side._stop = False  # a stop only counts for one training

    def _train_one(self, steps, cores, save_every, resume, render_fn, render_every, episodes, stop_when, eval_every, eval_episodes,
                   eval_env, self_play_every, save_buffer, callback, progress_bar, tensorboard) -> TrainingStats:  # fmt: skip
        """Training for a single brain."""
        resume = self._grow_first(resume)
        if self._stopped_early():
            self.stats = TrainingStats()
            self._never_began()
            return self.stats
        self.check()
        algo, reason = self._choose(cores)
        self.algorithm_reason = reason
        budget = int(steps if steps is not None else 50_000 if episodes is None else 10**9)
        planned = budget if steps is not None or episodes is None else episodes * (self.time_limit or 500)
        planned = planned if planned < background.ENDLESS else 1_000_000
        tester = None
        if eval_every:
            tester = eval_env or (self._make_tester() if self._make_fn else None)
            if tester is None:
                raise RLHookError("[rlhook] eval_every needs a second copy of the game: use RLHook.parallel(...), or pass eval_env=.")

        device = self._pick_device(algo)
        path = self._brain_path()
        resuming = resume and os.path.exists(zip_path(path))
        if resume and not resuming:
            self._say(f"No {zip_path(path)} yet, so starting fresh.")
        if resuming:
            algo, reason = self._check_resume(path, algo, reason)
            device = self._pick_device(algo)
        self._advise(algo, budget, cores)

        self.stats = TrainingStats()
        previous = self.model
        vec: Any = None
        try:
            if cores > 1:
                factory = _Factory(self._make_fn, getattr(self, "_worker_settings", {}))
                vec = _Workers([factory] * cores)
            else:
                vec = DummyVecEnv([lambda: self])
            vec = VecMonitor(vec)
            gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
            self._say(f"Policy: {self.policy_type} | Cores: {cores} | Device: {device.upper()} (GPU: {gpu})")
            self._say(f"Algorithm: {algo.name.upper()}, because {reason}")
            if resuming:
                self._say(f"Resuming from {zip_path(path)}...")
                self.model = self._load_file(path, env=vec, device=device)
                self._resume_settings()
                if tensorboard:
                    self.model.tensorboard_log = tensorboard
                if os.path.exists(f"{path}_buffer.pkl") and hasattr(self.model, "load_replay_buffer"):
                    self.model.load_replay_buffer(f"{path}_buffer.pkl")
            else:
                self.model = self._new_model(algo, vec, device, planned, cores, tensorboard)
            self.render_fn = render_fn if cores == 1 else None
            self.render_every = max(1, int(render_every))
            hooks = self._callbacks(callback, cores, save_every, episodes, stop_when, eval_every, eval_episodes, tester, self_play_every, resuming)
            extra: Dict[str, Any] = {} if not progress_bar or budget >= 10**9 else {"progress_bar": True}
            if self._stop:  # while everything was being set up
                self.model = previous
                self._never_began()
                return self.stats
            try:
                self.model.learn(total_timesteps=budget, callback=CallbackList(hooks), reset_num_timesteps=not resuming, **extra)
            except KeyboardInterrupt:
                print("\n[rlhook] Stopped early—saving progress...")
            finally:
                self.render_fn = None
                self._save_file(path)
                if save_buffer and hasattr(self.model, "save_replay_buffer"):
                    self.model.save_replay_buffer(f"{path}_buffer.pkl")
                self._say(f"Saved brain to {zip_path(path)}")
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            raise RLHookError(
                "[rlhook] a worker process crashed. Its own error is printed above. If there is none, make sure training "
                "is inside `if __name__ == '__main__':`, and try cores=1 to see the problem directly."
            ) from exc
        finally:
            self.render_fn = None
            if vec is not None and cores > 1:
                try:
                    vec.close()
                except (EOFError, BrokenPipeError, ConnectionResetError):
                    pass
            if tester is not None and eval_env is None:
                tester.close()
        self.begin_episode()
        self._say(f"Training finished: {self.stats}")
        return self.stats

    def _train_both(self, steps, cores, save_every, resume, render_fn, render_every, stop_when, rounds, callback, tensorboard,
                    eval_every=None, eval_episodes=5, eval_env=None) -> TrainingStats:  # fmt: skip
        """Training for ``self_play="separate"``: one brain learns while the other one stands still."""
        if rounds < 1:
            raise RLHookError(f"[rlhook] rounds must be above 0, got {rounds}.")
        sides = self._both()
        tester = None
        if eval_every:
            tester = eval_env or (self._make_tester() if self._make_fn else None)
            if tester is None:
                raise RLHookError("[rlhook] eval_every needs a second copy of the game: use RLHook.parallel(...), or pass eval_env=.")
        best: Dict[int, float] = {}

        def test(seat: int) -> EvalResult:
            """How well one player does against random moves, which never get better or worse."""
            tester.model, tester.second.model = self.model, self.second.model
            return tester.evaluate(eval_episodes)[seat]

        early = [side._stopped_early() for side in sides]
        for side in sides:
            side.stats = TrainingStats()
        if any(early):
            self._never_began()
            return self.stats
        self.check()
        resume = self._grow_first(resume)
        plans = []
        for side in sides:  # look at both before changing anything
            algo, reason = side._choose(cores)
            side._resumed = resume and os.path.exists(zip_path(side._brain_path()))
            plans.append(side._check_resume(side._brain_path(), algo, reason) if side._resumed else (algo, reason))
        previous, began = [side.model for side in sides], False
        folder = tempfile.TemporaryDirectory(prefix="rlhook_")
        vecs: List[Any] = []
        chunk = 1
        try:
            for side, (algo, side.algorithm_reason) in zip(sides, plans):
                if cores > 1:
                    settings = {**getattr(self, "_worker_settings", {}), "self_play": "separate", "_seat": side._seat}
                    vec: Any = _Workers([_Factory(self._make_fn, settings)] * cores)
                else:
                    vec = DummyVecEnv([lambda side=side: side])
                vecs.append(VecMonitor(vec))
                path, device = side._brain_path(), side._pick_device(algo)
                if side._resumed:
                    side.model = side._load_file(path, env=vecs[-1], device=device)
                    side._resume_settings()
                else:
                    side.model = side._new_model(algo, vecs[-1], device, steps if steps < background.ENDLESS else 1_000_000, cores, tensorboard)
                    side._pool.clear()
                self._say(f"Player {side._seat}: {'continuing' if side._resumed else 'new brain'}, {algo.name.upper()}, because {side.algorithm_reason}")
                side._advise(algo, steps, cores)
                chunk = max(chunk, getattr(side.model, "n_steps", 1) * cores)
            if steps >= background.ENDLESS:
                rounds = steps // max(chunk, 20_000)  # keep taking turns until stopped
            turns = max(1, min(rounds, steps // chunk))
            if any(side._stop for side in sides):  # while everything was being set up
                self._never_began()
                return self.stats
            began = True
            for turn in range(turns):
                for side, vec, other in zip(sides, vecs, sides[::-1]):
                    if turn or other._seat == 0 or other._resumed:  # an untrained rival is no better than a random one
                        rival = os.path.join(folder.name, f"player{other._seat}_{turn}")
                        other._save_file(rival)
                        vec.env_method("add_opponent", rival)
                        os.remove(zip_path(rival))
                    path = side._brain_path()
                    hook = HookCallback(side, save_every=save_every or 0, envs=cores, stop_when=stop_when and (lambda _: stop_when(self)),
                                        checkpoint=lambda n, b=side, p=path: b._save_file(checkpoint_path(p, n)), eval_every=eval_every,
                                        evaluate=lambda s=side._seat: test(s), ties=True,
                                        on_best=lambda b=side: b._save_file(b._brain_path(f"{self._base_path()}_best")))  # fmt: skip
                    hook.best = best.get(side._seat, -np.inf)
                    extra = [] if callback is None else list(callback) if isinstance(callback, (list, tuple)) else [callback]
                    shown = [viewer.NetworkCallback(side, self._net)] if self._net is not None else []
                    side.model._last_obs = None  # start with a new game, since the other player used this one
                    side.render_fn, side.render_every = (render_fn if cores == 1 else None), max(1, int(render_every))
                    side.model.learn(max(1, steps // turns), callback=CallbackList([hook, *shown, *extra]), reset_num_timesteps=turn == 0 and not side._resumed)
                    side.render_fn = None
                    best[side._seat] = hook.best
                    if side._stop or hook.stopped:
                        return self.stats
                self._say(f"Round {turn + 1}{f' of {turns}' if turns < 10_000 else ''}: player 0 averages {self.stats.mean_reward():.2f}, player 1 {self.second.stats.mean_reward():.2f}")
        except KeyboardInterrupt:
            print("\n[rlhook] Stopped early—saving progress...")
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            raise RLHookError("[rlhook] a worker process crashed. Its own error is printed above. Try cores=1 to see the problem directly.") from exc
        finally:
            for side, before in zip(sides, previous):
                side.render_fn = None
                if not began:
                    side.model = before
                elif side.model is not None:
                    self._say(f"Saved player {side._seat}'s brain to {side._save_file(side._brain_path())}")
            if cores > 1:
                for vec in vecs:
                    try:
                        vec.close()
                    except (EOFError, BrokenPipeError, ConnectionResetError):
                        pass
            folder.cleanup()
            if tester is not None and eval_env is None:
                tester.close()
            self.begin_episode()
        return self.stats

    def _new_model(self, algo, env, device, steps, cores, tensorboard, policy_kwargs=None) -> Any:
        params = algorithms.default_params(algo, space=self._action_space, obs_bytes=self._pipe.nbytes, steps=steps, envs=cores)
        params["learning_rate"] = self.learning_rate
        if self.self_play and algo.name in ("ppo", "a2c", "maskable_ppo"):
            params["ent_coef"] = 0.01  # keep trying other moves, or both sides settle into one narrow style
        kwargs = self._policy_kwargs() if policy_kwargs is None else policy_kwargs
        if kwargs or isinstance(algo.path, str):
            params["policy_kwargs"] = kwargs
        if self.seed_value is not None:
            params["seed"] = self.seed_value
        if tensorboard:
            params["tensorboard_log"] = tensorboard
        params.update(self.algorithm_params)
        params.setdefault("verbose", self.verbose)
        params.setdefault("device", device)
        try:
            return algo.cls(self._policy_name(algo), env, **params)
        except TypeError as exc:
            raise RLHookError(f"[rlhook] {algo.name.upper()} didn't accept its settings: {exc}") from exc

    def _make_tester(self) -> "RLHook":
        tester = self._make_fn()
        for key, value in getattr(self, "_worker_settings", {}).items():
            setattr(tester, key, value)
        return tester

    def _callbacks(self, user, cores, save_every, episodes, stop_when, eval_every, eval_episodes, tester, self_play_every, resuming) -> list:
        path = self._brain_path()

        def checkpoint(step: int) -> None:
            self._save_file(checkpoint_path(path, step))

        def evaluate() -> EvalResult:
            tester.model = self.model
            return tester.evaluate(eval_episodes)

        hooks: List[BaseCallback] = [
            HookCallback(self, save_every=save_every or 0, checkpoint=checkpoint, episodes=episodes, stop_when=stop_when,
                         eval_every=eval_every, evaluate=evaluate, on_best=lambda: self._save_file(f"{path}_best"), envs=cores)
        ]  # fmt: skip
        if self.self_play and self.opponent is None:
            folder = tempfile.TemporaryDirectory(prefix="rlhook_")
            count = iter(range(10**9))

            def copy() -> str:
                target = os.path.join(folder.name, f"opponent_{next(count) % 20}")
                self._save_file(target)
                return target

            hooks.append(SelfPlayCallback(copy, self_play_every, cores, resuming))
        if self._net is not None:
            hooks.append(viewer.NetworkCallback(self, self._net))
        if user is not None:
            hooks += list(user) if isinstance(user, (list, tuple)) else [user]
        return hooks

    def _advise(self, algo, steps: int, cores: int) -> None:
        def warn(text: str) -> None:
            warnings.warn(f"[rlhook] {text}", RLHookWarning, stacklevel=4)

        if algo.name in ("ppo", "maskable_ppo"):
            rollout = self.algorithm_params.get("n_steps", 2048) * cores
            if steps < rollout:
                warn(f"PPO plays {rollout} steps before it first learns, but you asked for {steps}. Expect it to train for {rollout}.")
        images = [b for k, b in self._boxes() if self._pipe.leaves[k].kind == "image"]
        if any(max(b.shape[1:]) > 128 for b in images):
            warn("images over 128 pixels train slowly. image_size=84 is usually plenty.")
        if images and self._pick_device(algo) == "cpu":
            warn("training on images without a GPU is slow. See the README for installing PyTorch with CUDA.")
        if self._device.startswith("cuda") and not images and not algo.off_policy and max(self.brain_size, default=0) <= 512:
            warn("with a brain this small, PPO and A2C usually run faster on the CPU. device='auto' picks that for you.")
        if self.legal_fn is not None and not algo.masks:
            warn(f"{algo.name.upper()} can't see which moves are legal. Illegal picks become random legal ones; PPO learns this better.")
        if cores > (os.cpu_count() or cores):
            warn(f"cores={cores} is more than this computer's {os.cpu_count()}.")

    def _boxes(self):
        space = self._pipe.space
        return list(space.spaces.items()) if self._pipe.is_dict else [("", space)]

    def _grow_first(self, resume: Any) -> bool:
        """With ``resume="grow"``, make the saved brains fit first. After that it's a normal resume."""
        if isinstance(resume, str) and resume != "grow":
            raise RLHookError(f"[rlhook] resume must be True, False or 'grow', got {resume!r}.")
        if resume == "grow":
            for side in self._both():
                if os.path.exists(zip_path(side._brain_path())):
                    grow.grow(side, side._brain_path())
        return bool(resume)

    def _check_resume(self, path: str, algo: Any, reason: str) -> Tuple[Any, str]:
        """Refuse to resume a brain that can't become what was asked for.

        Returns the algorithm that will really be used, and why. Only settings that were
        asked for count, so a script that leaves them out continues with the saved ones.
        """
        file = zip_path(path)
        saved = self._load_file(path, device="cpu")
        theirs = algorithms.lookup(type(saved))
        family = {"maskable_ppo": "ppo", "recurrent_ppo": "ppo"}
        advice = "Leave the setting out to continue with the saved brain, or use resume=False or another model_path to train a new one."
        if self.algorithm != "auto":
            wanted = algorithms.lookup(self.algorithm)
            if wanted.name != theirs.name and not (wanted.name == "ppo" and family.get(theirs.name) == "ppo"):
                raise ModelMismatchError(
                    f"[rlhook] can't resume {file} with a different algorithm: it was trained with {theirs.name.upper()}, and you asked for {wanted.name.upper()}. {advice}"
                )
        kwargs = getattr(saved, "policy_kwargs", None) or {}
        now = self._policy_kwargs()

        def sizes(value: Any) -> Any:
            if isinstance(value, dict):
                return {k: sizes(v) for k, v in value.items()}
            return [int(v) for v in value] if isinstance(value, (list, tuple)) else value

        asked = "brain_size" in self._asked or self.brain_size != [256, 256] or "net_arch" in self.policy_params
        ours, was = sizes(now.get("net_arch")), sizes(kwargs.get("net_arch"))
        if asked and self.policy == "auto" and ours != was:
            raise ModelMismatchError(
                f"[rlhook] can't resume {file} with a different brain_size: it was trained with {was or 'the default size'}, "
                f"and you asked for {ours or self.brain_size}. {advice}"
            )
        ignored = [k for k in ("activation_fn", "features_extractor_class", "features_extractor_kwargs") if k in now and now[k] != kwargs.get(k)]
        if ignored or (self.memory and not theirs.memory):
            names = {"activation_fn": "activation", "features_extractor_class": "the features extractor", "features_extractor_kwargs": "normalize or features_params"}
            what = [names[k] for k in ignored] + (["memory"] if self.memory and not theirs.memory else [])
            warnings.warn(f"[rlhook] {file} was trained with other settings for {', '.join(what)}. Resuming keeps the saved ones.", RLHookWarning, stacklevel=5)
        return theirs, reason if theirs.name == algo.name else "that is what the saved brain uses"

    def _resume_settings(self) -> None:
        """Give a resumed brain the settings that can still change."""
        params = dict(self.algorithm_params)
        asked = "learning_rate" in params or "learning_rate" in self._asked or self.learning_rate != 3e-4
        rate = params.pop("learning_rate", self.learning_rate)
        old = getattr(self.model, "learning_rate", None)
        if asked and rate != old:
            if hasattr(self.model, "_setup_lr_schedule"):
                self.model.learning_rate = rate
                self.model._setup_lr_schedule()
                self._say(f"Learning rate: {rate if not callable(rate) else 'your schedule'} (was {old if not callable(old) else 'a schedule'})")
            else:
                warnings.warn("[rlhook] this algorithm can't change its learning rate when resuming, so it keeps the saved one.", RLHookWarning, stacklevel=4)
        if params:
            self._say("Resuming keeps the saved brain's other settings; algorithm_params only apply to new brains.")

    def tune(self, minutes: float = 20, *, cores: Union[int, str] = 1, tries: int = 12) -> "tuning.TuneResult":
        """Try different settings on your game for a while, and use the best ones from now on.

        Many settings get a short training each, the better half gets a longer one, and so
        on. Your current settings are always among them, and stay unless something clearly
        beats them. ``print()`` the result to see the table and the code to keep the winner::

            print(ai.tune(minutes=20))
            ai.train(steps=500_000)      # uses what tune() found

        Your saved brain isn't touched; the best one from tuning is ``<model_path>_tuned.zip``.
        Settings you gave yourself, such as ``learning_rate``, are left alone.
        """
        if self.self_play:
            raise RLHookError("[rlhook] tune() doesn't work with self_play yet: scores against a changing opponent can't be compared.")
        if minutes <= 0 or tries < 2:
            raise RLHookError("[rlhook] tune() needs minutes above 0 and at least 2 tries.")
        if cores == "auto":
            cores = max(1, (os.cpu_count() or 2) - 1) if self._make_fn else 1
        if cores > 1 and self._make_fn is None:
            raise RLHookError("[rlhook] to use cores > 1, create your AI with RLHook.parallel(make_game).")
        self._build_spaces()
        self._stop = False
        return tuning.tune(self, minutes, int(cores), tries, lambda: _Workers([_Factory(self._make_fn, getattr(self, "_worker_settings", {}))] * int(cores)))

    # ------------------------------------------------------------------
    # Training while the game is open
    # ------------------------------------------------------------------
    _TRAINER = ("algorithm", "algorithm_params", "brain_size", "learning_rate", "policy", "policy_params", "activation", "features_extractor",
                "features_params", "normalize", "memory", "second_brain", "seed_value", "verbose", "_device", "_asked")  # fmt: skip

    def start_training(
        self, steps: Optional[int] = None, cores: Union[int, str] = "auto", resume: Any = True, *, save_seconds: float = 10.0, **options: Any,
    ) -> "background.TrainingRun":  # fmt: skip
        """Train in the background while your game stays open. Returns right away.

        Call ``ai.refresh()`` in the game loop to pick up the newest brain::

            def make_game():
                game = Game()                  # no window in here
                return RLHook(game.see, game.reset, game.reward, game.over).action(...)

            if __name__ == "__main__":
                ai = RLHook.parallel(make_game)
                run = ai.start_training()
                while playing:
                    ai.refresh()
                    ai.act()
                    draw(run.stats)
                run.stop()

        If the game closes or crashes, training saves the brain and ends by itself.

        Args:
            steps: Stop after this many decisions. Default: train until ``run.stop()``.
            cores: Games to run at once. "auto" leaves one core for your game.
            resume: Continue from the saved brain and its statistics, if there is one. Can be "grow".
            save_seconds: Time between saves, and so how fresh ``refresh()`` can be.
            options: Any other option of ``train()``, such as ``eval_every``.
        """
        if self._make_fn is None:
            raise RLHookError("[rlhook] start_training() needs a function that builds the game, so that training can have its own copy: "
                              "ai = RLHook.parallel(make_game).")  # fmt: skip
        if self.run is not None and self.run.running:
            raise RLHookError("[rlhook] this AI is already training in the background. Call run.stop() first.")
        bad = {"render_fn", "render_every", "show_network", "eval_env", "progress_bar"} & set(options)
        if bad:
            raise RLHookError(f"[rlhook] {', '.join(sorted(bad))} can't be used with start_training(), because the training runs in another process.")
        if steps is not None and steps < 1:
            raise RLHookError(f"[rlhook] steps must be above 0, got {steps}.")
        if cores == "auto":
            cores = max(1, (os.cpu_count() or 2) - 1)
        self._build_spaces()
        resume = self._grow_first(resume)
        for side in self._both():  # report settings that don't fit right here, not in the other process
            algo, reason = side._choose(cores)
            if resume and os.path.exists(zip_path(side._brain_path())):
                side._check_resume(side._brain_path(), algo, reason)
        options = {"save_every": None, "progress_bar": False, **options}
        self._told_failure = False
        for side in self._both():
            side._fresh = background.Refresher(side._read_brain, side._brain_path())
            if resume:
                side._fresh.mark = None  # whatever is saved is worth loading
            else:
                side.model = None  # play at random until the new brain's first save
        self.run = background.TrainingRun(self, steps, cores, resume, save_seconds, options)
        return self.run

    def refresh(self, wait: bool = False) -> bool:
        """Use the newest saved brain. Cheap enough to call every frame.

        A new brain is loaded on the side, so the game doesn't stutter, and is used from the
        first call after that. Returns True when that happens. ``wait=True`` waits for it.
        """
        changed = False
        for side in self._both():
            if side._fresh is None:
                side._build_spaces()
                side._fresh = background.Refresher(side._read_brain, side._brain_path())
                side._fresh.mark = None  # load it once, to be sure it's the newest
            model = side._fresh.poll(wait)
            if model is not None:
                side.model, changed = model, True
        run = self.run
        if run is not None and not run.running and run.stats.state == "failed" and not self._told_failure:
            self._told_failure = True
            warnings.warn(f"[rlhook] background training failed: {run.stats.error}", RLHookWarning, stacklevel=2)
        return changed

    def _read_brain(self) -> Any:
        return self._load_file(self._brain_path())

    def _base_path(self) -> str:
        path = os.fspath(self.model_path)
        return path[:-4] if path.endswith(".zip") else path

    def _for_trainer(self) -> Dict[str, Any]:
        """The settings a training process needs to build the same AI."""
        out = {name: getattr(self, name) for name in self._TRAINER}
        return {**out, "model_path": os.path.abspath(self._base_path()), "_worker_settings": dict(getattr(self, "_worker_settings", {}))}

    def _apply_trainer(self, settings: Dict[str, Any]) -> None:
        for name, value in {**settings["_worker_settings"], **settings}.items():
            setattr(self, name, value)
        self._built, self._other = False, None

    def pause(self) -> None:
        """Pause training from another thread or a callback, until ``unpause()``."""
        for side in self._both():
            side._paused = True

    def unpause(self) -> None:
        """Continue after ``pause()``."""
        for side in self._both():
            side._paused = False

    def stop(self) -> None:
        """Stop training after the current step and save. Safe to call from another thread.

        If training is only just about to start (within 5 seconds), it doesn't start, and
        the saved brain stays as it was.
        """
        for side in (self, self._other):
            if side is not None:
                side._stop_time, side._stop = time.monotonic(), True

    def _stopped_early(self) -> bool:
        """Get ready for a new training. True if ``stop()`` was called just before it."""
        self._paused = False
        when = self._stop_time
        if self._stop and time.monotonic() - when < 5:
            return True
        self._stop = False
        if self._stop_time != when:  # stop() came in at this very moment
            self._stop = True
        return self._stop

    def _never_began(self) -> None:
        self._say("Training did not start, because stop() was called. The saved brain is unchanged.")

    # ------------------------------------------------------------------
    # Saving and loading
    # ------------------------------------------------------------------
    def _brain_path(self, base: Optional[Any] = None) -> str:
        path = os.fspath(self.model_path if base is None else base)
        path = path[:-4] if path.endswith(".zip") else path
        return f"{path}_player{self._seat}" if self._separate else path

    def save(self, path: Optional[Any] = None) -> str:
        """Save the brain (to ``model_path`` by default). Returns the file name.

        With ``self_play="separate"`` this saves both, as ``<path>_player0.zip`` and ``<path>_player1.zip``.
        """
        return [side._save_file(side._brain_path(path)) for side in self._both()][0]

    def _save_file(self, path: Any) -> str:
        if self.model is None:
            raise RLHookError("[rlhook] there is no brain to save yet. Train or load one first.")
        from . import __version__

        algo = algorithms.lookup(type(self.model))
        meta = {"rlhook": __version__, "algorithm": algo.name, "observations": self._pipe.describe(),
                "controls": self._scheme.names, "actions": [n for n, _ in self.actions]}  # fmt: skip
        if isinstance(self._scheme, ControlScheme):  # so that resume="grow" can tell what is new
            groups = grow._groups_now(self)
            meta["kinds"] = [kind for _, kind, _ in groups]
            meta["options"] = {name: options for name, kind, options in groups if kind == "choice" and len(options) <= 5_000}
        if self.input_names is not None:
            meta["input_names"] = {k: list(v) for k, v in self.input_names.items()} if isinstance(self.input_names, Mapping) else list(self.input_names)
        return save_model(self.model, path, meta)

    def export(self, path: Any) -> List[str]:
        """Write the brain so it can play without PyTorch or RLHook, using only NumPy.

        ``ai.export("neon_brain")`` writes ``neon_brain.npz`` (the numbers) and
        ``neon_brain.py`` (the player). Ship both with your game::

            from neon_brain import Brain

            brain = Brain()
            move = brain.act(obs)    # the same as ai.act(execute=False)

        Works for PPO, A2C, DQN, SAC and TD3 brains without ``memory``. With
        ``self_play="separate"`` it writes one of each for both players. Returns the file names.
        """
        from .export import write_brain

        self._need_model()
        sides = self._both()
        out = []
        for side in sides:
            out += write_brain(side, f"{os.fspath(path)}_player{side._seat}" if len(sides) == 2 else path)
        self._say(f"Exported the brain to {', '.join(out)}")
        return out

    def load(self, path: Optional[Any] = None) -> "RLHook":
        """Load a brain (from ``model_path`` by default), or both with ``self_play="separate"``.

        Only load files you trust.
        """
        self._build_spaces()
        for side in self._both():
            side.model = side._load_file(side._brain_path(path))
            side._lstm, side._episode_start = None, True
        self._acting = {}
        return self

    def _need_model(self) -> None:
        self._build_spaces()
        if self.model is None or (len(self._both()) == 2 and self.second.model is None):
            self.load()

    def _load_file(self, path: Any, env: Any = None, device: Optional[str] = None, compare: bool = True) -> Any:
        file = zip_path(path)
        if not os.path.exists(file):
            raise FileNotFoundError(f"[rlhook] there is no trained brain at {os.path.abspath(file)}. Run train() first, or check model_path.")
        meta = read_meta(file) or {}
        name = meta.get("algorithm", "ppo")  # RLHook 0.2 only had PPO
        if self.algorithm != "auto" and not isinstance(self.algorithm, str) and name not in algorithms.ALGORITHMS:
            algo = algorithms.lookup(self.algorithm)
        elif name in algorithms.ALGORITHMS:
            algo = algorithms.ALGORITHMS[name]
        else:
            raise ModelMismatchError(f"[rlhook] {file} was trained with '{name}'. Call register_algorithm('{name}', ...) before loading it.")
        try:
            model = algo.cls.load(file, env=None, device=device or self._pick_device(algo))
        except KeyError as exc:
            raise ModelMismatchError(f"[rlhook] {file} isn't a usable brain file ({exc}).") from exc
        if compare:
            self._compare(model, meta, file)
        if env is None:
            return model
        # Loading twice costs little and gives SB3 the environment to size its buffers.
        return algo.cls.load(file, env=env, device=device or self._pick_device(algo))

    def _compare(self, model: Any, meta: Dict[str, Any], file: str) -> None:
        theirs, ours = getattr(model, "observation_space", None), self._observation_space
        if theirs is not None and theirs != ours:
            hint = ""
            if not meta and getattr(theirs, "dtype", None) == np.float32 and getattr(ours, "dtype", None) == np.uint8:
                hint = " This brain is from RLHook 0.2, which read images as plain numbers: add observation=rlhook.Numbers()."
            raise ModelMismatchError(
                f"[rlhook] {file} was trained on different observations.\n  brain: {theirs}\n  now:   {ours}\n"
                f"Undo the change to obs_fn, train a new brain, or if you only added inputs, use train(resume='grow').{hint}"
            )
        theirs = getattr(model, "action_space", None)
        if theirs is not None and theirs != self._action_space:
            raise ModelMismatchError(
                f"[rlhook] {file} was trained with different actions.\n  brain: {theirs} {meta.get('actions') or meta.get('controls') or ''}\n"
                f"  now:   {self._action_space} {[n for n, _ in self.actions] or self._scheme.names}\nUndo the change, train a new brain, or if you only added some, use train(resume='grow')."
            )
        old, new = meta.get("actions"), [n for n, _ in self.actions]
        if (old and old != new) or (meta.get("controls") and meta["controls"] != self._scheme.names):
            warnings.warn(f"[rlhook] {file} was trained with actions {old or meta['controls']}, but they are now {new or self._scheme.names}. "
                          "If you only renamed them that's fine; if you reordered them, the AI will press the wrong ones.", RLHookWarning, stacklevel=4)  # fmt: skip

    # ------------------------------------------------------------------
    # Using the AI
    # ------------------------------------------------------------------
    def _ask(self, model: Any, obs: Any, mask: Any, deterministic: bool, remember: bool = False) -> Any:
        algo = algorithms.lookup(type(model))
        if algo.memory:
            state = self._lstm if remember else None
            action, state = model.predict(obs, state=state, episode_start=np.array([self._episode_start if remember else True]), deterministic=deterministic)
            if remember:
                self._lstm, self._episode_start = state, False
            return action
        if algo.masks and mask is not None:
            return model.predict(obs, action_masks=mask, deterministic=deterministic)[0]
        action = model.predict(obs, deterministic=deterministic)[0]
        if mask is not None and not self._scheme.allowed(action, mask):
            action = self._scheme.sample(self.np_random, mask)
        return action

    def _decide(self, obs: Any, deterministic: bool = True, player: Optional[int] = None) -> Any:
        mask = self._mask_for(self._player if player is None else player) if self.legal_fn else None
        action = self._ask(self.model, obs, mask, deterministic, remember=True)
        self._show(obs, mask)
        return action

    # ------------------------------------------------------------------
    # Showing the network
    # ------------------------------------------------------------------
    def show_network(self, dots: Any = 12) -> None:
        """Open a window that shows the neural network live: dots, connections and names.

        It reacts whenever the AI decides something, through ``act``, ``watch`` or
        ``train``, and stays open until you close it. Needs ``pip install pygame-ce``.

        ``dots`` is how many dots to show per layer (the busiest ones), or "all" for the
        whole network. The button in the window switches between the two.
        """
        self._need_model()
        self._open_network(dots)
        for side in self._both():
            obs = side._pipe.encode(side._see(side._seat if self._separate else self._to_move()))
            if side.frame_stack > 1:
                obs = side._peek()
            side._show(obs)
        self._net.flush()

    def hide_network(self) -> None:
        """Close the network window."""
        if self._net is not None:
            self._net.close()
        for side in self._both():
            side._net = None

    def _open_network(self, dots: Any) -> None:
        if self._net is None or self._net.closed:
            self._net = viewer.NetworkWindow(dots)
        for side in self._both():
            side._net = self._net

    def _show(self, obs: Any, mask: Any = None) -> None:
        if self._net is not None:
            self._net.update(self, obs, mask, memory=self._lstm[0][-1, 0] if self._lstm is not None else None)

    def act(self, execute: bool = True, deterministic: bool = True, player: Optional[int] = None) -> Any:
        """Ask the AI for one move, for use inside your own game loop.

        Call it once per game step. With ``action_repeat`` or ``every=``, the AI only makes
        a new decision as often as it did in training, and repeats the last one in between.
        Call ``begin_episode()`` when a new round starts, so it doesn't carry one over.

        Returns the action's name if you only used ``action``. Otherwise returns a dict
        with every control, such as ``{"steering": 0.35, "brake": 0.0}``. With
        ``execute=False`` nothing is run, so you can apply the move yourself.
        ``player`` is only for self-play games (default: whoever's turn it is).
        """
        early = self.model is None and self.run is not None and self.run.running and self._fresh.look() == self._fresh.mark
        if not early:
            self._need_model()
        if player is None:
            player = self._whose_turn() if self.self_play else 0
        brain = self._partner() if self._separate and player != self._seat else self
        if brain.model is None and not early:
            brain._need_model()
        now = self._acting.setdefault(player, {"left": 0, "decisions": 0, "held": {}})
        if now["left"] <= 0:
            if brain.model is None:  # training only just started: a random move until there is a brain
                raw = self._scheme.sample(self.np_random, self._mask_for(player) if self.legal_fn else None)
            else:
                raw = brain._decide(brain._pipe.push(self._see(player)), deterministic, player)
            now["values"] = self._scheme.decode(raw)
            self._hold(now["values"], now["held"], now["decisions"])
            now["decisions"] += 1
            now["left"] = self.action_repeat
        now["left"] -= 1
        values = dict(now["values"])
        if execute:
            self._execute(values)
            if self.self_play:
                self._turn = 1 - self._turn
            return self.last_action
        if self._overrides:
            values = {**values, **self._overrides}
        return self._scheme.public(values)

    def raw_output(self, player: Optional[int] = None) -> Dict[str, Any]:
        """What the network says about the current state, before a move is picked.

        Depending on the algorithm: probabilities per option, mean and spread per
        control, or a predicted score per action, plus the expected future reward.

        ``"controls"`` has the same by name: ``{option: probability}`` for actions, choices
        and toggles (a score with DQN), and ``{"mean": ..., "spread": ...}`` in its own units
        for a continuous control. ``player`` is only for self-play games (default: whoever's
        turn it is).
        """
        self._need_model()
        if player is None:
            player = self._to_move()
        if self._separate and player != self._seat:
            return self._partner().raw_output(player)
        out = self._raw_output(player)
        out["controls"] = self._name_outputs(out)
        return out

    def _name_outputs(self, out: Dict[str, Any]) -> Dict[str, Any]:
        """The same numbers as in ``out``, sorted by control."""
        flat = out.get("mean", out.get("output"))
        if flat is None:
            found = out["probabilities"] if "probabilities" in out else out["scores"]
            each = list(found.values()) if isinstance(found, dict) else None
            if isinstance(self._action_space, spaces.MultiBinary):
                names = self._scheme.names if isinstance(self._scheme, ControlScheme) else [f"action {i}" for i in range(len(found))]
                return {name: {False: 1 - float(p), True: float(p)} for name, p in zip(names, found)}
            if isinstance(self._scheme, ControlScheme):
                if self._scheme.only_actions:
                    return {ACTION: dict(found)}
                groups = [found] if len(self._scheme.parts) == 1 else each
                return {p.name: {o: float(v) for o, v in zip(p.options, g)} for p, g in zip(self._scheme.parts, groups)}
            if each is not None:
                return {f"action {i}": {o: float(v) for o, v in enumerate(g)} for i, g in enumerate(each)}
            return {ACTION: {o: float(v) for o, v in zip(self.output_names or range(len(found)), found)}}
        spread, named, i = out.get("spread"), {}, 0
        if not isinstance(self._scheme, ControlScheme):
            low, high = self._action_space.low.ravel(), self._action_space.high.ravel()
            for i, value in enumerate(flat):
                name = self.output_names[i] if self.output_names else f"action {i}"
                squashed = "output" in out  # SAC and TD3 answer in -1..1
                named[name] = {"mean": float(low[i] + (value + 1) / 2 * (high[i] - low[i]) if squashed else np.clip(value, low[i], high[i]))}
                if spread is not None:
                    named[name]["spread"] = float(spread[i])
            return named
        for part, width in zip(self._scheme.parts, self._scheme.widths):
            if isinstance(part, Control):
                named[part.name] = {"mean": part.from_unit(flat[i])}
                if spread is not None and part.low is not None and part.high is not None:
                    named[part.name]["spread"] = float(spread[i]) * (part.high - part.low) / 2
            elif isinstance(part, Toggle):
                named[part.name] = {"score": float(flat[i])}  # on when above 0
            else:
                named[part.name] = {o: float(v) for o, v in zip(part.options, flat[i : i + width])}
            i += width
        return named

    def _raw_output(self, player: int) -> Dict[str, Any]:
        policy = self.model.policy
        if hasattr(policy, "lstm_actor"):
            raise RLHookError("[rlhook] raw_output isn't available with memory=True.")
        obs = self._pipe.encode(self._see(player)) if self.frame_stack == 1 else self._peek()
        with torch.no_grad():
            tensor, _ = policy.obs_to_tensor(obs)
            if hasattr(policy, "q_net"):
                return {"scores": self._label(policy.q_net(tensor)[0].cpu().numpy())}
            if not hasattr(policy, "get_distribution"):
                return {"output": policy.actor(tensor, deterministic=True)[0].cpu().numpy() if self.model.__class__.__name__ == "SAC" else policy.actor(tensor)[0].cpu().numpy()}
            extra = {"action_masks": self._mask_for(player)} if self.legal_fn and algorithms.lookup(type(self.model)).masks else {}
            dist = policy.get_distribution(tensor, **extra)
            value = float(policy.predict_values(tensor)[0])
            inner = getattr(dist, "distribution", None)
            inner = inner if inner is not None else getattr(dist, "distributions", None)
            if isinstance(inner, (list, tuple)):
                probs = [d.probs[0].cpu().numpy() for d in inner]
                names = [p.name for p in self._scheme.parts] or range(len(probs))
                return {"probabilities": dict(zip(names, probs)), "value": value}
            if hasattr(inner, "probs") and inner.probs is not None:
                return {"probabilities": self._label(inner.probs[0].cpu().numpy()), "value": value}
            return {"mean": inner.mean[0].cpu().numpy(), "spread": inner.stddev[0].cpu().numpy(), "value": value}

    def _to_move(self) -> int:
        """The player to look at when none is given: whoever moves now, or always 1 for ``ai.second``."""
        if not self.self_play:
            return 0
        return 1 if self._separate and self._seat == 1 else self._whose_turn()

    def _peek(self) -> Any:
        frames = self._pipe._frames.copy()
        obs = self._pipe.push(self._see(self._player))
        self._pipe._frames = frames
        return obs

    def _label(self, values: np.ndarray) -> Any:
        if self._scheme.only_actions and len(values) == len(self.actions):
            return {name: float(v) for (name, _), v in zip(self.actions, values)}
        return values

    def watch(self, render_fn: Optional[Callable] = None, episodes: Optional[int] = None, *, fps: Optional[float] = None, deterministic: bool = True, show_network: Any = False) -> None:
        """Watch the trained AI play. Press Ctrl+C to stop, or set ``episodes=5``.

        ``show_network`` also opens a window with the live network. See ``show_network()``.
        """
        self._need_model()
        if show_network:
            self._open_network(show_network)
        if self.self_play and self.opponent is None and not self._pool:
            self._pool = [self.model]
        if self._separate:
            self._partner()._need_model()
            self._pool = [self._partner().model]
        mix, self._random_games = self._random_games, 0.0
        obs, _ = self.reset()
        played = 0
        try:
            while True:
                start = time.perf_counter()
                obs, _, done, cut, _ = self.step(self._decide(obs, deterministic))
                if render_fn:
                    render_fn()
                if fps:
                    time.sleep(max(0.0, 1.0 / fps - (time.perf_counter() - start)))
                if done or cut:
                    played += 1
                    if episodes and played >= episodes:
                        break
                    obs, _ = self.reset()
        except KeyboardInterrupt:
            print("\n[rlhook] Stopped watching.")
        finally:
            self._random_games = mix

    def evaluate(
        self, episodes: int = 10, deterministic: bool = True, envs: Optional[Mapping[str, "RLHook"]] = None,
        opponent: Any = None, max_steps: Optional[int] = None,
    ) -> Union[EvalResult, Dict[str, EvalResult]]:  # fmt: skip
        """Measure how well the brain plays. Nothing is learned.

        Args:
            envs: Other RLHooks with the same observations and actions, such as other
                tracks: ``{"city": city_ai, "forest": forest_ai}``. Returns one result each.
            opponent: For self-play: "random" (default), a brain file, or a function. With
                ``self_play="separate"`` also "each other". You then get one result per
                player: ``{0: ..., 1: ...}``.
            max_steps: Give up on an episode after this many decisions.
        """
        if episodes < 1:
            raise RLHookError("[rlhook] episodes must be at least 1.")
        self._need_model()
        if len(self._both()) == 2:
            if envs is not None:
                raise RLHookError("[rlhook] evaluate(envs=) isn't available with self_play='separate'.")
            return {side._seat: side._evaluate(episodes, deterministic, opponent, max_steps) for side in self._both()}
        if envs is not None:
            results = {}
            for name, other in envs.items():
                other._build_spaces()
                other._compare(self.model, {}, "this brain")
                before, other.model = other.model, self.model
                try:
                    results[name] = other.evaluate(episodes, deterministic, opponent=opponent, max_steps=max_steps)
                finally:
                    other.model = before
            return results
        return self._evaluate(episodes, deterministic, opponent, max_steps)

    def _evaluate(self, episodes: int, deterministic: bool, opponent: Any, max_steps: Optional[int]) -> EvalResult:
        saved = self._pool, self.opponent, self._random_games
        if self.self_play:
            self._pool, self._random_games = [], 0.0
            if callable(opponent):
                self.opponent = opponent
            elif opponent == "each other" and self._separate:
                self._partner()._need_model()
                self._pool = [self._partner().model]
            elif opponent not in (None, "random"):
                self.add_opponent(opponent)
        scores, lengths, parts = [], [], {}
        try:
            for _ in range(episodes):
                obs, _ = self.reset()
                while True:
                    obs, _, done, cut, _ = self.step(self._decide(obs, deterministic))
                    if done or cut or (max_steps and self.episode_length >= max_steps):
                        break
                scores.append(self.episode_reward)
                lengths.append(self.episode_length)
                for name, value in self._totals.items():
                    parts[name] = parts.get(name, 0.0) + value / episodes
        finally:
            self._pool, self.opponent, self._random_games = saved
        return EvalResult(scores, lengths, parts)


class _EnvMaker:
    """Rebuilds a ``from_env`` RLHook in another process."""

    def __init__(self, cls: type, make: Callable, settings: Dict[str, Any]):
        self.cls, self.make, self.settings = cls, make, settings

    def __call__(self) -> RLHook:
        return self.cls.from_env(self.make, **self.settings)


def _short(value: Any) -> str:
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {_short(v)}" for k, v in value.items()) + "}"
    if isinstance(value, np.ndarray):
        if value.size <= 8:
            return np.array2string(value, precision=3, separator=", ").replace("\n", "")
        return f"array{value.shape} {value.min():.3g}..{value.max():.3g}"
    return f"{value:.4g}" if isinstance(value, float) else repr(value)

