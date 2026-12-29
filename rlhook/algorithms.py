"""Algorithm registry, automatic selection and default settings.

The algorithms themselves come from Stable-Baselines3 and sb3-contrib.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any, Dict, FrozenSet, Iterable, Optional, Tuple, Type, Union

import numpy as np
from gymnasium import spaces

from .errors import IncompatibleAlgorithmError

DISCRETE, MULTI, CONTINUOUS = "discrete", "multi", "continuous"
_KIND_TEXT = {
    DISCRETE: "one choice per step",
    MULTI: "several choices or buttons at once",
    CONTINUOUS: "continuous controls",
}


@dataclass(frozen=True)
class Algorithm:
    name: str
    path: Union[str, type]
    actions: FrozenSet[str]
    off_policy: bool = False
    masks: bool = False
    memory: bool = False

    @property
    def cls(self) -> type:
        if isinstance(self.path, str):
            module, name = self.path.split(":")
            return getattr(import_module(module), name)
        return self.path


_ALL = frozenset({DISCRETE, MULTI, CONTINUOUS})
ALGORITHMS: Dict[str, Algorithm] = {
    a.name: a
    for a in (
        Algorithm("ppo", "stable_baselines3:PPO", _ALL),
        Algorithm("a2c", "stable_baselines3:A2C", _ALL),
        Algorithm("dqn", "stable_baselines3:DQN", frozenset({DISCRETE}), off_policy=True),
        Algorithm("sac", "stable_baselines3:SAC", frozenset({CONTINUOUS}), off_policy=True),
        Algorithm("td3", "stable_baselines3:TD3", frozenset({CONTINUOUS}), off_policy=True),
        Algorithm("maskable_ppo", "sb3_contrib:MaskablePPO", frozenset({DISCRETE, MULTI}), masks=True),
        Algorithm("recurrent_ppo", "sb3_contrib:RecurrentPPO", _ALL, memory=True),
    )
}


def register_algorithm(name: str, cls: type, actions: Iterable[str] = _ALL, off_policy: Optional[bool] = None) -> None:
    """Make a custom algorithm available as ``RLHook(algorithm=name)``.

    ``cls`` must follow the Stable-Baselines3 interface: ``cls(policy, env, **params)``
    with ``learn``, ``predict``, ``save`` and ``load``. ``actions`` lists what it can
    handle: "discrete", "multi" and/or "continuous".
    """
    actions = frozenset(actions)
    if not actions <= _ALL:
        raise ValueError(f"[rlhook] actions must come from {sorted(_ALL)}.")
    _BY_CLASS.clear()
    ALGORITHMS[name.lower()] = Algorithm(name.lower(), cls, actions, _is_off_policy(cls) if off_policy is None else off_policy)


def _is_off_policy(cls: Type) -> bool:
    from stable_baselines3.common.off_policy_algorithm import OffPolicyAlgorithm

    return isinstance(cls, type) and issubclass(cls, OffPolicyAlgorithm)


def action_kind(space: spaces.Space) -> str:
    if isinstance(space, spaces.Discrete):
        return DISCRETE
    return CONTINUOUS if isinstance(space, spaces.Box) else MULTI


_BY_CLASS: Dict[Any, Algorithm] = {}


def lookup(algorithm: Any) -> Algorithm:
    """Find an algorithm by name or class."""
    if isinstance(algorithm, type) and algorithm in _BY_CLASS:
        return _BY_CLASS[algorithm]
    if isinstance(algorithm, str):
        try:
            return ALGORITHMS[algorithm.lower()]
        except KeyError:
            raise IncompatibleAlgorithmError(
                f"[rlhook] unknown algorithm '{algorithm}'. Choose from {sorted(ALGORITHMS)}, "
                "or pass a class that follows the Stable-Baselines3 interface."
            ) from None
    if isinstance(algorithm, type):
        found = next((a for a in ALGORITHMS.values() if a.cls is algorithm), None)
        _BY_CLASS[algorithm] = found or Algorithm(algorithm.__name__, algorithm, _ALL, _is_off_policy(algorithm))
        return _BY_CLASS[algorithm]
    raise IncompatibleAlgorithmError(f"[rlhook] algorithm must be a name or a class, got {algorithm!r}.")


def choose(
    algorithm: Any, space: spaces.Space, *, masked: bool, memory: bool, images: bool, envs: int
) -> Tuple[Algorithm, str]:
    """Pick (or check) the algorithm. Returns it and the reason in plain words."""
    kind = action_kind(space)
    if masked and memory:
        raise IncompatibleAlgorithmError("[rlhook] memory=True and legal_fn can't be combined: no available algorithm does both.")
    if algorithm != "auto":
        algo = lookup(algorithm)
        if kind not in algo.actions:
            fits = [a.name for a in ALGORITHMS.values() if kind in a.actions and a.masks == masked and a.memory == memory]
            raise IncompatibleAlgorithmError(
                f"[rlhook] {algo.name.upper()} can't be used here: your AI has {_KIND_TEXT[kind]}, and {algo.name.upper()} "
                f"only handles {' or '.join(_KIND_TEXT[k] for k in sorted(algo.actions))}. "
                f"Use one of {fits}, or algorithm='auto'."
            )
        if memory and not algo.memory:
            if algo.name != "ppo":
                raise IncompatibleAlgorithmError(f"[rlhook] memory=True needs recurrent PPO, not {algo.name.upper()}.")
            return ALGORITHMS["recurrent_ppo"], "you chose PPO, and memory=True needs its recurrent version"
        if masked and algo.name == "ppo":
            return ALGORITHMS["maskable_ppo"], "you chose PPO, and legal_fn needs its maskable version"
        return algo, "you chose it"
    if memory:
        return ALGORITHMS["recurrent_ppo"], "memory=True needs a recurrent network, which only recurrent PPO has"
    if masked:
        return ALGORITHMS["maskable_ppo"], "legal_fn is set, and maskable PPO never picks an illegal move"
    if kind == CONTINUOUS and envs == 1 and not images:
        return ALGORITHMS["sac"], (
            "the controls are continuous and one game runs at a time, where SAC learns the most per step "
            "(PPO is faster per step if your game is very quick)"
        )
    if kind == CONTINUOUS:
        why = "several games run at once" if envs > 1 else "image memories would be too large for SAC"
        return ALGORITHMS["ppo"], f"the controls are continuous and {why}, which suits PPO"
    return ALGORITHMS["ppo"], f"your AI has {_KIND_TEXT[kind]}, and PPO is the most dependable starting point for that"


def default_params(algo: Algorithm, *, space: spaces.Space, obs_bytes: int, steps: int, envs: int) -> Dict[str, Any]:
    """Settings that differ from the library defaults, and why."""
    if algo.name not in ("dqn", "sac", "td3"):
        return {}
    # Library default is 1M memories whatever their size: 40+ GB for images. Stay under ~1 GB.
    fits = int(1e9 // max(1, 2 * obs_bytes))
    params: Dict[str, Any] = {"buffer_size": max(1_000, min(1_000_000, fits, max(100_000, steps)))}
    if algo.name == "dqn":
        # The default of 10,000 barely updates the target network in short trainings.
        params["target_update_interval"] = min(10_000, max(250, steps // 50))
        params["exploration_fraction"] = 0.2
    elif envs > 1:
        params["gradient_steps"] = -1  # one update per game step, not per batch of games
    if algo.name == "td3":
        from stable_baselines3.common.noise import NormalActionNoise

        n = int(np.prod(space.shape))
        params["action_noise"] = NormalActionNoise(np.zeros(n), 0.1 * np.ones(n))  # TD3 doesn't explore without it
    return params
