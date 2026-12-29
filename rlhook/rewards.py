"""Reward components, shaping, and tools to find out why a reward misbehaves."""
from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from .errors import RewardError


class Shaping:
    """Potential-based shaping: rewards progress without changing the best strategy.

    ``potential`` returns a number that is higher in better states, such as
    ``lambda: -distance_to_goal``. Use it as (part of) ``reward_fn``.
    """

    def __init__(self, potential: Callable[[], float], gamma: float = 0.99, weight: float = 1.0):
        self.potential, self.gamma, self.weight = potential, gamma, weight
        self._last: Optional[float] = None

    def reset(self) -> None:
        """Called by RLHook when an episode starts."""
        self._last = float(self.potential())

    def __call__(self) -> float:
        now = float(self.potential())
        last = now if self._last is None else self._last
        self._last = now
        return self.weight * (self.gamma * now - last)


def required_args(fn: Callable) -> int:
    """How many positional arguments ``fn`` insists on (0 if that can't be known)."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return 0
    return sum(p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params)


def compile_reward(reward: Any) -> Tuple[Callable, List[Any]]:
    """Accept a function, or ``{name: fn}`` / ``{name: (fn, weight)}``.

    Returns the callable and any parts that want ``reset()`` each episode.
    """
    if isinstance(reward, Mapping):
        parts = {}
        for name, item in reward.items():
            fn, weight = item if isinstance(item, tuple) else (item, 1.0)
            if not callable(fn):
                raise RewardError(f"[rlhook] reward component '{name}' must be a function, or (function, weight).")
            parts[str(name)] = (fn, float(weight))
        if not parts:
            raise RewardError("[rlhook] reward_fn is an empty dict.")

        # Only components that ask for the player get it.
        wants = {k: required_args(fn) > 0 for k, (fn, _) in parts.items()}

        def combined(*args):
            return {k: w * number(fn(*args) if wants[k] else fn(), f"reward component '{k}'") for k, (fn, w) in parts.items()}

        return combined, [fn for fn, _ in parts.values() if isinstance(fn, Shaping)]
    if not callable(reward):
        raise RewardError("[rlhook] reward_fn must be a function, or a dict of functions.")
    return reward, [reward] if isinstance(reward, Shaping) else []


def number(value: Any, name: str = "reward_fn") -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise RewardError(f"[rlhook] {name} must return a number, got {type(value).__name__}.") from None
    if not math.isfinite(out):
        raise RewardError(f"[rlhook] {name} returned {out}. Check for a division by zero.")
    return out


def total(value: Any) -> Tuple[float, Optional[Dict[str, float]]]:
    """Split a reward into (sum, components or None)."""
    if isinstance(value, Mapping):
        parts = {str(k): number(v, f"reward component '{k}'") for k, v in value.items()}
        return sum(parts.values()), parts
    return number(value), None


class RewardReport:
    """What the reward function did over some test episodes. Print it."""

    def __init__(self, rewards, components, lengths, endings, policy):
        self.policy = policy
        self.rewards: List[List[float]] = rewards
        self.components: Dict[str, List[float]] = components
        self.lengths: List[int] = lengths
        self.endings: Dict[str, int] = endings
        self.warnings = self._diagnose()

    def _diagnose(self) -> List[str]:
        out, flat = [], np.array([r for ep in self.rewards for r in ep])
        if not flat.size:
            return ["No steps were played."]
        if np.ptp(flat) == 0:
            out.append(f"The reward is always {flat[0]:g}, so there is nothing to learn from.")
        elif np.mean(flat != 0) < 0.01:
            out.append("Under 1% of steps give any reward. Add a small hint, for example rlhook.Shaping.")
        if self.endings.get("cut off", 0) == len(self.lengths):
            out.append("No episode ever ended by itself. Check done_fn, or set time_limit.")
        finals = [ep[-1] for ep in self.rewards if len(ep) > 1]
        body = [r for ep in self.rewards for r in ep[:-1]]
        if finals and body and np.mean(body) > 0 and np.mean(finals) < 0 and np.mean(body) * 20 > -np.mean(finals):
            out.append("Just staying alive earns points. The AI may stall instead of finishing.")
        sizes = {k: float(np.abs(v).sum()) for k, v in self.components.items()}
        everything = sum(sizes.values())
        for name, size in sizes.items():
            if size == 0:
                out.append(f"Component '{name}' was always 0.")
            elif len(sizes) > 1 and size > 0.95 * everything:
                out.append(f"Component '{name}' is over 95% of the reward and drowns out the rest.")
        if np.abs(flat).max() > 1000:
            out.append(f"Rewards reach {np.abs(flat).max():g}. Values around -10..10 train more reliably.")
        return out

    def __str__(self) -> str:
        totals = [sum(ep) for ep in self.rewards]
        lines = [
            f"Reward report: {len(totals)} episodes, {self.policy} actions",
            f"  per episode: average {np.mean(totals):.3g}, worst {min(totals):.3g}, best {max(totals):.3g}",
            f"  length: average {np.mean(self.lengths):.4g} steps; endings: "
            + ", ".join(f"{k} {v}" for k, v in self.endings.items()),
        ]
        if self.components:
            lines.append(f"  {'component':<18}{'per step':>10}{'min':>10}{'max':>10}{'nonzero':>10}")
            for name, vals in self.components.items():
                v = np.array(vals)
                lines.append(f"  {name[:17]:<18}{v.mean():>10.3g}{v.min():>10.3g}{v.max():>10.3g}{np.mean(v != 0):>10.0%}")
        lines += [f"  ! {w}" for w in self.warnings] or ["  No obvious problems."]
        return "\n".join(lines)

    __repr__ = __str__
