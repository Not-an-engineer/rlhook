"""Actions and controls: what the AI can do, and how network outputs become it."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from gymnasium import spaces

from .errors import ActionError

ACTION = "action"  # name of the group made by .action() calls


class Choice:
    """One pick out of several options."""

    def __init__(self, name: str, options: Sequence[Any], fn: Optional[Callable] = None):
        self.name, self.fn = name, fn
        self.options = range(options) if isinstance(options, (int, np.integer)) else list(options)
        if len(self.options) < 1:
            raise ActionError(f"[rlhook] choice '{name}' needs at least one option.")
        self._index: Optional[dict] = None

    @property
    def n(self) -> int:
        return len(self.options)

    neutral = property(lambda self: self.options[0])

    def index(self, value: Any) -> int:
        if isinstance(self.options, range):
            if isinstance(value, (int, np.integer)) and 0 <= value < len(self.options):
                return int(value)
        else:
            if self._index is None or len(self._index) != len(self.options):
                try:
                    self._index = {o: i for i, o in enumerate(self.options)}
                except TypeError:
                    self._index = {}
            try:
                return self._index[value]
            except (KeyError, TypeError):
                if value in self.options:
                    return self.options.index(value)
        raise ActionError(f"[rlhook] {value!r} is not an option of '{self.name}'.")

    def run(self, value: Any, args: tuple) -> Any:
        return self.fn(*args, value) if self.fn else None


class ActionGroup(Choice):
    """The classic RLHook buttons: exactly one runs per step."""

    def __init__(self, actions: List[Tuple[str, Optional[Callable]]]):
        self.name, self.fn, self.actions = ACTION, None, actions
        self._index = None

    @property
    def options(self):  # type: ignore[override]
        return [a[0] for a in self.actions]

    @property
    def n(self) -> int:
        return len(self.actions)

    @property
    def neutral(self):
        """The no-op if there is one, otherwise None (run nothing)."""
        return next((name for name, fn in self.actions if fn is None), None)

    def index(self, value):
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value not in self.options:
            if 0 <= value < self.n:
                return int(value)
        return super().index(value)

    def run(self, value, args):
        if value is None:
            return None
        fn = self.actions[self.index(value)][1]
        return fn(*args) if fn else None


class Toggle(Choice):
    """An independent on/off button."""

    def __init__(self, name, fn=None):
        super().__init__(name, [False, True], fn)

    def index(self, value):
        return int(bool(value))


class Control:
    """A continuous control such as steering."""

    n = 1

    def __init__(self, name, low=-1.0, high=1.0, fn=None, every=1, scale=1.0, neutral=None):
        self.name, self.fn, self.every, self.scale = name, fn, int(every), float(scale)
        self.low = None if low is None else float(low)
        self.high = None if high is None else float(high)
        if self.low is not None and self.high is not None and not self.low < self.high:
            raise ActionError(f"[rlhook] control '{name}': low ({low}) must be less than high ({high}).")
        if self.every < 1:
            raise ActionError(f"[rlhook] control '{name}': every must be 1 or more.")
        if not self.scale > 0:
            raise ActionError(f"[rlhook] control '{name}': scale must be above 0.")
        if neutral is None:
            neutral = min(max(0.0, self.low if self.low is not None else 0.0), self.high if self.high is not None else 0.0)
        self.neutral = float(neutral)

    def from_unit(self, x: float) -> float:
        """Map the network's -1..1 output to this control's range."""
        x = min(1.0, max(-1.0, float(x)))
        lo, hi = self.low, self.high
        if lo is not None and hi is not None:
            return lo + (x + 1.0) * 0.5 * (hi - lo)
        if lo is None and hi is None:
            return self.scale * x / (1.001 - abs(x))
        u = (x + 1.0) * 0.5 if lo is not None else (1.0 - x) * 0.5
        far = self.scale * u / (1.001 - u)
        return lo + far if lo is not None else hi - far

    def clip(self, value: Any) -> float:
        value = float(value)
        if not np.isfinite(value):
            raise ActionError(f"[rlhook] control '{self.name}' was given {value}.")
        if self.low is not None:
            value = max(self.low, value)
        return value if self.high is None else min(self.high, value)

    def run(self, value, args):
        return self.fn(*args, value) if self.fn else None


class ControlScheme:
    """Combines every action and control into one Gymnasium action space."""

    native = False

    def __init__(self, parts: list):
        if not parts:
            raise ActionError(
                "[rlhook] No actions registered! Call ai.action('name', fn) or ai.control('name', low, high) first."
            )
        self.parts = parts
        self.names = [p.name for p in parts]
        self.only_actions = len(parts) == 1 and isinstance(parts[0], ActionGroup)
        self.continuous = any(isinstance(p, Control) for p in parts)
        if self.continuous:
            # An on/off button is one threshold; a choice is one score per option.
            self.widths = [1 if isinstance(p, (Control, Toggle)) else p.n for p in parts]
            wide = [p.name for p, w in zip(parts, self.widths) if w > 64]
            if wide:
                raise ActionError(f"[rlhook] {wide} has over 64 options, too many to combine with continuous controls.")
            self.space: spaces.Space = spaces.Box(-1.0, 1.0, (sum(self.widths),), np.float32)
        elif len(parts) == 1 and not isinstance(parts[0], Toggle):
            self.space = spaces.Discrete(parts[0].n)
        elif all(isinstance(p, Toggle) for p in parts):
            self.space = spaces.MultiBinary(len(parts))
        else:
            self.space = spaces.MultiDiscrete([p.n for p in parts])

    # -- network output -> values ------------------------------------------
    def decode(self, raw: Any) -> Dict[str, Any]:
        if self.continuous:
            raw = np.asarray(raw, dtype=np.float64).ravel()
            out, i = {}, 0
            for part, width in zip(self.parts, self.widths):
                if isinstance(part, Control):
                    out[part.name] = part.from_unit(raw[i])
                elif isinstance(part, Toggle):
                    out[part.name] = bool(raw[i] > 0)
                else:
                    out[part.name] = part.options[int(np.argmax(raw[i : i + width]))]
                i += width
            return out
        if isinstance(self.space, spaces.Discrete):
            return {self.parts[0].name: self.parts[0].options[int(raw)]}
        return {p.name: p.options[int(i)] for p, i in zip(self.parts, np.asarray(raw).ravel())}

    def neutral(self) -> Dict[str, Any]:
        return {p.name: p.neutral for p in self.parts}

    def validate(self, values: Dict[str, Any]) -> Dict[str, Any]:
        """Check hand-written values, e.g. from ``override``."""
        parts = dict(zip(self.names, self.parts))
        out = {}
        for name, value in values.items():
            if name not in parts:
                raise ActionError(f"[rlhook] there is no control named '{name}'. Yours are {self.names}.")
            part = parts[name]
            if isinstance(part, Control):
                out[name] = part.clip(value)
            elif isinstance(part, ActionGroup) and value is None:
                out[name] = None
            else:
                out[name] = part.options[part.index(value)]
        return out

    def execute(self, values: Dict[str, Any], args: tuple = ()) -> Dict[str, Any]:
        """Run every registered function; returns what they returned."""
        return {p.name: p.run(values[p.name], args) for p in self.parts}

    def public(self, values: Dict[str, Any]) -> Any:
        """What users see: a name for plain actions, a dict for controls."""
        return values[ACTION] if self.only_actions else dict(values)

    # -- legal moves --------------------------------------------------------
    def mask(self, legal: Any) -> np.ndarray:
        """Boolean mask over options, built from whatever ``legal_fn`` returned."""
        if self.continuous:
            raise ActionError("[rlhook] legal_fn only works with actions, choices and toggles, not continuous controls.")
        if len(self.parts) == 1 and not isinstance(legal, dict):
            return self._part_mask(self.parts[0], legal)
        if not isinstance(legal, dict):
            raise ActionError(f"[rlhook] with several controls, legal_fn must return a dict with keys from {self.names}.")
        unknown = set(legal) - set(self.names)
        if unknown:
            raise ActionError(f"[rlhook] legal_fn mentions unknown controls {sorted(unknown)}.")
        return np.concatenate(
            [self._part_mask(p, legal[p.name]) if p.name in legal else np.ones(p.n, bool) for p in self.parts]
        )

    @staticmethod
    def _part_mask(part, legal) -> np.ndarray:
        arr = legal if isinstance(legal, np.ndarray) else None
        if arr is not None and arr.dtype == np.bool_:
            if arr.shape != (part.n,):
                raise ActionError(f"[rlhook] legal mask for '{part.name}' has shape {arr.shape}, expected ({part.n},).")
            mask = arr.copy()
        else:
            mask = np.zeros(part.n, bool)
            legal = list(legal)
            if isinstance(part.options, range) and legal:
                idx = np.asarray(legal)
                if idx.dtype.kind not in "iu" or idx.min() < 0 or idx.max() >= part.n:
                    raise ActionError(f"[rlhook] legal_fn returned options outside 0..{part.n - 1} for '{part.name}'.")
                mask[idx] = True
            else:
                for option in legal:
                    mask[part.index(option)] = True
        if not mask.any():
            raise ActionError(
                f"[rlhook] legal_fn returned no legal option for '{part.name}', but the episode isn't over. "
                "done_fn should return True when nobody can move."
            )
        return mask

    def sample(self, rng: np.random.Generator, mask: Optional[np.ndarray] = None) -> Any:
        """A random raw action, respecting ``mask``."""
        if self.continuous:
            return rng.uniform(-1, 1, self.space.shape).astype(np.float32)
        if isinstance(self.space, spaces.Discrete):
            return int(rng.integers(self.parts[0].n)) if mask is None else int(rng.choice(np.flatnonzero(mask)))
        picks, i = [], 0
        for p in self.parts:
            sub = np.ones(p.n, bool) if mask is None else mask[i : i + p.n]
            picks.append(int(rng.choice(np.flatnonzero(sub))))
            i += p.n
        return np.array(picks)

    def allowed(self, raw: Any, mask: np.ndarray) -> bool:
        i = 0
        for p, pick in zip(self.parts, np.asarray(raw).ravel()):
            if not mask[i + int(pick)]:
                return False
            i += p.n
        return True

    def describe(self) -> dict:
        out: dict = {}
        for p in self.parts:
            if isinstance(p, Control):
                out[p.name] = f"continuous {p.low if p.low is not None else '-inf'}..{p.high if p.high is not None else 'inf'}"
            elif isinstance(p, Toggle):
                out[p.name] = "on/off"
            else:
                opts = list(p.options[:12])
                out[p.name] = f"pick 1 of {p.n}: {opts}{'...' if p.n > 12 else ''}"
        return out


class GymScheme:
    """Drives a Gymnasium environment's own action space."""

    only_actions = False
    parts: list = []

    def __init__(self, space: spaces.Space, step: Callable[[Any], Any]):
        self.inner, self._step = space, step
        self.native = self._is_native(space)
        self.leaves: list = []
        if self.native:
            self.space = space
        else:
            self._collect(space, ())
            boxes = any(isinstance(s, spaces.Box) for _, s in self.leaves)
            if boxes:
                self.space = spaces.Box(-1.0, 1.0, (sum(self._width(s) for _, s in self.leaves),), np.float32)
            else:
                nvec = [n for _, s in self.leaves for n in self._nvec(s)]
                self.space = spaces.Discrete(nvec[0]) if len(nvec) == 1 else spaces.MultiDiscrete(nvec)
        self.continuous = isinstance(self.space, spaces.Box)
        self.names = [ACTION]

    @staticmethod
    def _is_native(s) -> bool:
        if isinstance(s, spaces.Discrete):
            return int(s.start) == 0
        if isinstance(s, spaces.Box):
            return s.dtype.kind == "f" and bool(np.isfinite(s.low).all() and np.isfinite(s.high).all())
        if isinstance(s, spaces.MultiDiscrete):
            return len(s.shape) == 1 and not np.any(getattr(s, "start", 0))
        return isinstance(s, spaces.MultiBinary) and len(s.shape) == 1

    def _collect(self, s, path) -> None:
        if isinstance(s, spaces.Dict):
            for k, sub in s.spaces.items():
                self._collect(sub, path + (k,))
        elif isinstance(s, spaces.Tuple):
            for i, sub in enumerate(s.spaces):
                self._collect(sub, path + (i,))
        elif isinstance(s, (spaces.Box, spaces.Discrete, spaces.MultiDiscrete, spaces.MultiBinary)):
            self.leaves.append((path, s))
        else:
            raise ActionError(f"[rlhook] {type(s).__name__} action spaces aren't supported.")

    @staticmethod
    def _nvec(s) -> list:
        if isinstance(s, spaces.Discrete):
            return [int(s.n)]
        if isinstance(s, spaces.MultiDiscrete):
            return [int(n) for n in s.nvec.ravel()]
        return [2] * int(np.prod(s.shape))

    def _width(self, s) -> int:
        return int(np.prod(s.shape)) if isinstance(s, (spaces.Box, spaces.MultiBinary)) else sum(self._nvec(s))

    def _leaf_value(self, s, raw, picks):
        if isinstance(s, spaces.Box):
            flat = [
                Control("x", lo if np.isfinite(lo) else None, hi if np.isfinite(hi) else None).from_unit(x)
                for x, lo, hi in zip(raw, s.low.ravel(), s.high.ravel())
            ]
            arr = np.array(flat).reshape(s.shape)
            return (np.rint(arr) if s.dtype.kind in "iu" else arr).astype(s.dtype)
        if isinstance(s, spaces.Discrete):
            return int(s.start) + int(picks[0])
        if isinstance(s, spaces.MultiDiscrete):
            return (np.reshape(picks, s.shape) + getattr(s, "start", 0)).astype(s.dtype)
        return np.reshape(picks, s.shape).astype(s.dtype)

    def decode(self, raw):
        if self.native:
            if isinstance(self.space, spaces.Discrete):
                return {ACTION: int(raw)}
            raw = np.asarray(raw)
            if self.continuous:
                raw = np.clip(raw, self.space.low, self.space.high)
            return {ACTION: raw.astype(self.space.dtype).reshape(self.space.shape)}
        raw, i, values = np.atleast_1d(np.asarray(raw)), 0, {}
        for path, s in self.leaves:
            if self.continuous:
                chunk = raw[i : i + self._width(s)]
                i += self._width(s)
                picks = None
                if isinstance(s, spaces.MultiBinary):
                    picks = (chunk > 0).astype(int)
                elif not isinstance(s, spaces.Box):
                    picks, j = [], 0
                    for n in self._nvec(s):
                        picks.append(int(np.argmax(chunk[j : j + n])))
                        j += n
                values[path] = self._leaf_value(s, chunk, picks)
            else:
                k = len(self._nvec(s))
                values[path] = self._leaf_value(s, None, raw[i : i + k])
                i += k
        return {ACTION: self._rebuild(self.inner, (), values)}

    def _rebuild(self, s, path, values):
        if isinstance(s, spaces.Dict):
            return {k: self._rebuild(sub, path + (k,), values) for k, sub in s.spaces.items()}
        if isinstance(s, spaces.Tuple):
            return tuple(self._rebuild(sub, path + (i,), values) for i, sub in enumerate(s.spaces))
        return values[path]

    def neutral(self):
        if isinstance(self.inner, spaces.Box):
            return {ACTION: np.clip(np.zeros(self.inner.shape, self.inner.dtype), self.inner.low, self.inner.high)}
        raw = np.zeros(self.space.shape, np.float32) if self.continuous else np.zeros(self.space.shape, int)
        return self.decode(raw)

    def validate(self, values):
        if set(values) != {ACTION}:
            raise ActionError("[rlhook] Gymnasium environments have one control, called 'action'.")
        if not self.inner.contains(values[ACTION]):
            raise ActionError(f"[rlhook] {values[ACTION]!r} is not inside {self.inner}.")
        return dict(values)

    def execute(self, values, args=()):
        return {ACTION: self._step(values[ACTION])}

    def public(self, values):
        return values[ACTION]

    def mask(self, legal):
        sizes = self._nvec(self.space) if not self.continuous else []
        if not sizes:
            raise ActionError("[rlhook] legal moves need a discrete action space.")
        arr = np.asarray(legal)
        if arr.shape == (sum(sizes),) and (arr.dtype == np.bool_ or sum(sizes) > 1 and set(np.unique(arr)) <= {0, 1} and arr.dtype == np.int8):
            mask = arr.astype(bool)
        elif len(sizes) == 1:
            mask = np.zeros(sizes[0], bool)
            mask[arr.astype(int)] = True
        else:
            raise ActionError(f"[rlhook] the legal mask must be {sum(sizes)} booleans.")
        if not mask.any():
            raise ActionError("[rlhook] no legal action is available, but the episode isn't over.")
        return mask

    def sample(self, rng, mask=None):
        if self.continuous:
            return rng.uniform(self.space.low, self.space.high).astype(np.float32)
        sizes, picks, i = self._nvec(self.space), [], 0
        for n in sizes:
            sub = np.ones(n, bool) if mask is None else mask[i : i + n]
            picks.append(int(rng.choice(np.flatnonzero(sub))))
            i += n
        return picks[0] if isinstance(self.space, spaces.Discrete) else np.array(picks)

    def allowed(self, raw, mask):
        i = 0
        for n, pick in zip(self._nvec(self.space), np.atleast_1d(np.asarray(raw))):
            if not mask[i + int(pick)]:
                return False
            i += n
        return True

    def describe(self):
        return {ACTION: str(self.inner)}
