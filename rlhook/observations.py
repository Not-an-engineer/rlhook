"""Turns whatever ``obs_fn`` returns into arrays a neural network can read.

Every observation becomes one or more *leaves*. Each leaf is one of:

* numbers: float32 of any shape (the only kind RLHook 0.2 supported)
* image: uint8, channels first
* grid: float32, channels first (boards, feature planes, spectrograms)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple, Union

import numpy as np
from gymnasium import spaces

from .errors import ObservationError

Size = Union[int, Tuple[int, int], None]


# --------------------------------------------------------------------------
# Public descriptions, used as RLHook(observation=...)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Numbers:
    """Plain numbers. Give ``low`` and ``high`` to rescale them to -1..1."""

    low: Any = None
    high: Any = None


@dataclass(frozen=True)
class Image:
    """An image: (H, W), (H, W, C) or (C, H, W). Floats must be in 0..1.

    ``size`` is ``(height, width)`` or one int for a square.
    """

    size: Size = None
    grayscale: bool = False


@dataclass(frozen=True)
class Video:
    """A clip: (T, H, W) or (T, H, W, C). Frames are stacked as channels."""

    size: Size = None
    grayscale: bool = False


@dataclass(frozen=True)
class Grid:
    """A 2D/3D array with spatial meaning that is not a picture, e.g. a board."""

    channels_last: Optional[bool] = None


@dataclass(frozen=True)
class Audio:
    """A chunk of samples, (N,) or (N, channels), turned into a spectrogram."""

    bins: int = 32
    window: int = 256
    hop: int = 128


Spec = Union[Numbers, Image, Video, Grid, Audio, spaces.Space]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _array(value: Any, where: str) -> np.ndarray:
    if value is None:
        raise ObservationError(f"[rlhook] {where} is None. Did obs_fn forget to return something?")
    try:
        arr = np.asarray(value)
    except ValueError as exc:
        raise ObservationError(
            f"[rlhook] {where} has rows of different lengths, so it can't become an array. "
            "Return a dict such as {'camera': ..., 'speed': ...} for mixed data."
        ) from exc
    if arr.dtype.kind not in "biuf":
        raise ObservationError(
            f"[rlhook] {where} must contain numbers, got {type(value).__name__} (dtype {arr.dtype}). "
            "Turn text or objects into numbers first."
        )
    if arr.size == 0:
        raise ObservationError(f"[rlhook] {where} is empty (shape {arr.shape}).")
    return arr


def _pair(size: Size) -> Optional[Tuple[int, int]]:
    if size is None:
        return None
    if isinstance(size, (int, np.integer)):
        size = (int(size), int(size))
    size = tuple(int(s) for s in size)
    if len(size) != 2 or min(size) < 1:
        raise ObservationError(f"[rlhook] image size must be an int or (height, width), got {size}.")
    return size  # type: ignore[return-value]


def _channels_last(shape: Tuple[int, ...], where: str) -> bool:
    if shape[-1] in (1, 3, 4):
        return True
    if shape[0] in (1, 3, 4):
        return False
    raise ObservationError(
        f"[rlhook] {where} has shape {shape}. Images need 1, 3 or 4 channels, as (H, W, C) or (C, H, W)."
    )


def resize(chw: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize a channels-first uint8 image."""
    if chw.shape[1:] == size:
        return chw
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(chw)).float().unsqueeze(0)
    if size[0] <= chw.shape[1] and size[1] <= chw.shape[2]:
        out = F.interpolate(t, size=size, mode="area")
    else:
        out = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
    return out[0].round_().clamp_(0, 255).byte().numpy()


def _to_uint8(arr: np.ndarray, where: str) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8) * 255
    if arr.dtype.kind == "f":
        lo, hi = float(arr.min()), float(arr.max())
        if not (lo >= -1e-3 and hi <= 1.001):
            raise ObservationError(
                f"[rlhook] {where} is a float image with values {lo:.3g}..{hi:.3g}. "
                "Float images must be 0..1; otherwise pass uint8 0..255."
            )
        return (np.clip(arr, 0, 1) * 255).round().astype(np.uint8)
    if arr.min() < 0 or arr.max() > 255:
        raise ObservationError(f"[rlhook] {where} has pixel values outside 0..255.")
    return arr.astype(np.uint8)


_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


# --------------------------------------------------------------------------
# Leaves
# --------------------------------------------------------------------------
class _Leaf:
    kind = "numbers"
    space: spaces.Box

    def __init__(self, where: str, shape: Tuple[int, ...]):
        self.where, self.raw_shape = where, shape

    def _check(self, arr: np.ndarray) -> np.ndarray:
        if arr.shape != self.raw_shape:
            raise ObservationError(
                f"[rlhook] {self.where} changed shape from {self.raw_shape} to {arr.shape}. "
                "It must stay the same size every step (pad with zeros if needed)."
            )
        return arr

    def encode(self, value: Any) -> np.ndarray:
        raise NotImplementedError


class _NumbersLeaf(_Leaf):
    def __init__(self, sample, where, spec: Numbers = Numbers()):
        arr = _array(sample, where)
        super().__init__(where, arr.shape)
        shape = arr.shape or (1,)
        self.scale = None
        if (spec.low is None) != (spec.high is None):
            raise ObservationError(f"[rlhook] {where}: give both low and high, or neither.")
        if spec.low is not None:
            low, high = np.asarray(spec.low, np.float32), np.asarray(spec.high, np.float32)
            if not np.all(high > low):
                raise ObservationError(f"[rlhook] {where}: high must be greater than low.")
            self.scale = (low, 2.0 / (high - low))
            self.space = spaces.Box(-1.0, 1.0, shape, np.float32)
        else:
            self.space = spaces.Box(-np.inf, np.inf, shape, np.float32)

    def encode(self, value):
        try:
            arr = np.array(value, dtype=np.float32)
        except (TypeError, ValueError):
            arr = _array(value, self.where).astype(np.float32)
        if arr.shape != self.raw_shape:
            self._check(arr)
        if not np.isfinite(arr).all():
            raise ObservationError(f"[rlhook] {self.where} contains NaN or infinity: {arr!r:.200}")
        if self.scale is not None:
            arr = np.clip((arr - self.scale[0]) * self.scale[1] - 1.0, -1.0, 1.0).astype(np.float32)
        return arr if arr.ndim else arr.reshape(1)


class _ImageLeaf(_Leaf):
    kind = "image"

    def __init__(self, sample, where, spec: Image = Image()):
        arr = _array(sample, where)
        if arr.ndim not in (2, 3):
            raise ObservationError(f"[rlhook] {where} has shape {arr.shape}; an image needs 2 or 3 dimensions.")
        super().__init__(where, arr.shape)
        self.last = arr.ndim == 3 and _channels_last(arr.shape, where)
        self.size, self.gray = _pair(spec.size), spec.grayscale
        self.space = spaces.Box(0, 255, self.encode(arr).shape, np.uint8)

    def encode(self, value):
        arr = _to_uint8(self._check(_array(value, self.where)), self.where)
        if arr.ndim == 2:
            chw = arr[None]
        else:
            chw = arr.transpose(2, 0, 1) if self.last else arr
        if self.gray and chw.shape[0] >= 3:
            chw = np.tensordot(_LUMA, chw[:3].astype(np.float32), axes=1).round().astype(np.uint8)[None]
        if self.size is not None:
            chw = resize(chw, self.size)
        return np.array(chw, dtype=np.uint8, order="C")


class _VideoLeaf(_Leaf):
    kind = "image"

    def __init__(self, sample, where, spec: Video = Video()):
        arr = _array(sample, where)
        if arr.ndim not in (3, 4):
            raise ObservationError(f"[rlhook] {where} has shape {arr.shape}; a video needs (T, H, W) or (T, H, W, C).")
        super().__init__(where, arr.shape)
        self.frame = _ImageLeaf(arr[0], f"{where} frame", Image(spec.size, spec.grayscale))
        self.space = spaces.Box(0, 255, self.encode(arr).shape, np.uint8)

    def encode(self, value):
        arr = self._check(_array(value, self.where))
        return np.concatenate([self.frame.encode(f) for f in arr], axis=0)


class _GridLeaf(_Leaf):
    kind = "grid"

    def __init__(self, sample, where, spec: Grid = Grid()):
        arr = _array(sample, where)
        if arr.ndim not in (2, 3):
            raise ObservationError(f"[rlhook] {where} has shape {arr.shape}; a grid needs 2 or 3 dimensions.")
        super().__init__(where, arr.shape)
        self.last = False
        if arr.ndim == 3:
            self.last = spec.channels_last if spec.channels_last is not None else arr.shape[2] <= arr.shape[0]
            # A (C, 8, 8) board has equal last dims, so prefer channels first there.
            if spec.channels_last is None and arr.shape[1] == arr.shape[2] != arr.shape[0]:
                self.last = False
        self.space = spaces.Box(-np.inf, np.inf, self.encode(arr).shape, np.float32)

    def encode(self, value):
        arr = self._check(_array(value, self.where)).astype(np.float32)
        if not np.isfinite(arr).all():
            raise ObservationError(f"[rlhook] {self.where} contains NaN or infinity.")
        if arr.ndim == 2:
            return arr[None]
        return np.ascontiguousarray(arr.transpose(2, 0, 1)) if self.last else arr


class _AudioLeaf(_Leaf):
    kind = "grid"

    def __init__(self, sample, where, spec: Audio = Audio()):
        arr = _array(sample, where)
        if arr.ndim not in (1, 2):
            raise ObservationError(f"[rlhook] {where} has shape {arr.shape}; audio needs (N,) or (N, channels).")
        if arr.shape[0] < 16:
            raise ObservationError(f"[rlhook] {where} has only {arr.shape[0]} samples; audio needs at least 16.")
        super().__init__(where, arr.shape)
        self.window = min(spec.window, arr.shape[0])
        self.hop = max(1, spec.hop)
        self.hann = np.hanning(self.window).astype(np.float32)
        freqs = self.window // 2 + 1
        self.edges = np.linspace(0, freqs, min(spec.bins, freqs) + 1).astype(int)[:-1]
        self.widths = np.diff(np.append(self.edges, freqs)).astype(np.float32)
        self.space = spaces.Box(0, np.inf, self.encode(arr).shape, np.float32)

    def encode(self, value):
        arr = self._check(_array(value, self.where))
        x = arr.astype(np.float32)
        if arr.dtype.kind in "iu":
            info = np.iinfo(arr.dtype)
            x = (x - (info.max + 1) / 2 if arr.dtype.kind == "u" else x) / float(info.max if arr.dtype.kind == "i" else (info.max + 1) / 2)
        if not np.isfinite(x).all():
            raise ObservationError(f"[rlhook] {self.where} contains NaN or infinity.")
        if x.ndim == 2:
            x = x.mean(axis=1)
        frames = np.lib.stride_tricks.sliding_window_view(x, self.window)[:: self.hop]
        mag = np.abs(np.fft.rfft(frames * self.hann, axis=1))
        pooled = np.add.reduceat(mag, self.edges, axis=1) / self.widths
        return np.log1p(pooled).T[None].astype(np.float32)


class _OneHotLeaf(_Leaf):
    """Gymnasium Discrete / MultiDiscrete observations."""

    def __init__(self, where, sizes, starts, shape):
        super().__init__(where, shape)
        self.sizes, self.starts = np.asarray(sizes).ravel(), np.asarray(starts).ravel()
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)[:-1]]).astype(int)
        self.total = int(self.sizes.sum())
        self.space = spaces.Box(0.0, 1.0, (self.total,), np.float32)

    def encode(self, value):
        idx = np.asarray(value).ravel().astype(int) - self.starts
        if idx.shape != self.sizes.shape or (idx < 0).any() or (idx >= self.sizes).any():
            raise ObservationError(f"[rlhook] {self.where}: value {value!r} is outside its space.")
        out = np.zeros(self.total, np.float32)
        out[self.offsets + idx] = 1.0
        return out


def _leaf_from_space(space: spaces.Space, where: str) -> _Leaf:
    if isinstance(space, spaces.Box):
        zero = np.zeros(space.shape, space.dtype)
        leaf = _detect(zero, where)
        if type(leaf) is _NumbersLeaf and space.shape:
            low, high = space.low.astype(np.float32), space.high.astype(np.float32)
            leaf.space = spaces.Box(low, high, space.shape, np.float32)
        return leaf
    if isinstance(space, spaces.Discrete):
        return _OneHotLeaf(where, [space.n], [space.start], ())
    if isinstance(space, spaces.MultiDiscrete):
        starts = getattr(space, "start", np.zeros_like(space.nvec))
        return _OneHotLeaf(where, space.nvec, starts, space.shape)
    if isinstance(space, spaces.MultiBinary):
        return _NumbersLeaf(np.zeros(space.shape), where)
    raise ObservationError(
        f"[rlhook] {where}: {type(space).__name__} spaces aren't supported. "
        "Convert it to numbers in a wrapper, or use obs_fn with a fixed-size array."
    )


def _detect(sample: Any, where: str, image_size: Size = None, grayscale: bool = False) -> _Leaf:
    arr = _array(sample, where)
    asked = image_size is not None or grayscale
    if arr.dtype == np.uint8 or (asked and arr.ndim in (3, 4)):
        if arr.ndim == 4 and arr.shape[-1] in (1, 3, 4):
            return _VideoLeaf(arr, where, Video(image_size, grayscale))
        if arr.ndim == 3 and min(sorted(arr.shape)[1:]) >= 8 and (arr.shape[-1] in (1, 3, 4) or arr.shape[0] in (1, 3, 4)):
            return _ImageLeaf(arr, where, Image(image_size, grayscale))
        if arr.ndim == 2 and min(arr.shape) >= 36:
            return _ImageLeaf(arr, where, Image(image_size, grayscale))
    if arr.ndim == 3:
        return _GridLeaf(arr, where)
    return _NumbersLeaf(arr, where)


_BUILDERS = {Numbers: _NumbersLeaf, Image: _ImageLeaf, Video: _VideoLeaf, Grid: _GridLeaf, Audio: _AudioLeaf}


# --------------------------------------------------------------------------
# Structure
# --------------------------------------------------------------------------
def _is_mixed(value: Any) -> bool:
    """True for a list/tuple whose items don't stack into one array."""
    if not isinstance(value, (tuple, list)) or not value:
        return False
    if any(isinstance(v, Mapping) for v in value):
        return True
    if not any(isinstance(v, (np.ndarray, list, tuple)) for v in value):
        return False
    return len({np.shape(v) if not _is_mixed(v) else None for v in value}) > 1


def flatten(value: Any, prefix: str = "") -> Optional[dict]:
    """Flatten nested dicts/tuples to ``{'a.b': leaf}``; None if ``value`` is one leaf."""
    if isinstance(value, Mapping):
        items = [(str(k), v) for k, v in value.items()]
    elif _is_mixed(value):
        items = [(str(i), v) for i, v in enumerate(value)]
    else:
        return None
    out: dict = {}
    for key, item in items:
        name = f"{prefix}{key}"
        inner = flatten(item, f"{name}.")
        out.update(inner if inner is not None else {name: item})
    return out


def _flatten_space(space: spaces.Space, prefix: str = "") -> Optional[dict]:
    if isinstance(space, spaces.Dict):
        items = list(space.spaces.items())
    elif isinstance(space, spaces.Tuple):
        items = [(str(i), s) for i, s in enumerate(space.spaces)]
    else:
        return None
    out: dict = {}
    for key, item in items:
        name = f"{prefix}{key}"
        inner = _flatten_space(item, f"{name}.")
        out.update(inner if inner is not None else {name: item})
    return out


def _flatten_like(value: Any, keys, prefix: str = "") -> dict:
    """Flatten Gym Dict/Tuple values, whose items may all share one shape."""
    items = value.items() if isinstance(value, Mapping) else enumerate(value)
    out: dict = {}
    for key, item in items:
        name = f"{prefix}{key}"
        if name in keys:
            out[name] = item
        else:
            out.update(_flatten_like(item, keys, f"{name}."))
    return out


class ObservationPipeline:
    """Detects, validates, converts and (optionally) stacks observations."""

    def __init__(self, sample: Any, spec: Any = None, image_size: Size = None, grayscale: bool = False, frame_stack: int = 1):
        self.frame_stack = int(frame_stack)
        if self.frame_stack < 1:
            raise ObservationError("[rlhook] frame_stack must be 1 or more.")
        self._from_space = isinstance(spec, spaces.Space)
        self.leaves: dict = {}
        if self._from_space:
            flat = _flatten_space(spec)
            self.is_dict = flat is not None
            for key, sub in (flat if flat is not None else {"": spec}).items():
                self.leaves[key] = _leaf_from_space(sub, self._where(key))
                if (image_size is not None or grayscale) and self.leaves[key].kind == "image":
                    self.leaves[key] = _ImageLeaf(np.zeros(sub.shape, np.uint8), self._where(key), Image(image_size, grayscale))
        else:
            flat = flatten(sample)
            self.is_dict = flat is not None
            specs = spec if isinstance(spec, Mapping) else {"": spec}
            if self.is_dict and spec is not None and not isinstance(spec, Mapping):
                raise ObservationError("[rlhook] obs_fn returns several observations, so observation= must be a dict too.")
            items = flat if flat is not None else {"": sample}
            if not items:
                raise ObservationError("[rlhook] obs_fn returned an empty dict.")
            unknown = [k for k, v in specs.items() if k not in items and v is not None]
            if unknown:
                raise ObservationError(f"[rlhook] observation= mentions {unknown}, but obs_fn returns {list(items)}.")
            for key, value in items.items():
                sub = specs.get(key)
                where = self._where(key)
                if sub is None:
                    self.leaves[key] = _detect(value, where, image_size, grayscale)
                elif isinstance(sub, spaces.Space):
                    self.leaves[key] = _leaf_from_space(sub, where)
                elif type(sub) in _BUILDERS:
                    self.leaves[key] = _BUILDERS[type(sub)](value, where, sub)
                else:
                    raise ObservationError(
                        f"[rlhook] {where}: unknown observation description {sub!r}. "
                        "Use Numbers, Image, Video, Grid, Audio or a Gymnasium space."
                    )
        self._frames: deque = deque(maxlen=self.frame_stack)
        self.space = self._make_space()

    @staticmethod
    def _where(key: str) -> str:
        return f"observation '{key}'" if key else "obs_fn's observation"

    def _make_space(self) -> spaces.Space:
        out = {}
        for key, leaf in self.leaves.items():
            box = leaf.space
            if self.frame_stack > 1:
                n = self.frame_stack
                if leaf.kind == "numbers":
                    low, high = np.stack([box.low] * n), np.stack([box.high] * n)
                else:
                    low, high = np.concatenate([box.low] * n), np.concatenate([box.high] * n)
                box = spaces.Box(low, high, dtype=box.dtype)
            out[key] = box
        return spaces.Dict(out) if self.is_dict else out[""]

    @property
    def kinds(self) -> dict:
        """``{name: 'numbers' | 'image' | 'grid'}`` (name is '' for a single observation)."""
        return {k: leaf.kind for k, leaf in self.leaves.items()}

    @property
    def nbytes(self) -> int:
        boxes = self.space.spaces.values() if self.is_dict else [self.space]
        return int(sum(np.prod(b.shape) * b.dtype.itemsize for b in boxes))

    def encode(self, value: Any):
        """Convert one raw observation, ignoring frame stacking."""
        if not self.is_dict:
            return self.leaves[""].encode(value)
        flat = _flatten_like(value, self.leaves) if self._from_space else flatten(value)
        if flat is None or flat.keys() != self.leaves.keys():
            got = list(flat) if flat is not None else type(value).__name__
            raise ObservationError(f"[rlhook] observation keys changed: expected {list(self.leaves)}, got {got}.")
        return {k: leaf.encode(flat[k]) for k, leaf in self.leaves.items()}

    def begin(self) -> None:
        """Forget stacked frames (start of an episode)."""
        self._frames.clear()

    def push(self, value: Any):
        """Convert one raw observation and add it to the frame stack."""
        obs = self.encode(value)
        if self.frame_stack == 1:
            return obs
        self._frames.append(obs)
        while len(self._frames) < self.frame_stack:
            self._frames.append(obs)
        if not self.is_dict:
            return self._join("", list(self._frames))
        return {k: self._join(k, [f[k] for f in self._frames]) for k in self.leaves}

    def _join(self, key, frames):
        return np.stack(frames) if self.leaves[key].kind == "numbers" else np.concatenate(frames)

    def describe(self) -> dict:
        boxes = self.space.spaces if self.is_dict else {"observation": self.space}
        return {k: f"{self.leaves.get(k, self.leaves.get('')).kind} {b.shape} {b.dtype}" for k, b in boxes.items()}
