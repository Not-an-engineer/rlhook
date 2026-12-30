"""Plays a game with a brain trained by RLHook. This file only needs NumPy.

    from BRAIN import Brain

    brain = Brain()
    move = brain.act(obs)      # obs: exactly what obs_fn returned while training

``move`` is the action's name, or a dict with every control, such as
``{"steering": 0.35, "brake": 0.0}``. Call ``act`` once per game step, and
``brain.begin_episode()`` when a new round starts. Games with legal moves also pass those:
``brain.act(obs, legal=["Left", "Right"])``.
"""
import ast
import json
import os

import numpy as np

FORMAT = 1


def _relu(x):
    return np.maximum(x, 0)


def _gelu(x):  # the exact version, like PyTorch's default
    from math import erf

    return x * 0.5 * (1 + np.vectorize(erf, otypes=[np.float32])(x / np.sqrt(np.float32(2))))


ACTIVATIONS = {
    "relu": _relu,
    "tanh": np.tanh,
    "elu": lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0))),
    "gelu": _gelu,
    "silu": lambda x: x / (1 + np.exp(-np.clip(x, -60, 60))),
    "leaky_relu": lambda x: np.where(x > 0, x, x * np.float32(0.01)),
}


class Brain:
    """A trained brain, ready to play."""

    def __init__(self, path=None):
        path = path or os.path.splitext(os.path.abspath(__file__))[0]
        with np.load(path if path.endswith(".npz") else path + ".npz", allow_pickle=False) as data:
            self.arrays = {k: data[k] for k in data.files if k != "brain"}
            self.info = json.loads(str(data["brain"]))
        if self.info["format"] > FORMAT:
            raise ValueError("this brain was exported by a newer RLHook; use the player file that came with it")
        self.parts = [dict(p, options=self._options(p)) for p in self.info["parts"]]
        self.begin_episode()

    @staticmethod
    def _options(part):
        if part["type"] == "toggle":
            return [False, True]
        options = part.get("options")
        return list(range(options)) if isinstance(options, int) else None if options is None else ast.literal_eval(options)

    def begin_episode(self):
        """Forget the last round: stacked frames and held decisions."""
        self._frames, self._held, self._left, self._decisions, self._values = [], {}, 0, 0, None

    # -- what the brain sees ------------------------------------------------
    def _see(self, obs):
        leaves = self.info["leaves"]
        flat = {"": obs} if not self.info["dict"] else self._flatten(obs)
        if set(flat) != set(leaves):
            raise ValueError(f"the brain needs these observations: {sorted(leaves)}, but got {sorted(flat)}")
        return {k: getattr(self, "_" + leaf["type"])(leaf, flat[k]) for k, leaf in leaves.items()}

    def _flatten(self, value, prefix=""):
        out = {}
        for key, item in value.items() if hasattr(value, "items") else enumerate(value):
            name = f"{prefix}{key}"
            out.update({name: item} if name in self.info["leaves"] else self._flatten(item, name + "."))
        return out

    @staticmethod
    def _check(leaf, value, dtype=None):
        arr = np.asarray(value, dtype)
        if list(arr.shape) != leaf["shape"]:
            raise ValueError(f"an observation has shape {arr.shape}, but the brain was trained with {tuple(leaf['shape'])}")
        return arr

    def _numbers(self, leaf, value):
        x = self._check(leaf, value, np.float32)
        if leaf.get("low") is not None:
            low, high = np.asarray(leaf["low"], np.float32), np.asarray(leaf["high"], np.float32)
            x = np.clip((x - low) * (2 / (high - low)) - 1, -1, 1).astype(np.float32)
        return x if x.ndim else x.reshape(1)

    def _onehot(self, leaf, value):
        out, at = np.zeros(sum(leaf["sizes"]), np.float32), 0
        for size, start, pick in zip(leaf["sizes"], leaf["starts"], np.asarray(value).ravel()):
            out[at + int(pick) - start] = 1
            at += size
        return out

    def _grid(self, leaf, value):
        x = self._check(leaf, value).astype(np.float32)
        return x[None] if x.ndim == 2 else x.transpose(2, 0, 1) if leaf["last"] else x

    def _image(self, leaf, value):
        x = self._check(leaf, value)
        if x.dtype == np.bool_:
            x = x * np.uint8(255)
        elif x.dtype.kind == "f":
            x = (np.clip(x, 0, 1) * 255).round()
        x = x[None] if x.ndim == 2 else x.transpose(2, 0, 1) if leaf["last"] else x
        x = x.astype(np.float32)
        if leaf["gray"] and len(x) >= 3:
            x = np.tensordot(np.array([0.299, 0.587, 0.114], np.float32), x[:3], axes=1).round()[None]
        return self._resize(x, leaf["size"]) if leaf["size"] and list(x.shape[1:]) != leaf["size"] else x

    def _video(self, leaf, value):
        return np.concatenate([self._image(leaf["frame"], f) for f in self._check(leaf, value)])

    @staticmethod
    def _resize(x, size):
        def shrink(a, n):  # the average over each new pixel's area, along the last axis
            total = np.concatenate([np.zeros(a.shape[:-1] + (1,)), np.cumsum(a, -1, dtype=np.float64)], -1)
            old = a.shape[-1]
            first = np.arange(n) * old // n
            last = -(-(np.arange(1, n + 1) * old) // n)
            return (total[..., last] - total[..., first]) / (last - first)

        def blend(a, n):
            old = a.shape[-1]
            at = np.clip((np.arange(n) + 0.5) * old / n - 0.5, 0, old - 1)
            low = np.floor(at).astype(int)
            t = at - low
            return a[..., low] * (1 - t) + a[..., np.minimum(low + 1, old - 1)] * t

        way = shrink if size[0] <= x.shape[1] and size[1] <= x.shape[2] else blend
        x = way(way(x, size[1]).swapaxes(1, 2), size[0]).swapaxes(1, 2)
        return np.clip(np.rint(x), 0, 255).astype(np.float32)

    def _audio(self, leaf, value):
        arr = self._check(leaf, value)
        x = arr.astype(np.float32)
        if arr.dtype.kind in "iu":
            top = np.iinfo(arr.dtype).max
            half = (top + 1) / 2
            x = (x - half) / half if arr.dtype.kind == "u" else x / top
        x = x.mean(1) if x.ndim == 2 else x
        window = leaf["window"]
        frames = np.lib.stride_tricks.sliding_window_view(x, window)[:: leaf["hop"]]
        loud = np.abs(np.fft.rfft(frames * np.hanning(window).astype(np.float32), axis=1))
        widths = np.diff(np.append(leaf["edges"], window // 2 + 1))
        return np.log1p(np.add.reduceat(loud, leaf["edges"], axis=1) / widths).T[None].astype(np.float32)

    # -- the network --------------------------------------------------------
    def _run(self, x, steps):
        for name, *args in steps:
            if name == "linear":
                x = self.arrays[args[0]] @ x + (self.arrays[args[1]] if args[1] else 0)
            elif name == "flatten":
                x = x.reshape(-1)
            elif name == "norm":
                x = np.clip((x - self.arrays[args[0]]) / np.sqrt(self.arrays[args[1]] + np.float32(1e-6)), -10, 10)
            elif name == "conv":
                x = self._conv(x, *args)
            elif name == "pool":
                n = args[0]
                c, h, w = x.shape
                x = x[:, : h // n * n, : w // n * n].reshape(c, h // n, n, w // n, n).max((2, 4))
            else:
                x = ACTIVATIONS[name](x)
        return x

    def _conv(self, x, weight, bias, stride, pad):
        kernel = self.arrays[weight]
        size = kernel.shape[2:]
        if any(pad):
            x = np.pad(x, ((0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
        views = np.lib.stride_tricks.sliding_window_view(x, size, axis=(1, 2))[:, :: stride[0], :: stride[1]]
        c, h, w = views.shape[:3]
        flat = views.transpose(0, 3, 4, 1, 2).reshape(c * size[0] * size[1], h * w)
        return (kernel.reshape(len(kernel), -1) @ flat + self.arrays[bias][:, None]).reshape(-1, h, w)

    def output(self, obs):
        """The network's raw numbers for an observation."""
        seen = self._see(obs)
        stack = self.info["stack"]
        if stack > 1:
            self._frames = (self._frames or [seen] * (stack - 1))[-(stack - 1) :] + [seen]
            join = {k: np.stack if leaf["type"] in ("numbers", "onehot") else np.concatenate for k, leaf in self.info["leaves"].items()}
            seen = {k: join[k]([f[k] for f in self._frames]) for k in seen}
        joined = [self._run(seen[k].astype(np.float32) / (255 if self.info["leaves"][k]["type"] in ("image", "video") else 1), steps)
                  for k, steps in self.info["inputs"]]  # fmt: skip
        return self._run(np.concatenate(joined), self.info["network"])

    # -- decisions ----------------------------------------------------------
    def act(self, obs, legal=None):
        """The brain's move for this observation. ``legal`` limits it to the options allowed right now."""
        if self._left <= 0:
            if self.info["masks"] and legal is None:
                raise ValueError("this game has legal moves: call act(obs, legal=...)")
            self._values = self._decode(self.output(obs), legal)
            for part in self.parts:  # controls that only change every few decisions
                if part.get("every", 1) > 1:
                    if self._decisions % part["every"] and part["name"] in self._held:
                        self._values[part["name"]] = self._held[part["name"]]
                    else:
                        self._held[part["name"]] = self._values[part["name"]]
            self._decisions += 1
            self._left = self.info["repeat"]
        self._left -= 1
        return self._values[self.parts[0]["name"]] if self.info["single"] else dict(self._values)

    def _allowed(self, part, legal):
        if legal is None or (isinstance(legal, dict) and part["name"] not in legal):
            return np.ones(len(part["options"]), bool)
        legal = legal[part["name"]] if isinstance(legal, dict) else legal
        if isinstance(legal, np.ndarray) and legal.dtype == np.bool_:
            return legal
        legal = list(legal)
        return np.array([o in legal or (part["type"] == "actions" and i in legal) for i, o in enumerate(part["options"])])

    def _decode(self, out, legal):
        low, high = self.info["low"], self.info["high"]
        if low is not None:  # continuous
            out = np.clip(out, low, high) if not self.info["squashed"] else low + 0.5 * (out + 1) * (np.asarray(high) - low)
        if self.info["raw"] == "box":
            return {"action": out.astype(self.info["dtype"]).reshape(self.info["shape"])}
        values, at = {}, 0
        for part in self.parts:
            if part["type"] == "control":
                values[part["name"]], width = self._scale(part, float(out[at])), 1
            elif part["type"] == "toggle" and self.info["one_per_toggle"]:
                values[part["name"]], width = bool(out[at] > 0), 1
            else:
                width = len(part["options"])
                scores = np.where(self._allowed(part, legal), out[at : at + width], -np.inf)
                values[part["name"]] = part["options"][int(np.argmax(scores))]
            at += width
        if self.info["raw"] == "list":
            return {"action": np.array([values[p["name"]] for p in self.parts], dtype=self.info["dtype"])}
        return values

    @staticmethod
    def _scale(part, x):
        x, low, high, scale = min(1.0, max(-1.0, x)), part["low"], part["high"], part["scale"]
        if low is not None and high is not None:
            return low + (x + 1) * 0.5 * (high - low)
        if low is None and high is None:
            return scale * x / (1.001 - abs(x))
        u = (x + 1) * 0.5 if low is not None else (1 - x) * 0.5
        far = scale * u / (1.001 - u)
        return low + far if low is not None else high - far
