"""Live picture of what the neural network is doing."""
from __future__ import annotations

import importlib.util
import os
import pickle
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.preprocessing import preprocess_obs
from stable_baselines3.common.torch_layers import CombinedExtractor, FlattenExtractor
from torch import nn

from .controls import ActionGroup, Control, ControlScheme, Toggle
from .errors import RLHookError
from .networks import AutoExtractor


def _parts(model: Any) -> Tuple[Any, List[nn.Module], Optional[nn.LSTM]]:
    """(features extractor, the layers that lead to the action, LSTM or None)."""
    policy = model.policy
    if hasattr(policy, "q_net"):
        return policy.q_net.features_extractor, [policy.q_net.q_net], None
    if hasattr(policy, "mlp_extractor") and hasattr(policy, "action_net"):
        extractor = getattr(policy, "pi_features_extractor", policy.features_extractor)
        return extractor, [policy.mlp_extractor.policy_net, policy.action_net], getattr(policy, "lstm_actor", None)
    actor = getattr(policy, "actor", None)
    if actor is not None and hasattr(actor, "mu"):
        return actor.features_extractor, [getattr(actor, "latent_pi", nn.Identity()), actor.mu], None
    raise RLHookError(f"[rlhook] show_network can't draw a {type(policy).__name__}; it knows the PPO, A2C, DQN, SAC and TD3 networks.")


def _flat(layers: List[nn.Module]) -> List[nn.Module]:
    out: List[nn.Module] = []
    for layer in layers:
        out += _flat(list(layer.children())) if isinstance(layer, nn.Sequential) else [layer]
    for layer in out:
        if not isinstance(layer, nn.Linear) and any(True for _ in layer.parameters()):
            raise RLHookError(f"[rlhook] show_network can only draw fully connected layers, not {type(layer).__name__}.")
    return out


@torch.no_grad()
def activations(model: Any, obs: Any, memory: Optional[np.ndarray] = None) -> List[np.ndarray]:
    """How active every dot is for one observation, layer by layer, input first."""
    extractor, layers, lstm = _parts(model)
    policy = model.policy
    tensor, _ = policy.obs_to_tensor(obs)
    x = extractor(preprocess_obs(tensor, policy.observation_space, normalize_images=policy.normalize_images)).float()
    out = [x]
    if lstm is not None:
        size = lstm.hidden_size
        x = torch.zeros(1, size, device=x.device) if memory is None else torch.as_tensor(memory, device=x.device).float().reshape(1, size)
        out.append(x)
    for layer in _flat(layers):
        x = layer(x)
        if isinstance(layer, nn.Linear):
            out.append(x)
        else:
            out[-1] = x
    return [a[0].cpu().numpy() for a in out]


@torch.no_grad()
def weights(model: Any) -> List[np.ndarray]:
    """The connections between layers, as arrays of (to, from)."""
    _, layers, lstm = _parts(model)
    out = []
    if lstm is not None:  # the weights that decide what gets written to memory
        size = lstm.hidden_size
        out.append(lstm.weight_ih_l0[2 * size : 3 * size])
    out += [layer.weight for layer in _flat(layers) if isinstance(layer, nn.Linear)]
    return [w.detach().cpu().numpy().astype(np.float16) for w in out]


def _names(given: Any, key: str, count: int, many: bool) -> List[str]:
    """Names for one numeric observation."""
    names = given.get(key) if isinstance(given, dict) else given if not many else None
    if names is not None:
        names = [names] if isinstance(names, str) else [str(n) for n in names]
        if count % len(names):
            raise RLHookError(f"[rlhook] input_names has {len(names)} names for {count} numbers.")
        times = count // len(names)
        if times == 1:
            return names
        ago = [f" ({times - 1 - t} ago)" if t < times - 1 else "" for t in range(times)]  # frame_stack
        return [n + a for a in ago for n in names]
    base = key or "input"
    return [base] if count == 1 else [f"{base} {i + 1}" for i in range(count)]


def describe(hook: Any) -> Dict[str, Any]:
    """Names and sizes of everything in the picture."""
    model, pipe = hook.model, hook._pipe
    ws = weights(model)
    sizes = [ws[0].shape[1]] + [w.shape[0] for w in ws]
    extractor, _, lstm = _parts(model)
    inputs: List[Optional[str]] = [None] * sizes[0]
    boxes = pipe.space.spaces.items() if pipe.is_dict else [("", pipe.space)]
    many, at, numbers = pipe.is_dict, 0, []
    # Our own extractor and the standard ones for plain numbers keep the inputs in order.
    plain = isinstance(extractor, (FlattenExtractor, CombinedExtractor)) and all(k == "numbers" for k in pipe.kinds.values())
    known = isinstance(extractor, AutoExtractor) or plain
    if known:
        for key, box in boxes:
            if len(box.shape) == 3 and isinstance(extractor, AutoExtractor):
                at += (sizes[0] - _number_count(pipe)) // max(1, sum(len(b.shape) == 3 for _, b in boxes))
            else:
                count = int(np.prod(box.shape))
                inputs[at : at + count] = _names(hook.input_names, key, count, many)
                numbers.append((key, at, count))
                at += count
    kinds = [""] * len(sizes)
    if any(kind != "numbers" for kind in pipe.kinds.values()):
        kinds[0] = "picture"
    if lstm is not None:
        kinds[1] = "memory"
    return {"sizes": sizes, "inputs": inputs, "outputs": _outputs(hook, sizes[-1]), "numbers": numbers, "kinds": kinds}


def _number_count(pipe: Any) -> int:
    boxes = pipe.space.spaces.values() if pipe.is_dict else [pipe.space]
    return sum(int(np.prod(b.shape)) for b in boxes if len(b.shape) != 3)


def _outputs(hook: Any, count: int) -> List[str]:
    if hook.output_names is not None:
        if len(hook.output_names) != count:
            raise RLHookError(f"[rlhook] output_names has {len(hook.output_names)} names, but the network has {count} outputs.")
        return [str(n) for n in hook.output_names]
    scheme, out = hook._scheme, []
    if isinstance(scheme, ControlScheme):
        single = len(scheme.parts) == 1
        for part in scheme.parts:
            if isinstance(part, Control) or (isinstance(part, Toggle) and (scheme.continuous or isinstance(scheme.space, spaces.MultiBinary))):
                out.append(part.name)
            elif single or isinstance(part, ActionGroup):
                out += [f"{part.name} {o}" if isinstance(o, (int, np.integer)) else str(o) for o in part.options]
            else:
                out += [f"{part.name}: {({False: 'off', True: 'on'}[o] if isinstance(part, Toggle) else o)}" for o in part.options]
    return out if len(out) == count else [f"action {i}" for i in range(count)]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def read_outputs(hook: Any, raw: np.ndarray, mask: Any = None) -> Tuple[List[str], np.ndarray, List[bool]]:
    """(text, strength 0..1, chosen?) for every output dot."""
    space, name = hook._action_space, type(hook.model).__name__
    raw = np.asarray(raw, np.float64)
    if isinstance(space, spaces.Box):
        unit = np.clip(np.tanh(raw) if name == "SAC" else raw, -1, 1)
        if isinstance(hook._scheme, ControlScheme):
            texts, chosen, strength, i = [], [], np.abs(unit), 0
            for part, width in zip(hook._scheme.parts, hook._scheme.widths):
                if isinstance(part, Control):
                    value = part.from_unit(unit[i])
                    texts.append(f"{value + 0.0:.2f}".replace("-0.00", "0.00"))
                    if part.low is not None and part.high is not None:  # how far from its resting value
                        strength[i] = abs(value - part.neutral) / max(part.high - part.neutral, part.neutral - part.low)
                    chosen.append(True)
                elif isinstance(part, Toggle):
                    texts.append("on" if unit[i] > 0 else "off")
                    chosen.append(bool(unit[i] > 0))
                else:
                    best = int(np.argmax(raw[i : i + width]))
                    texts += [""] * width
                    chosen += [n == best for n in range(width)]
                i += width
            return texts, strength, chosen
        low, high = space.low.ravel(), space.high.ravel()
        real = low + (unit + 1) / 2 * (high - low) if name in ("SAC", "TD3") else np.clip(raw, low, high)
        return [f"{v:.2f}" for v in real], np.abs(2 * (real - low) / (high - low) - 1), [True] * len(raw)
    if isinstance(space, spaces.MultiBinary):
        odds = 1 / (1 + np.exp(-raw))
        return [f"{p:.0%}" for p in odds], odds, [bool(p > 0.5) for p in odds]
    if mask is not None and np.shape(mask) == raw.shape:
        raw = np.where(mask, raw, -1e9)
    widths = [int(space.n)] if isinstance(space, spaces.Discrete) else [int(n) for n in space.nvec]
    texts, strength, chosen, i = [], [], [], 0
    for width in widths:
        part = raw[i : i + width]
        best, odds = int(np.argmax(part)), _softmax(part)
        if name == "DQN":  # these are predicted scores, not chances
            texts += ["" if v <= -1e8 else f"{v:.2f}" for v in part]
            odds = _softmax(part / max(1e-6, float(np.std(part[part > -1e8]))))
        else:
            texts += [f"{p:.0%}" for p in odds]
        strength += list(odds)
        chosen += [n == best for n in range(width)]
        i += width
    return texts, np.asarray(strength), chosen


def _pictures(hook: Any, obs: Any) -> Dict[str, np.ndarray]:
    out = {}
    for key, value in (obs.items() if isinstance(obs, dict) else [("", obs)]):
        if hook._pipe.leaves[key].kind == "numbers":
            continue
        value = np.asarray(value)
        if value.dtype == np.uint8:
            newest = value[-3:] if value.shape[0] % 3 == 0 else value[-1:]
        else:  # boards and sounds: one brightness per square
            newest = np.abs(value).sum(axis=0, keepdims=True)
            newest = (255 * newest / max(1e-6, float(newest.max()))).astype(np.uint8)
        step = max(1, max(newest.shape[1:]) // 120)
        newest = newest[:, ::step, ::step]
        out[key] = np.repeat(newest, 3, axis=0).transpose(1, 2, 0) if newest.shape[0] == 1 else newest.transpose(1, 2, 0)
    return out


class Feed:
    """Turns a playing or training RLHook into messages for ``NetworkPanel.feed``."""

    def __init__(self, sink: Any, fps: Optional[float] = 20.0):
        self.sink, self.fps = sink, fps
        self._specs: Dict[Any, Tuple[int, Dict[str, Any]]] = {}
        self._last: Dict[Any, float] = {}
        self._weights_at: Dict[Any, Tuple[float, int]] = {}
        self.closed = False

    def update(self, hook: Any, obs: Any, mask: Any = None, *, panel: Any = None, title: str = "", head: str = "",
               memory: Any = None, training: bool = False) -> None:  # fmt: skip
        """Show ``hook``'s network reacting to ``obs``."""
        now = time.time()
        panel = hook._seat if panel is None else panel
        if self.closed or (self.fps and now - self._last.get(panel, 0) < 1 / self.fps):
            return
        self._last[panel] = now
        model = hook.model
        known = self._specs.get(panel)
        if known is None or known[0] != id(model):
            spec = describe(hook)
            known = self._specs[panel] = (id(model), spec)
            title = title or (f"Player {hook._seat}" if hook._separate else "Network")
            self.sink({"type": "spec", "panel": panel, "title": title, **{k: spec[k] for k in ("sizes", "inputs", "outputs", "kinds")}})
            self._weights_at.pop(panel, None)
        spec = known[1]
        sent, steps = self._weights_at.get(panel, (0.0, -1))
        pause = 1.0 if sum(a * b for a, b in zip(spec["sizes"], spec["sizes"][1:])) < 300_000 else 4.0
        if steps < 0 or (now - sent > pause and (training or model.num_timesteps != steps)):
            self._weights_at[panel] = (now, model.num_timesteps)
            self.sink({"type": "weights", "panel": panel, "weights": weights(model)})
        acts = activations(model, obs, memory)
        texts, strength, chosen = read_outputs(hook, acts[-1], mask)
        values = [""] * spec["sizes"][0]
        for key, at, count in spec["numbers"]:
            raw = np.asarray(obs[key] if isinstance(obs, dict) else obs).ravel()
            values[at : at + count] = [f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}" for v in raw]
        self.sink({
            "type": "frame", "panel": panel, "acts": [a.astype(np.float16) for a in acts], "values": values, "texts": texts,
            "strength": strength.astype(np.float16), "chosen": chosen, "pictures": _pictures(hook, obs),
            "head": head or f"{type(model).__name__}, trained for {model.num_timesteps:,} steps",
        })  # fmt: skip


class NetworkWindow(Feed):
    """A window in its own process. Only the newest picture is sent, so it can't slow anything down."""

    def __init__(self, dots: Any = 12):
        if dots is True:
            dots = 12
        if dots != "all" and (not isinstance(dots, (int, np.integer)) or dots < 1):
            raise RLHookError(f"[rlhook] show_network takes True, a number of dots per layer, or 'all', got {dots!r}.")
        if importlib.util.find_spec("pygame") is None:
            raise RLHookError("[rlhook] the network window needs pygame: pip install pygame-ce")
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_window.py")
        self._process = subprocess.Popen(  # its own output channels, or a finished script would seem to hang while the window is open
            [sys.executable, script, str(dots)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        self._waiting: Dict[Any, bytes] = {}
        self._ready = threading.Condition()
        super().__init__(self._put)
        threading.Thread(target=self._send, daemon=True).start()

    def _put(self, message: Dict[str, Any]) -> None:
        with self._ready:
            self._waiting[message["panel"], ("spec", "weights", "frame").index(message["type"])] = pickle.dumps(message)
            self._ready.notify()

    def _send(self) -> None:
        pipe = self._process.stdin
        try:
            while True:
                with self._ready:
                    while not self._waiting:
                        self._ready.wait()
                    batch = [self._waiting[k] for k in sorted(self._waiting, key=lambda k: k[1])]
                    self._waiting = {}
                for data in batch:
                    pipe.write(struct.pack("<I", len(data)) + data)  # type: ignore[union-attr]
                pipe.flush()  # type: ignore[union-attr]
        except (OSError, ValueError):
            if not self.closed and self._process.wait() not in (0, None):
                print("[rlhook] the network window stopped unexpectedly. The rest carries on without it.")
            self.closed = True  # the window was closed; carry on without it

    def flush(self, seconds: float = 2.0) -> None:
        """Wait until the latest picture has been handed to the window."""
        end = time.time() + seconds
        while self._waiting and not self.closed and time.time() < end:
            time.sleep(0.01)
        time.sleep(0.05)

    def close(self) -> None:
        """Close the window."""
        self.closed = True
        self._process.kill()
        self._process.wait()


class NetworkCallback(BaseCallback):
    """Shows the network of the brain that is being trained."""

    def __init__(self, hook: Any, feed: Feed, panel: Any = None, title: str = ""):
        super().__init__()
        self.hook, self.feed, self.panel, self.title = hook, feed, panel, title

    def _on_step(self) -> bool:
        obs = self.locals.get("new_obs")
        if obs is None or self.feed.closed:
            return True
        first = {k: v[0] for k, v in obs.items()} if isinstance(obs, dict) else obs[0]
        states = getattr(self.model, "_last_lstm_states", None)
        memory = states.pi[0][-1, 0].cpu().numpy() if states is not None else None
        stats = self.hook.stats
        score = f", average score {stats.mean_reward():.2f}" if stats.episodes else ""
        self.feed.update(self.hook, first, panel=self.panel, title=self.title, memory=memory, training=True,
                         head=f"{type(self.model).__name__}, {self.num_timesteps:,} steps{score}")  # fmt: skip
        return True
