"""Writes a brain in a form that plays with only NumPy installed."""
from __future__ import annotations

import ast
import json
import os
import re
from typing import Any, Dict, List

import numpy as np
from gymnasium import spaces
from torch import nn

from . import _player, algorithms, networks, observations
from .controls import ActionGroup, Control, ControlScheme, Toggle
from .errors import RLHookError

_ACTIVATIONS = {cls: name for name, cls in networks.ACTIVATIONS.items()}


class _Writer:
    def __init__(self) -> None:
        self.arrays: Dict[str, np.ndarray] = {}

    def _keep(self, tensor: Any) -> str:
        name = f"w{len(self.arrays)}"
        self.arrays[name] = tensor.detach().cpu().numpy().astype(np.float32)
        return name

    def steps(self, module: nn.Module) -> List[list]:
        """The module as a list of simple steps the player knows."""
        if isinstance(module, nn.Sequential):
            return [step for child in module for step in self.steps(child)]
        if isinstance(module, nn.Linear):
            return [["linear", self._keep(module.weight), self._keep(module.bias) if module.bias is not None else None]]
        if isinstance(module, nn.Conv2d) and module.groups == 1 and module.dilation == (1, 1) and module.bias is not None:
            return [["conv", self._keep(module.weight), self._keep(module.bias), list(module.stride), list(module.padding)]]
        if isinstance(module, nn.MaxPool2d) and isinstance(module.kernel_size, int):
            return [["pool", module.kernel_size]]
        if isinstance(module, networks.RunningNorm):
            return [["norm", self._keep(module.running_mean), self._keep(module.running_var)]]
        if isinstance(module, nn.Flatten):
            return [["flatten"]]
        if isinstance(module, nn.Identity):
            return []
        if type(module) in _ACTIVATIONS:
            return [[_ACTIVATIONS[type(module)]]]
        raise RLHookError(f"[rlhook] export() doesn't know the layer {type(module).__name__}. It covers the networks RLHook makes itself.")


def _leaf(leaf: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"shape": list(leaf.raw_shape)}
    if isinstance(leaf, observations._OneHotLeaf):
        return {**out, "type": "onehot", "sizes": leaf.sizes.tolist(), "starts": leaf.starts.tolist()}
    if isinstance(leaf, observations._VideoLeaf):
        return {**out, "type": "video", "frame": _leaf(leaf.frame)}
    if isinstance(leaf, observations._ImageLeaf):
        return {**out, "type": "image", "last": leaf.last, "gray": bool(leaf.gray), "size": list(leaf.size) if leaf.size else None}
    if isinstance(leaf, observations._GridLeaf):
        return {**out, "type": "grid", "last": bool(leaf.last)}
    if isinstance(leaf, observations._AudioLeaf):
        return {**out, "type": "audio", "window": int(leaf.window), "hop": int(leaf.hop), "edges": leaf.edges.tolist()}
    out["type"] = "numbers"
    if leaf.scale is not None:
        low, factor = leaf.scale
        out.update(low=np.asarray(low).tolist(), high=(np.asarray(low) + 2.0 / np.asarray(factor)).tolist())
    return out


def _part(part: Any) -> Dict[str, Any]:
    if isinstance(part, Control):
        return {"name": part.name, "type": "control", "low": part.low, "high": part.high, "scale": part.scale, "every": part.every}
    if isinstance(part, Toggle):
        return {"name": part.name, "type": "toggle"}
    options: Any = part.options
    if isinstance(options, range):
        options = len(options)
    else:
        options = [o.item() if isinstance(o, np.generic) else o for o in options]
        text = repr(options)
        try:
            if ast.literal_eval(text) != options:
                raise ValueError
        except (ValueError, SyntaxError):
            raise RLHookError(f"[rlhook] the options of '{part.name}' can't be written to a file. Use text or numbers as options.") from None
        options = text
    return {"name": part.name, "type": "actions" if isinstance(part, ActionGroup) else "choice", "options": options}


def _controls(hook: Any) -> Dict[str, Any]:
    scheme, space = hook._scheme, hook._action_space
    out: Dict[str, Any] = {"raw": None, "single": False, "one_per_toggle": False, "low": None, "high": None, "dtype": None, "shape": None}
    if isinstance(space, spaces.Box):
        out.update(low=space.low.tolist(), high=space.high.tolist())
    if isinstance(scheme, ControlScheme):
        out.update(parts=[_part(p) for p in scheme.parts], single=scheme.only_actions,
                   one_per_toggle=scheme.continuous or isinstance(space, spaces.MultiBinary))  # fmt: skip
        return out
    if not scheme.native:
        raise RLHookError("[rlhook] export() doesn't support this environment's nested action space.")
    out.update(single=True, dtype=space.dtype.str, shape=list(space.shape))
    if isinstance(space, spaces.Box):
        out.update(raw="box", low=space.low.ravel().tolist(), high=space.high.ravel().tolist(), parts=[{"name": "action", "type": "box"}])
    elif isinstance(space, spaces.Discrete):
        out.update(parts=[{"name": "action", "type": "choice", "options": int(space.n)}])
    elif isinstance(space, spaces.MultiBinary):
        out.update(raw="list", one_per_toggle=True, parts=[{"name": str(i), "type": "toggle"} for i in range(space.shape[0])])
    else:
        out.update(raw="list", parts=[{"name": str(i), "type": "choice", "options": int(n)} for i, n in enumerate(space.nvec)])
    if out["raw"] == "list":
        out["parts"][0]["name"], out["single"] = "action", True
    return out


def _network(model: Any, name: str, write: _Writer) -> tuple:
    """(features extractor, steps after it, is the output squashed to -1..1?)"""
    policy = model.policy
    if name in ("ppo", "a2c", "maskable_ppo"):
        extractor = policy.features_extractor if policy.share_features_extractor else policy.pi_features_extractor
        return extractor, [*write.steps(policy.mlp_extractor.policy_net), *write.steps(policy.action_net)], bool(getattr(policy, "squash_output", False))
    if name == "dqn":
        return policy.q_net.features_extractor, write.steps(policy.q_net.q_net), False
    if name == "sac":
        return policy.actor.features_extractor, [*write.steps(policy.actor.latent_pi), *write.steps(policy.actor.mu), ["tanh"]], True
    if name == "td3":
        return policy.actor.features_extractor, write.steps(policy.actor.mu), True
    raise RLHookError(f"[rlhook] export() can't do {name.upper()} brains{' (memory=True)' if name == 'recurrent_ppo' else ''} yet.")


def _inputs(hook: Any, extractor: Any, write: _Writer) -> List[list]:
    if isinstance(extractor, networks.AutoExtractor):
        keys = extractor.keys if extractor.is_dict else [""]
        return [[k, write.steps(net) + ([] if isinstance(net, nn.Sequential) else [["flatten"]] if not isinstance(net, nn.Flatten) else [])]
                for k, net in zip(keys, extractor.nets)]  # fmt: skip
    if type(extractor).__name__ == "FlattenExtractor":
        return [["", [["flatten"]]]]
    if type(extractor).__name__ == "CombinedExtractor" and all(isinstance(m, nn.Flatten) for m in extractor.extractors.values()):
        return [[k, [["flatten"]]] for k in extractor.extractors]
    if type(extractor).__name__ == "NatureCNN":
        return [["", write.steps(extractor.cnn) + write.steps(extractor.linear)]]
    raise RLHookError("[rlhook] export() can't include your own features extractor. It covers the networks RLHook makes itself.")


def write_brain(hook: Any, path: Any) -> List[str]:
    """Write ``<path>.npz`` and ``<path>.py``."""
    path = os.fspath(path)
    path = os.path.splitext(path)[0] if path.endswith((".npz", ".py")) else path
    folder, name = os.path.split(path)
    if not re.fullmatch(r"[A-Za-z_]\w*", name) or name == "rlhook":
        raise RLHookError(f"[rlhook] '{name}' can't be used, because Python has to import it. Use letters, numbers and _, such as 'my_brain'.")
    target = f"{path}.py"
    if os.path.exists(target):
        with open(target, encoding="utf-8", errors="replace") as f:
            if "Plays a game with a brain trained by RLHook" not in f.read(200):
                raise RLHookError(f"[rlhook] {target} already exists and isn't an exported brain. Pick another name.")
    write, algo = _Writer(), algorithms.lookup(type(hook.model)).name
    extractor, network, squashed = _network(hook.model, algo, write)
    info = {
        "format": _player.FORMAT, "algorithm": algo, "dict": hook._pipe.is_dict, "stack": hook._pipe.frame_stack,
        "leaves": {k: _leaf(leaf) for k, leaf in hook._pipe.leaves.items()}, "inputs": _inputs(hook, extractor, write),
        "network": network, "squashed": squashed, "masks": hook.legal_fn is not None, "repeat": hook.action_repeat, **_controls(hook),
    }  # fmt: skip
    if folder:
        os.makedirs(folder, exist_ok=True)
    np.savez_compressed(f"{path}.npz", brain=np.array(json.dumps(info)), **write.arrays)
    with open(_player.__file__, encoding="utf-8") as f:
        code = f.read()
    with open(target, "w", encoding="utf-8") as f:
        f.write(code.replace("from BRAIN import", f"from {name} import"))
    return [f"{path}.npz", target]
