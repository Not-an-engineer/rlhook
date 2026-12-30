"""Moves a trained brain into a game that gained inputs or actions (``resume="grow"``)."""
from __future__ import annotations

import shutil
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn

from . import algorithms, networks
from .controls import Control, ControlScheme, Toggle
from .errors import ModelMismatchError
from .training import read_meta, zip_path

_FAMILY = ("ppo", "a2c", "maskable_ppo")


def _no(text: str) -> ModelMismatchError:
    return ModelMismatchError(f"[rlhook] this brain can't grow into your game: {text}")


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def _boxes(space: spaces.Space) -> Dict[str, spaces.Box]:
    return dict(space.spaces) if isinstance(space, spaces.Dict) else {"": space}


def _nets(extractor: Any) -> List[Tuple[str, nn.Module]]:
    """(key, module) in the order their outputs are joined."""
    if isinstance(extractor, networks.AutoExtractor):
        return list(zip(extractor.keys if extractor.is_dict else [""], extractor.nets))
    if hasattr(extractor, "extractors"):
        return list(extractor.extractors.items())
    if type(extractor).__name__ == "FlattenExtractor":
        return [("", extractor.flatten)]
    raise _no("it uses its own features extractor.")


def _names(given: Any, key: str, count: int) -> Optional[List[str]]:
    given = given.get(key) if isinstance(given, dict) else given if key == "" else None
    return [str(n) for n in given] if given is not None and len(given) == count and len(set(given)) == count else None


def _columns(old: Any, new: Any, old_names: Any, new_names: Any, stack: int) -> Tuple[List[Optional[int]], Dict[str, List[Optional[int]]]]:
    """For every joined feature of the new brain: which one of the old brain it was (None if new)."""
    was, now = _boxes(old.observation_space), _boxes(new.observation_space)
    if ("" in was) != ("" in now):
        raise _no("obs_fn changed between returning a dict and returning a list. Keep the old form and add to it.")
    lost = [k for k in was if k not in now]
    if lost:
        raise _no(f"the observations {lost} are gone. Growing can only add. (To take one out, keep sending 0 for it.)")
    start, at = {}, 0
    for key, _ in _nets(old.policy.features_extractor):
        start[key] = at
        at += _width(old, key)
    joined: List[Optional[int]] = []
    inside: Dict[str, List[Optional[int]]] = {}
    for key, _ in _nets(new.policy.features_extractor):
        size = _width(new, key)
        if key not in was:
            inside[key] = [None] * size
        elif was[key].shape == now[key].shape and (was[key].dtype == now[key].dtype):
            before, after = _names(old_names, key, size // stack), _names(new_names, key, size // stack)
            if len(now[key].shape) < 3 and before and after and before != after and set(before) == set(after):  # only reordered
                inside[key] = [f * len(before) + before.index(n) for f in range(stack) for n in after]
            elif len(now[key].shape) < 3 and before and after and set(before) != set(after):
                raise _no(f"the inputs {sorted(set(before) - set(after))} are gone. Growing can only add.")
            else:
                inside[key] = list(range(size))
        else:
            a, b = was[key].shape, now[key].shape
            label = f"'{key}'" if key else "obs_fn's list"
            flat = len(a) == len(b) == (2 if stack > 1 else 1)
            if not flat or was[key].dtype != now[key].dtype or a[:-1] != b[:-1]:
                raise _no(f"{label} changed from shape {a} to {b}. Only plain lists of numbers can get longer. Add images and grids under a new key.")
            n, m = a[-1], b[-1]
            if m < n:
                raise _no(f"{label} went from {n} numbers to {m}. Growing can only add. (To take one out, keep sending 0 for it.)")
            before, after = _names(old_names, key, n), _names(new_names, key, m)
            if before and after:
                gone = [x for x in before if x not in after]
                if gone:
                    raise _no(f"the inputs {gone} are gone. Growing can only add.")
                match: List[Optional[int]] = [before.index(x) if x in before else None for x in after]
            else:
                match = [*range(n), *[None] * (m - n)]  # new numbers go at the end
            inside[key] = [None if i is None else f * n + i for f in range(stack) for i in match]
        joined += [None if i is None or key not in was else start[key] + i for i in inside[key]]
    return joined, inside


def _width(model: Any, key: str) -> int:
    box = _boxes(model.observation_space)[key]
    if len(box.shape) == 3 and isinstance(model.policy.features_extractor, networks.AutoExtractor):
        net = dict(_nets(model.policy.features_extractor))[key]
        return [m for m in net.modules() if isinstance(m, nn.Linear)][-1].out_features
    return int(np.prod(box.shape))


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
Group = Tuple[str, str, List[str]]  # name, "control" | "toggle" | "choice", options


def _groups_now(hook: Any) -> List[Group]:
    if isinstance(hook._scheme, ControlScheme):
        return [(p.name, "control", []) if isinstance(p, Control) else (p.name, "toggle", ["False", "True"]) if isinstance(p, Toggle)
                else (p.name, "choice", [str(o) for o in p.options]) for p in hook._scheme.parts]  # fmt: skip
    return _from_space(hook._action_space, {})


def _from_space(space: spaces.Space, meta: Dict[str, Any]) -> List[Group]:
    """What an old brain controlled, from its action space and what was saved with it."""
    names, options = meta.get("controls") or [], meta.get("options") or {}
    kinds = meta.get("kinds")
    if kinds:
        return [(n, k, ["False", "True"] if k == "toggle" else options.get(n, [])) for n, k in zip(names, kinds)]
    if isinstance(space, spaces.Discrete):
        saved = meta.get("actions") or [str(i) for i in range(int(space.n))]
        return [(names[0] if names else "action", "choice", [str(a) for a in saved])]
    if isinstance(space, spaces.MultiBinary):
        return [(names[i] if names else str(i), "toggle", ["False", "True"]) for i in range(int(space.n))]
    if isinstance(space, spaces.MultiDiscrete):
        return [(names[i] if names else str(i), "choice", [str(j) for j in range(int(n))]) for i, n in enumerate(space.nvec)]
    size = int(np.prod(space.shape))
    if names and names != ["action"] and len(names) != size:
        raise _no("it was saved by an older RLHook that didn't note its controls. Resume it once with the old game, then grow.")
    return [(names[i] if len(names) == size else str(i), "control", []) for i in range(size)]


def _neutral(hook: Any, name: str) -> float:
    """The network output that means "neutral" for a new control."""
    part = next((p for p in hook._scheme.parts if p.name == name), None) if isinstance(hook._scheme, ControlScheme) else None
    if part is None:
        return 0.0
    low, high = -1.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if part.from_unit(middle) < part.neutral else (low, middle)
    return min(0.95, max(-0.95, (low + high) / 2))


def _rows(hook: Any, old: Any, new: Any, meta: Dict[str, Any]):
    """The new brain's last layer: (weight, bias, log_std) built from the old one's."""
    box = isinstance(new.action_space, spaces.Box)
    if box != isinstance(old.action_space, spaces.Box):
        raise _no("it has no continuous controls and your game now does, or the other way around. Those need a new brain.")
    weight, bias = old.policy.action_net.weight.data, old.policy.action_net.bias.data
    spread = old.policy.log_std.data if box else None
    before: Dict[str, Tuple[str, List[str], int]] = {}
    at, one = 0, box or isinstance(old.action_space, spaces.MultiBinary)
    for name, kind, options in _from_space(old.action_space, meta):
        before[name] = (kind, options, at)
        at += 1 if kind == "control" or (kind == "toggle" and one) else len(options)
    if at != len(bias):
        raise _no("its controls don't add up. Train a new one.")
    groups = _groups_now(hook)
    if len(before) == 1 and len(groups) == 1 and list(before)[0] != groups[0][0]:
        before = {groups[0][0]: next(iter(before.values()))}  # renamed
    gone = [n for n in before if n not in {g[0] for g in groups}]
    if gone:
        raise _no(f"the controls {gone} are gone. Growing can only add.")
    zero, rows, shifts, spreads = torch.zeros_like(weight[0]), [], [], []
    usual = float(spread.mean()) if box else 0.0
    single = box or isinstance(new.action_space, spaces.MultiBinary)

    def put(row: Any, shift: Any, width: Any = None) -> None:
        rows.append(row), shifts.append(torch.as_tensor(shift, dtype=bias.dtype)), spreads.append(torch.tensor(usual) if width is None else width)

    for name, kind, options in groups:
        kind_was, options_was, i = before.get(name, (None, [], 0))
        if kind_was is None:
            # A new control starts out doing nothing: weights of 0, and a lean towards neutral.
            if kind == "control":
                put(zero, _neutral(hook, name))
            elif kind == "toggle" and single:
                put(zero, -0.5 if box else -2.0)
            else:
                for j in range(len(options)):
                    put(zero, (0.5 if box else 2.0) if j == 0 else 0.0)
            continue
        if kind_was != kind and {kind_was, kind} != {"choice", "toggle"}:
            raise _no(f"'{name}' changed from a {kind_was} to a {kind}.")
        if kind == "control" or (kind == "toggle" and single):
            put(weight[i], bias[i], spread[i] if box else None)
        elif kind == "toggle" and one:  # its own on/off output becomes a pair: off, on
            put(zero, 0.0)
            put(weight[i], bias[i])
        else:
            lost = [o for o in options_was if o not in options]
            if lost and len(options) >= len(options_was) and all(o.isdigit() for o in options_was):  # saved without names
                options_was, lost = options[: len(options_was)], []
            if lost:
                raise _no(f"'{name}' lost the options {lost}. Growing can only add. (To take one out, use legal_fn.)")
            n = len(options_was)
            for option in options:
                if option in options_was:
                    j = i + options_was.index(option)
                    put(weight[j], bias[j], spread[j] if box else None)
                else:  # the average of the others, so it's tried sometimes but is never the favorite yet
                    put(weight[i : i + n].mean(0), bias[i : i + n].mean() - (1.0 if box else 0.0))
    return torch.stack(rows), torch.stack(shifts), torch.stack(spreads) if box else None


# --------------------------------------------------------------------------
# Putting it together
# --------------------------------------------------------------------------
def _seen(hook: Any, steps: int = 400) -> Optional[Dict[str, np.ndarray]]:
    """Observations from random play, to judge the size of new inputs."""
    try:
        obs, _ = hook.reset()
        out = [obs]
        for _ in range(steps):
            obs, _, done, cut, _ = hook.step(hook._legal_sample())
            out.append(obs)
            if done or cut:
                obs, _ = hook.reset()
    except Exception:
        return None
    if isinstance(obs, dict):
        return {k: np.stack([np.asarray(o[k], np.float32).ravel() for o in out]) for k in obs if np.ndim(obs[k]) < 3}
    return {"": np.stack([np.asarray(o, np.float32).ravel() for o in out])}


def _copy(old: nn.Module, new: nn.Module) -> None:
    state = old.state_dict()
    for name, value in new.state_dict().items():
        if name in state and state[name].shape == value.shape:
            value.copy_(state[name])


@torch.no_grad()
def grow(hook: Any, path: str, can_play: bool = True) -> bool:
    """Rewrite the brain at ``path`` to fit the game as it is now. False if it already does."""
    file = zip_path(path)
    hook._build_spaces()
    old = hook._load_file(path, device="cpu", compare=False)
    meta = read_meta(file) or {}
    same = old.observation_space == hook._observation_space and old.action_space == hook._action_space
    now = [n for n, _ in hook.actions]
    if same and (not meta.get("actions") or meta["actions"] == now) and (not meta.get("controls") or meta["controls"] == hook._scheme.names):
        return False
    was = algorithms.lookup(type(old))
    if was.name not in _FAMILY:
        raise _no(f"only PPO and A2C brains can grow, and this one is {was.name.upper()}.")
    wanted, _ = hook._choose(1)
    algo = wanted if was.name != "a2c" and wanted.name in ("ppo", "maskable_ppo") else was
    if hook.legal_fn is not None and not algo.masks:
        algo = algorithms.lookup("maskable_ppo") if was.name == "ppo" else was
    # Keep the shape of the old brain, whatever the current settings are.
    before, kwargs = dict(old.policy_kwargs or {}), dict(hook._policy_kwargs())
    normal = any(isinstance(m, networks.RunningNorm) for m in old.policy.modules())
    for key in ("net_arch", "activation_fn"):
        kwargs.pop(key, None)
        if key in before:
            kwargs[key] = before[key]
    if normal or kwargs.get("features_extractor_class") is networks.AutoExtractor:
        kwargs["features_extractor_class"] = networks.AutoExtractor
        kwargs["features_extractor_kwargs"] = {**(before.get("features_extractor_kwargs") or kwargs.get("features_extractor_kwargs") or {}), "normalize": normal}
        if set(hook._pipe.kinds.values()) == {"numbers"} and not normal:
            kwargs.pop("features_extractor_class"), kwargs.pop("features_extractor_kwargs")
    model = hook._new_model(algo, DummyVecEnv([lambda: hook]), "cpu", 100_000, 1, None, kwargs)

    joined, inside = _columns(old, model, meta.get("input_names"), hook.input_names, hook.frame_stack)
    rows, shifts, spreads = _rows(hook, old, model, meta)
    first_old, first_new = old.policy.mlp_extractor, model.policy.mlp_extractor
    if not len(first_old.policy_net) or not len(first_old.value_net):
        raise _no("it has no hidden layers.")
    kept_new = [i for i, j in enumerate(joined) if j is not None]
    kept_old = [j for j in joined if j is not None]
    for a, b in ((first_old.policy_net, first_new.policy_net), (first_old.value_net, first_new.value_net)):
        _copy(a, b)
        b[0].weight.zero_()  # new inputs have no influence yet
        b[0].weight[:, kept_new] = a[0].weight[:, kept_old]
        b[0].bias.copy_(a[0].bias)
    _copy(old.policy.value_net, model.policy.value_net)
    model.policy.action_net.weight.copy_(rows)
    model.policy.action_net.bias.copy_(shifts)
    if spreads is not None:
        model.policy.log_std.copy_(spreads)
    olds = dict(_nets(old.policy.features_extractor))
    samples = _seen(hook) if normal and can_play else None
    for key, net in _nets(model.policy.features_extractor):
        if key in olds:
            _copy(olds[key], net)
        norm = net[-1] if isinstance(net, nn.Sequential) and isinstance(net[-1], networks.RunningNorm) else None
        if norm is None:
            continue
        source = olds[key][-1] if key in olds else None
        if samples is not None and key in samples:
            norm.running_mean.copy_(torch.as_tensor(samples[key].mean(0)))
            spread = torch.as_tensor(samples[key].var(0))
            norm.running_var.copy_(torch.where(spread < 1e-6, torch.ones_like(spread), spread))  # it may start to vary later
        else:
            norm.running_mean.zero_(), norm.running_var.fill_(1.0)
        count = len(samples[key]) if samples is not None and key in samples else 1
        if source is not None:
            new_at = [i for i, j in enumerate(inside[key]) if j is not None]
            old_at = [j for j in inside[key] if j is not None]
            norm.running_mean[new_at], norm.running_var[new_at] = source.running_mean[old_at], source.running_var[old_at]
            count = min(float(source.running_count), 50_000.0)  # so the new inputs' numbers can still settle
        norm.running_count.fill_(count)
    model.num_timesteps = old.num_timesteps
    model._total_timesteps = getattr(old, "_total_timesteps", old.num_timesteps)
    if "learning_rate" not in hook._asked and "learning_rate" not in hook.algorithm_params:
        model.learning_rate = old.learning_rate
        model._setup_lr_schedule()

    backup = f"{path}_before_growing.zip"
    shutil.copyfile(file, backup)
    current, hook.model = hook.model, model
    try:
        hook._save_file(path)
    finally:
        hook.model = current
    more = _news(old, model, inside)
    hook._say(f"The brain grew{more}. It starts out playing as before. The old one is kept as {backup}")
    return True


def _news(old: Any, new: Any, inside: Dict[str, List[Optional[int]]]) -> str:
    inputs = sum(j is None for column in inside.values() for j in column)
    outputs = len(new.policy.action_net.bias) - len(old.policy.action_net.bias)
    parts = [f"{n} new {what}{'s' if n != 1 else ''}" for n, what in ((inputs, "input"), (outputs, "output")) if n > 0]
    return f": {' and '.join(parts)}" if parts else ""
