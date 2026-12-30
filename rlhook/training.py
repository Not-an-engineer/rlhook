"""Statistics, checkpoints and the callback that connects RLHook to training."""
from __future__ import annotations

import csv
import io
import json
import os
import time
import warnings
import zipfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .errors import RLHookWarning

META = "rlhook.json"


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------
def zip_path(path: Any) -> str:
    path = os.fspath(path)
    return path if path.endswith(".zip") else f"{path}.zip"


def checkpoint_path(path: str, step: int) -> str:
    """Checkpoints go to ./checkpoints, also when the brain itself has a full path."""
    return os.path.join("./checkpoints/", f"{os.path.basename(path) if os.path.isabs(path) else path}_{step}_steps")


def save_model(model: Any, path: Any, meta: Dict[str, Any]) -> str:
    """Save atomically, so a program reading the newest brain never sees half a file."""
    path = zip_path(path)
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    buffer = io.BytesIO()
    try:
        model.save(buffer)
        data = buffer.getvalue()
        if not zipfile.is_zipfile(io.BytesIO(data)):
            raise TypeError("not a zip")
    except (TypeError, AttributeError, ValueError):
        model.save(path)  # a custom algorithm with its own format
        return path
    buffer = io.BytesIO(data)
    with zipfile.ZipFile(buffer, "a") as z:
        z.writestr(META, json.dumps(meta, indent=1, default=str))
    part = f"{path}.{os.getpid()}.part"
    with open(part, "wb") as f:
        f.write(buffer.getvalue())
    for attempt in range(20):
        try:
            os.replace(part, path)
            return path
        except PermissionError:  # Windows: another program has the old file open
            time.sleep(0.05 * (attempt + 1))
    os.replace(part, path)
    return path


def read_meta(path: Any) -> Optional[Dict[str, Any]]:
    """RLHook's own information in a brain file; None for RLHook 0.2 brains."""
    try:
        with zipfile.ZipFile(zip_path(path)) as z:
            return json.loads(z.read(META)) if META in z.namelist() else None
    except zipfile.BadZipFile:
        return None


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
@dataclass
class EvalResult:
    """Scores from ``evaluate``. ``mean_reward`` is the headline number."""

    rewards: List[float]
    lengths: List[int]
    components: Dict[str, float] = field(default_factory=dict)

    @property
    def episodes(self) -> int:
        return len(self.rewards)

    @property
    def mean_reward(self) -> float:
        return float(np.mean(self.rewards))

    @property
    def std_reward(self) -> float:
        return float(np.std(self.rewards))

    @property
    def mean_length(self) -> float:
        return float(np.mean(self.lengths))

    def __str__(self) -> str:
        return (
            f"{self.mean_reward:.3g} average reward (spread {self.std_reward:.3g}) "
            f"over {self.episodes} episodes, {self.mean_length:.4g} steps each"
        )


class TrainingStats:
    """Everything recorded while training: one row per finished episode."""

    def __init__(self) -> None:
        self.steps: List[int] = []
        self.rewards: List[float] = []
        self.lengths: List[int] = []
        self.seconds: List[float] = []
        self.components: List[Dict[str, float]] = []
        self.evaluations: List[Dict[str, float]] = []
        self.updates: List[Dict[str, float]] = []
        self.total_steps = 0

    def add(self, step, reward, length, seconds, components=None) -> None:
        """Record one finished episode."""
        self.steps.append(int(step))
        self.rewards.append(float(reward))
        self.lengths.append(int(length))
        self.seconds.append(round(float(seconds), 3))
        self.components.append(components or {})

    @property
    def episodes(self) -> int:
        return len(self.rewards)

    @property
    def best_reward(self) -> float:
        return max(self.rewards) if self.rewards else float("nan")

    def mean_reward(self, last: int = 100) -> float:
        """Average episode reward over the ``last`` episodes."""
        return float(np.mean(self.rewards[-last:])) if self.rewards else float("nan")

    def mean_length(self, last: int = 100) -> float:
        """Average episode length over the ``last`` episodes."""
        return float(np.mean(self.lengths[-last:])) if self.lengths else float("nan")

    def to_csv(self, path: Any) -> None:
        """Write one row per episode, including reward components."""
        names = sorted({k for c in self.components for k in c})
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["episode", "step", "reward", "length", "seconds", *names])
            for i in range(self.episodes):
                row = [i + 1, self.steps[i], self.rewards[i], self.lengths[i], self.seconds[i]]
                w.writerow(row + [self.components[i].get(n, 0.0) for n in names])

    def to_json(self, path: Any) -> None:
        """Write everything, including evaluations and algorithm losses."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f)

    def __str__(self) -> str:
        if not self.episodes:
            return f"{self.total_steps} steps, no finished episodes"
        return (
            f"{self.total_steps} steps, {self.episodes} episodes, "
            f"last-100 average reward {self.mean_reward():.3g}, best {self.best_reward:.3g}, "
            f"average length {self.mean_length():.4g}"
        )

    __repr__ = __str__


# --------------------------------------------------------------------------
# Callback
# --------------------------------------------------------------------------
class HookCallback(BaseCallback):
    """Records stats, saves checkpoints and handles stop, pause and evaluation."""

    def __init__(self, hook, *, save_every=0, checkpoint=None, episodes=None, stop_when=None,
                 eval_every=None, evaluate=None, on_best=None, envs=1, ties=False):  # fmt: skip
        super().__init__()
        self.hook, self.stats = hook, hook.stats
        self.save_freq = max(1, save_every // envs) if save_every else 0
        self.checkpoint, self.episodes, self.stop_when = checkpoint, episodes, stop_when
        self.eval_freq = max(1, eval_every // envs) if eval_every else 0
        self.evaluate, self.on_best = evaluate, on_best
        self.best = -np.inf
        self.ties = ties  # is an equally good, newer brain better?
        self._norm_batch: Any = None
        self._warned = False
        self.stopped = False  # True if training ended early on request

    def _on_training_start(self) -> None:
        self.t0, self.done0, self.steps0 = time.time(), self.stats.episodes, self.num_timesteps

    # Normalization only changes between rollouts, so PPO never compares an
    # old and a new action probability computed with different statistics.
    def _on_rollout_start(self) -> None:
        if self._norm_batch is not None:
            for module in self.model.policy.modules():
                if hasattr(module, "update_norms"):
                    module.update_norms(self._norm_batch)
            self._norm_batch = None
        values = {k: float(v) for k, v in self.model.logger.name_to_value.items() if k.startswith("train/")}
        if values:
            self.stats.updates.append({"step": self.num_timesteps, **values})

    def _on_rollout_end(self) -> None:
        if not self.hook.normalize:
            return
        buffer = getattr(self.model, "rollout_buffer", None)
        if buffer is None:
            obs = self.model._last_obs
        else:
            obs = buffer.observations
            lead = 2  # (steps, envs, ...)
            flat = lambda a: a.reshape(-1, *a.shape[lead:])  # noqa: E731
            obs = {k: flat(v) for k, v in obs.items()} if isinstance(obs, dict) else flat(obs)
        self._norm_batch = {k: np.array(v) for k, v in obs.items()} if isinstance(obs, dict) else np.array(obs)

    def _on_step(self) -> bool:
        self.stats.total_steps = self.num_timesteps
        for info in self.locals.get("infos", ()):
            if "episode" in info:
                ep = info["episode"]
                self.stats.add(self.num_timesteps, ep["r"], ep["l"], time.time() - self.t0, info.get("rlhook_components"))
        done = self.stats.episodes - self.done0
        if not self._warned and not done and self.num_timesteps - self.steps0 > 20_000 * self.training_env.num_envs:
            self._warned = True
            warnings.warn("[rlhook] No episode has ended after 20,000 steps. Check done_fn, or set time_limit.", RLHookWarning)
        if self.save_freq and self.n_calls % self.save_freq == 0:
            self.checkpoint(self.num_timesteps)
        if self.eval_freq and self.n_calls % self.eval_freq == 0:
            result = self.evaluate()
            self.stats.evaluations.append({"step": self.num_timesteps, "mean_reward": result.mean_reward, "mean_length": result.mean_length})
            self.hook._say(f"Evaluation at {self.num_timesteps} steps: {result}")
            if result.mean_reward > self.best or (self.ties and result.mean_reward == self.best):
                self.best = result.mean_reward
                self.on_best()
        while self.hook._paused and not self.hook._stop:
            time.sleep(0.05)
        self.stopped = bool(
            self.hook._stop or (self.episodes and done >= self.episodes) or (self.stop_when and self.stop_when(self.hook))
        )
        return not self.stopped


class SelfPlayCallback(BaseCallback):
    """Regularly gives every game a fresh copy of the brain to play against."""

    def __init__(self, save, every: int, envs: int, at_start: bool = False):
        super().__init__()
        self.at_start = at_start
        self.save_copy, self.freq = save, max(1, every // envs)

    def _on_training_start(self) -> None:
        if self.at_start:
            self.training_env.env_method("add_opponent", self.save_copy())

    def _on_step(self) -> bool:
        if self.n_calls % self.freq == 0:
            self.training_env.env_method("add_opponent", self.save_copy())
        return True
