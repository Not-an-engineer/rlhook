"""``ai.tune()``: tries different settings on your game and keeps the best."""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from . import algorithms
from .errors import RLHookError
from .training import HookCallback, TrainingStats

# Sensible values, not every value: a short search can only compare a few.
_OPTIONS: Dict[str, Dict[str, list]] = {
    "ppo": {"learning_rate": [1e-4, 3e-4, 1e-3, 2.5e-3], "n_steps": [256, 512, 1024, 2048], "batch_size": [64, 128, 256],
            "gamma": [0.95, 0.98, 0.99, 0.995], "ent_coef": [0.0, 0.003, 0.01, 0.03], "n_epochs": [5, 10, 20]},
    "a2c": {"learning_rate": [3e-4, 7e-4, 2e-3], "n_steps": [5, 16, 32], "gamma": [0.95, 0.98, 0.99, 0.995], "ent_coef": [0.0, 0.003, 0.01]},
    "dqn": {"learning_rate": [1e-4, 3e-4, 1e-3], "gamma": [0.95, 0.98, 0.99], "batch_size": [32, 64, 128], "train_freq": [1, 4, 8],
            "exploration_fraction": [0.1, 0.2, 0.4]},
    "sac": {"learning_rate": [1e-4, 3e-4, 1e-3], "gamma": [0.95, 0.98, 0.99], "batch_size": [128, 256], "tau": [0.005, 0.02]},
    "td3": {"learning_rate": [3e-4, 1e-3], "gamma": [0.95, 0.98, 0.99], "batch_size": [128, 256], "tau": [0.005, 0.02]},
}  # fmt: skip


class _Clock(BaseCallback):
    """Ends training when its time is up, but only once something was learned."""

    def __init__(self, seconds: float):
        super().__init__()
        self.until, self.rounds, self.first = time.monotonic() + seconds, 0, False

    def _on_rollout_start(self) -> None:
        self.rounds, self.first = self.rounds + 1, True

    def _on_step(self) -> bool:
        first, self.first = self.first, False
        # PPO learns between rounds of play, so stopping halfway through one would waste it.
        return not (time.monotonic() > self.until and (first or not hasattr(self.model, "rollout_buffer")) and self.rounds > 1)


class Trial:
    """One set of settings and how it did."""

    def __init__(self, settings: Dict[str, Any]):
        self.settings = settings
        self.model: Any = None
        self.steps = 0
        self.scores: List[float] = []
        self.error: Optional[str] = None

    @property
    def score(self) -> float:
        """Average episode reward in its last test."""
        return float(np.mean(self.scores)) if self.scores else float("-inf")

    def __repr__(self) -> str:
        what = ", ".join(f"{k}={v:g}" for k, v in self.settings.items()) or "your current settings"
        return f"{self.score:.4g}: {what}" if self.scores else f"failed: {what} ({self.error})"


class TuneResult:
    """What ``ai.tune()`` found. ``print()`` it."""

    def __init__(self, trials: List[Trial], best: Trial, seconds: float):
        #: Every set of settings that was tried, best first.
        self.trials = trials
        self.settings: Dict[str, Any] = dict(best.settings)
        self.score, self.baseline = best.score, next(t.score for t in trials if not t.settings)
        self.seconds = seconds

    def code(self) -> str:
        """The winning settings as arguments for ``RLHook(...)``."""
        params = {k: v for k, v in self.settings.items() if k != "learning_rate"}
        out = [f"learning_rate={self.settings['learning_rate']:g}"] if "learning_rate" in self.settings else []
        return ", ".join(out + ([f"algorithm_params={params!r}"] if params else []))

    def __str__(self) -> str:
        lines = [f"Tried {len(self.trials)} sets of settings in {self.seconds / 60:.1f} minutes (average episode reward):"]
        lines += [f"  {t!r}" for t in self.trials[:8]]
        if self.settings:
            lines.append(f"Best: {self.score:.4g}, against {self.baseline:.4g} with your current settings. To keep it: RLHook(..., {self.code()})")
        else:
            lines.append("Nothing clearly beat your current settings, so they stay.")
        return "\n".join(lines)

    __repr__ = __str__


def _ideas(name: str, fixed: set, count: int, rng: np.random.Generator) -> List[Dict[str, Any]]:
    options = {k: v for k, v in _OPTIONS[name].items() if k not in fixed}
    out: List[Dict[str, Any]] = [{}]
    for _ in range(count * 50):
        if len(out) >= count or not options:
            break
        idea = {k: v[int(rng.integers(len(v)))] for k, v in options.items()}
        if "n_steps" in idea and idea.get("batch_size", 0) > idea["n_steps"]:
            continue
        if idea not in out:
            out.append(idea)
    return out


def tune(ai: Any, minutes: float, cores: int, tries: int, workers: Any) -> TuneResult:
    """The search behind ``ai.tune``: many short trainings, then longer ones for the better half."""
    began = time.monotonic()
    algo, _ = ai._choose(cores)
    family = "ppo" if algo.name in ("ppo", "maskable_ppo", "recurrent_ppo") else algo.name
    if family not in _OPTIONS:
        raise RLHookError(f"[rlhook] tune() doesn't know {algo.name.upper()}. It can tune {sorted(_OPTIONS)}.")
    fixed = set(ai.algorithm_params) | ({"learning_rate"} if "learning_rate" in ai._asked else set())
    trials = [Trial(s) for s in _ideas(family, fixed, tries, np.random.default_rng(ai.seed_value or 0))]
    ai.check()
    env = VecMonitor(workers() if cores > 1 else DummyVecEnv([lambda: ai]))
    device, seconds = ai._pick_device(algo), minutes * 60
    before = {k: getattr(ai, k) for k in ("model", "stats", "learning_rate", "algorithm_params", "render_fn", "verbose")}
    rounds = 1
    while len(trials) / 2**rounds > 2:
        rounds += 1
    rounds = min(3, rounds) + 1

    def use(settings: Dict[str, Any]) -> None:
        extra = {k: v for k, v in settings.items() if k != "learning_rate"}
        ai.learning_rate = settings.get("learning_rate", before["learning_rate"])
        ai.algorithm_params = {**before["algorithm_params"], **extra}

    def play(trial: Trial, share: float) -> None:
        use(trial.settings)
        ai.stats, ai.model = TrainingStats(), trial.model
        ai.verbose = 0
        try:
            if trial.model is None:
                trial.model = ai.model = ai._new_model(algo, env, device, 100_000, cores, None)
            ai.model._last_obs = None  # start with a new round, since other brains used this game
            ai.model.learn(10**9, callback=CallbackList([HookCallback(ai, envs=cores), _Clock(share * 0.85)]), reset_num_timesteps=trial.steps == 0)
            trial.steps = int(ai.model.num_timesteps)
            trial.scores, until = [], time.monotonic() + share * 0.15
            while len(trial.scores) < 5 or (time.monotonic() < until and len(trial.scores) < 50):
                trial.scores += ai.evaluate(1, max_steps=5_000).rewards
        except (ValueError, FloatingPointError, RuntimeError) as exc:  # e.g. a learning rate that made the network explode
            if isinstance(exc, RLHookError):
                raise
            trial.error, trial.scores = str(exc).splitlines()[0][:120], []

    best = trials[0]
    try:
        left = list(trials)
        for number in range(rounds):
            for trial in left:
                remaining = seconds - (time.monotonic() - began)
                pending = len(left) - left.index(trial)
                play(trial, max(0.2, remaining / (rounds - number) / pending))
                if ai._stop:
                    break
            left.sort(key=lambda t: -t.score)
            if before["verbose"]:
                ai.verbose = before["verbose"]
                ai._say(f"Tuning, round {number + 1} of {rounds}: best so far {left[0]!r}")
            if ai._stop or number == rounds - 1:
                break
            # The current settings always stay in, so the winner has really beaten them.
            left = left[: max(2, len(left) // 2)]
            left += [trials[0]] if trials[0] not in left else []
        winner = left[0]
        if winner is not trials[0] and winner.scores and trials[0].scores:
            noise = np.sqrt(np.var(winner.scores) / len(winner.scores) + np.var(trials[0].scores) / len(trials[0].scores))
            best = winner if winner.score - trials[0].score > noise else trials[0]
        elif winner.scores:
            best = winner
    except KeyboardInterrupt:
        print("\n[rlhook] Stopped tuning early.")
        done = [t for t in trials if t.scores]
        best = max(done, key=lambda t: (t.steps, t.score)) if done else trials[0]
    finally:
        env.close() if cores > 1 else None
        for key, value in before.items():
            setattr(ai, key, value)
        ai._stop = False
        ai.begin_episode()
    order = {id(t): t.steps for t in trials}
    result = TuneResult(sorted(trials, key=lambda t: (-(t is best), -t.score, -order[id(t)])), best, time.monotonic() - began)
    use(best.settings)
    if "learning_rate" in best.settings:
        ai._asked.add("learning_rate")
    if best.model is not None and best.scores:
        ai.model = best.model
        meta = {"rlhook_tuned": best.settings, "algorithm": algorithms.lookup(type(best.model)).name}
        base = ai._brain_path()
        ai._save_file(f"{base}_tuned")
        with open(f"{base}_tuned.json", "w", encoding="utf-8") as f:
            json.dump({**meta, "score": best.score, "baseline": result.baseline}, f, indent=1)
        ai.model = before["model"]
        ai._say(f"The best brain from tuning is {os.path.basename(base)}_tuned.zip. Your own brain wasn't touched.")
    return result


__all__ = ["Trial", "TuneResult", "tune"]
