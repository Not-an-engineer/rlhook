"""Several AIs acting at the same time in one game."""
from __future__ import annotations

import copy
import multiprocessing
import os
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import cloudpickle
import numpy as np
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.vec_env import VecEnv

from . import grow, rewards
from .core import RLHook
from .errors import RLHookError
from .training import EvalResult, HookCallback, TrainingStats, checkpoint_path, zip_path
from .viewer import NetworkCallback, NetworkWindow


class MultiAgent:
    """Train many agents that act at the same time: cars in a race, robots in a team.

    Your functions receive the agent's name::

        game = MultiAgent(["red", "blue"], obs_fn=see, reset_fn=restart, reward_fn=score, done_fn=over)
        game.control("steering", -1, 1).control("throttle", 0, 1)
        game.on_step(drive)      # drive({"red": {...}, "blue": {...}})
        game.train(steps=200_000)

    For two players who take turns (chess, tic-tac-toe), use ``RLHook(self_play=True)``.

    Args:
        agents: Agent names.
        obs_fn: ``obs_fn(agent)`` returns what that agent sees.
        reset_fn: ``reset_fn()`` restarts the whole game.
        reward_fn: ``reward_fn(agent)``. Return the same value to teammates for cooperation.
        done_fn: ``done_fn()`` ends the game for everyone, or ``done_fn(agent)`` for one
            agent at a time; then the game ends when all are done.
        policies: "shared" (one brain controls every agent), "separate" (one each), or a
            dict such as ``{"cop1": "cops", "cop2": "cops", "thief": "thief"}``.
        legal_fn: ``legal_fn(agent)`` returns the options allowed right now.
        time_limit: Cut episodes off after this many steps.
        model_path: Brains are saved as ``<model_path>_<policy>.zip``.
        settings: Any other ``RLHook`` setting, used for every brain.
    """

    def __init__(
        self, agents: Sequence[str], obs_fn: Callable, reset_fn: Callable, reward_fn: Callable, done_fn: Optional[Callable] = None,
        *, policies: Union[str, Mapping[str, str]] = "shared", legal_fn: Optional[Callable] = None,
        time_limit: Optional[int] = None, model_path: str = "rlhook_brain", **settings: Any,
    ):  # fmt: skip
        self.agents = list(agents)
        if not self.agents or len(set(self.agents)) != len(self.agents):
            raise RLHookError("[rlhook] agents must be a list of different names.")
        if done_fn is None and not time_limit:
            raise RLHookError("[rlhook] episodes need an end: give done_fn or time_limit.")
        blocked = {"memory", "self_play", "action_repeat", "truncated_fn", "turn_fn", "opponent"} & {k for k, v in settings.items() if v}
        if blocked:
            raise RLHookError(f"[rlhook] MultiAgent doesn't support {sorted(blocked)}.")
        self.obs_fn, self.reset_fn, self.done_fn, self.legal_fn = obs_fn, reset_fn, done_fn, legal_fn
        self.time_limit = time_limit
        self._reward, self._resettable = rewards.compile_reward(reward_fn)
        self._done_per_agent = done_fn is not None and rewards.required_args(done_fn) > 0
        if policies == "shared":
            self.policy_of = {a: "shared" for a in self.agents}
        elif policies == "separate":
            self.policy_of = {a: str(a) for a in self.agents}
        elif isinstance(policies, Mapping) and set(policies) == set(self.agents):
            self.policy_of = {a: str(policies[a]) for a in self.agents}
        else:
            raise RLHookError("[rlhook] policies must be 'shared', 'separate', or a dict naming every agent.")
        self.brains: Dict[str, RLHook] = {}
        for policy in dict.fromkeys(self.policy_of.values()):
            first = self.members(policy)[0]
            self.brains[policy] = RLHook(
                lambda a=first: self.obs_fn(a), reset_fn, lambda: 0.0, lambda: False, model_path=f"{model_path}_{policy}",
                legal_fn=(lambda a=first: self.legal_fn(a)) if legal_fn else None, **settings,
            )  # fmt: skip
        self._step_fns: List[Callable] = []
        self._pipes: Dict[str, Any] = {}
        self._rng = np.random.default_rng(settings.get("seed"))
        self.last_actions: Dict[str, Any] = {}
        self.alive: Dict[str, bool] = {}
        self.length = 0
        self.totals: Dict[str, float] = {}
        self.parts: Dict[str, Dict[str, float]] = {}
        self._make_fn: Optional[Callable] = None

    @classmethod
    def parallel(cls, make_game: Callable[[], "MultiAgent"]) -> "MultiAgent":
        """Use a function that builds the game, so that ``train(cores=...)`` can run several at once."""
        game = make_game()
        if not isinstance(game, MultiAgent):
            raise RLHookError(f"[rlhook] the function given to parallel() must return a MultiAgent, got {type(game).__name__}.")
        game._make_fn = make_game
        return game

    def members(self, policy: str) -> List[str]:
        """The agents controlled by one brain."""
        return [a for a in self.agents if self.policy_of[a] == policy]

    # -- controls -----------------------------------------------------------
    def _each(self, policy: Optional[str], method: str, *args: Any, **kwargs: Any) -> "MultiAgent":
        if policy is not None and policy not in self.brains:
            raise RLHookError(f"[rlhook] there is no policy '{policy}'. Yours are {list(self.brains)}.")
        for name, brain in self.brains.items():
            if policy in (None, name):
                getattr(brain, method)(*args, **kwargs)
        return self

    def action(self, name: str, fn: Optional[Callable] = None, *, policy: Optional[str] = None) -> "MultiAgent":
        """Register a move, run as ``fn(agent)``. ``policy`` limits it to one brain."""
        return self._each(policy, "action", name, fn)

    def control(self, name: str, low: Any = -1.0, high: Any = 1.0, fn: Optional[Callable] = None, *, policy: Optional[str] = None, **options: Any) -> "MultiAgent":
        """Register a continuous control, run as ``fn(agent, value)``."""
        if options.get("every", 1) != 1:
            raise RLHookError("[rlhook] MultiAgent doesn't support every=.")
        return self._each(policy, "control", name, low, high, fn, **options)

    def toggle(self, name: str, fn: Optional[Callable] = None, *, policy: Optional[str] = None) -> "MultiAgent":
        """Register an on/off button, run as ``fn(agent, on)``."""
        return self._each(policy, "toggle", name, fn)

    def choice(self, name: str, options: Any, fn: Optional[Callable] = None, *, policy: Optional[str] = None) -> "MultiAgent":
        """Register a pick-one control, run as ``fn(agent, pick)``."""
        return self._each(policy, "choice", name, options, fn)

    def on_step(self, fn: Callable) -> Callable:
        """Call ``fn({agent: action})`` once per step with every active agent's action."""
        self._step_fns.append(fn)
        return fn

    # -- running the game ---------------------------------------------------
    def _build(self) -> None:
        if self._pipes and all(b._built for b in self.brains.values()):
            return
        for brain in self.brains.values():
            brain._build_spaces()
        for agent in self.agents:
            pipe = copy.copy(self.brains[self.policy_of[agent]]._pipe)
            pipe._frames = copy.copy(pipe._frames)
            self._pipes[agent] = pipe

    def reset(self) -> Dict[str, Any]:
        """Start an episode. Returns ``{agent: observation}``."""
        self._build()
        self.reset_fn()
        self.length = 0
        self.alive = {a: True for a in self.agents}
        self.totals = {a: 0.0 for a in self.agents}
        self.parts = {a: {} for a in self.agents}
        for part in self._resettable:
            part.reset()
        for pipe in self._pipes.values():
            pipe.begin()
        return {a: self._pipes[a].push(self.obs_fn(a)) for a in self.agents}

    def _mask(self, agent: str) -> Optional[np.ndarray]:
        if self.legal_fn is None:
            return None
        scheme = self.brains[self.policy_of[agent]]._scheme
        if not self.alive.get(agent, True):
            return np.ones(sum(p.n for p in scheme.parts), bool)
        return scheme.mask(self.legal_fn(agent))

    def _pick(self, agent: str, obs: Any, deterministic: bool) -> Any:
        brain = self.brains[self.policy_of[agent]]
        mask = self._mask(agent)
        if brain.model is None:
            return brain._scheme.sample(self._rng, mask)
        if brain._net is not None and agent == self.members(self.policy_of[agent])[0]:  # one agent per brain
            brain._net.update(brain, obs, mask, panel=self.policy_of[agent], title=str(agent))
        return brain._ask(brain.model, obs, mask, deterministic)

    def _play(self, raw: Mapping[str, Any]):
        """Apply every active agent's network output. Returns rewards, who just finished, over, cut."""
        actions = {}
        for agent in self.agents:
            if self.alive[agent]:
                scheme = self.brains[self.policy_of[agent]]._scheme
                pick, mask = raw[agent], self._mask(agent)
                if mask is not None and not scheme.allowed(pick, mask):
                    pick = scheme.sample(self._rng, mask)
                values = scheme.decode(pick)
                scheme.execute(values, (agent,))
                actions[agent] = scheme.public(values)
        self.last_actions = actions
        for fn in self._step_fns:
            fn(actions)
        self.length += 1
        gained, finished = {a: 0.0 for a in self.agents}, []
        for agent in actions:
            gained[agent], parts = rewards.total(self._reward(agent))
            self.totals[agent] += gained[agent]
            for name, value in (parts or {}).items():
                self.parts[agent][name] = self.parts[agent].get(name, 0.0) + value
        over = False
        if self._done_per_agent:
            for agent in actions:
                if self.done_fn(agent):
                    finished.append(agent)
                    self.alive[agent] = False
            over = not any(self.alive.values())
        elif self.done_fn is not None:
            over = bool(self.done_fn())
        cut = bool(self.time_limit and self.length >= self.time_limit and not over)
        return gained, finished, over, cut

    def _random(self) -> Dict[str, Any]:
        return {a: self.brains[self.policy_of[a]]._scheme.sample(self._rng, self._mask(a)) for a in self.agents if self.alive.get(a, True)}

    def _try_out(self, steps: int) -> None:
        self._build()
        self.reset()
        for _ in range(steps):
            _, _, over, cut = self._play(self._random())
            for agent in self.agents:
                self._pipes[agent].push(self.obs_fn(agent))
            if over or cut:
                self.reset()

    # -- looking it over ----------------------------------------------------
    def check(self) -> None:
        """Play a few random steps to catch mistakes in your functions before training."""
        self._try_out(4)
        if self.done_fn is not None:
            done = self.done_fn(self.agents[0]) if self._done_per_agent else self.done_fn()
            if not isinstance(done, (bool, np.bool_, int, np.integer)):
                raise RLHookError(f"[rlhook] done_fn must return True or False, got {type(done).__name__}.")
        for name, brain in self.brains.items():
            brain._say(f"Sanity check passed for '{name}' ({', '.join(map(str, self.members(name)))})! Sees: {brain._pipe.describe()} | Controls: {brain._scheme.describe()}")

    def summary(self) -> str:
        """Every brain, the agents it controls and its settings, as readable text."""
        self._build()
        lines = [f"MultiAgent with {len(self.agents)} agents and {len(self.brains)} brain{'s' if len(self.brains) > 1 else ''}"]
        for name, brain in self.brains.items():
            config = brain.config()
            algo, reason = brain._choose(len(self.members(name)))
            lines += [f"Brain '{name}' controls {', '.join(map(str, self.members(name)))}", f"  file: {brain._brain_path()}.zip"]
            lines += [f"  sees: {', '.join(f'{k}: {v}' for k, v in config['observations'].items())}"]
            lines += [f"  controls: {', '.join(f'{k}: {v}' for k, v in config['controls'].items())}"]
            lines += [f"  algorithm: {algo.name}, because {reason}", f"  brain_size: {config['brain_size']}, learning_rate: {config['learning_rate']}"]
        return "\n".join(lines)

    def debug_rewards(self, episodes: int = 10, policy: str = "random", max_steps: int = 2_000) -> Dict[str, rewards.RewardReport]:
        """Play test episodes and report what each agent's reward does. ``print()`` one of them.

        ``policy`` is "random", or "trained" to use the current brains.
        """
        if policy not in ("random", "trained"):
            raise RLHookError("[rlhook] policy must be 'random' or 'trained'.")
        self._build()
        if policy == "trained":
            self._need_models()
        scores: Dict[str, List[List[float]]] = {a: [] for a in self.agents}
        parts: Dict[str, Dict[str, List[float]]] = {a: {} for a in self.agents}
        endings = {a: {"finished": 0, "cut off": 0} for a in self.agents}
        for _ in range(episodes):
            obs, over, cut = self.reset(), False, False
            for a in self.agents:
                scores[a].append([])
            while not (over or cut) and self.length < max_steps:
                playing = [a for a in self.agents if self.alive[a]]
                before = {a: dict(self.parts[a]) for a in playing}
                gained, _, over, cut = self._play(self._random() if policy == "random" else {a: self._pick(a, obs[a], True) for a in playing})
                for a in playing:
                    scores[a][-1].append(gained[a])
                    for name, total in self.parts[a].items():
                        parts[a].setdefault(name, []).append(total - before[a].get(name, 0.0))
                obs = {a: self._pipes[a].push(self.obs_fn(a)) for a in self.agents if self.alive[a]}
            for a in self.agents:
                endings[a]["finished" if over or not self.alive[a] else "cut off"] += 1
        return {a: rewards.RewardReport(scores[a], parts[a], [len(e) for e in scores[a]], endings[a], policy) for a in self.agents}

    def pause(self) -> None:
        """Pause training from another thread or a callback, until ``unpause()``."""
        for brain in self.brains.values():
            brain.pause()

    def unpause(self) -> None:
        """Continue after ``pause()``."""
        for brain in self.brains.values():
            brain.unpause()

    # -- training -----------------------------------------------------------
    def train(self, steps: int = 100_000, *, rounds: int = 10, resume: Union[bool, str] = False, save_every: Optional[int] = 25_000,
              callback: Any = None, progress_bar: bool = False, show_network: Any = False, cores: Union[int, str] = 1) -> Dict[str, TrainingStats]:  # fmt: skip
        """Train every brain, then save them all.

        With several brains they take turns: one learns while the others play without
        learning, ``rounds`` times over. ``steps`` is per brain, counting every agent it
        controls. Returns ``{policy: statistics}``. ``show_network`` opens a window with the
        live networks, as in ``RLHook.show_network``. ``cores`` above 1 (or "auto") plays
        several games at once; that needs ``MultiAgent.parallel(make_game)``.
        """
        if cores == "auto":
            cores = max(1, (os.cpu_count() or 2) - 1) if self._make_fn else 1
        if not isinstance(cores, (int, np.integer)) or cores < 1:
            raise RLHookError(f"[rlhook] cores must be a whole number above 0, or 'auto', got {cores!r}.")
        if cores > 1 and self._make_fn is None:
            raise RLHookError("[rlhook] To use cores > 1, create your game with MultiAgent.parallel(make_game) and put training inside `if __name__ == '__main__':`.")
        if steps < 1 or rounds < 1:
            raise RLHookError("[rlhook] steps and rounds must be above 0.")
        if show_network:
            self._open_network(show_network)
        early = [brain._stopped_early() for brain in self.brains.values()]
        try:
            if any(early):
                for brain in self.brains.values():
                    brain.stats = TrainingStats()
                next(iter(self.brains.values()))._never_began()
                return self.stats
            return self._train(steps, rounds, resume, save_every, callback, progress_bar, int(cores))
        finally:
            for brain in self.brains.values():
                brain._stop = False  # a stop only counts for one training

    def _train(self, steps, rounds, resume, save_every, callback, progress_bar, cores) -> Dict[str, TrainingStats]:
        self._build()
        if isinstance(resume, str) and resume != "grow":
            raise RLHookError(f"[rlhook] resume must be True, False or 'grow', got {resume!r}.")
        if resume == "grow":
            for brain in self.brains.values():
                if os.path.exists(zip_path(brain._brain_path())):
                    grow.grow(brain, brain._brain_path(), can_play=False)
        self._try_out(1)  # so mistakes in the game's functions show up right away
        venvs, chunk, plans = {}, 1, {}
        for name, brain in self.brains.items():  # look at every brain before changing any
            algo, reason = brain._choose(len(self.members(name)) * cores)
            brain._resumed = resume and os.path.exists(zip_path(brain._brain_path()))
            plans[name] = brain._check_resume(brain._brain_path(), algo, reason) if brain._resumed else (algo, reason)
        previous = {name: brain.model for name, brain in self.brains.items()}
        team = _Team(self._make_fn, cores) if cores > 1 else None
        try:
            return self._take_turns(steps, rounds, save_every, callback, progress_bar, cores, team, venvs, chunk, plans, previous)
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            raise RLHookError("[rlhook] a worker process crashed. Its own error is printed above. Try cores=1 to see the problem directly.") from exc
        finally:
            if team is not None:
                team.close()

    def _take_turns(self, steps, rounds, save_every, callback, progress_bar, cores, team, venvs, chunk, plans, previous) -> Dict[str, TrainingStats]:
        for name, brain in self.brains.items():
            venv = venvs[name] = _AgentsVecEnv(self, name) if team is None else _TeamVecEnv(self, name, team)
            algo, reason = plans[name]
            brain.algorithm_reason, brain.stats = reason, TrainingStats()
            device, path = brain._pick_device(algo), brain._brain_path()
            brain._say(f"Brain '{name}' controls {self.members(name)}: {algo.name.upper()}, because {reason}")
            if brain._resumed:
                brain.model = brain._load_file(path, env=venv, device=device)
                brain._resume_settings()
            else:
                brain.model = brain._new_model(algo, venv, device, steps, venv.num_envs, None)
            chunk = max(chunk, getattr(brain.model, "n_steps", 1) * venv.num_envs)
        if any(brain._stop for brain in self.brains.values()):  # while everything was being set up
            for name, brain in self.brains.items():
                brain.model = previous[name]
            brain._never_began()
            return self.stats
        turns = 1 if len(self.brains) == 1 else max(1, min(rounds, steps // chunk))
        try:
            for turn in range(turns):
                for name, brain in self.brains.items():
                    if team is not None and len(self.brains) > 1:
                        team.share({n: b for n, b in self.brains.items() if n != name})
                    path = brain._brain_path()
                    hook = HookCallback(brain, save_every=save_every or 0, envs=venvs[name].num_envs,
                                        checkpoint=lambda n, b=brain, p=path: b.save(checkpoint_path(p, n)))  # fmt: skip
                    brain.model._last_obs = None  # the game moved on while others trained
                    shown = [NetworkCallback(brain, brain._net, name, self.members(name)[0])] if brain._net is not None else []
                    extra = [] if callback is None else list(callback) if isinstance(callback, (list, tuple)) else [callback]
                    brain.model.learn(max(1, steps // turns), callback=CallbackList([hook, *shown, *extra]),
                                      reset_num_timesteps=turn == 0 and not brain._resumed, progress_bar=progress_bar)  # fmt: skip
                    if any(b._stop for b in self.brains.values()):
                        return self.stats
        except KeyboardInterrupt:
            print("\n[rlhook] Stopped early—saving progress...")
        finally:
            self.save()
        return self.stats

    def show_network(self, dots: Any = 12) -> None:
        """Open a window with every brain's network, side by side. It reacts to ``act``, ``watch`` and ``train``."""
        self._need_models()
        self._open_network(dots)
        for name, brain in self.brains.items():
            agent = self.members(name)[0]
            brain._net.update(brain, brain._pipe.encode(self.obs_fn(agent)) if brain.frame_stack == 1 else brain._peek(), panel=name, title=str(agent))
        brain._net.flush()

    def _open_network(self, dots: Any) -> None:
        first = next(iter(self.brains.values()))
        if first._net is None or first._net.closed:
            first._net = NetworkWindow(dots)
        for brain in self.brains.values():
            brain._net = first._net

    @property
    def stats(self) -> Dict[str, TrainingStats]:
        """Training statistics of every brain."""
        return {name: brain.stats for name, brain in self.brains.items()}

    def stop(self) -> None:
        """Stop training after the current step and save, or keep one that is just about to start from starting."""
        for brain in self.brains.values():
            brain.stop()

    def save(self) -> List[str]:
        """Save every brain. Returns the file names."""
        return [brain.save() for brain in self.brains.values() if brain.model is not None]

    def load(self) -> "MultiAgent":
        """Load every brain."""
        self._build()
        for brain in self.brains.values():
            brain.load()
        return self

    def _need_models(self) -> None:
        self._build()
        for brain in self.brains.values():
            brain._need_model()

    # -- using it -----------------------------------------------------------
    def act(self, deterministic: bool = True) -> Dict[str, Any]:
        """One decision per agent for the current state, without running anything."""
        self._need_models()
        out = {}
        for agent in self.agents:
            if self.alive.get(agent, True):
                raw = self._pick(agent, self._pipes[agent].push(self.obs_fn(agent)), deterministic)
                scheme = self.brains[self.policy_of[agent]]._scheme
                out[agent] = scheme.public(scheme.decode(raw))
        return out

    def _episodes(self, episodes: Optional[int], deterministic: bool, each: Optional[Callable] = None, fps: Optional[float] = None):
        self._need_models()
        played = 0
        while episodes is None or played < episodes:
            obs, over, cut = self.reset(), False, False
            while not (over or cut):
                start = time.perf_counter()
                _, _, over, cut = self._play({a: self._pick(a, obs[a], deterministic) for a in self.agents if self.alive[a]})
                obs = {a: self._pipes[a].push(self.obs_fn(a)) for a in self.agents if self.alive[a]}
                if each:
                    each()
                if fps:
                    time.sleep(max(0.0, 1.0 / fps - (time.perf_counter() - start)))
            played += 1
            yield dict(self.totals), self.length, self.parts

    def watch(self, render_fn: Optional[Callable] = None, episodes: Optional[int] = None, *, fps: Optional[float] = None, deterministic: bool = True, show_network: Any = False) -> None:
        """Watch the trained agents play. Ctrl+C stops. ``show_network`` opens the network window."""
        if show_network:
            self._open_network(show_network)
        try:
            for _ in self._episodes(episodes, deterministic, render_fn, fps):
                pass
        except KeyboardInterrupt:
            print("\n[rlhook] Stopped watching.")

    def evaluate(self, episodes: int = 10, deterministic: bool = True) -> Dict[str, EvalResult]:
        """Average reward per agent."""
        if episodes < 1:
            raise RLHookError("[rlhook] episodes must be at least 1.")
        games = list(self._episodes(episodes, deterministic))
        out = {}
        for a in self.agents:
            names = dict.fromkeys(name for g in games for name in g[2][a])
            parts = {name: sum(g[2][a].get(name, 0.0) for g in games) / episodes for name in names}
            out[a] = EvalResult([g[0][a] for g in games], [g[1] for g in games], parts)
        return out


class _AgentsVecEnv(VecEnv):
    """Shows one brain's agents to Stable-Baselines3 as parallel environments."""

    def __init__(self, game: MultiAgent, policy: str):
        self.game, self.mine = game, game.members(policy)
        self.others = [a for a in game.agents if a not in self.mine]
        brain = game.brains[policy]
        self._obs: Dict[str, Any] = {}
        super().__init__(len(self.mine), brain._observation_space, brain._action_space)

    def _stack(self, items: List[Any]) -> Any:
        if isinstance(items[0], dict):
            return {k: np.stack([i[k] for i in items]) for k in items[0]}
        return np.stack(items)

    def reset(self):
        self._obs = self.game.reset()
        self.reset_infos = [{} for _ in self.mine]
        return self._stack([self._obs[a] for a in self.mine])

    def step_async(self, actions) -> None:
        self._actions = actions

    def step_wait(self):
        game = self.game
        was = dict(game.alive)
        raw = dict(zip(self.mine, self._actions))
        raw.update({a: game._pick(a, self._obs[a], False) for a in self.others if was[a]})
        gained, finished, over, cut = game._play(raw)
        for a in game.agents:
            if was[a]:
                self._obs[a] = game._pipes[a].push(game.obs_fn(a))
        infos, dones = [], np.zeros(len(self.mine), bool)
        for i, a in enumerate(self.mine):
            info: Dict[str, Any] = {}
            # An agent that is out waits for the others; its steps are empty one-step episodes.
            dones[i] = over or cut or not game.alive[a]
            if dones[i]:
                info["terminal_observation"] = self._obs[a]
                info["TimeLimit.truncated"] = cut and was[a] and a not in finished
                if was[a]:
                    info["episode"] = {"r": game.totals[a], "l": game.length, "t": 0.0}
                    if game.parts[a]:
                        info["rlhook_components"] = dict(game.parts[a])
            infos.append(info)
        reward = np.array([gained[a] for a in self.mine], np.float32)
        if over or cut:
            self._obs = game.reset()
        return self._stack([self._obs[a] for a in self.mine]), reward, dones, infos

    def close(self) -> None:
        pass

    def get_attr(self, attr_name: str, indices=None) -> List[Any]:
        if attr_name == "action_masks" and self.game.legal_fn is not None:
            return [lambda a=a: self.game._mask(a) for a in self.mine]
        if attr_name == "render_mode":
            return [None] * self.num_envs
        raise AttributeError(attr_name)

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        raise NotImplementedError

    def env_method(self, method_name: str, *args: Any, indices=None, **kwargs: Any) -> List[Any]:
        if method_name == "action_masks":
            return [self.game._mask(a) for a in self.mine]
        raise AttributeError(method_name)

    def env_is_wrapped(self, wrapper_class, indices=None) -> List[bool]:
        return [False] * self.num_envs


# --------------------------------------------------------------------------
# Several games at once
# --------------------------------------------------------------------------
def _play_games(pipe: Any, packed: bytes) -> None:
    """A worker process: one whole game, seen through the eyes of whichever brain is learning."""
    import torch

    from .background import ignore_ctrl_c

    ignore_ctrl_c()  # the main process decides when to stop
    torch.set_num_threads(1)
    game = cloudpickle.loads(packed)()
    game._build()
    views = {name: _AgentsVecEnv(game, name) for name in game.brains}
    while True:
        try:
            what, policy, data = pipe.recv()
        except (EOFError, ConnectionResetError):
            return
        if what == "reset":
            pipe.send(views[policy].reset())
        elif what == "step":
            views[policy].step_async(data)
            pipe.send(views[policy].step_wait())
        elif what == "masks":
            pipe.send([game._mask(a) for a in views[policy].mine])
        elif what == "brains":
            for name, path in data.items():
                game.brains[name].model = game.brains[name]._load_file(path, device="cpu")
            pipe.send(True)
        else:
            return


class _Team:
    """The worker processes. All brains share them, since only one learns at a time."""

    def __init__(self, make: Any, cores: int):
        methods = multiprocessing.get_all_start_methods()
        ctx = multiprocessing.get_context("forkserver" if "forkserver" in methods else "spawn")
        packed = cloudpickle.dumps(make)
        self.pipes, self.processes = [], []
        for _ in range(cores):
            ours, theirs = ctx.Pipe()
            process = ctx.Process(target=_play_games, args=(theirs, packed), daemon=True)
            process.start()
            theirs.close()
            self.pipes.append(ours)
            self.processes.append(process)

    def ask(self, what: str, policy: str, data: Optional[List[Any]] = None) -> List[Any]:
        for i, pipe in enumerate(self.pipes):
            pipe.send((what, policy, data[i] if data is not None else None))
        return [pipe.recv() for pipe in self.pipes]

    def share(self, brains: Mapping[str, RLHook]) -> None:
        """Give every game the newest copy of the brains that aren't learning right now."""
        with tempfile.TemporaryDirectory(prefix="rlhook_") as folder:
            paths = {}
            for i, (name, brain) in enumerate(brains.items()):
                paths[name] = os.path.join(folder, f"brain_{i}")
                brain._save_file(paths[name])
            self.ask("brains", "", [paths] * len(self.pipes))

    def close(self) -> None:
        for pipe in self.pipes:
            try:
                pipe.send(("close", "", None))
            except (OSError, ValueError):
                pass
        for process in self.processes:
            process.join(5)
            if process.is_alive():
                process.terminate()


class _TeamVecEnv(_AgentsVecEnv):
    """One brain's agents in every worker's game."""

    def __init__(self, game: MultiAgent, policy: str, team: _Team):
        super().__init__(game, policy)
        self.team, self.policy = team, policy
        self.num_envs = len(self.mine) * len(team.pipes)

    def _join(self, parts: List[Any]) -> Any:
        if isinstance(parts[0], dict):
            return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        return np.concatenate(parts)

    def reset(self):
        self.reset_infos = [{} for _ in range(self.num_envs)]
        return self._join(self.team.ask("reset", self.policy))

    def step_wait(self):
        n = len(self.mine)
        out = self.team.ask("step", self.policy, [self._actions[i * n : (i + 1) * n] for i in range(len(self.team.pipes))])
        obs, reward, dones, infos = zip(*out)
        return self._join(list(obs)), np.concatenate(reward), np.concatenate(dones), [i for part in infos for i in part]

    def _masks(self) -> List[Any]:
        return [m for part in self.team.ask("masks", self.policy) for m in part]

    def get_attr(self, attr_name: str, indices=None) -> List[Any]:
        if attr_name == "action_masks" and self.game.legal_fn is not None:
            return [True] * self.num_envs  # only tested for being there
        return super().get_attr(attr_name, indices)

    def env_method(self, method_name: str, *args: Any, indices=None, **kwargs: Any) -> List[Any]:
        if method_name == "action_masks":
            return self._masks()
        raise AttributeError(method_name)
