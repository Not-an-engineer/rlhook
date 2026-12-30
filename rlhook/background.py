"""Training in the background, in its own process, while the game stays open.

The two processes only share small files and two flags. Nothing is ever sent through a
pipe, because a pipe that nobody reads fills up and freezes the program writing to it.
"""
from __future__ import annotations

import atexit
import contextlib
import json
import multiprocessing
import os
import sys
import threading
import time
import traceback
import uuid
from typing import Any, Dict, List, Optional

import cloudpickle
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .errors import RLHookError
from .training import zip_path

ENDLESS = 10**9  # "train until I say stop"
_QUIET = {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy", "PYGAME_HIDE_SUPPORT_PROMPT": "1", "PYTHONUNBUFFERED": "1"}
_TAKEN = 75  # exit code: another process is training this brain
_LIVE = ("waiting", "starting", "training", "paused", "saving")


# --------------------------------------------------------------------------
# The files both sides read
# --------------------------------------------------------------------------
def _replace(part: str, path: str) -> bool:
    for attempt in range(10):
        try:
            os.replace(part, path)
            return True
        except PermissionError:  # Windows: the other process is reading it right now
            time.sleep(0.02 * (attempt + 1))
        except OSError:
            return False
    return False


def _write(path: str, data: Dict[str, Any]) -> None:
    part = f"{path}.{os.getpid()}.part"
    with contextlib.suppress(OSError):
        with open(part, "w", encoding="utf-8") as f:
            json.dump(data, f)
        _replace(part, path)


def _read(path: str) -> Dict[str, Any]:
    try:
        with open(path, "rb") as f:
            out = json.loads(f.read())
        return out if isinstance(out, dict) else {}
    except (OSError, ValueError):
        return {}


def _rows(data: bytes) -> List[Dict[str, Any]]:
    """Every readable line; a line cut short by a crash is skipped."""
    out = []
    for line in data.split(b"\n"):
        with contextlib.suppress(ValueError):
            row = json.loads(line)
            if isinstance(row, dict) and "step" in row:
                out.append(row)
    return out


def _busy(status: Dict[str, Any]) -> bool:
    return status.get("state") in _LIVE and abs(time.time() - status.get("updated", 0)) < 10


# --------------------------------------------------------------------------
# What the game sees
# --------------------------------------------------------------------------
class RunStats:
    """Progress of a background training, across every session of this brain."""

    def __init__(self) -> None:
        self.state = "starting"
        self.error: Optional[str] = None
        self.total_steps = 0
        self.steps_per_second = 0.0
        #: One row per second or so, only when episodes ended: ``step``, ``episodes``, ``reward``
        #: (average), ``best``, ``length``, ``wins`` and so on for named reward parts.
        self.history: List[Dict[str, Any]] = []

    @property
    def episodes(self) -> int:
        """Episodes finished, including earlier sessions."""
        return int(sum(r["episodes"] for r in self.history))

    @property
    def best_reward(self) -> float:
        return max((r["best"] for r in self.history), default=float("nan"))

    def _recent(self, key: str, last: int) -> float:
        total, count = 0.0, 0
        for row in reversed(self.history):
            total, count = total + row[key] * row["episodes"], count + row["episodes"]
            if count >= last:
                break
        return total / count if count else float("nan")

    def mean_reward(self, last: int = 100) -> float:
        """Average episode reward over about the ``last`` episodes."""
        return self._recent("reward", last)

    def mean_length(self, last: int = 100) -> float:
        """Average episode length over about the ``last`` episodes."""
        return self._recent("length", last)

    def __str__(self) -> str:
        if not self.history:
            return f"{self.state}: {self.total_steps:,} steps"
        return (f"{self.state}: {self.total_steps:,} steps ({self.steps_per_second:,.0f}/s), {self.episodes:,} episodes, "
                f"last-100 average reward {self.mean_reward():.3g}, best {self.best_reward:.3g}")  # fmt: skip

    __repr__ = __str__


class TrainingRun:
    """A training going on in the background. Made by ``ai.start_training()``."""

    def __init__(self, ai: Any, steps: Optional[int], cores: Any, resume: Any, save_seconds: float, options: Dict[str, Any]):
        if multiprocessing.parent_process() is not None:
            raise RLHookError("[rlhook] start_training() was called again by a training process. Put the code that opens your game "
                              "inside `if __name__ == '__main__':`, so that training can import your file without starting the game.")  # fmt: skip
        self._ai, self.id = ai, uuid.uuid4().hex[:12]
        self.folder = os.path.abspath(f"{ai._base_path()}_training")
        os.makedirs(self.folder, exist_ok=True)
        self._status = os.path.join(self.folder, "status.json")
        self._history = os.path.join(self.folder, "history.jsonl")
        self._offset, self._session, self._seen, self._looked = 0, "", {}, 0.0
        self._stats = RunStats()
        if resume:
            self._catch_up("")
        job = {"make": ai._make_fn, "settings": ai._for_trainer(), "steps": steps, "cores": cores, "resume": resume,
               "save_seconds": save_seconds, "options": options, "folder": self.folder, "id": self.id, "cwd": os.getcwd()}  # fmt: skip
        try:
            packed = cloudpickle.dumps(job)
        except Exception as exc:
            raise RLHookError(f"[rlhook] the function that builds your game can't be sent to the training process: {exc}. "
                              "Build windows, files and other live objects inside that function, or outside of the training part of your game.") from exc  # fmt: skip
        ctx = multiprocessing.get_context("spawn")
        self._stop, self._pause = ctx.Event(), ctx.Event()
        self._process = ctx.Process(target=_trainer, args=(packed, self._stop, self._pause), name="rlhook-trainer")
        before = {k: os.environ.get(k) for k in _QUIET}
        os.environ.update(_QUIET)  # the trainer imports your file too, and must not open a window or play sounds
        try:
            self._process.start()
        finally:
            for key, value in before.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        # Runs before multiprocessing's own exit handler, which would wait for the trainer forever.
        atexit.register(self._at_exit)

    # -- looking ------------------------------------------------------------
    @property
    def running(self) -> bool:
        """True until the training process has saved and closed."""
        return self._process.is_alive()

    def _catch_up(self, session: str) -> None:
        """Read the history lines that were added since last time."""
        if session != self._session:  # the trainer rewrote the file when it started
            self._session, self._offset, self._stats.history = session, 0, []
        try:
            with open(self._history, "rb") as f:
                f.seek(self._offset)
                new = f.read()
        except OSError:
            return
        new = new[: new.rfind(b"\n") + 1]  # leave a half-written line for next time
        self._offset += len(new)
        self._stats.history += _rows(new)

    @property
    def stats(self) -> RunStats:
        """Live progress: ``print(run.stats)``, ``run.stats.mean_reward()``, ``run.stats.history``..."""
        now, alive = time.monotonic(), self.running
        if alive and now - self._looked < 0.2:
            return self._stats
        self._looked = now
        status, out = _read(self._status), self._stats
        if status.get("run") == self.id:
            self._seen = status
            out.state, out.error = status["state"], status.get("error")
            out.steps_per_second = status.get("speed", 0.0)
            if status.get("ready"):
                out.total_steps = status["steps"]
                self._catch_up(self.id)
        elif self._stats.history:
            out.total_steps = int(self._stats.history[-1]["step"])
        if not alive and out.state in _LIVE and self._process.exitcode == 0:
            out.state = "stopped"  # ended well, but a next training already took over the status file
        elif not alive and out.state in _LIVE:
            code = self._process.exitcode
            out.state = "failed"
            out.error = "another program is already training this brain. Close it first, or use another model_path." if code == _TAKEN else f"the training process ended without a word (exit code {code}). See {os.path.join(self.folder, 'log.txt')}"
        if not alive:
            out.steps_per_second = 0.0
        return out

    # -- steering -----------------------------------------------------------
    def pause(self) -> None:
        """Pause training, for example while the game needs the whole computer."""
        self._pause.set()

    def unpause(self) -> None:
        """Continue after ``pause()``."""
        self._pause.clear()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Wait until training ends by itself. Returns False if it's still going after ``timeout`` seconds."""
        self._process.join(timeout)
        return not self.running

    def stop(self, wait: bool = True, timeout: float = 60.0) -> RunStats:
        """Save the brain, end training, and load that brain into the AI. Returns the final stats.

        With ``wait=False`` it returns right away, and ``running`` turns False once it's saved.
        """
        self._stop.set()
        if wait:
            self._process.join(timeout)
            if self.running:  # the game itself hangs in there; the last regular save still counts
                self._process.terminate()
                self._process.join(5)
            self._ai.refresh(wait=True)
        self._looked = 0.0
        return self.stats

    def _at_exit(self) -> None:
        self._stop.set()
        self._process.join(30)
        if self._process.is_alive():
            self._process.terminate()

    def __enter__(self) -> "TrainingRun":
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

    def __repr__(self) -> str:
        return f"<TrainingRun {self.stats}>"


# --------------------------------------------------------------------------
# Loading new brains without a hitch in the game
# --------------------------------------------------------------------------
class Refresher:
    """Notices a newer brain file and loads it on another thread."""

    def __init__(self, load: Any, path: str):
        self.load, self.path = load, zip_path(path)
        self.mark = self.look()  # the file that is already in use
        self.checked = 0.0
        self.thread: Optional[threading.Thread] = None
        self.found: Any = None

    def look(self) -> Any:
        try:
            info = os.stat(self.path)
            return info.st_mtime_ns, info.st_size
        except OSError:
            return None

    def _work(self, mark: Any) -> None:
        try:
            self.found = (mark, self.load(), None)
        except (OSError, EOFError):  # being replaced right now; try again later
            self.found = None
        except Exception as exc:
            self.found = (mark, None, exc)

    def poll(self, wait: bool = False) -> Any:
        """A newly loaded model, or None."""
        if self.thread is None and (wait or time.monotonic() - self.checked > 0.25):
            self.checked = time.monotonic()
            mark = self.look()
            if mark is not None and mark != self.mark:
                self.found = None
                self.thread = threading.Thread(target=self._work, args=(mark,), daemon=True)
                self.thread.start()
        if self.thread is None:
            return None
        if wait:
            self.thread.join()
        if self.thread.is_alive():
            return None
        self.thread, found = None, self.found
        if found is None:
            return self.poll(True) if wait and self.look() not in (None, self.mark) else None
        self.mark, model, error = found
        if error is not None:
            raise error
        return model


# --------------------------------------------------------------------------
# The training process
# --------------------------------------------------------------------------
def _be_polite() -> None:
    """Let the game go first when the computer is busy. Worker processes inherit this."""
    with contextlib.suppress(Exception):
        if os.name == "nt":
            import ctypes

            kernel = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000)  # below normal
        else:
            os.nice(5)


def ignore_ctrl_c() -> None:
    """Ctrl+C reaches every process of a program. Only the game should react."""
    import signal

    with contextlib.suppress(ValueError):  # not the main thread
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def _on_window_close(stop: Any, finished: threading.Event) -> Any:
    """Windows ends every program in a closed console window after 5 seconds. Use them to save."""
    if os.name != "nt":
        return None
    try:
        import ctypes

        @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)  # type: ignore[attr-defined]
        def handler(event: int) -> int:
            if event < 2:  # Ctrl+C, Ctrl+Break: the game's business
                return 1
            stop()
            finished.wait(4.5)
            return 1

        ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, 1)  # type: ignore[attr-defined]
        return handler  # must stay referenced
    except Exception:
        return None


class _Reporter(BaseCallback):
    """Runs inside training: saves every few seconds and writes down the results."""

    def __init__(self, hook: Any, job: Dict[str, Any], status: Dict[str, Any], send: Any):
        super().__init__()
        self.hook, self.job, self.status, self.send = hook, job, status, send
        self.path = os.path.join(job["folder"], "history.jsonl")
        self.saved = self.told = 0.0
        self.count: Dict[int, int] = {}

    def _on_training_start(self) -> None:
        if self.status.get("ready"):
            return
        rows = []
        if self.job["resume"]:  # steps after the last save were lost, so their results go too
            with contextlib.suppress(OSError), open(self.path, "rb") as f:
                rows = [r for r in _rows(f.read()) if r["step"] <= self.num_timesteps]
        part = f"{self.path}.part"
        with open(part, "wb") as f:
            f.write(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
        if not _replace(part, self.path):
            raise RLHookError(f"[rlhook] can't write to {self.path}. Is it open in another program?")
        self.status["mark"] = (time.monotonic(), self.num_timesteps)
        self.send(state="training", steps=self.num_timesteps, ready=True)

    def _save(self) -> None:
        for side in self.hook._both():
            if side.model is not None:
                side._save_file(side._brain_path())
        self.saved = time.monotonic()

    def _write_down(self) -> None:
        stats = self.hook.stats  # player 0's, with two brains
        done, self.count = self.count.get(id(stats), 0), {id(stats): stats.episodes}
        rewards, lengths = stats.rewards[done:], stats.lengths[done:]
        if not rewards:
            return
        row = {"step": stats.steps[-1], "episodes": len(rewards), "reward": float(np.mean(rewards)), "best": max(rewards),
               "length": float(np.mean(lengths)), "time": round(time.time())}  # fmt: skip
        parts: Dict[str, float] = {}
        for episode in stats.components[done:]:
            for name, value in episode.items():
                parts[name] = parts.get(name, 0.0) + value / len(rewards)
        if parts:
            row["components"] = parts
        with contextlib.suppress(OSError), open(self.path, "ab") as f:  # one write, so readers never see half a line for long
            f.write(json.dumps(row).encode() + b"\n")

    def _on_step(self) -> bool:
        now = time.monotonic()
        if now - self.told >= 1.0:
            self.told = now
            self._write_down()
            then, steps = self.status["mark"]
            if now - then >= 5:
                self.status["speed"] = (self.num_timesteps - steps) / (now - then)
                self.status["mark"] = (now, self.num_timesteps)
            self.status["steps"] = self.num_timesteps
        if now - self.saved >= self.job["save_seconds"]:
            self._save()
        return True

    def _on_training_end(self) -> None:
        self._write_down()
        self.status["steps"] = self.num_timesteps


def _trainer(packed: bytes, stop: Any, pause: Any) -> None:
    """The whole life of the training process."""
    ignore_ctrl_c()
    _be_polite()
    job = cloudpickle.loads(packed)
    os.chdir(job["cwd"])
    folder, parent = job["folder"], multiprocessing.parent_process()
    path = os.path.join(folder, "status.json")
    status: Dict[str, Any] = {"run": job["id"], "pid": os.getpid(), "state": "waiting", "steps": 0, "speed": 0.0}
    lock, finished = threading.Lock(), threading.Event()
    hook: Any = None

    def send(**changes: Any) -> None:
        with lock:
            status.update(changes)
            _write(path, {k: v for k, v in status.items() if k != "mark"} | {"updated": time.time()})

    def wanted() -> bool:
        return not stop.is_set() and (parent is None or parent.is_alive())

    # The game may have been closed and opened again while the last training was still saving.
    until = time.monotonic() + 45
    other = _read(path)
    while _busy(other) and wanted():
        if time.monotonic() > until:  # someone else really is training this brain
            os._exit(_TAKEN)
        time.sleep(0.3)
        other = _read(path)
    send()

    log = open(os.path.join(folder, "log.txt"), "w", encoding="utf-8", errors="replace", buffering=1)
    sys.stdout = sys.stderr = log
    print(f"Training started {time.ctime()}, Python {sys.version.split()[0]}, process {os.getpid()}")

    def watch() -> None:
        asked = 0.0
        while not finished.wait(0.25):
            if not wanted():
                asked = asked or time.monotonic()
                if hook is not None:
                    hook.stop()
                if time.monotonic() - asked > 120:  # the game's own code hangs
                    send(state="stopped")
                    os._exit(1)
            if hook is not None and (hook._paused != pause.is_set()) and hook.model is not None:
                (hook.pause if pause.is_set() else hook.unpause)()
            if time.time() - told[0] >= 1:
                told[0] = time.time()
                live = "saving" if asked else "paused" if pause.is_set() and status.get("ready") else "training" if status.get("ready") else "starting"
                send(state=live)

    told = [0.0]
    threading.Thread(target=watch, daemon=True).start()
    keep = _on_window_close(stop.set, finished)
    end: Dict[str, Any] = {"state": "stopped", "error": None}
    try:
        for name in os.listdir(folder):  # left behind by a crash in the middle of a write
            if name.endswith(".part") and not name.startswith("status"):
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(folder, name))
        import torch

        from .core import RLHook

        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        made = RLHook.parallel(job["make"])
        made._apply_trainer(job["settings"])
        reporter = _Reporter(made, job, status, send)
        options = dict(job["options"])
        given = options.pop("callback", None)
        extra = [] if given is None else list(given) if isinstance(given, (list, tuple)) else [given]
        hook = made
        hook.train(steps=job["steps"] or ENDLESS, cores=job["cores"], resume=job["resume"], callback=[reporter, *extra], **options)
        if job["steps"] and wanted():
            end["state"] = "finished"
    except BaseException as exc:
        if wanted() or not isinstance(exc, (RLHookError, EOFError, ConnectionError)):
            traceback.print_exc()
            end = {"state": "failed", "error": str(exc) or type(exc).__name__}
        # Otherwise: workers that ended a moment before the trainer, while closing. The brain is saved.
    finally:
        finished.set()
        time.sleep(0.05)
        send(**end)
        print(f"Training {end['state']} {time.ctime()}")
        log.flush()
    del keep
    if end["state"] == "failed":
        raise SystemExit(1)

