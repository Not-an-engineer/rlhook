"""RLHook: plug-and-play reinforcement learning for Python games and simulations."""
from importlib.metadata import PackageNotFoundError, version

from .algorithms import ALGORITHMS, register_algorithm
from .core import RLHook
from .errors import (
    ActionError,
    IncompatibleAlgorithmError,
    ModelMismatchError,
    ObservationError,
    RewardError,
    RLHookError,
    RLHookWarning,
)
from .multiagent import MultiAgent
from .observations import Audio, Grid, Image, Numbers, Video
from .rewards import RewardReport, Shaping
from .training import EvalResult, TrainingStats

try:
    __version__ = version("rlhook")
except PackageNotFoundError:  # running from a source folder
    __version__ = "0+unknown"

EasyTrainer = RLHook

__all__ = [
    "ALGORITHMS", "ActionError", "Audio", "EasyTrainer", "EvalResult", "Grid", "Image", "IncompatibleAlgorithmError",
    "ModelMismatchError", "MultiAgent", "Numbers", "ObservationError", "RLHook", "RLHookError", "RLHookWarning",
    "RewardError", "RewardReport", "Shaping", "TrainingStats", "Video", "register_algorithm",
]  # fmt: skip
