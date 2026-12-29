"""Exceptions and warnings raised by RLHook."""


class RLHookError(Exception):
    """Base class for every RLHook error."""


class ObservationError(RLHookError, ValueError):
    """An observation has an unsupported type, shape or value."""


class ActionError(RLHookError, ValueError):
    """Actions or controls are missing, duplicated or invalid."""


class RewardError(RLHookError, ValueError):
    """The reward function returned something that is not a usable number."""


class IncompatibleAlgorithmError(RLHookError, ValueError):
    """The chosen algorithm cannot work with these actions or options."""


class ModelMismatchError(RLHookError, ValueError):
    """A saved brain does not match the current observations or actions."""


class RLHookWarning(UserWarning):
    """Something will run, but probably not the way you want."""
