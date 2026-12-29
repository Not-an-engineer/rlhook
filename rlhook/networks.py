"""Neural network pieces: automatic feature extraction and activations."""
from __future__ import annotations

from typing import Any, Dict, Type, Union

import torch
from gymnasium import spaces
from stable_baselines3.common.preprocessing import get_flattened_obs_dim
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

ACTIVATIONS: Dict[str, Type[nn.Module]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "elu": nn.ELU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "leaky_relu": nn.LeakyReLU,
}


def activation(value: Union[str, Type[nn.Module]]) -> Type[nn.Module]:
    """Turn ``"relu"`` (or a torch class) into a torch activation class."""
    if isinstance(value, str):
        try:
            return ACTIVATIONS[value.lower()]
        except KeyError:
            raise ValueError(f"[rlhook] unknown activation '{value}'. Choose from {sorted(ACTIVATIONS)}.") from None
    return value


class RunningNorm(nn.Module):
    """Rescales inputs to mean 0, spread 1. Statistics are saved inside the brain."""

    def __init__(self, shape):
        super().__init__()
        self.register_buffer("running_mean", torch.zeros(shape))
        self.register_buffer("running_var", torch.ones(shape))
        self.register_buffer("running_count", torch.tensor(0.0, dtype=torch.float64))

    @torch.no_grad()
    def update(self, batch: torch.Tensor) -> None:
        """Merge the statistics of ``batch`` (first dimension is samples)."""
        batch = batch.to(self.running_mean.device).float()
        n, m = batch.shape[0], self.running_count.item()
        mean, var = batch.mean(0), batch.var(0, unbiased=False)
        delta, all_ = mean - self.running_mean, m + n
        new_var = (self.running_var * m + var * n + delta**2 * (m * n / all_)) / all_
        self.running_mean += delta * (n / all_)
        self.running_var.copy_(new_var)
        self.running_count.fill_(all_)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.running_mean) / torch.sqrt(self.running_var + 1e-6)).clamp(-10, 10)


def make_cnn(space: spaces.Box, features: int) -> nn.Module:
    """A CNN sized to the input: the classic Atari network, or a small one below 36 pixels."""
    channels, h, w = space.shape
    if min(h, w) >= 36:
        body = nn.Sequential(
            nn.Conv2d(channels, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(),
        )  # fmt: skip
    else:
        pool = nn.MaxPool2d(2) if min(h, w) >= 16 else nn.Identity()
        body = nn.Sequential(
            nn.Conv2d(channels, 32, 3, 1, 1), nn.ReLU(), pool,
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.Flatten(),
        )  # fmt: skip
    with torch.no_grad():
        size = body(torch.zeros(1, channels, h, w)).shape[1]
    return nn.Sequential(body, nn.Linear(size, features), nn.ReLU())


class AutoExtractor(BaseFeaturesExtractor):
    """Images and grids go through CNNs, numbers go straight in, then all are joined."""

    def __init__(self, observation_space: spaces.Space, cnn_features: int = 256, normalize: bool = False):
        parts = observation_space.spaces if isinstance(observation_space, spaces.Dict) else {"_": observation_space}
        nets, sizes = {}, 0
        for key, space in parts.items():
            if len(space.shape) == 3:
                nets[key] = make_cnn(space, cnn_features)
                sizes += cnn_features
            else:
                size = get_flattened_obs_dim(space)
                nets[key] = nn.Sequential(nn.Flatten(), RunningNorm(size)) if normalize else nn.Flatten()
                sizes += size
        super().__init__(observation_space, sizes)
        # Module names can't contain dots, so store them by position.
        self.keys = list(nets)
        self.nets = nn.ModuleList(nets.values())
        self.is_dict = isinstance(observation_space, spaces.Dict)

    def forward(self, observations: Any) -> torch.Tensor:
        if not self.is_dict:
            return self.nets[0](observations)
        return torch.cat([net(observations[k]) for k, net in zip(self.keys, self.nets)], dim=1)

    def update_norms(self, observations: Any) -> None:
        """Feed raw observations to every RunningNorm."""
        for key, net in zip(self.keys, self.nets):
            if isinstance(net, nn.Sequential) and isinstance(net[-1], RunningNorm):
                x = observations[key] if self.is_dict else observations
                net[-1].update(torch.as_tensor(x).flatten(1))


__all__ = ["ACTIVATIONS", "AutoExtractor", "RunningNorm", "activation", "make_cnn"]
