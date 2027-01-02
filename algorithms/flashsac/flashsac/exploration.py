# Copyright 2027 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Rollout exploration and entropy tuning for FlashSAC."""

import math
from typing import Protocol

import torch


class _Actor(Protocol):
    def get_mean_and_std(
        self, observations: torch.Tensor, training: bool
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


def truncated_zeta_cdf(mu: float = 2.0, max_n: int = 16) -> torch.Tensor:
    """Return the cumulative probabilities for noise durations 1 through max_n."""
    if max_n < 1:
        raise ValueError(f"Expected max_n >= 1, got {max_n}")
    if not math.isfinite(mu) or mu <= 0:
        raise ValueError(f"Expected a positive finite mu, got {mu}")
    weights = torch.arange(1, max_n + 1, dtype=torch.float32).pow(-mu)
    cdf = (weights / weights.sum()).cumsum(dim=0)
    cdf[-1] = 1.0
    return cdf


class RolloutSampler:
    """Keep rollout-local noise out of policy weight synchronization.

    Training rows must keep their environment order. Each row has independent
    noise, while one pair of scalar counters controls the duration for all rows.
    """

    def __init__(
        self,
        num_envs: int,
        action_dim: int,
        *,
        warmup_transitions: int = 100_000,
        mu: float = 2.0,
        max_n: int = 16,
        device: torch.device | None = None,
    ) -> None:
        if num_envs < 1 or action_dim < 1:
            raise ValueError(
                f"Expected positive num_envs and action_dim, got {num_envs}, {action_dim}"
            )
        if warmup_transitions < 0:
            raise ValueError(
                f"Expected nonnegative warmup_transitions, got {warmup_transitions}"
            )
        self.warmup_transitions = warmup_transitions
        self.cdf = truncated_zeta_cdf(mu, max_n).to(device=device)
        self.noise = self.cdf.new_zeros((num_envs, action_dim))
        self.cur_n = self.cdf.new_ones((), dtype=torch.int32)
        self.cur_count = torch.zeros_like(self.cur_n)

    def reset(self) -> None:
        """Discard cached exploration state after restarting the simulator."""
        self.noise.zero_()
        self.cur_count.zero_()
        self.cur_n.fill_(1)

    @torch.no_grad()
    def sample(
        self,
        actor: _Actor,
        observations: torch.Tensor,
        *,
        training: bool,
        env_steps: int,
    ) -> torch.Tensor:
        """Return one bounded action per observation.

        env_steps counts completed training transitions across environments.
        Evaluation always uses the current policy, even during random warmup.
        """
        num_envs, action_dim = self.noise.shape
        if observations.ndim != 2 or (training and observations.shape[0] != num_envs):
            raise ValueError(
                f"Expected observations [B, D] with B={num_envs} in training, got {observations.shape}"
            )
        if env_steps < 0:
            raise ValueError(f"Expected nonnegative env_steps, got {env_steps}")
        if training and env_steps < self.warmup_transitions:
            return torch.empty_like(self.noise).uniform_(-1, 1)

        # Both rollout modes use the actor's running normalization statistics.
        mean, std = actor.get_mean_and_std(observations, training=False)
        expected = (observations.shape[0], action_dim)
        if mean.shape != expected or std.shape != expected:
            raise ValueError(
                f"Expected mean and std {expected}, got {mean.shape} and {std.shape}"
            )
        if not training:
            return mean.tanh()

        # Draw both candidates on every step to preserve the reference RNG stream.
        refresh = (self.cur_count == 0) | (self.cur_count >= self.cur_n)
        candidate = torch.randn_like(mean)
        u = torch.rand((), device=self.cdf.device)
        duration = torch.searchsorted(self.cdf, u, right=True, out_int32=True) + 1
        self.noise.copy_(torch.where(refresh, candidate, self.noise))
        self.cur_n.copy_(torch.where(refresh, duration, self.cur_n))
        self.cur_count.copy_(torch.where(refresh, 1, self.cur_count + 1))
        return (mean + std * self.noise).tanh()


def target_entropy(action_dim: int, target_sigma: float = 0.15) -> float:
    """Compute the joint differential entropy of an isotropic Gaussian."""
    if action_dim < 1:
        raise ValueError(f"Expected positive action_dim, got {action_dim}")
    if not math.isfinite(target_sigma) or target_sigma <= 0:
        raise ValueError(f"Expected positive finite target_sigma, got {target_sigma}")
    return 0.5 * action_dim * math.log(2 * math.pi * math.e * target_sigma**2)


def temperature_loss(
    log_temp: torch.Tensor, entropy: torch.Tensor, target: float
) -> torch.Tensor:
    """Tune one exponential temperature using the actor's pre-update entropy."""
    if log_temp.numel() != 1:
        raise ValueError(f"Expected one log temperature, got {log_temp.shape}")
    return log_temp.reshape(()).exp() * (entropy.detach() - target).mean()
