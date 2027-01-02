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

"""Running return statistics for FlashSAC's replay-time reward scaling."""

import math

import torch
from torch import nn


class RunningMeanStd(nn.Module):
    """Merge batches of scalar returns using the parallel variance formula."""

    def __init__(self, device: torch.device | None = None) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, device=device, dtype=torch.float32))
        self.register_buffer("var", torch.ones_like(self.mean))
        self.register_buffer("count", self.mean.new_zeros(()))

    @torch.no_grad()
    def update(self, samples: torch.Tensor) -> None:
        """Merge one nonempty vector of per-environment returns."""
        if samples.ndim != 1 or samples.numel() == 0:
            raise ValueError(f"Expected nonempty samples [N], got {samples.shape}")
        samples = samples.float()
        size = samples.numel()
        total = self.count + size
        weight = size / total
        delta = samples.mean() - self.mean
        # FlashSAC adds epsilon to the old variance weight, not to the count.
        within = self.var * (self.count + 1e-4) + samples.var(unbiased=False) * size
        between = delta.square() * self.count * weight
        self.mean.add_(delta * weight)
        self.var.copy_((within + between) / total)
        self.count.copy_(total)


class RewardNormalizer(nn.Module):
    """Track returns at collection time and scale replay samples on demand.

    Keep this state on the training worker, separate from policy weights. Save
    its state_dict alongside the optimizers so replay keeps a consistent scale.
    """

    def __init__(
        self,
        num_envs: int,
        gamma: float,
        max_return: float = 5.0,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if num_envs < 1:
            raise ValueError(f"Expected num_envs >= 1, got {num_envs}")
        if not 0 <= gamma <= 1:
            raise ValueError(f"Expected gamma in [0, 1], got {gamma}")
        if not math.isfinite(max_return) or max_return <= 0:
            raise ValueError(f"Expected finite max_return > 0, got {max_return}")
        self.gamma = gamma
        self.max_return = max_return
        self.rms = RunningMeanStd(device=device)
        self.register_buffer("returns", self.rms.mean.new_zeros(num_envs))
        self.register_buffer("max_abs_return", self.rms.mean.new_zeros(1))

    @torch.no_grad()
    def update(
        self,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
    ) -> None:
        """Process fresh transitions in time order, with stable environment columns.

        Each input has shape [T, num_envs] or [num_envs] for a single step.
        Call once per rollout, including warmup, and never on replay samples.
        """
        n = self.returns.numel()
        if rewards.ndim not in (1, 2) or rewards.shape[-1] != n or not rewards.numel():
            raise ValueError(
                f"Expected nonempty rewards [{n}] or [T, {n}], got {rewards.shape}"
            )
        if terminated.shape != rewards.shape or truncated.shape != rewards.shape:
            raise ValueError(
                f"Expected terminated and truncated of shape {rewards.shape}, "
                f"got {terminated.shape} and {truncated.shape}"
            )

        done = torch.logical_or(terminated, truncated).reshape(-1, n)
        for reward, boundary in zip(rewards.float().reshape(-1, n), done, strict=True):
            # The reference discards history before adding the boundary reward.
            self.returns.copy_(self.gamma * (~boundary).float() * self.returns + reward)
            self.max_abs_return.copy_(
                torch.maximum(self.max_abs_return, self.returns.abs().max())
            )
            self.rms.update(self.returns)

    @property
    def scale(self) -> torch.Tensor:
        """Return the current divisor shared by replay sampling and logging."""
        std = torch.sqrt(self.rms.var + 1e-8)
        return torch.maximum(std, self.max_abs_return / self.max_return)

    def normalize_rewards(self, rewards: torch.Tensor) -> torch.Tensor:
        """Scale rewards without modifying the replay buffer or its statistics."""
        return rewards / self.scale

    def reset_returns(self) -> None:
        """Clear only episode-local history after restarting the simulator."""
        self.returns.zero_()
