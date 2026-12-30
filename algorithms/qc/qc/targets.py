# Copyright 2026 The RLinf Authors.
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

"""Q-Chunking Bellman target utilities."""

from __future__ import annotations

import torch


def chunked_td_target(
    rewards: torch.Tensor,
    terminations: torch.Tensor,
    truncations: torch.Tensor,
    bootstrap: torch.Tensor,
    gamma: float | torch.Tensor,
    executed_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute a discounted chunk target with termination-aware bootstrap.

    Rewards through the first boundary are included. Rewards after that
    boundary are ignored. Natural termination masks bootstrap. Truncation keeps
    bootstrap with a discount based on the executed primitive-step count. The
    environment adapter may fold a boundary flag into the last chunk slot, so
    ``executed_mask`` controls reward and discount length while boundary flags
    retain their folded terminal meaning.
    """
    if rewards.ndim != 2:
        raise ValueError("rewards must have shape [batch, chunk]")
    if terminations.shape != rewards.shape or truncations.shape != rewards.shape:
        raise ValueError("boundary tensors must match rewards")
    if bootstrap.ndim != 1 or bootstrap.shape[0] != rewards.shape[0]:
        raise ValueError("bootstrap must have shape [batch]")

    batch_size, chunk_len = rewards.shape
    gamma_tensor = torch.as_tensor(gamma, dtype=rewards.dtype, device=rewards.device)
    if gamma_tensor.ndim == 0:
        gamma_per_sample = gamma_tensor.expand(batch_size)
    elif gamma_tensor.shape == (batch_size,):
        gamma_per_sample = gamma_tensor
    else:
        raise ValueError("gamma must be a scalar or have shape [batch]")
    if (
        not torch.isfinite(gamma_per_sample).all()
        or ((gamma_per_sample < 0) | (gamma_per_sample > 1)).any()
    ):
        raise ValueError("gamma values must be finite and in [0, 1]")

    boundaries = terminations | truncations
    if executed_mask is None:
        seen_before = (
            torch.cat(
                [torch.zeros_like(boundaries[:, :1]), boundaries[:, :-1]], dim=1
            ).cumsum(dim=1)
            > 0
        )
        executed = ~seen_before
    else:
        if executed_mask.shape != rewards.shape or executed_mask.dtype != torch.bool:
            raise ValueError("executed_mask must be a bool tensor matching rewards")
        executed = executed_mask
        if ((~executed[:, :-1]) & executed[:, 1:]).any():
            raise ValueError("executed_mask must be a contiguous prefix")

    steps = torch.arange(chunk_len, dtype=rewards.dtype, device=rewards.device)
    discounts = gamma_per_sample.unsqueeze(1).pow(steps.unsqueeze(0))
    discounted_rewards = (rewards * executed * discounts).sum(dim=1)
    executed_steps = executed.sum(dim=1)
    natural_terminal = terminations.any(dim=1)
    bootstrap_discount = gamma_per_sample.pow(executed_steps)
    return discounted_rewards + bootstrap_discount * bootstrap * ~natural_terminal
