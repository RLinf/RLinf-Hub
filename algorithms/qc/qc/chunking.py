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

"""Pure tensor helpers for preserving action-chunk episode boundaries."""

from __future__ import annotations

from typing import Any

import torch


def _gather_step(values: list[Any], indices: torch.Tensor) -> Any:
    """Gather one time-indexed value per batch row from nested observations."""
    first = values[0]
    if isinstance(first, dict):
        return {
            key: _gather_step([value[key] for value in values], indices)
            for key in first
        }
    if isinstance(first, torch.Tensor):
        stacked = torch.stack(values, dim=1)
        batch = torch.arange(stacked.shape[0], device=stacked.device)
        return stacked[batch, indices.to(stacked.device)]
    return first


def summarize_chunk(
    observations: list[Any],
    rewards: torch.Tensor,
    terminations: torch.Tensor,
    truncations: torch.Tensor,
) -> dict[str, Any]:
    """Mask post-boundary steps and return the first-boundary observation."""
    if rewards.ndim != 2 or not observations or len(observations) != rewards.shape[1]:
        raise ValueError("observations and rewards must contain the same chunk steps")
    if terminations.shape != rewards.shape or truncations.shape != rewards.shape:
        raise ValueError("boundary tensors must match rewards")

    boundaries = terminations | truncations
    seen_before = (
        torch.cat(
            [torch.zeros_like(boundaries[:, :1]), boundaries[:, :-1]], dim=1
        ).cumsum(dim=1)
        > 0
    )
    executed_mask = ~seen_before
    first_boundary = boundaries & executed_mask
    has_boundary = first_boundary.any(dim=1)
    first_index = first_boundary.to(torch.int64).argmax(dim=1)
    final_index = torch.where(
        has_boundary,
        first_index,
        torch.full_like(first_index, rewards.shape[1] - 1),
    )
    final_observation = _gather_step(observations, final_index)
    masked_rewards = rewards.masked_fill(~executed_mask, 0)

    folded_terminations = torch.zeros_like(terminations)
    folded_truncations = torch.zeros_like(truncations)
    folded_terminations[:, -1] = terminations.any(dim=1)
    folded_truncations[:, -1] = truncations.any(dim=1)
    return {
        "rewards": masked_rewards,
        "executed_mask": executed_mask,
        "terminations": folded_terminations,
        "truncations": folded_truncations,
        "final_observation": final_observation,
    }


def replace_batch_rows(current: Any, replacement: Any, mask: torch.Tensor) -> Any:
    """Replace selected batch rows in nested tensor info structures."""
    if isinstance(current, dict) and isinstance(replacement, dict):
        return {
            key: replace_batch_rows(current[key], replacement[key], mask)
            if key in current and key in replacement
            else current.get(key, replacement.get(key))
            for key in current.keys() | replacement.keys()
        }
    if isinstance(current, torch.Tensor) and isinstance(replacement, torch.Tensor):
        if current.ndim == 0 or replacement.shape != current.shape:
            return current
        expanded = mask.to(current.device).reshape(
            mask.shape[0], *((1,) * (current.ndim - 1))
        )
        return torch.where(expanded, replacement.to(current.device), current)
    return current


def mask_inactive_action(action: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """Zero policy commands after each environment reaches its first boundary."""
    if action.ndim < 2 or active.shape != action.shape[:1]:
        raise ValueError("active must match the action batch dimension")
    return action.masked_fill(
        ~active.to(action.device).reshape(active.shape[0], *((1,) * (action.ndim - 1))),
        0,
    )
