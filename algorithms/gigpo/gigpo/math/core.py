# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Independent PyTorch implementation of fixed-source GiGPO numerics."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .contract import GiGPOBatch, GiGPOConfig, validate_batch
from .response_projection import project_turn_scalars


@dataclass(frozen=True)
class GiGPOOutput:
    """Float32 CPU advantages and ragged response rows in input order."""

    row_ids: tuple[str, ...]
    discounted_step_return: torch.Tensor
    episode_advantage: torch.Tensor
    step_advantage: torch.Tensor
    joint_advantage: torch.Tensor
    advantages: tuple[torch.Tensor, ...]
    returns: tuple[torch.Tensor, ...]


def _normalize(
    values: Sequence[torch.Tensor],
    mode: str,
    epsilon: float,
    singleton_is_zero: bool = False,
) -> torch.Tensor:
    """Normalize one ordered float32 group using PyTorch sample std."""
    group_values = torch.stack(tuple(values)).to(dtype=torch.float32, device="cpu")
    if group_values.numel() == 1:
        if singleton_is_zero:
            mean = group_values[0]
        else:
            # Official Episode singleton behavior: mean=0, std=1.
            mean = torch.tensor(0.0, dtype=torch.float32)
        std = torch.tensor(1.0, dtype=torch.float32)
    else:
        mean = torch.mean(group_values)
        std = torch.std(group_values, correction=1)
    if mode == "mean_norm":
        return group_values - mean
    return (group_values - mean) / (std + float(epsilon))


def compute_gigpo(batch: GiGPOBatch, config: GiGPOConfig) -> GiGPOOutput:
    """Compute source-first GiGPO advantages for a validated CPU batch.

    Returns:
        Turn-level statistics and response-masked rows in the input row order.
    """
    validate_batch(batch, config)
    row_count = len(batch.row_ids)
    # The group-local episode_id is never used alone as a trajectory identity.
    episodes = {}
    for index, (group_id, episode_id) in enumerate(
        zip(batch.prompt_group_id, batch.episode_id)
    ):
        episodes.setdefault((group_id, episode_id), []).append(index)

    discounted = torch.empty(row_count, dtype=torch.float32, device="cpu")
    gamma = float(config.gamma)
    for indices in episodes.values():
        ordered = sorted(indices, key=lambda index: int(batch.turn_index[index].item()))
        running = torch.tensor(0.0, dtype=torch.float64, device="cpu")
        for index in reversed(ordered):
            reward = batch.raw_step_reward[index].to(dtype=torch.float64)
            running = reward + gamma * running
            discounted[index] = running.to(dtype=torch.float32)

    episode_groups = {}
    anchor_groups = {}
    for index, (group_id, anchor_id) in enumerate(
        zip(batch.prompt_group_id, batch.anchor_state_id.tolist())
    ):
        episode_groups.setdefault(group_id, []).append(index)
        anchor_groups.setdefault((group_id, int(anchor_id)), []).append(index)

    episode_advantage = torch.empty(row_count, dtype=torch.float32)
    for group_id, indices in episode_groups.items():
        normalized = _normalize(
            [batch.episode_outcome[index] for index in indices],
            config.normalization_mode,
            config.epsilon,
            singleton_is_zero=False,
        )
        episode_advantage[indices] = normalized

    step_advantage = torch.empty(row_count, dtype=torch.float32)
    for indices in anchor_groups.values():
        normalized = _normalize(
            [discounted[index] for index in indices],
            config.normalization_mode,
            config.epsilon,
            singleton_is_zero=True,
        )
        step_advantage[indices] = normalized

    joint = episode_advantage + float(config.step_advantage_weight) * step_advantage
    if not torch.isfinite(discounted).all().item():
        raise ValueError("discounted_step_return contains NaN or Inf")
    if not torch.isfinite(joint).all().item():
        raise ValueError("joint_advantage contains NaN or Inf")
    advantages = project_turn_scalars(joint, batch.response_masks, batch.row_lengths)
    returns = tuple(row.clone() for row in advantages)
    return GiGPOOutput(
        row_ids=batch.row_ids,
        discounted_step_return=discounted,
        episode_advantage=episode_advantage,
        step_advantage=step_advantage,
        joint_advantage=joint,
        advantages=advantages,
        returns=returns,
    )
