# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Input and configuration contract for the GiGPO math core."""

import math
from dataclasses import dataclass

import torch


class ContractError(ValueError):
    """Raised when a batch is not safe to pass to the GiGPO math core."""


@dataclass(frozen=True)
class EpisodeManifest:
    """Completeness record for one prompt-group-local episode."""

    prompt_group_id: int
    episode_id: int
    expected_turn_count: int
    terminal_observed: bool
    status: str = "complete"


@dataclass(frozen=True)
class PromptGroupManifest:
    """Expected episode membership for one closed prompt group."""

    prompt_group_id: int
    expected_episode_ids: tuple[int, ...]
    closed: bool = True


@dataclass(frozen=True)
class GiGPOBatch:
    """CPU turn rows and manifests accepted by the math core."""

    row_ids: tuple[str, ...]
    episode_outcome: torch.Tensor
    raw_step_reward: torch.Tensor
    prompt_group_id: tuple[int, ...]
    episode_id: tuple[int, ...]
    turn_index: torch.Tensor
    anchor_state_id: torch.Tensor
    response_masks: tuple[torch.Tensor, ...]
    row_lengths: tuple[int, ...]
    episode_manifests: tuple[EpisodeManifest, ...]
    prompt_group_manifests: tuple[PromptGroupManifest, ...]


@dataclass(frozen=True)
class GiGPOConfig:
    """Source-first GiGPO math parameters."""

    gamma: float = 1.0
    normalization_mode: str = "mean_norm"
    epsilon: float = 1e-6
    step_advantage_weight: float = 1.0


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def validate_config(config: GiGPOConfig) -> None:
    """Validate source-compatible discounting and normalization parameters."""
    _require(isinstance(config, GiGPOConfig), "config must be GiGPOConfig")
    for name in ("gamma", "epsilon", "step_advantage_weight"):
        value = getattr(config, name)
        _require(
            isinstance(value, (int, float)) and not isinstance(value, bool),
            f"{name} must be a numeric scalar",
        )
        _require(math.isfinite(float(value)), f"{name} must be finite")
    # The source code computes gamma=0, though the paper states gamma in (0,1].
    _require(
        0.0 <= float(config.gamma) <= 1.0,
        "gamma must be in [0, 1] for this source-compatible prototype",
    )
    _require(
        config.normalization_mode in ("mean_norm", "mean_std_norm"),
        "normalization_mode must be 'mean_norm' or 'mean_std_norm'",
    )
    if config.normalization_mode == "mean_std_norm":
        _require(float(config.epsilon) > 0.0, "epsilon must be > 0 for mean_std_norm")
    else:
        _require(float(config.epsilon) >= 0.0, "epsilon must be >= 0 for mean_norm")
    # Equation (8) defines omega >= 0. The fixed Python function does not
    # validate this; enforcing the paper's domain is an adapter policy.
    _require(
        float(config.step_advantage_weight) >= 0.0, "step_advantage_weight must be >= 0"
    )


def _check_scalar_tensor(
    name: str, value: object, dtype: torch.dtype, size: int
) -> None:
    _require(torch.is_tensor(value), f"{name} must be a torch.Tensor")
    _require(value.dtype == dtype, f"{name} must have dtype {dtype}, got {value.dtype}")
    _require(value.device.type == "cpu", f"{name} must be on CPU")
    _require(
        value.dim() == 1 and value.numel() == size,
        f"{name} must have shape [{size}], got {tuple(value.shape)}",
    )


def validate_batch(batch: GiGPOBatch, config: GiGPOConfig) -> bool:
    """Validate CPU tensor shapes, row alignment, and complete manifests.

    Returns:
        True when every row and manifest satisfies the math-core contract.
    """
    validate_config(config)
    _require(isinstance(batch, GiGPOBatch), "batch must be GiGPOBatch")
    for field_name in (
        "row_ids",
        "episode_outcome",
        "raw_step_reward",
        "prompt_group_id",
        "episode_id",
        "turn_index",
        "anchor_state_id",
        "response_masks",
        "row_lengths",
        "episode_manifests",
        "prompt_group_manifests",
    ):
        _require(
            getattr(batch, field_name, None) is not None, f"{field_name} is required"
        )
    bsz = len(batch.row_ids)
    _require(
        all(isinstance(row_id, str) and row_id for row_id in batch.row_ids),
        "row_id values must be non-empty strings",
    )
    _require(len(set(batch.row_ids)) == bsz, "duplicate row_id")

    _check_scalar_tensor("episode_outcome", batch.episode_outcome, torch.float32, bsz)
    _check_scalar_tensor("raw_step_reward", batch.raw_step_reward, torch.float32, bsz)
    _check_scalar_tensor("turn_index", batch.turn_index, torch.int64, bsz)
    _check_scalar_tensor("anchor_state_id", batch.anchor_state_id, torch.int64, bsz)
    _require(
        torch.isfinite(batch.episode_outcome).all().item(),
        "episode_outcome contains NaN or Inf",
    )
    _require(
        torch.isfinite(batch.raw_step_reward).all().item(),
        "raw_step_reward contains NaN or Inf",
    )

    for name, values in (
        ("prompt_group_id", batch.prompt_group_id),
        ("episode_id", batch.episode_id),
    ):
        _require(len(values) == bsz, f"{name} must have length B")
        _require(
            all(type(value) is int for value in values),
            f"{name} values must be integers",
        )
    _require(len(batch.row_lengths) == bsz, "row_lengths must have length B")
    _require(len(batch.response_masks) == bsz, "response_masks must have length B")

    rows_by_episode: dict[tuple[int, int], list[int]] = {}
    observed_group_ids: set[int] = set()
    for row_idx, (row_id, group_id, episode_id) in enumerate(
        zip(batch.row_ids, batch.prompt_group_id, batch.episode_id)
    ):
        turn = int(batch.turn_index[row_idx].item())
        anchor = int(batch.anchor_state_id[row_idx].item())
        _require(turn >= 0, f"negative turn_index at row {row_id}")
        _require(anchor >= 0, f"negative anchor_state_id at row {row_id}")
        length = batch.row_lengths[row_idx]
        _require(
            type(length) is int and length > 0,
            f"row_length must be a positive integer at row {row_id}",
        )
        mask = batch.response_masks[row_idx]
        _require(
            torch.is_tensor(mask) and mask.dtype == torch.bool,
            f"response_mask must be a bool tensor at row {row_id}",
        )
        _require(mask.device.type == "cpu", "response_mask must be on CPU")
        _require(
            mask.dim() == 1 and mask.numel() == length,
            f"response_mask/row_length mismatch at row {row_id}",
        )
        _require(mask.any().item(), f"empty response at row {row_id}")
        key = (group_id, episode_id)
        rows_by_episode.setdefault(key, []).append(row_idx)
        observed_group_ids.add(group_id)

    group_manifests: dict[int, PromptGroupManifest] = {}
    for manifest in batch.prompt_group_manifests:
        group_id = manifest.prompt_group_id
        _require(type(group_id) is int, "prompt_group_id in manifest must be int")
        _require(
            group_id not in group_manifests,
            f"duplicate prompt-group manifest {group_id}",
        )
        _require(manifest.closed, f"prompt group {group_id} is not closed/complete")
        expected = manifest.expected_episode_ids
        _require(len(expected) > 0, f"prompt group {group_id} expects no episodes")
        _require(
            all(type(value) is int for value in expected),
            f"prompt group {group_id} expected episode IDs must be ints",
        )
        _require(
            len(set(expected)) == len(expected),
            f"prompt group {group_id} has duplicate expected episode IDs",
        )
        group_manifests[group_id] = manifest

    episode_manifests: dict[tuple[int, int], EpisodeManifest] = {}
    for manifest in batch.episode_manifests:
        key = (manifest.prompt_group_id, manifest.episode_id)
        _require(key not in episode_manifests, f"duplicate episode manifest {key}")
        _require(
            key[0] in group_manifests, f"episode {key} has no prompt-group manifest"
        )
        _require(
            manifest.status == "complete",
            f"episode {key} has non-complete status '{manifest.status}'",
        )
        _require(
            manifest.terminal_observed,
            f"episode {key} lacks an observed terminal marker",
        )
        _require(
            type(manifest.expected_turn_count) is int
            and manifest.expected_turn_count > 0,
            f"episode {key} expected_turn_count must be positive",
        )
        episode_manifests[key] = manifest

    _require(
        observed_group_ids == set(group_manifests),
        "prompt-group manifests do not match observed row groups",
    )
    _require(
        set(rows_by_episode) == set(episode_manifests),
        "episode manifests do not match observed trajectories",
    )

    observed_ids_by_group: dict[int, set[int]] = {}
    for group_id, episode_id in episode_manifests:
        observed_ids_by_group.setdefault(group_id, set()).add(episode_id)
    for group_id, group_manifest in group_manifests.items():
        observed_episode_ids = observed_ids_by_group.get(group_id, set())
        _require(
            observed_episode_ids == set(group_manifest.expected_episode_ids),
            f"prompt group {group_id} is missing or has unexpected episodes",
        )

    for key, row_indices in rows_by_episode.items():
        manifest = episode_manifests[key]
        turns = [int(batch.turn_index[index].item()) for index in row_indices]
        _require(
            len(turns) == manifest.expected_turn_count,
            f"episode {key} turn count does not match complete manifest",
        )
        _require(
            sorted(turns) == list(range(manifest.expected_turn_count)),
            f"episode {key} has missing or duplicate turn_index",
        )
        outcomes = batch.episode_outcome[row_indices]
        _require(
            torch.equal(outcomes, outcomes[0].expand_as(outcomes)),
            f"episode {key} has inconsistent episode_outcome",
        )

    _require(bsz > 0, "batch has no turn rows")
    return True
