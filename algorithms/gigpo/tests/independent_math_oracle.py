# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python float64 GiGPO oracle derived from the audited source contract."""

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class IndependentResult:
    """Source-shaped scalar outputs and response rows from the Python oracle."""

    row_ids: tuple[str, ...]
    discounted_step_return: tuple[float, ...]
    episode_advantage: tuple[float, ...]
    step_advantage: tuple[float, ...]
    joint_advantage: tuple[float, ...]
    advantages: tuple[tuple[float, ...], ...]
    returns: tuple[tuple[float, ...], ...]


def _normalize(
    values: Sequence[float], mode: str, epsilon: float, episode_singleton: bool
) -> tuple[float, ...]:
    """Apply source normalization with Python float64 sample statistics."""
    if len(values) == 1:
        mean = 0.0 if episode_singleton else values[0]
        standard_deviation = 1.0
    else:
        mean = math.fsum(values) / len(values)
        squared_deviations = math.fsum((value - mean) ** 2 for value in values)
        standard_deviation = math.sqrt(squared_deviations / (len(values) - 1))

    if mode == "mean_norm":
        return tuple(value - mean for value in values)
    if mode == "mean_std_norm":
        return tuple(
            (value - mean) / (standard_deviation + epsilon) for value in values
        )
    raise ValueError(f"unsupported normalization mode: {mode}")


def compute_independent_gigpo(
    row_ids: Sequence[str],
    episode_outcomes: Sequence[float],
    raw_step_rewards: Sequence[float],
    prompt_group_ids: Sequence[int],
    episode_ids: Sequence[int],
    turn_indices: Sequence[int],
    anchor_ids: Sequence[int],
    response_masks: Sequence[Sequence[bool]],
    row_lengths: Sequence[int],
    gamma: float,
    normalization_mode: str,
    epsilon: float,
    step_advantage_weight: float,
) -> IndependentResult:
    """Compute GiGPO by direct group-wise arithmetic, without torch or Hub code.

    The audited source contract uses turn-row samples for Episode statistics,
    sample standard deviation (`n - 1`), Episode singleton `(mean=0, std=1)`,
    Step singleton `(mean=value, std=1)`, and exact anchor groups local to a
    prompt group. Returns are reverse-discounted by composite episode ID;
    joint advantage is `episode + weight * step`; response scalars are masked
    row by row. Python floats provide IEEE float64 arithmetic for this oracle.
    """
    row_count = len(row_ids)
    fields = (
        episode_outcomes,
        raw_step_rewards,
        prompt_group_ids,
        episode_ids,
        turn_indices,
        anchor_ids,
        response_masks,
        row_lengths,
    )
    if any(len(field) != row_count for field in fields):
        raise ValueError("independent oracle fields must have the same row count")

    rows_by_episode = {}
    for row_index, key in enumerate(zip(prompt_group_ids, episode_ids)):
        rows_by_episode.setdefault(key, []).append(row_index)

    discounted = [0.0] * row_count
    for row_indices in rows_by_episode.values():
        ordered = sorted(row_indices, key=lambda index: turn_indices[index])
        running = 0.0
        for row_index in reversed(ordered):
            running = float(raw_step_rewards[row_index]) + float(gamma) * running
            discounted[row_index] = running

    rows_by_prompt = {}
    rows_by_anchor = {}
    for row_index, (group_id, anchor_id) in enumerate(
        zip(prompt_group_ids, anchor_ids)
    ):
        rows_by_prompt.setdefault(group_id, []).append(row_index)
        rows_by_anchor.setdefault((group_id, anchor_id), []).append(row_index)

    episode_advantage = [0.0] * row_count
    for row_indices in rows_by_prompt.values():
        values = [float(episode_outcomes[index]) for index in row_indices]
        normalized = _normalize(
            values, normalization_mode, epsilon, episode_singleton=True
        )
        for row_index, value in zip(row_indices, normalized):
            episode_advantage[row_index] = value

    step_advantage = [0.0] * row_count
    for row_indices in rows_by_anchor.values():
        values = [discounted[index] for index in row_indices]
        normalized = _normalize(
            values, normalization_mode, epsilon, episode_singleton=False
        )
        for row_index, value in zip(row_indices, normalized):
            step_advantage[row_index] = value

    joint = [
        episode_advantage[index] + float(step_advantage_weight) * step_advantage[index]
        for index in range(row_count)
    ]
    advantages = []
    for index, (value, mask, row_length) in enumerate(
        zip(joint, response_masks, row_lengths)
    ):
        if len(mask) != row_length:
            raise ValueError(f"response mask length mismatch at row {index}")
        advantages.append(tuple(value if active else 0.0 for active in mask))
    advantage_rows = tuple(advantages)

    return IndependentResult(
        row_ids=tuple(row_ids),
        discounted_step_return=tuple(discounted),
        episode_advantage=tuple(episode_advantage),
        step_advantage=tuple(step_advantage),
        joint_advantage=tuple(joint),
        advantages=advantage_rows,
        returns=tuple(tuple(row) for row in advantage_rows),
    )
