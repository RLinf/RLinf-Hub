# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic three-way differential fixtures and comparison metrics."""

import math
import random
from dataclasses import replace

import torch
from gigpo_math import GiGPOConfig

from .fixtures import seeded_batch
from .independent_math_oracle import compute_independent_gigpo

RANDOM_SEED = 20261203
RANDOM_CASES = 20
RTOL = 1e-5
ATOL = 1e-6
RELATIVE_ZERO_CUTOFF = 1e-12
COMPONENT_NAMES = (
    "discounted_step_return",
    "episode_advantage",
    "step_advantage",
    "joint_advantage",
    "advantages",
    "returns",
)


def randomized_cases():
    """Yield fixed-seed small valid batches with bijectively renamed IDs."""
    config_rng = random.Random(RANDOM_SEED)
    gamma_values = (0.0, 0.5, 0.95, 1.0)
    modes = ("mean_norm", "mean_std_norm")
    weights = (0.0, 0.25, 1.0, 2.0)
    for case_index in range(RANDOM_CASES):
        batch = seeded_batch(RANDOM_SEED + case_index)
        group_values = sorted(set(batch.prompt_group_id))
        group_map = {value: 13 + 17 * value for value in group_values}
        episode_map = {value: 5 + 11 * value for value in set(batch.episode_id)}
        anchor_map = {
            value: 7 + 19 * value for value in set(batch.anchor_state_id.tolist())
        }
        renamed_episode_manifests = tuple(
            replace(
                manifest,
                prompt_group_id=group_map[manifest.prompt_group_id],
                episode_id=episode_map[manifest.episode_id],
            )
            for manifest in batch.episode_manifests
        )
        renamed_group_manifests = tuple(
            replace(
                manifest,
                prompt_group_id=group_map[manifest.prompt_group_id],
                expected_episode_ids=tuple(
                    episode_map[value] for value in manifest.expected_episode_ids
                ),
            )
            for manifest in batch.prompt_group_manifests
        )
        batch = replace(
            batch,
            prompt_group_id=tuple(group_map[value] for value in batch.prompt_group_id),
            episode_id=tuple(episode_map[value] for value in batch.episode_id),
            anchor_state_id=torch.tensor(
                [anchor_map[value] for value in batch.anchor_state_id.tolist()],
                dtype=torch.int64,
            ),
            episode_manifests=renamed_episode_manifests,
            prompt_group_manifests=renamed_group_manifests,
        )
        mode = config_rng.choice(modes)
        yield (
            f"random_{case_index:02d}",
            batch,
            GiGPOConfig(
                gamma=config_rng.choice(gamma_values),
                normalization_mode=mode,
                epsilon=1e-6
                if mode == "mean_std_norm"
                else config_rng.choice((0.0, 1e-6)),
                step_advantage_weight=config_rng.choice(weights),
            ),
        )


def numerical_boundary_cases():
    """Small legal numerical-pressure fixtures, excluding the known overflow."""
    from .fixtures import make_batch

    return (
        (
            "small_values_near_epsilon",
            make_batch(
                [
                    {
                        "group_id": 19,
                        "episodes": [
                            {
                                "episode_id": 31,
                                "outcome": 2e-7,
                                "rewards": [2e-7],
                                "anchors": [5],
                            },
                            {
                                "episode_id": 47,
                                "outcome": -2e-7,
                                "rewards": [-2e-7],
                                "anchors": [5],
                            },
                        ],
                    }
                ]
            ),
            GiGPOConfig(
                gamma=0.95,
                normalization_mode="mean_std_norm",
                epsilon=1e-6,
                step_advantage_weight=0.25,
            ),
        ),
        (
            "one_ulp_group_variance",
            make_batch(
                [
                    {
                        "group_id": 23,
                        "episodes": [
                            {
                                "episode_id": 41,
                                "outcome": 1.0,
                                "rewards": [1.0],
                                "anchors": [7],
                            },
                            {
                                "episode_id": 83,
                                "outcome": 1.0000001192092896,
                                "rewards": [1.0000001192092896],
                                "anchors": [7],
                            },
                        ],
                    }
                ]
            ),
            GiGPOConfig(
                gamma=1.0,
                normalization_mode="mean_std_norm",
                epsilon=1e-6,
                step_advantage_weight=1.0,
            ),
        ),
        (
            "large_finite_episode_values",
            make_batch(
                [
                    {
                        "group_id": 29,
                        "episodes": [
                            {
                                "episode_id": 53,
                                "outcome": 1e18,
                                "rewards": [0.0],
                                "anchors": [2],
                            },
                            {
                                "episode_id": 89,
                                "outcome": -1e18,
                                "rewards": [0.0],
                                "anchors": [2],
                            },
                        ],
                    }
                ]
            ),
            GiGPOConfig(
                gamma=0.0,
                normalization_mode="mean_std_norm",
                epsilon=1e-6,
                step_advantage_weight=0.5,
            ),
        ),
        (
            "large_discount_cancellation",
            make_batch(
                [
                    {
                        "group_id": 37,
                        "episodes": [
                            {
                                "episode_id": 101,
                                "outcome": 1.0,
                                "rewards": [1e18, -1e18, 1e18],
                                "anchors": [3, 5, 7],
                            },
                            {
                                "episode_id": 211,
                                "outcome": -1.0,
                                "rewards": [0.0],
                                "anchors": [11],
                            },
                        ],
                    }
                ]
            ),
            GiGPOConfig(
                gamma=1.0,
                normalization_mode="mean_std_norm",
                epsilon=1e-6,
                step_advantage_weight=0.0,
            ),
        ),
    )


def independent_result_for_batch(batch, config):
    """Adapt fixture fields to primitive values, then call the separate oracle."""
    return compute_independent_gigpo(
        row_ids=batch.row_ids,
        episode_outcomes=batch.episode_outcome.tolist(),
        raw_step_rewards=batch.raw_step_reward.tolist(),
        prompt_group_ids=batch.prompt_group_id,
        episode_ids=batch.episode_id,
        turn_indices=batch.turn_index.tolist(),
        anchor_ids=batch.anchor_state_id.tolist(),
        response_masks=tuple(mask.tolist() for mask in batch.response_masks),
        row_lengths=batch.row_lengths,
        gamma=config.gamma,
        normalization_mode=config.normalization_mode,
        epsilon=config.epsilon,
        step_advantage_weight=config.step_advantage_weight,
    )


def _component_values(output, name):
    value = getattr(output, name)
    if torch.is_tensor(value):
        return value.detach().to(device="cpu").tolist()
    if isinstance(value, (list, tuple)):
        return [_component_values_value(item) for item in value]
    return value


def _component_values_value(value):
    if torch.is_tensor(value):
        return value.detach().to(device="cpu").tolist()
    if isinstance(value, (list, tuple)):
        return [_component_values_value(item) for item in value]
    return value


def _shape_signature(value):
    if torch.is_tensor(value):
        return tuple(value.shape)
    if isinstance(value, (list, tuple)):
        if not value:
            return (0,)
        if all(
            not isinstance(item, (list, tuple)) and not torch.is_tensor(item)
            for item in value
        ):
            return (len(value),)
        return (len(value), tuple(_shape_signature(item) for item in value))
    return ()


def _flatten(value):
    if torch.is_tensor(value):
        value = value.detach().to(device="cpu").reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        flattened = []
        for item in value:
            flattened.extend(_flatten(item))
        return flattened
    return [float(value)]


def compare_component(actual, expected, name):
    """Compare one scalar or ragged-row component without production helpers."""
    actual_shape = _shape_signature(actual)
    expected_shape = _shape_signature(expected)
    actual_values = _flatten(actual)
    expected_values = _flatten(expected)
    shape_mismatch = actual_shape != expected_shape or len(actual_values) != len(
        expected_values
    )
    paired = min(len(actual_values), len(expected_values))
    abs_errors = []
    relative_errors = []
    mismatches = 0
    nonfinite = 0
    for actual_value, expected_value in zip(
        actual_values[:paired], expected_values[:paired]
    ):
        if not math.isfinite(actual_value) or not math.isfinite(expected_value):
            nonfinite += 1
            mismatches += 1
            continue
        error = abs(actual_value - expected_value)
        abs_errors.append(error)
        if abs(expected_value) > RELATIVE_ZERO_CUTOFF:
            relative_errors.append(error / abs(expected_value))
        if error > ATOL + RTOL * abs(expected_value):
            mismatches += 1

    mismatches += abs(len(actual_values) - len(expected_values))
    if shape_mismatch and len(actual_values) == len(expected_values):
        mismatches += 1
    return {
        "component": name,
        "compared_values": paired,
        "max_abs_error": max(abs_errors, default=0.0),
        "max_relative_error": max(relative_errors, default=0.0),
        "mismatched_values": mismatches,
        "nonfinite_values": nonfinite,
        "shape_mismatch": shape_mismatch,
        "rtol": RTOL,
        "atol": ATOL,
    }


def compare_outputs(actual, expected):
    """Compare all six verified outputs between independent implementations."""
    return [
        compare_component(getattr(actual, name), getattr(expected, name), name)
        for name in COMPONENT_NAMES
    ]


def assert_outputs_close(test_case, actual, expected, label):
    comparisons = compare_outputs(actual, expected)
    failures = [
        item
        for item in comparisons
        if item["mismatched_values"]
        or item["shape_mismatch"]
        or item["nonfinite_values"]
    ]
    test_case.assertFalse(failures, f"{label} mismatch: {failures}")
    return comparisons


def comparison_summary(comparisons):
    """Summarize component records without hiding mismatches or nonfinite values."""
    return {
        "components": len(comparisons),
        "compared_values": sum(item["compared_values"] for item in comparisons),
        "mismatched_values": sum(item["mismatched_values"] for item in comparisons),
        "nonfinite_values": sum(item["nonfinite_values"] for item in comparisons),
        "shape_mismatch_components": sum(
            item["shape_mismatch"] for item in comparisons
        ),
        "max_abs_error": max(
            (item["max_abs_error"] for item in comparisons), default=0.0
        ),
        "max_relative_error": max(
            (item["max_relative_error"] for item in comparisons), default=0.0
        ),
    }


def case_metadata(name, batch, config):
    """Return auditable config and actual size for a randomized fixture."""
    return {
        "name": name,
        "rows": len(batch.row_ids),
        "prompt_groups": len(set(batch.prompt_group_id)),
        "episodes": len(batch.episode_manifests),
        "anchors": len(set(zip(batch.prompt_group_id, batch.anchor_state_id.tolist()))),
        "response_tokens": sum(batch.row_lengths),
        "gamma": config.gamma,
        "normalization_mode": config.normalization_mode,
        "epsilon": config.epsilon,
        "step_advantage_weight": config.step_advantage_weight,
    }
