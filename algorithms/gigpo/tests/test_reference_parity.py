# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Parity against unchanged functions from the pinned GiGPO source file."""

import json
import os
import random
import unittest

from gigpo.math.contract import GiGPOConfig
from gigpo.math.core import compute_gigpo

from .fixtures import golden_batch, make_batch, seeded_batch
from .parity_utils import components, measure
from .reference_oracle import (
    reference_source_available,
    run_official_reference,
    verify_source_sha256,
)

PARITY_ROWS = []
PARITY_CASE_NAMES = []
PARITY_FAILURES = []
PARITY_ERRORS = []
RANDOM_SEED = 20261129
RANDOM_BATCH_CASES = 100


def run_case(case_name, batch, config):
    try:
        prototype = compute_gigpo(batch, config)
        oracle, oracle_info = run_official_reference(batch, config)
    except Exception as error:
        _save_failing_fixture(case_name, batch, config, repr(error), [])
        PARITY_ERRORS.append({"case": case_name, "error": repr(error)})
        raise
    PARITY_CASE_NAMES.append(case_name)
    checks = []
    for component_name, actual, expected in components(prototype, oracle):
        result = measure(case_name, component_name, actual, expected)
        result["source_sha256"] = oracle_info["source_sha256"]
        PARITY_ROWS.append(result)
        checks.append(result)
    failures = [
        row
        for row in checks
        if row["shape_mismatch"] or row["nonfinite_count"] or row["mismatched_count"]
    ]
    if failures:
        PARITY_FAILURES.extend(failures)
        _save_failing_fixture(case_name, batch, config, "numerical mismatch", failures)
        raise AssertionError(f"{case_name} parity failed: {failures}")
    return prototype, oracle


def _save_failing_fixture(case_name, batch, config, error, metrics):
    output_dir = os.path.join(os.path.dirname(__file__), "failing_fixtures")
    os.makedirs(output_dir, exist_ok=True)
    safe_name = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in case_name
    )
    path = os.path.join(output_dir, safe_name + ".json")
    payload = {
        "case": case_name,
        "error": error,
        "config": {
            "gamma": config.gamma,
            "normalization_mode": config.normalization_mode,
            "epsilon": config.epsilon,
            "step_advantage_weight": config.step_advantage_weight,
        },
        "rows": [
            {
                "row_id": batch.row_ids[index],
                "prompt_group_id": batch.prompt_group_id[index],
                "episode_id": batch.episode_id[index],
                "turn_index": int(batch.turn_index[index].item()),
                "episode_outcome": float(batch.episode_outcome[index].item()),
                "raw_step_reward": float(batch.raw_step_reward[index].item()),
                "anchor_state_id": int(batch.anchor_state_id[index].item()),
                "row_length": batch.row_lengths[index],
                "response_mask": batch.response_masks[index].tolist(),
            }
            for index in range(len(batch.row_ids))
        ],
        "episode_manifests": [
            manifest.__dict__ for manifest in batch.episode_manifests
        ],
        "prompt_group_manifests": [
            {
                "prompt_group_id": manifest.prompt_group_id,
                "expected_episode_ids": list(manifest.expected_episode_ids),
                "closed": manifest.closed,
            }
            for manifest in batch.prompt_group_manifests
        ],
        "metrics": metrics,
    }
    with open(path, "w", encoding="utf-8") as fixture_file:
        json.dump(payload, fixture_file, indent=2, ensure_ascii=False)


def _group(group_id, episodes):
    return {"group_id": group_id, "episodes": episodes}


def _episode(episode_id, outcome, rewards, anchors=None):
    return {
        "episode_id": episode_id,
        "outcome": outcome,
        "rewards": rewards,
        "anchors": anchors
        if anchors is not None
        else [index % 2 for index in range(len(rewards))],
    }


def deterministic_cases():
    base = golden_batch()
    cases = [("hand_golden", base, GiGPOConfig(gamma=0.5, step_advantage_weight=0.5))]
    cases.append(
        (
            "equal_trajectory_lengths",
            make_batch(
                [
                    _group(
                        0,
                        [
                            _episode(0, 0.0, [1.0, 2.0], [4, 5]),
                            _episode(1, 2.0, [0.0, 1.0], [4, 5]),
                        ],
                    ),
                ]
            ),
            GiGPOConfig(gamma=0.95),
        )
    )
    cases.append(
        (
            "unequal_trajectory_lengths",
            base,
            GiGPOConfig(gamma=0.95, step_advantage_weight=1.0),
        )
    )
    cases.append(
        (
            "reused_group_local_episode_and_anchor_ids",
            make_batch(
                [
                    _group(7, [_episode(0, 1.0, [1.0, 2.0], [3, 3])]),
                    _group(8, [_episode(0, 3.0, [8.0, 0.0], [3, 3])]),
                ]
            ),
            GiGPOConfig(gamma=0.5),
        )
    )
    cases.append(
        (
            "repeated_anchor_within_episode",
            make_batch(
                [
                    _group(
                        0,
                        [
                            _episode(0, 2.0, [0.0, 2.0, 1.0], [9, 9, 9]),
                            _episode(1, 0.0, [3.0], [9]),
                        ],
                    ),
                ]
            ),
            GiGPOConfig(gamma=0.5),
        )
    )
    cases.append(
        (
            "episode_singleton",
            make_batch(
                [
                    _group(0, [_episode(0, 2.5, [1.0])]),
                ]
            ),
            GiGPOConfig(gamma=1.0),
        )
    )
    cases.append(
        (
            "step_singletons",
            make_batch(
                [
                    _group(
                        0,
                        [
                            _episode(0, 0.0, [1.0, 2.0], [1, 2]),
                            _episode(1, 1.0, [3.0], [3]),
                        ],
                    ),
                ]
            ),
            GiGPOConfig(gamma=0.0),
        )
    )
    cases.append(
        (
            "zero_variance",
            make_batch(
                [
                    _group(
                        0, [_episode(0, 1.0, [2.0], [1]), _episode(1, 1.0, [2.0], [1])]
                    ),
                ]
            ),
            GiGPOConfig(gamma=1.0, normalization_mode="mean_std_norm", epsilon=1e-6),
        )
    )
    cases.append(
        (
            "near_zero_variance",
            make_batch(
                [
                    _group(
                        0,
                        [
                            _episode(0, 1.0, [1.0], [1]),
                            _episode(1, 1.0000001192092896, [1.0000001192092896], [1]),
                        ],
                    ),
                ]
            ),
            GiGPOConfig(gamma=1.0, normalization_mode="mean_std_norm", epsilon=1e-6),
        )
    )
    cases.append(
        (
            "mean_std_norm",
            base,
            GiGPOConfig(
                gamma=0.5,
                normalization_mode="mean_std_norm",
                epsilon=1e-6,
                step_advantage_weight=0.75,
            ),
        )
    )
    cases.append(
        (
            "gamma_zero_weight_zero",
            base,
            GiGPOConfig(gamma=0.0, step_advantage_weight=0.0),
        )
    )
    cases.append(("gamma_half", base, GiGPOConfig(gamma=0.5)))
    cases.append(("gamma_095", base, GiGPOConfig(gamma=0.95)))
    cases.append(("gamma_one", base, GiGPOConfig(gamma=1.0)))
    order = list(reversed(range(len(base.row_ids))))
    cases.append(
        (
            "row_reorder_restored_by_identity",
            make_batch(
                [
                    _group(
                        0,
                        [
                            _episode(0, 1.0, [0.0, 2.0], [5, 8]),
                            _episode(1, 0.0, [3.0], [5]),
                        ],
                    ),
                    _group(1, [_episode(0, 7.0, [9.0], [5])]),
                ],
                row_order=order,
            ),
            GiGPOConfig(gamma=0.5),
        )
    )
    cases.append(
        ("weight_one", base, GiGPOConfig(gamma=0.5, step_advantage_weight=1.0))
    )
    cases.append(
        ("weight_zero", base, GiGPOConfig(gamma=0.5, step_advantage_weight=0.0))
    )
    cases.append(
        ("weight_fractional", base, GiGPOConfig(gamma=0.5, step_advantage_weight=0.25))
    )
    cases.append(
        (
            "ragged_masks",
            make_batch(
                [
                    _group(0, [_episode(0, -1.0, [0.0, 1.0], [2, 2])]),
                    _group(1, [_episode(0, 1.0, [2.0], [2])]),
                ]
            ),
            GiGPOConfig(gamma=0.95),
        )
    )
    return cases


class ReferenceParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not reference_source_available():
            raise unittest.SkipTest(
                "requires GIGPO_REFERENCE_ROOT pointing to the pinned GiGPO checkout"
            )
        verify_source_sha256()

    def test_deterministic_parity_cases(self):
        cases = deterministic_cases()
        for name, batch, config in cases:
            with self.subTest(case=name):
                run_case(name, batch, config)

    def test_100_seeded_random_valid_batches(self):
        rng = random.Random(RANDOM_SEED)
        gamma_values = [0.0, 0.5, 0.95, 1.0]
        modes = ["mean_norm", "mean_std_norm"]
        weights = [0.0, 0.25, 1.0, 2.0]
        for index in range(RANDOM_BATCH_CASES):
            batch = seeded_batch(RANDOM_SEED + index)
            mode = rng.choice(modes)
            config = GiGPOConfig(
                gamma=rng.choice(gamma_values),
                normalization_mode=mode,
                epsilon=1e-6 if mode == "mean_std_norm" else rng.choice([0.0, 1e-6]),
                step_advantage_weight=rng.choice(weights),
            )
            with self.subTest(random_case=index):
                run_case(f"random_{index:03d}", batch, config)


if __name__ == "__main__":
    unittest.main(verbosity=2)
