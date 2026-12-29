# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Strict fail-closed contract validation tests."""

import unittest
from dataclasses import replace

import torch
from gigpo.math.contract import (
    ContractError,
    GiGPOConfig,
    validate_batch,
    validate_config,
)

from .fixtures import batch_from_rows, golden_batch, make_batch

CONTRACT_CASES_RUN = []


def rows_from_batch(batch):
    rows = []
    for index, row_id in enumerate(batch.row_ids):
        rows.append(
            {
                "row_id": row_id,
                "group": batch.prompt_group_id[index],
                "episode": batch.episode_id[index],
                "turn": int(batch.turn_index[index].item()),
                "outcome": float(batch.episode_outcome[index].item()),
                "reward": float(batch.raw_step_reward[index].item()),
                "anchor": int(batch.anchor_state_id[index].item()),
                "mask": batch.response_masks[index].clone(),
            }
        )
    return rows


class ContractValidationTests(unittest.TestCase):
    def assert_invalid(self, name, batch, config=None, message=None):
        with self.subTest(contract_case=name):
            with self.assertRaises(ContractError) as caught:
                validate_batch(batch, config or GiGPOConfig())
            if message:
                self.assertIn(message, str(caught.exception))
        CONTRACT_CASES_RUN.append(name)

    def test_valid_manifest_and_non_mutating_compute_inputs(self):
        batch = golden_batch()
        config = GiGPOConfig(gamma=0.5, step_advantage_weight=0.5)
        before = {
            "outcome": batch.episode_outcome.clone(),
            "reward": batch.raw_step_reward.clone(),
            "turn": batch.turn_index.clone(),
            "anchor": batch.anchor_state_id.clone(),
            "masks": tuple(mask.clone() for mask in batch.response_masks),
        }
        self.assertTrue(validate_batch(batch, config))
        from gigpo.math.core import compute_gigpo

        compute_gigpo(batch, config)
        self.assertTrue(torch.equal(batch.episode_outcome, before["outcome"]))
        self.assertTrue(torch.equal(batch.raw_step_reward, before["reward"]))
        self.assertTrue(torch.equal(batch.turn_index, before["turn"]))
        self.assertTrue(torch.equal(batch.anchor_state_id, before["anchor"]))
        self.assertTrue(
            all(
                torch.equal(left, right)
                for left, right in zip(batch.response_masks, before["masks"])
            )
        )
        CONTRACT_CASES_RUN.extend(["complete_manifests_valid", "input_immutability"])

    def test_config_validation(self):
        valid = [GiGPOConfig(gamma=value) for value in (0.0, 0.5, 0.95, 1.0)]
        for config in valid:
            validate_config(config)
        CONTRACT_CASES_RUN.extend(
            ["valid_gamma_0", "valid_gamma_05", "valid_gamma_095", "valid_gamma_1"]
        )
        invalid_configs = [
            ("gamma_negative", replace(GiGPOConfig(), gamma=-0.01), "gamma"),
            ("gamma_above_one", replace(GiGPOConfig(), gamma=1.01), "gamma"),
            ("gamma_nan", replace(GiGPOConfig(), gamma=float("nan")), "gamma"),
            ("gamma_inf", replace(GiGPOConfig(), gamma=float("inf")), "gamma"),
            (
                "unknown_mode",
                replace(GiGPOConfig(), normalization_mode="bad"),
                "normalization_mode",
            ),
            (
                "std_epsilon_zero",
                replace(GiGPOConfig(), normalization_mode="mean_std_norm", epsilon=0.0),
                "epsilon must be > 0",
            ),
            (
                "std_epsilon_negative",
                replace(
                    GiGPOConfig(), normalization_mode="mean_std_norm", epsilon=-1.0
                ),
                "epsilon",
            ),
            (
                "std_epsilon_nan",
                replace(
                    GiGPOConfig(),
                    normalization_mode="mean_std_norm",
                    epsilon=float("nan"),
                ),
                "epsilon",
            ),
            (
                "std_epsilon_inf",
                replace(
                    GiGPOConfig(),
                    normalization_mode="mean_std_norm",
                    epsilon=float("inf"),
                ),
                "epsilon",
            ),
            (
                "negative_weight",
                replace(GiGPOConfig(), step_advantage_weight=-0.1),
                "step_advantage_weight",
            ),
            (
                "infinite_weight",
                replace(GiGPOConfig(), step_advantage_weight=float("inf")),
                "step_advantage_weight",
            ),
        ]
        for name, config, message in invalid_configs:
            with self.subTest(contract_case=name):
                with self.assertRaises(ContractError) as caught:
                    validate_config(config)
                self.assertIn(message, str(caught.exception))
            CONTRACT_CASES_RUN.append(name)

    def test_required_fields_shapes_dtypes_and_finiteness(self):
        batch = golden_batch()
        self.assert_invalid(
            "missing_episode_outcome",
            replace(batch, episode_outcome=None),
            message="episode_outcome",
        )
        self.assert_invalid(
            "missing_step_reward",
            replace(batch, raw_step_reward=None),
            message="raw_step_reward",
        )
        self.assert_invalid(
            "missing_response_masks",
            replace(batch, response_masks=None),
            message="response_masks",
        )
        self.assert_invalid(
            "missing_prompt_group_ids",
            replace(batch, prompt_group_id=None),
            message="prompt_group_id",
        )
        self.assert_invalid(
            "wrong_outcome_dtype",
            replace(batch, episode_outcome=batch.episode_outcome.double()),
            message="dtype",
        )
        self.assert_invalid(
            "wrong_step_shape",
            replace(batch, raw_step_reward=batch.raw_step_reward[:-1]),
            message="shape",
        )
        self.assert_invalid(
            "wrong_turn_dtype",
            replace(batch, turn_index=batch.turn_index.float()),
            message="dtype",
        )
        self.assert_invalid(
            "outcome_nan",
            replace(
                batch,
                episode_outcome=torch.tensor(
                    [float("nan"), 1, 0, 7], dtype=torch.float32
                ),
            ),
            message="NaN or Inf",
        )
        self.assert_invalid(
            "step_reward_inf",
            replace(
                batch,
                raw_step_reward=torch.tensor(
                    [0, 2, float("inf"), 9], dtype=torch.float32
                ),
            ),
            message="NaN or Inf",
        )

    def test_turn_completeness_and_terminal_manifest(self):
        batch = golden_batch()
        # A contiguous observed prefix cannot override the producer's expected tail.
        rows = rows_from_batch(batch)
        rows = [row for row in rows if row["row_id"] != "g0_e0_t1"]
        self.assert_invalid(
            "missing_tail_turn",
            batch_from_rows(
                rows, batch.episode_manifests, batch.prompt_group_manifests
            ),
            message="turn count",
        )

        rows = rows_from_batch(batch)
        rows[1]["turn"] = 0
        self.assert_invalid(
            "duplicate_turn_index",
            batch_from_rows(
                rows, batch.episode_manifests, batch.prompt_group_manifests
            ),
            message="missing or duplicate turn_index",
        )

        truncated = make_batch(
            [
                {
                    "group_id": 0,
                    "episodes": [
                        {
                            "episode_id": 0,
                            "outcome": 1.0,
                            "rewards": [1, 2],
                            "status": "truncated",
                            "terminal_observed": False,
                        },
                    ],
                }
            ]
        )
        self.assert_invalid(
            "truncated_even_with_contiguous_turns",
            truncated,
            message="non-complete status",
        )

        cancelled = make_batch(
            [
                {
                    "group_id": 0,
                    "episodes": [
                        {
                            "episode_id": 0,
                            "outcome": 1.0,
                            "rewards": [1],
                            "status": "cancelled",
                            "terminal_observed": False,
                        },
                    ],
                }
            ]
        )
        self.assert_invalid(
            "cancelled_episode", cancelled, message="non-complete status"
        )

        no_terminal = make_batch(
            [
                {
                    "group_id": 0,
                    "episodes": [
                        {
                            "episode_id": 0,
                            "outcome": 1.0,
                            "rewards": [1],
                            "terminal_observed": False,
                        },
                    ],
                }
            ]
        )
        self.assert_invalid(
            "complete_status_without_terminal", no_terminal, message="terminal marker"
        )

    def test_group_and_episode_manifests(self):
        batch = golden_batch()
        bad_group = replace(batch.prompt_group_manifests[0], closed=False)
        self.assert_invalid(
            "open_prompt_group",
            replace(
                batch,
                prompt_group_manifests=(bad_group, batch.prompt_group_manifests[1]),
            ),
            message="not closed",
        )
        missing_member = replace(
            batch.prompt_group_manifests[0], expected_episode_ids=(0, 1, 2)
        )
        self.assert_invalid(
            "missing_prompt_group_member",
            replace(
                batch,
                prompt_group_manifests=(
                    missing_member,
                    batch.prompt_group_manifests[1],
                ),
            ),
            message="missing or has unexpected episodes",
        )
        duplicate_episode_manifest = batch.episode_manifests + (
            batch.episode_manifests[0],
        )
        self.assert_invalid(
            "duplicate_episode_manifest",
            replace(batch, episode_manifests=duplicate_episode_manifest),
            message="duplicate episode manifest",
        )
        self.assert_invalid(
            "duplicate_group_manifest",
            replace(
                batch,
                prompt_group_manifests=(
                    batch.prompt_group_manifests[0],
                    batch.prompt_group_manifests[0],
                    batch.prompt_group_manifests[1],
                ),
            ),
            message="duplicate prompt-group manifest",
        )
        empty = make_batch(
            [
                {
                    "group_id": 0,
                    "episodes": [
                        {
                            "episode_id": 0,
                            "outcome": 0.0,
                            "rewards": [],
                            "anchors": [],
                            "masks": [],
                            "status": "empty",
                            "expected_turn_count": 0,
                            "terminal_observed": False,
                        },
                    ],
                }
            ]
        )
        self.assert_invalid("empty_trajectory", empty, message="non-complete status")

    def test_response_masks_outcomes_and_row_identity(self):
        batch = golden_batch()
        empty_mask = tuple(
            torch.zeros_like(mask) if index == 0 else mask
            for index, mask in enumerate(batch.response_masks)
        )
        self.assert_invalid(
            "empty_response",
            replace(batch, response_masks=empty_mask),
            message="empty response",
        )
        lengths = (batch.row_lengths[0] + 1,) + batch.row_lengths[1:]
        self.assert_invalid(
            "row_length_mask_mismatch",
            replace(batch, row_lengths=lengths),
            message="mask/row_length",
        )
        wrong_mask = (batch.response_masks[0].float(),) + batch.response_masks[1:]
        self.assert_invalid(
            "response_mask_wrong_dtype",
            replace(batch, response_masks=wrong_mask),
            message="bool tensor",
        )
        inconsistent = batch.episode_outcome.clone()
        inconsistent[1] = 2.0
        self.assert_invalid(
            "inconsistent_episode_outcome",
            replace(batch, episode_outcome=inconsistent),
            message="inconsistent episode_outcome",
        )
        duplicate_ids = (batch.row_ids[0], batch.row_ids[0]) + batch.row_ids[2:]
        self.assert_invalid(
            "duplicate_row_id",
            replace(batch, row_ids=duplicate_ids),
            message="duplicate row_id",
        )
        bad_anchor = batch.anchor_state_id.clone()
        bad_anchor[0] = -1
        self.assert_invalid(
            "negative_anchor_id",
            replace(batch, anchor_state_id=bad_anchor),
            message="negative anchor_state_id",
        )


class PackageAndCpuSmokeTests(unittest.TestCase):
    def test_public_math_api_imports_without_rlinf(self):
        from gigpo.math import GiGPOBatch, GiGPOConfig, compute_gigpo, validate_batch

        self.assertTrue(GiGPOBatch)
        self.assertTrue(GiGPOConfig)
        self.assertTrue(callable(compute_gigpo))
        self.assertTrue(callable(validate_batch))

    def test_golden_batch_executes_on_cpu(self):
        from gigpo.math import compute_gigpo

        batch = golden_batch()
        output = compute_gigpo(batch, GiGPOConfig(gamma=0.5))
        self.assertEqual(output.discounted_step_return.device.type, "cpu")
        self.assertEqual(output.joint_advantage.device.type, "cpu")
        self.assertEqual(len(output.advantages), len(batch.row_ids))
        self.assertTrue(all(row.device.type == "cpu" for row in output.advantages))
        self.assertTrue(all(torch.isfinite(row).all() for row in output.advantages))


if __name__ == "__main__":
    unittest.main(verbosity=2)
