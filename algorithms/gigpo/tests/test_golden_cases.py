# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Independent hand-calculated numerical cases for the GiGPO math module."""

import math
import unittest

import torch
from gigpo_math.contract import GiGPOConfig
from gigpo_math.core import compute_gigpo

from .fixtures import golden_batch, make_batch

GOLDEN_CASES_RUN = []


class GoldenCaseTests(unittest.TestCase):
    def test_hand_calculated_unequal_length_case(self):
        batch = golden_batch()
        output = compute_gigpo(batch, GiGPOConfig(gamma=0.5, step_advantage_weight=0.5))
        expected_discount = torch.tensor([1.0, 2.0, 3.0, 9.0])
        expected_episode = torch.tensor([1.0 / 3.0, 1.0 / 3.0, -2.0 / 3.0, 7.0])
        expected_step = torch.tensor([-1.0, 0.0, 1.0, 0.0])
        expected_joint = torch.tensor([-1.0 / 6.0, 1.0 / 3.0, -1.0 / 6.0, 7.0])
        self.assertTrue(
            torch.allclose(
                output.discounted_step_return, expected_discount, atol=1e-6, rtol=1e-5
            )
        )
        self.assertTrue(
            torch.allclose(
                output.episode_advantage, expected_episode, atol=1e-6, rtol=1e-5
            )
        )
        self.assertTrue(
            torch.allclose(output.step_advantage, expected_step, atol=1e-6, rtol=1e-5)
        )
        self.assertTrue(
            torch.allclose(output.joint_advantage, expected_joint, atol=1e-6, rtol=1e-5)
        )
        expected_tokens = (
            [0.0, -1.0 / 6.0],
            [0.0, 1.0 / 3.0, 1.0 / 3.0],
            [0.0, 0.0, -1.0 / 6.0],
            [0.0, 7.0],
        )
        for actual, expected in zip(output.advantages, expected_tokens):
            self.assertTrue(
                torch.allclose(actual, torch.tensor(expected), atol=1e-6, rtol=1e-5)
            )
        self.assertEqual(output.row_ids, batch.row_ids)
        self.assertEqual(
            [row.numel() for row in output.advantages], list(batch.row_lengths)
        )
        self.assertTrue(
            all(torch.equal(a, r) for a, r in zip(output.advantages, output.returns))
        )
        GOLDEN_CASES_RUN.extend(
            [
                "hand_discounted_returns",
                "hand_episode_advantage",
                "hand_step_advantage",
                "hand_joint_advantage",
                "ragged_response_projection",
                "returns_equal_advantages",
                "unequal_trajectory_turn_row_weighting",
            ]
        )

    def test_singletons_zero_and_near_zero_variance(self):
        singleton = make_batch(
            [
                {
                    "group_id": 0,
                    "episodes": [
                        {
                            "episode_id": 0,
                            "outcome": 2.5,
                            "rewards": [4.0],
                            "anchors": [1],
                        },
                    ],
                }
            ]
        )
        mean_out = compute_gigpo(singleton, GiGPOConfig(gamma=1.0))
        self.assertEqual(mean_out.episode_advantage.tolist(), [2.5])
        self.assertEqual(mean_out.step_advantage.tolist(), [0.0])
        GOLDEN_CASES_RUN.extend(
            ["episode_singleton_mean_norm", "step_singleton_mean_norm"]
        )

        epsilon = 1e-6
        std_out = compute_gigpo(
            singleton,
            GiGPOConfig(gamma=1.0, normalization_mode="mean_std_norm", epsilon=epsilon),
        )
        self.assertAlmostEqual(
            std_out.episode_advantage.item(), 2.5 / (1.0 + epsilon), places=6
        )
        self.assertEqual(std_out.step_advantage.item(), 0.0)
        GOLDEN_CASES_RUN.extend(
            ["episode_singleton_std_norm", "step_singleton_std_norm"]
        )

        zero_variance = make_batch(
            [
                {
                    "group_id": 0,
                    "episodes": [
                        {
                            "episode_id": 0,
                            "outcome": 1.0,
                            "rewards": [2.0],
                            "anchors": [7],
                        },
                        {
                            "episode_id": 1,
                            "outcome": 1.0,
                            "rewards": [2.0],
                            "anchors": [7],
                        },
                    ],
                }
            ]
        )
        zero_out = compute_gigpo(
            zero_variance,
            GiGPOConfig(normalization_mode="mean_std_norm", epsilon=epsilon),
        )
        self.assertTrue(
            torch.equal(zero_out.episode_advantage, torch.zeros(2, dtype=torch.float32))
        )
        self.assertTrue(
            torch.equal(zero_out.step_advantage, torch.zeros(2, dtype=torch.float32))
        )
        self.assertTrue(torch.isfinite(zero_out.joint_advantage).all().item())
        GOLDEN_CASES_RUN.append("zero_variance_positive_epsilon")

        near = make_batch(
            [
                {
                    "group_id": 0,
                    "episodes": [
                        {
                            "episode_id": 0,
                            "outcome": 1.0,
                            "rewards": [1.0],
                            "anchors": [1],
                        },
                        {
                            "episode_id": 1,
                            "outcome": 1.0000001192092896,
                            "rewards": [1.0000001192092896],
                            "anchors": [1],
                        },
                    ],
                }
            ]
        )
        near_out = compute_gigpo(
            near, GiGPOConfig(normalization_mode="mean_std_norm", epsilon=epsilon)
        )
        self.assertTrue(torch.isfinite(near_out.joint_advantage).all().item())
        GOLDEN_CASES_RUN.append("near_zero_variance_positive_epsilon")

    def test_gamma_weight_modes_and_composite_trajectory_key(self):
        one_episode = make_batch(
            [
                {
                    "group_id": 0,
                    "episodes": [
                        {
                            "episode_id": 0,
                            "outcome": 1.0,
                            "rewards": [1.0, 2.0],
                            "anchors": [3, 4],
                        },
                    ],
                }
            ]
        )
        for gamma in (0.0, 0.5, 0.95, 1.0):
            output = compute_gigpo(
                one_episode, GiGPOConfig(gamma=gamma, step_advantage_weight=0.0)
            )
            self.assertAlmostEqual(
                output.discounted_step_return[0].item(), 1.0 + gamma * 2.0, places=6
            )
            self.assertAlmostEqual(
                output.discounted_step_return[1].item(), 2.0, places=6
            )
            GOLDEN_CASES_RUN.append("gamma_{}".format(str(gamma).replace(".", "_")))

        grouped = make_batch(
            [
                {
                    "group_id": 10,
                    "episodes": [
                        {
                            "episode_id": 0,
                            "outcome": 1.0,
                            "rewards": [1.0, 2.0],
                            "anchors": [1, 2],
                        },
                    ],
                },
                {
                    "group_id": 11,
                    "episodes": [
                        {
                            "episode_id": 0,
                            "outcome": 3.0,
                            "rewards": [10.0, 0.0],
                            "anchors": [1, 2],
                        },
                    ],
                },
            ]
        )
        output = compute_gigpo(grouped, GiGPOConfig(gamma=0.5))
        self.assertTrue(
            torch.equal(
                output.discounted_step_return, torch.tensor([2.0, 2.0, 10.0, 0.0])
            )
        )
        GOLDEN_CASES_RUN.append("group_local_episode_id_composite_key")

        weighted = make_batch(
            [
                {
                    "group_id": 0,
                    "episodes": [
                        {
                            "episode_id": 0,
                            "outcome": 0.0,
                            "rewards": [1.0],
                            "anchors": [9],
                        },
                        {
                            "episode_id": 1,
                            "outcome": 2.0,
                            "rewards": [3.0],
                            "anchors": [9],
                        },
                    ],
                }
            ]
        )
        norm = compute_gigpo(
            weighted,
            GiGPOConfig(
                gamma=0.0, normalization_mode="mean_norm", step_advantage_weight=0.0
            ),
        )
        self.assertTrue(torch.equal(norm.episode_advantage, torch.tensor([-1.0, 1.0])))
        self.assertTrue(torch.equal(norm.joint_advantage, norm.episode_advantage))
        GOLDEN_CASES_RUN.append("zero_step_weight")

        std = compute_gigpo(
            weighted,
            GiGPOConfig(
                gamma=0.0,
                normalization_mode="mean_std_norm",
                epsilon=1e-6,
                step_advantage_weight=1.0,
            ),
        )
        expected = 2.0 / (math.sqrt(2.0) + 1e-6)
        self.assertAlmostEqual(std.joint_advantage[0].item(), -expected, places=6)
        self.assertAlmostEqual(std.joint_advantage[1].item(), expected, places=6)
        GOLDEN_CASES_RUN.append("mean_std_norm_hand_calculation")


if __name__ == "__main__":
    unittest.main(verbosity=2)
