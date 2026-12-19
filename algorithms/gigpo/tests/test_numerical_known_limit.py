# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Traceable diagnostic for the accepted source-compatible float32 limit."""

import math
import unittest

import torch
from gigpo.math import GiGPOConfig
from gigpo.math.core import compute_gigpo

from .differential_support import independent_result_for_batch
from .fixtures import make_batch
from .reference_oracle import reference_source_available, run_official_reference


def extreme_outcome_batch():
    return make_batch(
        [
            {
                "group_id": 23,
                "episodes": [
                    {
                        "episode_id": 41,
                        "outcome": 3e38,
                        "rewards": [0.0],
                        "anchors": [7],
                    },
                    {
                        "episode_id": 83,
                        "outcome": -3e38,
                        "rewards": [0.0],
                        "anchors": [11],
                    },
                ],
            }
        ]
    )


class NumericalKnownLimitTests(unittest.TestCase):
    def test_extreme_finite_outcomes_record_source_limit(self):
        batch = extreme_outcome_batch()
        config = GiGPOConfig(
            normalization_mode="mean_std_norm", epsilon=1e-6, step_advantage_weight=0.0
        )
        hub = compute_gigpo(batch, config)
        independent = independent_result_for_batch(batch, config)

        # The float64 specification retains a finite sample std and nonzero
        # normalized advantages; this is intentionally outside parity PASS.
        high = float(batch.episode_outcome[0].item())
        low = float(batch.episode_outcome[1].item())
        expected_std = math.sqrt((high**2 + low**2) / 1.0)
        self.assertTrue(math.isfinite(expected_std))
        self.assertAlmostEqual(
            independent.episode_advantage[0], high / expected_std, delta=1e-14
        )
        self.assertAlmostEqual(
            independent.episode_advantage[1], low / expected_std, delta=1e-14
        )

        source_values = torch.tensor([3e38, -3e38], dtype=torch.float32)
        source_mean = float(torch.mean(source_values).item())
        source_std = float(torch.std(source_values, correction=1).item())
        self.assertEqual(source_mean, 0.0)
        self.assertTrue(math.isinf(source_std))
        self.assertEqual(hub.episode_advantage.tolist(), [0.0, -0.0])

    def test_official_extreme_finite_source_limit(self):
        if not reference_source_available():
            raise unittest.SkipTest("optional pinned GiGPO reference unavailable")
        batch = extreme_outcome_batch()
        config = GiGPOConfig(
            normalization_mode="mean_std_norm", epsilon=1e-6, step_advantage_weight=0.0
        )
        official, _ = run_official_reference(batch, config)
        self.assertEqual(official.episode_advantage.tolist(), [0.0, -0.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
