# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Checks for the standard-library float64 specification oracle."""

import unittest

from gigpo.math import GiGPOConfig
from gigpo.math.core import compute_gigpo

from .differential_support import assert_outputs_close, independent_result_for_batch
from .fixtures import golden_batch


class IndependentOracleTests(unittest.TestCase):
    def test_oracle_agrees_with_hand_checked_source_first_fixture(self):
        batch = golden_batch()
        config = GiGPOConfig(gamma=0.5, step_advantage_weight=0.5)
        actual = compute_gigpo(batch, config)
        expected = independent_result_for_batch(batch, config)

        self.assertEqual(expected.row_ids, batch.row_ids)
        self.assertEqual(expected.discounted_step_return, (1.0, 2.0, 3.0, 9.0))
        for actual_value, hand_value in zip(
            expected.episode_advantage, (1.0 / 3.0, 1.0 / 3.0, -2.0 / 3.0, 7.0)
        ):
            self.assertAlmostEqual(actual_value, hand_value, delta=1e-15)
        self.assertEqual(expected.step_advantage, (-1.0, 0.0, 1.0, 0.0))
        self.assertEqual(expected.returns, expected.advantages)
        assert_outputs_close(self, actual, expected, "Hub vs independent oracle")


if __name__ == "__main__":
    unittest.main(verbosity=2)
