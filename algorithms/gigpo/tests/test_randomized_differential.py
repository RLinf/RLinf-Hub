# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Small reproducible Hub-to-float64-oracle differential sample."""

import unittest

from gigpo.math.core import compute_gigpo

from .differential_support import (
    RANDOM_CASES,
    assert_outputs_close,
    independent_result_for_batch,
    randomized_cases,
)


class RandomizedDifferentialTests(unittest.TestCase):
    def test_fixed_seed_cases_match_independent_oracle(self):
        case_count = 0
        for name, batch, config in randomized_cases():
            with self.subTest(case=name):
                actual = compute_gigpo(batch, config)
                expected = independent_result_for_batch(batch, config)
                assert_outputs_close(
                    self, actual, expected, f"{name} Hub vs float64 oracle"
                )
                case_count += 1
        self.assertEqual(case_count, RANDOM_CASES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
