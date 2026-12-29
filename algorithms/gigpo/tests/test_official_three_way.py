# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Three-way comparison against the pinned fixed source when available."""

import unittest

from gigpo.math.core import compute_gigpo

from .differential_support import (
    RANDOM_CASES,
    assert_outputs_close,
    independent_result_for_batch,
    randomized_cases,
)
from .reference_oracle import (
    reference_source_available,
    run_official_reference,
    verify_source_sha256,
)


class OfficialThreeWayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not reference_source_available():
            raise unittest.SkipTest(
                "requires GIGPO_REFERENCE_ROOT pointing to the pinned GiGPO checkout"
            )
        # Missing source skips, while a changed source hash is a hard failure.
        verify_source_sha256()

    def test_all_seeded_cases_compare_each_pair(self):
        case_count = 0
        for name, batch, config in randomized_cases():
            with self.subTest(case=name):
                hub = compute_gigpo(batch, config)
                independent = independent_result_for_batch(batch, config)
                official, metadata = run_official_reference(batch, config)
                self.assertEqual(
                    metadata["source_sha256"],
                    "fa709b91baf2331c4857fee32a249c4ca8d8d69e864d1e71f08730cc8c5cc456",
                )
                assert_outputs_close(self, hub, official, f"{name} Hub vs official")
                assert_outputs_close(
                    self, hub, independent, f"{name} Hub vs independent"
                )
                assert_outputs_close(
                    self, official, independent, f"{name} official vs independent"
                )
                case_count += 1
        self.assertEqual(case_count, RANDOM_CASES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
