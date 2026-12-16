# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Import smoke test for the standalone math package."""

import unittest

from gigpo_math import GiGPOBatch, GiGPOConfig, compute_gigpo, validate_batch


class PackageImportTests(unittest.TestCase):
    def test_public_math_api_imports_without_rlinf(self):
        self.assertTrue(GiGPOBatch)
        self.assertTrue(GiGPOConfig)
        self.assertTrue(callable(compute_gigpo))
        self.assertTrue(callable(validate_batch))


if __name__ == "__main__":
    unittest.main()
