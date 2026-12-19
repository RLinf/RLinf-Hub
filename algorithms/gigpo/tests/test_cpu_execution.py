# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Run the migrated math core with CPU tensors only."""

import unittest

import torch
from gigpo.math import GiGPOConfig, compute_gigpo

from .fixtures import golden_batch


class CpuExecutionTests(unittest.TestCase):
    def test_golden_batch_executes_on_cpu(self):
        batch = golden_batch()
        output = compute_gigpo(batch, GiGPOConfig(gamma=0.5))

        self.assertEqual(output.discounted_step_return.device.type, "cpu")
        self.assertEqual(output.joint_advantage.device.type, "cpu")
        self.assertEqual(len(output.advantages), len(batch.row_ids))
        self.assertTrue(all(row.device.type == "cpu" for row in output.advantages))
        self.assertTrue(all(torch.isfinite(row).all() for row in output.advantages))


if __name__ == "__main__":
    unittest.main()
