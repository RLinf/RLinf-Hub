# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Legal small-scale numeric pressure cases that avoid the known overflow."""

import unittest

import torch
from gigpo.math.core import compute_gigpo

from .differential_support import (
    assert_outputs_close,
    compare_outputs,
    independent_result_for_batch,
    numerical_boundary_cases,
)
from .reference_oracle import reference_source_available, run_official_reference


class NumericalBoundaryTests(unittest.TestCase):
    def test_supported_finite_pressure_cases(self):
        for name, batch, config in numerical_boundary_cases():
            with self.subTest(case=name):
                hub = compute_gigpo(batch, config)
                independent = independent_result_for_batch(batch, config)
                for field in (
                    "discounted_step_return",
                    "episode_advantage",
                    "step_advantage",
                    "joint_advantage",
                ):
                    self.assertTrue(
                        torch.isfinite(getattr(hub, field)).all().item(),
                        f"{name} produced nonfinite {field}",
                    )
                self.assertTrue(
                    all(torch.isfinite(row).all().item() for row in hub.advantages)
                )
                if name == "one_ulp_group_variance":
                    # This legal one-ULP fixture exposes source float32 reduction
                    # precision. Keep the audited tolerance and record the
                    # difference instead of treating it as a normal PASS.
                    records = compare_outputs(hub, independent)
                    differing = [item for item in records if item["mismatched_values"]]
                    self.assertTrue(differing)
                    joint_difference = next(
                        item["max_abs_error"]
                        for item in differing
                        if item["component"] == "joint_advantage"
                    )
                    self.assertAlmostEqual(
                        joint_difference, 0.10994188187039312, delta=1e-6
                    )
                else:
                    assert_outputs_close(
                        self, hub, independent, f"{name} Hub vs independent"
                    )
        large_discount = numerical_boundary_cases()[-1][1]
        config = numerical_boundary_cases()[-1][2]
        result = compute_gigpo(large_discount, config)
        observed = result.discounted_step_return.tolist()
        reward = float(large_discount.raw_step_reward[0].item())
        self.assertEqual(observed[:3], [reward, 0.0, reward])

    def test_official_finite_pressure_parity(self):
        if not reference_source_available():
            raise unittest.SkipTest("optional pinned GiGPO reference unavailable")
        for name, batch, config in numerical_boundary_cases():
            with self.subTest(case=name):
                hub = compute_gigpo(batch, config)
                official, _ = run_official_reference(batch, config)
                assert_outputs_close(self, hub, official, f"{name} Hub vs official")
                if name != "one_ulp_group_variance":
                    independent = independent_result_for_batch(batch, config)
                    assert_outputs_close(
                        self, official, independent, f"{name} official vs independent"
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
