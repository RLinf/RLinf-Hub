# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Numerical comparison metrics for Hub/reference parity."""

import torch

RTOL = 1e-5
ATOL = 1e-6
RELATIVE_ZERO_CUTOFF = 1e-12


def flatten_rows(rows):
    if torch.is_tensor(rows):
        return rows.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    return torch.cat(
        tuple(
            row.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
            for row in rows
        )
    )


def shape_signature(rows):
    if torch.is_tensor(rows):
        return (tuple(rows.shape),)
    return tuple(tuple(row.shape) for row in rows)


def measure(case_name, component, actual, expected):
    actual_shape = shape_signature(actual)
    expected_shape = shape_signature(expected)
    actual = flatten_rows(actual)
    expected = flatten_rows(expected)
    shape_mismatch = (
        actual_shape != expected_shape or actual.numel() != expected.numel()
    )
    count = min(actual.numel(), expected.numel())
    actual = actual[:count]
    expected = expected[:count]
    actual_finite = torch.isfinite(actual)
    expected_finite = torch.isfinite(expected)
    nonfinite_count = int(
        (~actual_finite).sum().item() + (~expected_finite).sum().item()
    )
    if count == 0:
        return {
            "case": case_name,
            "component": component,
            "compared_values": 0,
            "max_abs_error": 0.0,
            "mean_abs_error": 0.0,
            "max_relative_error": 0.0,
            "relative_values_excluded_near_zero": 0,
            "mismatched_count": 0,
            "nonfinite_count": nonfinite_count,
            "shape_mismatch": shape_mismatch,
            "rtol": RTOL,
            "atol": ATOL,
        }
    safe = actual_finite & expected_finite
    differences = torch.zeros_like(actual)
    differences[safe] = torch.abs(actual[safe] - expected[safe])
    if safe.any().item():
        max_abs = float(differences[safe].max().item())
        mean_abs = float(differences[safe].mean().item())
    else:
        max_abs = float("inf") if nonfinite_count else 0.0
        mean_abs = max_abs
    relative_mask = safe & (torch.abs(expected) > RELATIVE_ZERO_CUTOFF)
    excluded = int((safe & ~relative_mask).sum().item())
    if relative_mask.any().item():
        relative = differences[relative_mask] / torch.abs(expected[relative_mask])
        max_relative = float(relative.max().item())
    else:
        max_relative = 0.0
    close = torch.isclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=False)
    mismatch_count = (
        int((~close).sum().item())
        + abs(actual.numel() - expected.numel())
        + int(shape_mismatch and actual.numel() == expected.numel())
    )
    return {
        "case": case_name,
        "component": component,
        "compared_values": count,
        "max_abs_error": max_abs,
        "mean_abs_error": mean_abs,
        "max_relative_error": max_relative,
        "relative_values_excluded_near_zero": excluded,
        "mismatched_count": mismatch_count,
        "nonfinite_count": nonfinite_count,
        "shape_mismatch": shape_mismatch,
        "rtol": RTOL,
        "atol": ATOL,
    }


def components(prototype, oracle):
    return (
        (
            "discounted_step_return",
            prototype.discounted_step_return,
            oracle.discounted_step_return,
        ),
        ("episode_advantage", prototype.episode_advantage, oracle.episode_advantage),
        ("step_advantage", prototype.step_advantage, oracle.step_advantage),
        ("joint_advantage", prototype.joint_advantage, oracle.joint_advantage),
        ("response_token_advantages", prototype.advantages, oracle.advantages),
        ("returns", prototype.returns, oracle.returns),
    )
