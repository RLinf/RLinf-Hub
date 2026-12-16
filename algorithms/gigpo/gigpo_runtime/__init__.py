# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""GiGPO extension entry; importing the math package never imports RLinf."""


def register() -> None:
    """Register the real critic-free estimator, rejecting name collisions."""
    from rlinf.algorithms.registry import (
        ADV_REGISTRY,
        get_advantage_spec,
        register_advantage,
    )

    from .adapter import compute_gigpo_advantages

    existing = ADV_REGISTRY.get("gigpo")
    if existing is not None:
        spec = get_advantage_spec("gigpo")
        fn = getattr(existing, "__wrapped__", existing)
        if (
            fn is not compute_gigpo_advantages
            or not spec.dynamic
            or spec.requires_critic
            or not spec.requires_group_baseline
        ):
            raise RuntimeError("gigpo registry entry conflicts with this extension")
        return
    register_advantage(
        "gigpo", dynamic=True, requires_critic=False, requires_group_baseline=True
    )(compute_gigpo_advantages)
