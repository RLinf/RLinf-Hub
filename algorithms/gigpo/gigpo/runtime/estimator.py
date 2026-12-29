# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Select native multi-turn GRPO or the registered GiGPO estimator."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import MutableMapping
    from typing import Any

from collections.abc import Mapping

import torch


def configure_estimator(algorithm_cfg: MutableMapping[str, Any]) -> None:
    """Resolve the GRPO shorthand to RLinf's native TokenRows estimator."""
    if algorithm_cfg["adv_type"] == "grpo":
        algorithm_cfg["adv_type"] = "grpo_dynamic"
    if algorithm_cfg["adv_type"] == "grpo_dynamic":
        if "advantage_mode" not in algorithm_cfg:
            algorithm_cfg["advantage_mode"] = "trajectory"
    elif algorithm_cfg["adv_type"] != "gigpo":
        raise ValueError("online acceptance requires gigpo or native grpo_dynamic")


def estimator_batch(batch: Mapping, algorithm_cfg: Mapping) -> Mapping:
    """Shape raw episode returns once, at the runtime Actor boundary.

    Input rewards repeat the raw episode outcome on each turn. Penalties are
    per-turn costs, summed once per trajectory. GiGPO owns its shaping inside
    the math adapter and must receive the original batch unchanged.
    """
    if algorithm_cfg["adv_type"] != "grpo_dynamic":
        return batch
    penalty = batch.get("extra:invalid_action_penalty")
    if penalty is None:
        return batch
    rewards = batch["rewards"]
    if (
        penalty.shape != rewards.shape
        or not torch.isfinite(penalty).all()
        or bool((penalty < 0).any())
    ):
        raise ValueError(
            "invalid-action penalties must be finite nonnegative reward-aligned values"
        )
    indices = torch.tensor(batch["idx_to_traj"], device=rewards.device)
    costs = torch.zeros(
        int(indices.max()) + 1, device=rewards.device, dtype=rewards.dtype
    )
    costs.index_add_(0, indices, penalty.to(rewards))
    return {**batch, "rewards": rewards - costs[indices]}
