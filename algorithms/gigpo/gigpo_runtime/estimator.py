# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Select native multi-turn GRPO or the registered GiGPO estimator."""

from collections.abc import Mapping

import torch


def configure_estimator(algorithm_cfg) -> None:
    """Resolve the GRPO shorthand to RLinf's native TokenRows estimator."""
    if algorithm_cfg["adv_type"] == "grpo":
        algorithm_cfg["adv_type"] = "grpo_dynamic"
    if algorithm_cfg["adv_type"] == "grpo_dynamic":
        if "advantage_mode" not in algorithm_cfg:
            algorithm_cfg["advantage_mode"] = "trajectory"
    elif algorithm_cfg["adv_type"] != "gigpo":
        raise ValueError("online acceptance requires gigpo or native grpo_dynamic")


def estimator_batch(batch: Mapping, algorithm_cfg: Mapping) -> Mapping:
    """Apply the same episode invalid-action cost to native GRPO rewards."""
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


def advantage_evidence(batch: Mapping, algorithm_cfg: Mapping) -> dict:
    """Compute independent evidence through the configured estimator."""
    from rlinf.algorithms.registry import calculate_adv_and_returns, get_advantage_spec
    from rlinf.algorithms.utils import build_dynamic_advantage_kwargs

    prepared = estimator_batch(batch, algorithm_cfg)
    kwargs = build_dynamic_advantage_kwargs(
        prepared, algorithm_cfg, task_type="reasoning"
    )
    advantages, _ = calculate_adv_and_returns(**kwargs)
    result = {
        "advantage_estimator": algorithm_cfg["adv_type"],
        "advantage_function": get_advantage_spec(
            algorithm_cfg["adv_type"]
        ).fn.__module__,
        "joint_advantage": [
            float(row[mask][0]) for row, mask in zip(advantages, batch["response_mask"])
        ],
    }
    if algorithm_cfg["adv_type"] == "gigpo":
        from gigpo_math import compute_gigpo

        from .adapter import build_math_batch

        values = compute_gigpo(*build_math_batch(**kwargs))
        result.update(
            episode_advantage=values.episode_advantage.tolist(),
            step_advantage=values.step_advantage.tolist(),
        )
    return result


def step_evidence(
    previous: list[dict], current: list[dict], version: int
) -> list[dict]:
    """Extract only new rank evidence while keeping Actor history cumulative."""
    if len(previous) != len(current):
        raise RuntimeError("Actor evidence rank count changed within an update")
    result = []
    for before, after in zip(previous, current):
        if (
            before["optimizer_steps"] != version - 1
            or after["optimizer_steps"] != version
        ):
            raise RuntimeError(
                "Actor ranks did not complete exactly one optimizer step"
            )
        item = dict(after)
        for key in ("steps", "dispatch", "logprob_checks"):
            start = len(before[key])
            if len(after[key]) < start:
                raise RuntimeError("Actor evidence history shrank: " + key)
            item[key] = after[key][start:]
        if len(item["steps"]) != 1 or not item["dispatch"]:
            raise RuntimeError("Actor update omitted optimizer or advantage evidence")
        result.append(item)
    return result
