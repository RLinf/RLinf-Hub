# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Acceptance evidence helpers for the bounded online recipe."""

from collections.abc import Mapping


def advantage_evidence(batch: Mapping, algorithm_cfg: Mapping) -> dict:
    """Evaluate the configured RLinf estimator on a captured rollout batch."""
    from rlinf.algorithms.registry import calculate_adv_and_returns, get_advantage_spec
    from rlinf.algorithms.utils import build_dynamic_advantage_kwargs

    from gigpo.runtime.estimator import estimator_batch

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
        from gigpo.math import compute_gigpo
        from gigpo.runtime.adapter import build_math_batch

        values = compute_gigpo(*build_math_batch(**kwargs))
        result.update(
            episode_advantage=values.episode_advantage.tolist(),
            step_advantage=values.step_advantage.tolist(),
        )
    return result


def step_evidence(
    previous: list[dict], current: list[dict], version: int
) -> list[dict]:
    """Select this update's measurements from the actor's cumulative history."""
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
