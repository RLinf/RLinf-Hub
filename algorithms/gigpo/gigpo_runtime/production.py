# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Lossless per-group native Worker transport. No pinned Core modifications."""

import copy

import torch
from gigpo_math import ContractError
from rlinf.data.schema.reasoning_results import DynamicRolloutResult


def require(ok, msg):
    if not ok:
        raise ContractError(msg)


def require_sampling_temperature(algorithm_cfg):
    """Reject a learner temperature that differs from the fixed rollout policy."""
    temperature = algorithm_cfg.get("sampling_params", {}).get("temperature")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or temperature != 1.0
    ):
        raise ValueError(
            "GiGPO online sampling requires algorithm.sampling_params.temperature=1.0; "
            f"got {temperature!r}"
        )


def resolve_rollout_precision(cfg):
    """Sample in the Actor's compute precision unless a legal one is forced."""
    requested = str(cfg.gigpo.get("rollout_precision", "auto"))
    if requested == "auto":
        requested = str(cfg.actor.fsdp_config.mixed_precision.param_dtype)
    resolved = {"float32": "fp32", "bfloat16": "bf16"}.get(requested, requested)
    if resolved not in ("fp32", "bf16"):
        raise ValueError(
            "rollout precision must be fp32, bf16 or auto, got " + requested
        )
    return resolved


def require_group_split(groups_per_step, dp_world_size):
    """Every data-parallel rank must receive at least one complete prompt group."""
    if type(groups_per_step) is not int or type(dp_world_size) is not int:
        raise ValueError("rollout group and data-parallel rank counts must be integers")
    if dp_world_size < 1 or groups_per_step < 1 or groups_per_step % dp_world_size:
        raise ValueError(
            f"data.rollout_batch_size={groups_per_step} cannot be split over {dp_world_size} data-parallel Actor ranks; "
            "set it to the number of rollout groups collected per step"
        )


def require_matching_precision(recorded, actor_precision):
    """Replay is only meaningful when behavior and learner share one numerical policy."""
    if recorded != actor_precision:
        raise ValueError(
            f"replay behavior logprobs were sampled in {recorded} but this Actor computes in {actor_precision}; "
            "record matching evidence instead of comparing across precisions"
        )


def require_matching_attention(recorded, current):
    """Reject replay from a different attention implementation."""
    if recorded != current:
        raise ValueError(
            f"replay attention backend {recorded} differs from Actor backend {current}; "
            "collect matching behavior evidence"
        )


def to_rollout_result(batch, catalog, group_size):
    """One sealed group per channel item; behavior/reference semantics preserved."""
    n = len(batch["input_ids"])
    require(
        n > 0 and set(batch["idx_to_traj"]) == set(range(group_size)),
        "transport accepts exactly one complete local prompt group",
    )
    fields = {}
    for key, value in batch.items():
        if not key.startswith("extra:"):
            continue
        require(
            torch.is_tensor(value),
            "training extra fields must be tensors; keep text metadata in group catalog",
        )
        fields[key[6:]] = value.tolist()
    result = DynamicRolloutResult(
        num_sequence=n,
        group_size=group_size,
        idx_to_traj=list(batch["idx_to_traj"]),
        input_ids=[v.tolist() for v in batch["input_ids"]],
        prompt_lengths=batch["prompt_lengths"].tolist(),
        response_lengths=batch["response_lengths"].tolist(),
        is_end=batch["is_end"].tolist(),
        rewards=batch["rewards"].tolist(),
        extra_fields_train=fields,
        extra_fields_group={"gigpo_catalog": copy.deepcopy(catalog)},
    )
    if "rollout_logprobs" in batch:
        result.rollout_logprobs = [
            v[int(p) :].tolist()
            for v, p in zip(batch["rollout_logprobs"], batch["prompt_lengths"])
        ]
    if "recomputed_logprobs" in batch:
        result.recomputed_logprobs = batch["recomputed_logprobs"]
    return result


def finalize_worker_batch(batch, results, group_size):
    """Rebase complete manifests exactly like Core idx_to_traj merging.

    Ragged legal-token supports become per-row integer matrices, so native row
    padding, splitting and shuffle preserve them after extra metadata is dropped.
    Trajectory packing is intentionally unsupported for these action-level tries.
    """
    manifests = []
    constraints = []
    modes = set()
    require(
        isinstance(results, list) and len(results) > 0,
        "no rollout result reached this data-parallel rank; data.rollout_batch_size "
        "must be a positive multiple of the data-parallel world size",
    )
    for g, result in enumerate(results):
        require(result.group_size == group_size, "group-size mismatch")
        original = result.to_actor_batch()
        table = original["extra:gigpo_manifest"]
        require(
            table.ndim == 3
            and table.shape[1] == group_size
            and torch.equal(table, table[:1].expand_as(table)),
            "inconsistent per-group manifest",
        )
        m = table[0].clone()
        require(
            set(m[:, 0].tolist()) == set(range(group_size)), "nonlocal source manifest"
        )
        m[:, 0] += g * group_size
        manifests.append(m)
        catalog = result.extra_fields_group["gigpo_catalog"]
        mode = catalog.get("generation_mode", "constrained")
        modes.add(mode)
        require(len(modes) == 1, "cannot mix free-form and constrained distributions")
        if mode == "free_form":
            require(
                all(c is None for c in catalog["constraints"]),
                "free-form records must not contain legal token supports",
            )
            continue
        require(mode == "constrained", "unknown sampling distribution")
        for i in original["extra:constraint_id"].tolist():
            choices = catalog["constraints"][i]
            require(
                choices
                and all(
                    c and all(type(t) is int and t >= 0 for t in c) for c in choices
                ),
                "missing actual legal token support",
            )
            width = max(map(len, choices))
            matrix = torch.full((len(choices), width), -1, dtype=torch.int64)
            for j, tokens in enumerate(choices):
                matrix[j, : len(tokens)] = torch.tensor(tokens)
            constraints.append(matrix)
    if modes == {"constrained"}:
        require(
            len(constraints) == len(batch["input_ids"]), "constraint row order lost"
        )
    require(len({m.shape[1] for m in manifests}) == 1, "cannot mix manifest versions")
    table = torch.cat(manifests, dim=0)
    batch["extra:gigpo_manifest"] = table.unsqueeze(0).repeat(
        len(batch["input_ids"]), 1, 1
    )
    if modes == {"constrained"}:
        batch["gigpo_constraints"] = constraints
    # Native training removes idx_to_traj and extra:* after advantage dispatch.
    # Keep only tensor diagnostics needed by the subsequent training forward.
    batch["gigpo_trace_trajectory_index"] = torch.as_tensor(
        batch["idx_to_traj"], dtype=torch.int64
    )
    for key in ("turn_index", "policy_version"):
        if "extra:" + key in batch:
            batch["gigpo_trace_" + key] = batch["extra:" + key]
    return batch


def merge_rollout_results(results, group_size):
    batch = DynamicRolloutResult.merge_batches(
        [r.to_actor_batch() for r in results], group_size
    )
    return finalize_worker_batch(batch, results, group_size)
