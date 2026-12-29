# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Validated pre-pack TokenRows bridge to the unchanged CPU mathematical core."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rlinf.data.schema.actor_batch import TokenRows

from collections.abc import Mapping
from typing import Any

import torch

from gigpo.math import (
    ContractError,
    EpisodeManifest,
    GiGPOBatch,
    GiGPOConfig,
    PromptGroupManifest,
    compute_gigpo,
    validate_batch,
)

from .validation import require


def vector(value: Any, dtype: torch.dtype, n: int, name: str) -> torch.Tensor:
    """Validate dtype before copying a necessary aligned column to CPU."""
    require(isinstance(value, torch.Tensor), name + " must be a tensor")
    require(
        value.dtype == dtype and value.ndim == 1 and value.numel() == n,
        f"{name} expected {dtype} vector of length {n}; got dtype={value.dtype}, shape={tuple(value.shape)}",
    )
    return value.detach().to("cpu").clone()


def build_math_batch(
    rewards: torch.Tensor,
    loss_mask: TokenRows,
    group_size: int,
    idx_to_traj: Sequence[int],
    extra_fields: Mapping[str, torch.Tensor],
    prompt_lengths: torch.Tensor,
    is_end: torch.Tensor,
    gamma: float,
    algorithm_cfg: Mapping[str, Any],
    **kwargs: Any,
) -> tuple[GiGPOBatch, GiGPOConfig]:
    """Build a checked batch using an independently owned, full manifest table.

    Manifest v1 is int64 [N,E,3]; opt-in v2 is [N,E,4] with declared cap. Both are identical on every row.
    Each table record is (rebased trajectory ID, expected turn count, terminal
    code), with code 1=goal and 2=true failure. Only explicit v2 permits full cap-length code3 prefixes.
    The producer must establish E and counts before filtering and rebase the
    complete table alongside Core trajectory offsets. Repetition preserves a
    manifest even when every received row of an episode/group is lost.
    """
    require(isinstance(algorithm_cfg, Mapping), "algorithm_cfg must be a mapping")
    require(isinstance(extra_fields, Mapping), "extra_fields must be a mapping")
    require(
        type(group_size) is int and group_size > 1,
        f"group_size must exceed one; got {group_size!r}",
    )
    require(
        isinstance(loss_mask, list) and len(loss_mask) > 0,
        "loss_mask must be nonempty TokenRows",
    )
    n = len(loss_mask)
    require(
        isinstance(idx_to_traj, list)
        and len(idx_to_traj) == n
        and all(type(x) is int and x >= 0 for x in idx_to_traj),
        "idx_to_traj must contain aligned nonnegative integer identities",
    )
    require(
        kwargs.get("task_type", "reasoning") == "reasoning",
        "only reasoning is supported",
    )
    require(kwargs.get("kl_beta", 0.0) == 0.0, "reward KL is unsupported")
    require(
        not kwargs.get("normalize_advantages", False),
        "external normalization is unsupported",
    )
    require(
        not kwargs.get("use_reinpp_baseline", False), "reinpp baseline is unsupported"
    )
    require(kwargs.get("values") is None, "critic values are unsupported")
    require(
        algorithm_cfg.get("adv_type", "gigpo").lower() == "gigpo",
        "adv_type must be gigpo",
    )
    for key in (
        "normalize_advantages",
        "use_reinpp_baseline",
        "importance_sampling_fix",
    ):
        require(not algorithm_cfg.get(key, False), key + " is unsupported")
    for key in ("kl_beta", "reinpp_kl_beta"):
        require(algorithm_cfg.get(key, 0.0) == 0.0, key + " is unsupported")
    require(
        algorithm_cfg.get("group_size", group_size) == group_size,
        "group_size configuration mismatch",
    )
    require(algorithm_cfg.get("gamma", gamma) == gamma, "gamma configuration mismatch")
    require(
        "advantage_mode" not in algorithm_cfg,
        "advantage_mode is unsupported; use gigpo_mode",
    )
    allowed = {"gigpo_mode", "gigpo_epsilon", "gigpo_manifest_version"}
    require(
        not any(k.startswith("gigpo_") and k not in allowed for k in algorithm_cfg),
        "unknown gigpo configuration",
    )
    version = algorithm_cfg.get("gigpo_manifest_version")
    require(
        type(version) is int and version in (1, 2),
        "gigpo_manifest_version must be 1 or 2",
    )
    require(
        "gigpo_mode" in algorithm_cfg and "step_advantage_w" in algorithm_cfg,
        "explicit gigpo_mode and step_advantage_w are required",
    )
    config = GiGPOConfig(
        gamma=gamma,
        normalization_mode=algorithm_cfg["gigpo_mode"],
        epsilon=algorithm_cfg.get("gigpo_epsilon", 1e-6),
        step_advantage_weight=algorithm_cfg["step_advantage_w"],
    )
    raw_outcome = vector(rewards, torch.float32, n, "rewards")
    raw_step = vector(
        extra_fields.get("step_rewards"), torch.float32, n, "step_rewards"
    )
    penalty_value = extra_fields.get("invalid_action_penalty")
    if penalty_value is None:
        penalty = torch.zeros(n, dtype=torch.float32)
    else:
        penalty = vector(penalty_value, torch.float32, n, "invalid_action_penalty")
    require(
        torch.isfinite(penalty).all().item() and bool((penalty >= 0).all()),
        "invalid action penalty must be finite and nonnegative",
    )
    # Match pinned GiGPO while retaining the core contract that every turn in
    # one episode carries one identical episode outcome. Aggregate the final-
    # token penalties per episode; keep the step penalty row-local.
    trajectory_ids = torch.as_tensor(idx_to_traj, dtype=torch.int64)
    _, inverse = torch.unique(trajectory_ids, sorted=True, return_inverse=True)
    episode_totals = torch.zeros(int(inverse.max()) + 1, dtype=torch.float32)
    episode_totals.index_add_(0, inverse, penalty)
    episode_penalty = episode_totals[inverse]
    outcome = raw_outcome - episode_penalty
    step = raw_step - penalty
    turn = vector(extra_fields.get("turn_index"), torch.int64, n, "turn_index")
    anchor = vector(
        extra_fields.get("anchor_state_id"), torch.int64, n, "anchor_state_id"
    )
    prompts = vector(prompt_lengths, torch.int32, n, "prompt_lengths")
    vector(
        is_end, torch.bool, n, "is_end"
    )  # sequence signal only, never terminal evidence
    terminal = vector(
        extra_fields.get("termination_code"), torch.int64, n, "termination_code"
    )
    table = extra_fields.get("gigpo_manifest")
    expected_width = 3 if version == 1 else 4
    actual_shape = tuple(table.shape) if isinstance(table, torch.Tensor) else None
    actual_dtype = (
        str(table.dtype) if isinstance(table, torch.Tensor) else type(table).__name__
    )
    if not (
        isinstance(table, torch.Tensor)
        and table.dtype == torch.int64
        and table.ndim == 3
        and table.shape[0] == n
        and table.shape[2] == expected_width
        and table.shape[1] > 0
    ):
        raise ContractError(
            f"gigpo_manifest expected int64 [N,E,{expected_width}] with N={n}; "
            f"got dtype={actual_dtype}, shape={actual_shape}"
        )
    table = table.detach().to("cpu").clone()
    require(
        torch.equal(table, table[0].unsqueeze(0).expand_as(table)),
        "inconsistent manifest copies",
    )
    records = table[0].tolist()
    expected = {}
    for record in records:
        trajectory, count, code = record[:3]
        if version == 1:
            require(
                trajectory >= 0 and count > 0 and code in (1, 2),
                "manifest requires complete true-terminal episodes",
            )
        else:
            cap = record[3]
            require(
                trajectory >= 0 and cap > 0 and 0 < count <= cap and code in (1, 2, 3),
                "invalid bounded rollout manifest",
            )
            require(
                code != 3 or count == cap,
                "truncation requires the entire declared prefix",
            )
        require(trajectory not in expected, "duplicate manifest episode")
        expected[trajectory] = (count, code)
    groups = sorted({t // group_size for t in expected})
    for g in groups:
        require(
            {t for t in expected if t // group_size == g}
            == set(range(g * group_size, (g + 1) * group_size)),
            "manifest group membership is incomplete",
        )
    require(
        set(idx_to_traj) == set(expected),
        "received episodes do not match trusted manifest",
    )
    for i, trajectory in enumerate(idx_to_traj):
        require(
            terminal[i].item() == expected[trajectory][1],
            "terminal/truncation metadata mismatch",
        )
    if version == 2:
        env_done = vector(extra_fields.get("env_done"), torch.bool, n, "env_done")
        env_won = vector(extra_fields.get("env_won"), torch.bool, n, "env_won")
        for i, trajectory in enumerate(idx_to_traj):
            count, code = expected[trajectory]
            final = int(turn[i]) == count - 1
            require(
                not bool(env_done[i]) or final,
                "environment ended before last retained action",
            )
            require(
                not bool(env_won[i]) or (bool(env_done[i]) and final and code == 1),
                "won/done/termination mismatch",
            )
            if final and code == 1:
                require(
                    bool(env_won[i]) and bool(env_done[i]),
                    "goal lacks observed won/done",
                )
            if code == 3:
                require(not bool(env_won[i]), "won episode cannot be labeled truncated")
            if final and code == 2:
                lost = vector(extra_fields.get("env_lost"), torch.bool, n, "env_lost")
                require(
                    bool(lost[i]) and bool(env_done[i]) and not bool(env_won[i]),
                    "true failure needs independently observed lost evidence",
                )
    if "anchor_reference" in extra_fields:
        ref = vector(
            extra_fields["anchor_reference"], torch.int64, n, "anchor_reference"
        )
        require(torch.equal(ref, anchor), "anchor differs from trusted reference")
    masks = []
    for i, mask in enumerate(loss_mask):
        require(
            isinstance(mask, torch.Tensor)
            and mask.dtype == torch.bool
            and mask.ndim == 1,
            "loss_mask rows must be bool vectors",
        )
        require(
            0 <= prompts[i].item() < mask.numel(), "prompt length is outside token row"
        )
        mask = mask.detach().to("cpu").clone()
        require(
            not mask[: int(prompts[i])].any().item(), "prompt positions must be masked"
        )
        masks.append(mask)
    batch = GiGPOBatch(
        row_ids=tuple(f"traj{t}_turn{int(k)}" for t, k in zip(idx_to_traj, turn)),
        episode_outcome=outcome,
        raw_step_reward=step,
        prompt_group_id=tuple(t // group_size for t in idx_to_traj),
        episode_id=tuple(idx_to_traj),
        turn_index=turn,
        anchor_state_id=anchor,
        response_masks=tuple(masks),
        row_lengths=tuple(m.numel() for m in masks),
        episode_manifests=tuple(
            EpisodeManifest(t // group_size, t, count, True)
            for t, (count, _) in sorted(expected.items())
        ),
        prompt_group_manifests=tuple(
            PromptGroupManifest(g, tuple(range(g * group_size, (g + 1) * group_size)))
            for g in groups
        ),
    )
    validate_batch(batch, config)
    return batch, config


def compute_gigpo_advantages(
    rewards: torch.Tensor,
    loss_mask: TokenRows,
    group_size: int,
    idx_to_traj: Sequence[int],
    extra_fields: Mapping[str, torch.Tensor],
    prompt_lengths: torch.Tensor,
    is_end: torch.Tensor,
    gamma: float,
    algorithm_cfg: Mapping[str, Any],
    **kwargs: Any,
) -> tuple[TokenRows, None]:
    """Return CPU float32 TokenRows and None for the critic-free FSDP caller.

    No loss-mask positions are shifted. Core FSDP accepts CPU output and calls
    row.cpu(); no output accelerator round trip is required. GPU transfers are
    not validated by the CPU-only tests. Unrelated generic Core kwargs such as
    logprob/ref_logprob are unused when reward KL is zero.
    """
    batch, config = build_math_batch(
        rewards,
        loss_mask,
        group_size,
        idx_to_traj,
        extra_fields,
        prompt_lengths,
        is_end,
        gamma,
        algorithm_cfg,
        **kwargs,
    )
    result = compute_gigpo(batch, config)
    return list(result.advantages), None
