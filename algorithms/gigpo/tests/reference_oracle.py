# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Adapter that executes pinned upstream GiGPO functions without veRL/Ray.

Only the top-level ``verl.DataProto`` import name is stubbed. Algorithm
functions are loaded unchanged from the pinned source file and use real
NumPy/PyTorch. No source extraction or formula reimplementation occurs here.
"""

import hashlib
import importlib
import importlib.util
import io
import os
import sys
import types
from contextlib import redirect_stdout
from dataclasses import dataclass

import torch


def reference_core_path(reference_root=None):
    """Resolve the pinned source from an explicit root or portable checkout."""
    from pathlib import Path

    configured = reference_root or os.environ.get("GIGPO_REFERENCE_ROOT")
    if configured:
        return str(Path(configured).expanduser().resolve() / "gigpo/core_gigpo.py")
    path = Path(__file__).resolve()
    for parent in path.parents:
        candidate = parent / "repos/GiGPO/gigpo/core_gigpo.py"
        if candidate.is_file():
            return str(candidate)
    project_root = path.parents[5] if len(path.parents) > 5 else path.parents[-1]
    return str(project_root / "repos/GiGPO/gigpo/core_gigpo.py")


CORE_PATH = reference_core_path()
EXPECTED_SHA256 = "fa709b91baf2331c4857fee32a249c4ca8d8d69e864d1e71f08730cc8c5cc456"


def reference_source_available(
    path=CORE_PATH, required=None, dependencies=("numpy", "torch")
):
    """Check optional parity availability, failing when explicitly required."""
    if required is None:
        required = os.environ.get("GIGPO_REQUIRE_REFERENCE_PARITY") == "1"
    problem = None
    if not os.path.isfile(path):
        problem = (
            f"pinned GiGPO source is absent at {path}; "
            "set GIGPO_REFERENCE_ROOT to the checkout root"
        )
    else:
        for dependency in dependencies:
            try:
                importlib.import_module(dependency)
            except ImportError as exc:
                problem = f"reference dependency {dependency} is unavailable: {exc}"
                break
    if problem is None:
        return True
    if required:
        raise RuntimeError("reference parity was explicitly enabled, but " + problem)
    return False


@dataclass(frozen=True)
class OracleOutput:
    row_ids: tuple
    discounted_step_return: torch.Tensor
    episode_advantage: torch.Tensor
    step_advantage: torch.Tensor
    joint_advantage: torch.Tensor
    advantages: tuple
    returns: tuple


def verify_source_sha256():
    with open(CORE_PATH, "rb") as source_file:
        digest = hashlib.sha256(source_file.read()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"pinned GiGPO source SHA256 mismatch: {digest}")
    return digest


def _load_official_module():
    verify_source_sha256()
    module_name = "phase_1_5_pinned_gigpo_core"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing

    # This shim replaces only a type import. The source functions do not use
    # DataProto at runtime; the return helper accepts the documented fields on
    # a batch-like object. Preserve any caller's existing `verl` module.
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    previous_verl = sys.modules.get("verl")
    verl_stub = types.ModuleType("verl")
    verl_stub.DataProto = type("DataProto", (), {})
    sys.modules["verl"] = verl_stub
    try:
        spec = importlib.util.spec_from_file_location(module_name, CORE_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    finally:
        sys.dont_write_bytecode = previous_bytecode
        if previous_verl is None:
            sys.modules.pop("verl", None)
        else:
            sys.modules["verl"] = previous_verl
    return module


class _BatchLike:
    """Minimum fields read by official compute_step_discounted_returns."""


def _response_only_dense_input(batch, canonical_indices):
    counts = [
        int(batch.response_masks[index].sum().item()) for index in canonical_indices
    ]
    width = max(counts)
    mask = torch.zeros((len(counts), width), dtype=torch.bool, device="cpu")
    token_rewards = torch.zeros((len(counts), width), dtype=torch.float32, device="cpu")
    for output_index, input_index in enumerate(canonical_indices):
        count = counts[output_index]
        mask[output_index, :count] = True
        # EpisodeRewardManager writes the complete episode scalar at the last
        # valid response position; sum over response tokens yields that scalar.
        token_rewards[output_index, count - 1] = batch.episode_outcome[input_index]
    return token_rewards, mask


def run_official_reference(batch, config):
    """Run official helpers and map dense response outputs back by row ID."""
    import numpy as np

    source_sha = verify_source_sha256()
    module = _load_official_module()
    canonical = sorted(
        range(len(batch.row_ids)),
        key=lambda index: (
            batch.prompt_group_id[index],
            batch.episode_id[index],
            int(batch.turn_index[index].item()),
        ),
    )
    canonical_ids = [batch.row_ids[index] for index in canonical]
    source_batch = _BatchLike()
    trajectory_keys = []
    key_to_uid = {}
    for index in canonical:
        key = (batch.prompt_group_id[index], batch.episode_id[index])
        if key not in key_to_uid:
            key_to_uid[key] = len(key_to_uid)
        trajectory_keys.append(key_to_uid[key])
    source_batch.non_tensor_batch = {
        "rewards": np.asarray(
            [float(batch.raw_step_reward[index].item()) for index in canonical],
            dtype=np.float32,
        ),
        "traj_uid": np.asarray(trajectory_keys, dtype=np.int64),
        "active_masks": np.ones(len(canonical), dtype=np.float32),
    }
    source_batch.batch = {
        "input_ids": torch.zeros((len(canonical), 1), dtype=torch.long, device="cpu")
    }
    with torch.no_grad():
        official_discounted = module.compute_step_discounted_returns(
            source_batch, gamma=float(config.gamma)
        )

    token_rewards, response_mask = _response_only_dense_input(batch, canonical)
    prompt_group_ids = np.asarray(
        [batch.prompt_group_id[index] for index in canonical], dtype=np.int64
    )
    # IDs are group-local by contract; use unique oracle trajectory IDs as well.
    trajectory_ids = np.asarray(trajectory_keys, dtype=np.int64)
    anchor_observations = np.asarray(
        [
            f"group-{batch.prompt_group_id[index]}-anchor-{int(batch.anchor_state_id[index].item())}"
            for index in canonical
        ],
        dtype=object,
    )
    remove_std = config.normalization_mode == "mean_norm"
    with torch.no_grad(), redirect_stdout(io.StringIO()):
        episode_dense = module.episode_norm_reward(
            token_rewards,
            response_mask,
            prompt_group_ids,
            trajectory_ids,
            epsilon=float(config.epsilon),
            remove_std=remove_std,
            compute_mean_std_cross_steps=True,
        )
        step_group_ids = module.build_step_group(
            anchor_observations,
            prompt_group_ids,
            enable_similarity=False,
            summarize=False,
        )
        step_dense = module.step_norm_reward(
            official_discounted,
            response_mask,
            step_group_ids,
            epsilon=float(config.epsilon),
            remove_std=remove_std,
        )
        joint_dense, return_dense = module.compute_gigpo_outcome_advantage(
            token_level_rewards=token_rewards.clone(),
            step_rewards=official_discounted.clone(),
            response_mask=response_mask,
            anchor_obs=anchor_observations,
            index=prompt_group_ids,
            traj_index=trajectory_ids,
            epsilon=float(config.epsilon),
            step_advantage_w=float(config.step_advantage_weight),
            mode=config.normalization_mode,
            enable_similarity=False,
        )

    row_count = len(batch.row_ids)
    discounted = torch.empty(row_count, dtype=torch.float32)
    episode_advantage = torch.empty(row_count, dtype=torch.float32)
    step_advantage = torch.empty(row_count, dtype=torch.float32)
    joint = torch.empty(row_count, dtype=torch.float32)
    returns = torch.empty(row_count, dtype=torch.float32)
    token_rows = [None] * row_count
    return_rows = [None] * row_count
    for dense_index, input_index in enumerate(canonical):
        row_id = batch.row_ids[input_index]
        del row_id  # canonical mapping is explicit through input_index below.
        discounted[input_index] = official_discounted[dense_index]
        episode_advantage[input_index] = episode_dense[dense_index, 0]
        step_advantage[input_index] = step_dense[dense_index, 0]
        joint[input_index] = joint_dense[dense_index, 0]
        returns[input_index] = return_dense[dense_index, 0]
        token_rows[input_index] = joint[input_index] * batch.response_masks[
            input_index
        ].to(dtype=torch.float32)
        return_rows[input_index] = returns[input_index] * batch.response_masks[
            input_index
        ].to(dtype=torch.float32)

    if not torch.allclose(
        joint,
        episode_advantage + float(config.step_advantage_weight) * step_advantage,
        rtol=1e-5,
        atol=1e-6,
    ):
        raise AssertionError(
            "official helper outputs disagree with official joint output"
        )
    return OracleOutput(
        row_ids=batch.row_ids,
        discounted_step_return=discounted,
        episode_advantage=episode_advantage,
        step_advantage=step_advantage,
        joint_advantage=joint,
        advantages=tuple(token_rows),
        returns=tuple(return_rows),
    ), {"source_sha256": source_sha, "canonical_row_ids": canonical_ids}
