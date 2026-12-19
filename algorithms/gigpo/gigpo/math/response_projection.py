# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""RLinf-independent response-mask projection for ragged token rows."""

from collections.abc import Sequence

import torch

from .contract import ContractError


def project_turn_scalars(
    turn_scalars: torch.Tensor,
    response_masks: Sequence[torch.Tensor],
    row_lengths: Sequence[int],
) -> tuple[torch.Tensor, ...]:
    """Project CPU float32 turn values onto corresponding boolean masks."""
    if not torch.is_tensor(turn_scalars) or turn_scalars.dtype != torch.float32:
        raise ContractError("turn_scalars must be a float32 tensor")
    if turn_scalars.device.type != "cpu" or turn_scalars.dim() != 1:
        raise ContractError("turn_scalars must be a CPU vector")
    if (
        len(response_masks) != turn_scalars.numel()
        or len(row_lengths) != turn_scalars.numel()
    ):
        raise ContractError("turn scalar, mask, and row count mismatch")
    rows = []
    for index, (scalar, mask, row_length) in enumerate(
        zip(turn_scalars, response_masks, row_lengths)
    ):
        if (
            not torch.is_tensor(mask)
            or mask.dtype != torch.bool
            or mask.device.type != "cpu"
        ):
            raise ContractError(
                f"response_mask must be a CPU bool tensor at row {index}"
            )
        if mask.dim() != 1 or mask.numel() != row_length:
            raise ContractError(f"response_mask/row_length mismatch at row {index}")
        row = scalar * mask.to(dtype=torch.float32)
        if not torch.isfinite(row).all().item():
            raise ContractError(f"projected row {index} contains NaN or Inf")
        rows.append(row)
    return tuple(rows)
