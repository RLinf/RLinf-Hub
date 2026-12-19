# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""CPU-capable GiGPO math core, independent of RLinf runtime packages."""

from .contract import (
    ContractError,
    EpisodeManifest,
    GiGPOBatch,
    GiGPOConfig,
    PromptGroupManifest,
    validate_batch,
    validate_config,
)
from .core import GiGPOOutput, compute_gigpo
from .response_projection import project_turn_scalars

__all__ = [
    "ContractError",
    "EpisodeManifest",
    "GiGPOBatch",
    "GiGPOConfig",
    "GiGPOOutput",
    "PromptGroupManifest",
    "compute_gigpo",
    "project_turn_scalars",
    "validate_batch",
    "validate_config",
]
