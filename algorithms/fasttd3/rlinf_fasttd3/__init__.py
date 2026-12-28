# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""FastTD3 loss for RLinf's algorithm registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


def actor_loss(*, twin_q_values: Tensor | None = None, **kwargs) -> tuple[Tensor, dict]:
    """Maximize the smaller expected return of two action-conditioned critics."""
    if twin_q_values is None or kwargs:
        raise NotImplementedError(
            "FastTD3 actor_loss requires only twin_q_values without masks or extra inputs; "
            f"got twin_q_values={'None' if twin_q_values is None else 'Tensor'}, "
            f"extra kwargs={sorted(kwargs)}"
        )
    values = twin_q_values
    if values.ndim != 2 or values.shape[0] != 2 or values.shape[1] == 0:
        raise ValueError(
            f"Expected twin_q_values with shape [2, batch] (batch >= 1), "
            f"got {tuple(values.shape)}"
        )
    loss = -values.amin(0).mean()
    return loss, {"actor_loss": loss.detach() if loss.is_cuda else loss.detach().item()}


_registered: Callable | None = None


def checked_loss() -> Callable:
    """Require this process's exact registered wrapper, even after loader errors."""
    from rlinf.algorithms.registry import get_policy_loss

    if _registered is None or get_policy_loss("fasttd3") is not _registered:
        raise RuntimeError(
            "Missing or conflicting 'fasttd3' policy loss registration; "
            "expected rlinf_fasttd3.register() via RLINF_EXT_MODULE"
        )
    return _registered


def register() -> None:
    """Install the loss once and reject registry collisions."""
    global _registered
    from rlinf.algorithms.registry import LOSS_REGISTRY, register_policy_loss

    if "fasttd3" not in LOSS_REGISTRY:
        _registered = register_policy_loss("fasttd3")(actor_loss)
    checked_loss()
