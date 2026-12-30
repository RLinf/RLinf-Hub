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

"""PyTorch core for the QC flow actor and action-chunk critic."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class QCFlowActorCritic(nn.Module):
    """Flow actor and twin critics for low-dimensional continuous control."""

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.obs_dim = int(cfg["obs_dim"])
        self.action_dim = int(cfg["action_dim"])
        self.chunk_len = int(cfg["num_action_chunks"])
        self.num_flow_steps = int(cfg.get("num_flow_steps", 8))
        self.num_candidates = int(cfg.get("num_candidates", 8))
        hidden_dim = int(cfg.get("hidden_dim", 256))
        if min(self.obs_dim, self.action_dim, self.chunk_len, self.num_flow_steps) < 1:
            raise ValueError("QC model dimensions and flow steps must be positive")
        self.flat_action_dim = self.action_dim * self.chunk_len
        self.flow_velocity = nn.Sequential(
            nn.Linear(self.obs_dim + self.flat_action_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.flat_action_dim),
        )
        self.q_head = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.obs_dim + self.flat_action_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(2)
            ]
        )

    @property
    def num_action_chunks(self) -> int:
        return self.chunk_len

    def states(self, obs: dict[str, Any]) -> torch.Tensor:
        state = obs["states"]
        if state.ndim != 2 or state.shape[-1] != self.obs_dim:
            raise ValueError(f"states must have shape [B, {self.obs_dim}]")
        parameter = next(self.parameters())
        return state.to(device=parameter.device, dtype=parameter.dtype)

    def _velocity(
        self, states: torch.Tensor, noisy_actions: torch.Tensor, time: torch.Tensor
    ) -> torch.Tensor:
        return self.flow_velocity(torch.cat((states, noisy_actions, time), dim=-1))

    def sample_action_chunks(
        self,
        states: torch.Tensor,
        count: int = 1,
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Integrate the flow and return actions shaped ``[B, N, H, A]``."""
        if count < 1:
            raise ValueError("candidate count must be positive")
        if temperature < 0:
            raise ValueError("temperature must be nonnegative")
        batch = states.shape[0]
        repeated_states = (
            states[:, None, :]
            .expand(-1, count, -1)
            .reshape(batch * count, self.obs_dim)
        )
        initial = states.new_zeros(batch * count, self.flat_action_dim)
        if not deterministic:
            initial.normal_().mul_(temperature)
        actions = initial
        step_size = 1.0 / self.num_flow_steps
        for step in range(self.num_flow_steps):
            time = states.new_full((batch * count, 1), step * step_size)
            actions = actions + step_size * self._velocity(
                repeated_states, actions, time
            )
        return actions.clamp(-1.0, 1.0).reshape(
            batch, count, self.chunk_len, self.action_dim
        )

    def critic_forward(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        features = torch.cat((states, self._flatten_actions(states, actions)), dim=-1)
        return torch.stack([head(features) for head in self.q_head], dim=1)

    def _flatten_actions(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        batch = states.shape[0]
        if actions.shape not in (
            (batch, self.chunk_len, self.action_dim),
            (batch, self.flat_action_dim),
        ):
            raise ValueError(
                f"expected actions shaped [{batch}, {self.chunk_len}, {self.action_dim}] "
                f"or [{batch}, {self.flat_action_dim}], got {tuple(actions.shape)}"
            )
        return actions.flatten(start_dim=1)

    def flow_matching_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        executed_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute flow loss, optionally masking unexecuted action suffixes."""
        target = self._flatten_actions(states, actions)
        noise = torch.randn_like(target)
        time = torch.rand(states.shape[0], 1, device=states.device, dtype=states.dtype)
        noisy_actions = torch.lerp(noise, target, time)
        velocity_target = target - noise
        residual = self._velocity(states, noisy_actions, time) - velocity_target
        if executed_mask is None:
            return residual.square().mean()
        if tuple(executed_mask.shape) != (states.shape[0], self.chunk_len):
            raise ValueError("executed_mask must have shape [B, chunk]")
        action_mask = executed_mask.repeat_interleave(self.action_dim, dim=1)
        squared_error = residual.square().masked_fill(~action_mask, 0)
        valid_elements = action_mask.sum().clamp_min(1)
        return squared_error.sum() / valid_elements


def score_action_candidates(
    model: QCFlowActorCritic, states: torch.Tensor, candidates: torch.Tensor
) -> torch.Tensor:
    """Score candidates ``[B, N, H, A]`` and return twin Q values ``[B, N, 2]``."""
    if candidates.ndim != 4:
        raise ValueError("candidates must have shape [B, N, H, A]")
    batch, count, chunk_len, action_dim = candidates.shape
    if (chunk_len, action_dim) != (model.chunk_len, model.action_dim):
        raise ValueError("candidate action shape does not match model")
    repeated_states = (
        states[:, None, :]
        .expand(batch, count, -1)
        .reshape(batch * count, model.obs_dim)
    )
    flat_candidates = candidates.reshape(batch * count, chunk_len, action_dim)
    return (
        model.critic_forward(repeated_states, flat_candidates)
        .squeeze(-1)
        .reshape(batch, count, 2)
    )


def select_best_chunk(
    candidates: torch.Tensor, q_values: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select one complete candidate per state using conservative twin Q."""
    if candidates.ndim != 4 or q_values.ndim != 3:
        raise ValueError("expected candidates [B, N, H, A] and Q values [B, N, K]")
    if candidates.shape[:2] != q_values.shape[:2]:
        raise ValueError("candidate and Q batch dimensions must match")
    indices = q_values.min(dim=-1).values.argmax(dim=1)
    batch = torch.arange(candidates.shape[0], device=candidates.device)
    return candidates[batch, indices], indices
