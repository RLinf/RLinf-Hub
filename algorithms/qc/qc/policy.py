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

"""RLinf policy adapter for QC flow sampling and critic calls."""

from __future__ import annotations

from typing import Any

import torch
from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from torch import nn

from .model import QCFlowActorCritic, score_action_candidates, select_best_chunk


class QCFlowPolicy(nn.Module, BasePolicy):
    """RLinf embodied policy that samples and ranks action chunks."""

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.core = QCFlowActorCritic(cfg)

    @property
    def num_action_chunks(self) -> int:
        return self.core.num_action_chunks

    def forward(self, forward_type: ForwardType = ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.SAC:
            raise NotImplementedError(
                "QC does not provide SAC action log-probabilities; use its flow-matching actor."
            )
        if forward_type == ForwardType.SAC_Q:
            states = self.core.states(kwargs["obs"])
            return self.core.critic_forward(states, kwargs["actions"])
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        raise NotImplementedError(f"QC does not support {forward_type!r}")

    def default_forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Return flow-matching loss for provided chunks or sampled actions."""
        states = self.core.states(kwargs["obs"])
        candidate_count = kwargs.get("candidate_count")
        if candidate_count is not None:
            candidates = self.core.sample_action_chunks(
                states, count=int(candidate_count)
            )
            q_values = score_action_candidates(self.core, states, candidates)
            return {"candidates": candidates, "q_values": q_values}
        actions = kwargs.get("actions")
        if actions is None:
            return {"actions": self.core.sample_action_chunks(states).squeeze(1)}
        return {
            "loss": self.core.flow_matching_loss(
                states, actions, kwargs.get("executed_mask")
            )
        }

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        do_sample: bool = True,
        temperature: float = 1.0,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Sample and rank complete chunks for an embodied rollout."""
        del kwargs
        states = self.core.states(env_obs)
        count = self.core.num_candidates if do_sample else 1
        candidates = self.core.sample_action_chunks(
            states,
            count=count,
            deterministic=not do_sample,
            temperature=temperature,
        )
        if count > 1:
            candidate_q = score_action_candidates(self.core, states, candidates)
            actions, _ = select_best_chunk(candidates, candidate_q)
        else:
            actions = candidates[:, 0]
        output = {
            "prev_logprobs": states.new_zeros(states.shape[0], 1),
            "prev_values": states.new_zeros(states.shape[0], 1),
            "forward_inputs": {"states": states, "action": actions.flatten(1)},
        }
        return actions, output


def build_qc_policy(cfg: Any, torch_dtype: torch.dtype | None = None) -> QCFlowPolicy:
    """Build one policy definition for rollout and FSDP training workers."""
    model = QCFlowPolicy(cfg)
    return model.to(dtype=torch_dtype) if torch_dtype is not None else model
