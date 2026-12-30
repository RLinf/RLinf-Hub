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

from __future__ import annotations

import torch
from qc import QCFlowActorCritic, score_action_candidates, select_best_chunk


def make_model():
    return QCFlowActorCritic(
        {
            "obs_dim": 4,
            "action_dim": 2,
            "num_action_chunks": 3,
            "num_flow_steps": 2,
            "num_candidates": 4,
            "hidden_dim": 16,
        }
    )


def test_flow_actor_generates_chunks_and_critic_scores_candidates():
    model = make_model()
    states = torch.randn(2, 4)
    candidates = model.sample_action_chunks(states, count=5)
    q_values = score_action_candidates(model, states, candidates)
    selected, indices = select_best_chunk(candidates, q_values)

    assert candidates.shape == (2, 5, 3, 2)
    assert q_values.shape == (2, 5, 2)
    assert selected.shape == (2, 3, 2)
    assert torch.equal(selected, candidates[torch.arange(2), indices])


def test_flow_loss_masks_unexecuted_action_suffix():
    model = make_model()
    states = torch.randn(2, 4)
    actions = torch.zeros(2, 3, 2)
    mask = torch.tensor([[True, False, False], [True, True, True]])

    loss = model.flow_matching_loss(states, actions, mask)
    loss.backward()

    assert loss.ndim == 0
    assert any(
        parameter.grad is not None for parameter in model.flow_velocity.parameters()
    )


def test_flat_replay_actions_match_structured_chunks():
    model = make_model()
    states = torch.randn(2, 4)
    actions = torch.randn(2, 3, 2)
    mask = torch.tensor([[True, False, False], [True, True, True]])
    flat_actions = actions.flatten(1)

    torch.testing.assert_close(
        model.critic_forward(states, flat_actions),
        model.critic_forward(states, actions),
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        flat_loss = model.flow_matching_loss(states, flat_actions, mask)
        torch.random.default_generator.manual_seed(7)
        chunk_loss = model.flow_matching_loss(states, actions, mask)
    torch.testing.assert_close(flat_loss, chunk_loss)


def test_deterministic_flow_sampling_uses_zero_initial_noise():
    model = make_model()
    states = torch.randn(2, 4)

    first = model.sample_action_chunks(states, deterministic=True)
    second = model.sample_action_chunks(states, deterministic=True)

    assert torch.equal(first, second)
