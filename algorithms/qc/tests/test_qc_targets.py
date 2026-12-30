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
from qc import chunked_td_target


def test_complete_chunk_uses_gamma_to_the_h():
    target = chunked_td_target(
        torch.tensor([[1.0, 2.0, 3.0]]),
        torch.zeros(1, 3, dtype=torch.bool),
        torch.zeros(1, 3, dtype=torch.bool),
        torch.tensor([10.0]),
        0.9,
    )
    assert torch.allclose(
        target, torch.tensor([1 + 0.9 * 2 + 0.9**2 * 3 + 0.9**3 * 10])
    )


def test_termination_keeps_boundary_reward_and_masks_bootstrap():
    target = chunked_td_target(
        torch.tensor([[1.0, 2.0, 100.0]]),
        torch.tensor([[False, True, False]]),
        torch.zeros(1, 3, dtype=torch.bool),
        torch.tensor([10.0]),
        0.9,
    )
    assert torch.allclose(target, torch.tensor([2.8]))


def test_truncation_bootstraps_after_the_executed_prefix():
    target = chunked_td_target(
        torch.tensor([[1.0, 2.0, 100.0]]),
        torch.zeros(1, 3, dtype=torch.bool),
        torch.tensor([[False, True, False]]),
        torch.tensor([10.0]),
        0.9,
    )
    assert torch.allclose(target, torch.tensor([2.8 + 0.9**2 * 10]))


def test_per_sample_gamma_is_applied_independently():
    target = chunked_td_target(
        torch.zeros(2, 3),
        torch.zeros(2, 3, dtype=torch.bool),
        torch.zeros(2, 3, dtype=torch.bool),
        torch.ones(2),
        torch.tensor([0.5, 0.9]),
    )
    assert torch.allclose(target, torch.tensor([0.5**3, 0.9**3]))


def test_h_one_reduces_to_one_step_td():
    target = chunked_td_target(
        torch.tensor([[5.0], [2.0]]),
        torch.tensor([[True], [False]]),
        torch.zeros(2, 1, dtype=torch.bool),
        torch.tensor([100.0, 3.0]),
        0.95,
    )
    assert torch.allclose(target, torch.tensor([5.0, 2 + 0.95 * 3]))


def test_chunk_tail_boundary_uses_executed_mask_for_short_prefix():
    target = chunked_td_target(
        torch.tensor([[1.0, 2.0, 0.0, 0.0]]),
        torch.tensor([[False, False, False, True]]),
        torch.zeros(1, 4, dtype=torch.bool),
        torch.tensor([10.0]),
        0.9,
        executed_mask=torch.tensor([[True, True, False, False]]),
    )
    assert torch.allclose(target, torch.tensor([2.8]))


def test_chunk_tail_truncation_uses_executed_prefix_for_bootstrap_discount():
    target = chunked_td_target(
        torch.tensor([[1.0, 2.0, 0.0, 0.0]]),
        torch.zeros(1, 4, dtype=torch.bool),
        torch.tensor([[False, False, False, True]]),
        torch.tensor([10.0]),
        0.9,
        executed_mask=torch.tensor([[True, True, False, False]]),
    )
    assert torch.allclose(target, torch.tensor([2.8 + 0.9**2 * 10]))
