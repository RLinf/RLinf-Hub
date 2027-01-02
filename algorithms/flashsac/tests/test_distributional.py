# Copyright 2027 The RLinf Authors.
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

import pytest
import torch
from flashsac.distributional import (
    categorical_critic_loss,
    categorical_expectation,
    project_categorical_td_target,
    select_min_q_log_probs,
)


def test_expectation_preserves_logit_gradient():
    bins = torch.tensor([-2.0, 0.0, 2.0])
    logits = torch.tensor([[[0.0, 1.0, 2.0]], [[1.0, 0.0, -1.0]]], requires_grad=True)
    probs = logits.detach().softmax(-1)
    expected = 2 * (probs[..., 2] - probs[..., 0])
    q = categorical_expectation(logits.log_softmax(-1), bins.view(1, 1, -1))
    torch.testing.assert_close(q, expected)
    q.sum().backward()
    torch.testing.assert_close(logits.grad, probs * (bins - expected.unsqueeze(-1)))


def test_min_q_selects_one_whole_distribution_per_sample():
    # The last two distributions have the same mean but different variances.
    probs = torch.tensor(
        [
            [[0.9, 0.1, 0.0], [0.0, 0.1, 0.9], [0.5, 0.0, 0.5]],
            [[0.0, 0.1, 0.9], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0]],
        ]
    )
    q = categorical_expectation(probs.log(), torch.tensor([-1.0, 0.0, 1.0]))
    selected = select_min_q_log_probs(q, probs.log())
    torch.testing.assert_close(selected, probs[[0, 1, 0], [0, 1, 2]].log())
    single = select_min_q_log_probs(q[:, 1:2], probs[:, 1:2].log())
    torch.testing.assert_close(single, selected[1:2])


def test_soft_bellman_projection():
    probs = torch.zeros(1, 101)
    probs[0, 60] = 0.6
    probs[0, 70] = 0.4
    target = project_categorical_td_target(
        probs.log().requires_grad_(),
        rewards=torch.tensor([0.30], requires_grad=True),
        terminated=torch.tensor([False]),
        alpha_log_prob=torch.tensor([-0.02], requires_grad=True),
        gamma=0.9,
    )
    # 0.30 + 0.9 * (z + 0.02) maps 1 and 2 to 1.218 and 2.118.
    expected = torch.zeros_like(probs)
    expected[0, [62, 63, 71, 72]] = torch.tensor([0.492, 0.108, 0.328, 0.072])
    assert not target.requires_grad
    torch.testing.assert_close(target, expected, atol=1e-6, rtol=0)
    mean = target @ torch.linspace(-5, 5, 101)
    torch.testing.assert_close(mean, torch.tensor([1.578]), atol=1e-6, rtol=0)


def test_termination_clipping_and_accumulation():
    # A terminal reward, both support limits, then five atoms collapsing onto three.
    log_probs = torch.full((4, 5), 0.2).log()
    target = project_categorical_td_target(
        log_probs,
        rewards=torch.tensor([[0.25], [-10.0], [10.0], [0.0]]),
        terminated=torch.tensor([[True], [False], [False], [False]]),
        alpha_log_prob=torch.tensor([[-3.0], [0.0], [0.0], [0.0]]),
        gamma=0.5,
        num_bins=5,
        min_value=-2.0,
        max_value=2.0,
    )
    expected = torch.tensor(
        [
            [0.0, 0.0, 0.75, 0.25, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.3, 0.4, 0.3, 0.0],
        ]
    )
    torch.testing.assert_close(target, expected)


def test_projection_conserves_mass_and_mixed_batch_shapes():
    rng = torch.Generator().manual_seed(31)
    log_probs = torch.randn(64, 101, generator=rng).log_softmax(-1)
    rewards = 4 * torch.randn(64, generator=rng)
    terminated = torch.randint(2, (64, 1), generator=rng).float()
    alpha_log_prob = torch.randn(64, generator=rng)
    target = project_categorical_td_target(
        log_probs, rewards, terminated, alpha_log_prob, 0.99
    )
    assert target.shape == (64, 101)
    assert (target >= 0).all()
    torch.testing.assert_close(target.sum(-1), torch.ones(64), atol=1e-6, rtol=0)


def test_critic_cross_entropy_and_gradient():
    logits = torch.tensor(
        [
            [[0.0, 1.0, 2.0], [2.0, 1.0, 1.0]],
            [[1.0, 1.0, 2.0], [2.0, 0.0, 1.0]],
        ],
        requires_grad=True,
    )
    target = torch.tensor([[0.0, 0.4, 0.6], [1.0, 0.0, 0.0]], requires_grad=True)
    loss = categorical_critic_loss(logits.log_softmax(-1), target)
    expected = torch.nn.functional.cross_entropy(
        logits.detach().flatten(0, 1), target.detach().repeat(2, 1)
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert target.grad is None
    torch.testing.assert_close(
        logits.grad, (logits.detach().softmax(-1) - target.detach()) / 4
    )


def test_reject_invalid_support_and_broadcasting():
    log_probs = torch.zeros(2, 101).log_softmax(-1)
    args = (log_probs, torch.zeros(2), torch.zeros(2), torch.zeros(2), 0.99)
    with pytest.raises(ValueError, match="bin values"):
        categorical_expectation(log_probs, torch.zeros(100))
    with pytest.raises(ValueError, match="Expected"):
        select_min_q_log_probs(torch.zeros(2, 2), log_probs)
    with pytest.raises(ValueError, match="num_bins"):
        project_categorical_td_target(*args, num_bins=1)
    with pytest.raises(ValueError, match="min_value"):
        project_categorical_td_target(*args, min_value=5.0)
    with pytest.raises(ValueError, match="target_log_probs"):
        project_categorical_td_target(*args, num_bins=11)
    with pytest.raises(ValueError, match="rewards"):
        project_categorical_td_target(log_probs, torch.zeros(2, 2), *args[2:])
    with pytest.raises(ValueError, match="target_probs"):
        categorical_critic_loss(log_probs.expand(2, -1, -1), log_probs[:1].exp())
