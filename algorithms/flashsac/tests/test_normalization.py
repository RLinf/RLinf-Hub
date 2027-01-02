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

import io

import pytest
import torch
from flashsac.normalization import RewardNormalizer, RunningMeanStd


def test_two_environments_use_running_return_variance():
    norm = RewardNormalizer(num_envs=2, gamma=0.9)
    rewards = torch.tensor([[1.0, 0.0], [1.0, 0.5]], requires_grad=True)
    flags = torch.zeros_like(rewards, dtype=torch.bool)
    norm.update(rewards, flags, flags)
    torch.testing.assert_close(norm.returns, torch.tensor([1.9, 0.5]))
    torch.testing.assert_close(norm.max_abs_return, torch.tensor([1.9]))
    assert norm.rms.count.item() == 4
    torch.testing.assert_close(norm.rms.mean, torch.tensor([0.85]))
    # Population variance of [1, 0, 1.9, 0.5], plus both reference corrections.
    expected_var = 0.4925 + (1.0 + 0.25005) * 1e-4 / 4
    torch.testing.assert_close(
        norm.rms.var, torch.tensor([expected_var]), atol=1e-7, rtol=0
    )
    scaled = norm.normalize_rewards(torch.tensor([0.8]))
    torch.testing.assert_close(
        scaled, torch.tensor([0.8 / (expected_var + 1e-8) ** 0.5])
    )
    assert all(not buf.requires_grad for buf in norm.buffers())


def test_running_moments_merge_unequal_batches_and_singleton():
    rms = RunningMeanStd()
    rms.update(torch.tensor([2.0]))
    torch.testing.assert_close(rms.var, torch.tensor([1e-4]), atol=1e-9, rtol=0)
    rms.update(torch.tensor([4.0, 6.0, 8.0]))
    assert rms.count.item() == 4
    torch.testing.assert_close(rms.mean, torch.tensor([5.0]))
    torch.testing.assert_close(rms.var, torch.tensor([5.000025]), atol=1e-6, rtol=0)


def test_replay_uses_current_scale_without_updating_statistics():
    norm = RewardNormalizer(num_envs=2, gamma=0.9, max_return=4.0)
    raw = torch.tensor([[0.5], [-1.0]])
    flags = torch.zeros(2, dtype=torch.bool)
    norm.update(torch.tensor([-2.0, -2.0]), flags, flags)
    # The historical absolute peak sets the scale for nearly constant returns.
    torch.testing.assert_close(norm.normalize_rewards(raw), raw * 2)
    norm.update(torch.tensor([1.0, 1.0]), flags, flags)
    torch.testing.assert_close(norm.max_abs_return, torch.tensor([2.0]))
    # The two batches of returns are [-2, -2] and [-0.8, -0.8].
    std = (0.36 + (1.0 + 5e-5) * 1e-4 / 4 + 1e-8) ** 0.5
    snapshot = {key: value.clone() for key, value in norm.state_dict().items()}
    for _ in range(2):
        torch.testing.assert_close(norm.normalize_rewards(raw), raw / std)
    torch.testing.assert_close(raw, torch.tensor([[0.5], [-1.0]]))
    torch.testing.assert_close(norm.state_dict(), snapshot, atol=0, rtol=0)


def test_step_50_boundary_discards_history_but_keeps_current_reward():
    norm = RewardNormalizer(num_envs=3, gamma=0.9)
    rewards = torch.ones(51, 3)
    rewards[49] = torch.tensor([0.5, 0.25, 1.0])
    terminated = torch.zeros_like(rewards, dtype=torch.bool)
    truncated = torch.zeros_like(terminated)
    terminated[49, 0] = True
    truncated[49, 1] = True
    norm.update(rewards[:50], terminated[:50], truncated[:50])
    torch.testing.assert_close(
        norm.returns, torch.tensor([0.5, 0.25, 10 * (1 - 0.9**50)])
    )
    norm.update(rewards[50], terminated[50], truncated[50])
    torch.testing.assert_close(
        norm.returns, torch.tensor([1.45, 1.225, 10 * (1 - 0.9**51)])
    )


def test_checkpoint_resume_and_fresh_simulator_reset():
    rng = torch.Generator().manual_seed(17)
    rewards = torch.randn(12, 5, generator=rng)
    terminated = torch.rand(12, 5, generator=rng) < 0.1
    truncated = torch.rand(12, 5, generator=rng) < 0.2
    full = RewardNormalizer(num_envs=5, gamma=0.9)
    full.update(rewards, terminated, truncated)
    partial = RewardNormalizer(num_envs=5, gamma=0.9)
    partial.update(rewards[:4], terminated[:4], truncated[:4])
    checkpoint = io.BytesIO()
    torch.save(partial.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = RewardNormalizer(num_envs=5, gamma=0.9)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    restored.update(rewards[4:], terminated[4:], truncated[4:])
    torch.testing.assert_close(restored.state_dict(), full.state_dict(), atol=0, rtol=0)
    restored.reset_returns()
    torch.testing.assert_close(restored.returns, torch.zeros(5))
    torch.testing.assert_close(restored.max_abs_return, full.max_abs_return)
    torch.testing.assert_close(restored.rms.state_dict(), full.rms.state_dict())


def test_zero_rewards_and_shape_errors():
    norm = RewardNormalizer(num_envs=1, gamma=0.9)
    zeros = torch.zeros(3, 1)
    norm.update(zeros, zeros, zeros)
    torch.testing.assert_close(norm.normalize_rewards(zeros), zeros)
    with pytest.raises(ValueError, match="rewards"):
        norm.update(zeros.T, zeros.T, zeros.T)
    with pytest.raises(ValueError, match="terminated"):
        norm.update(zeros, zeros[0], zeros)
    with pytest.raises(ValueError, match="max_return"):
        RewardNormalizer(num_envs=1, gamma=0.9, max_return=0.0)
    assert norm.rms.count.item() == 3
