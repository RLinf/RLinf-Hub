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

import math

import pytest
import torch
from flashsac.exploration import (
    RolloutSampler,
    target_entropy,
    temperature_loss,
    truncated_zeta_cdf,
)


class _Actor:
    """Use the first two coordinates as action means."""

    def __init__(self):
        self.calls = 0

    def get_mean_and_std(self, observations, training):
        assert not training
        self.calls += 1
        mean = observations[:, :2]
        return mean, torch.full_like(mean, 0.2)


def test_truncated_zeta_probabilities():
    cdf = truncated_zeta_cdf()
    assert cdf.shape == (16,)
    assert cdf.dtype == torch.float32
    assert cdf[-1] == 1
    pmf = cdf.diff(prepend=torch.zeros(1))
    assert (pmf > 0).all()
    torch.testing.assert_close(
        cdf[:3], torch.tensor([0.63117504, 0.78896880, 0.85909939])
    )
    support = torch.arange(1, 17, dtype=torch.float32)
    torch.testing.assert_close(pmf @ support, torch.tensor(2.1338318))
    torch.testing.assert_close(
        truncated_zeta_cdf(mu=1.0, max_n=2), torch.tensor([2 / 3, 1.0])
    )


@torch.random.fork_rng(devices=[])
def test_warmup_counts_transitions_and_bypasses_actor():
    actor = _Actor()
    sampler = RolloutSampler(1024, 2, warmup_transitions=100_000)
    obs = torch.zeros(1024, 42)
    torch.random.default_generator.manual_seed(31)
    expected = torch.empty(1024, 2).uniform_(-1, 1)
    torch.random.default_generator.manual_seed(31)
    actions = sampler.sample(actor, obs, training=True, env_steps=97 * 1024)
    torch.testing.assert_close(actions, expected)
    assert actor.calls == 0
    assert sampler.cur_count == 0 and sampler.cur_n == 1
    assert not sampler.noise.any()
    sampler.sample(actor, obs, training=True, env_steps=98 * 1024)
    assert actor.calls == 1 and sampler.cur_count == 1
    assert sampler.noise.shape == (1024, 2)
    assert not torch.equal(sampler.noise[0], sampler.noise[1])
    for counter in (sampler.cur_count, sampler.cur_n):
        assert counter.ndim == 0 and counter.dtype == torch.int32


@torch.random.fork_rng(devices=[])
def test_repeat_noise_not_actions_and_refresh_on_next_step():
    actor = _Actor()
    sampler = RolloutSampler(2, 2, warmup_transitions=0)
    obs = torch.tensor([[0.1, 0.0], [0.2, 0.0]], requires_grad=True)
    noise = torch.tensor([[0.3, -0.5], [0.3, 0.5]])
    sampler.noise.copy_(noise)
    sampler.cur_count.fill_(1)
    sampler.cur_n.fill_(3)
    actions = sampler.sample(actor, obs, training=True, env_steps=2)
    expected = torch.tensor([[0.15864850, -0.09966799], [0.25429553, 0.09966799]])
    torch.testing.assert_close(actions, expected)
    assert not actions.requires_grad
    assert sampler.cur_count == 2
    shifted = sampler.sample(actor, obs + 0.1, training=True, env_steps=4)
    torch.testing.assert_close(shifted, torch.tanh(obs + 0.1 + 0.2 * noise))
    assert sampler.cur_count == sampler.cur_n == 3
    sampler.sample(actor, obs, training=True, env_steps=6)
    assert sampler.cur_count == 1 and 1 <= sampler.cur_n <= 16
    assert not torch.equal(sampler.noise, noise)
    sampler.reset()
    assert sampler.cur_count == 0 and sampler.cur_n == 1
    assert not sampler.noise.any()


@torch.random.fork_rng(devices=[])
def test_eval_does_not_change_training_noise_or_rng():
    actor = _Actor()
    sampler = RolloutSampler(8, 2, warmup_transitions=8)
    sampler.sample(actor, torch.ones(8, 3), training=True, env_steps=8)
    noise = sampler.noise.clone()
    count, length = sampler.cur_count.clone(), sampler.cur_n.clone()
    state = torch.get_rng_state()
    obs = torch.tensor([[0.5, -0.25, 1.0]])
    for steps in (0, 16):
        action = sampler.sample(actor, obs, training=False, env_steps=steps)
        torch.testing.assert_close(action, torch.tanh(obs[:, :2]))
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(sampler.noise, noise)
    assert sampler.cur_count == count and sampler.cur_n == length


def test_temperature_uses_detached_pre_update_entropy():
    target = target_entropy(action_dim=4)
    assert target == pytest.approx(-1.9127258067)
    assert target_entropy(8) == pytest.approx(2 * target)
    for value in (-3.0, -1.0):
        log_temp = torch.tensor(math.log(0.01), requires_grad=True)
        entropy = torch.tensor(value, requires_grad=True)
        loss = temperature_loss(log_temp, entropy, target)
        loss.backward()
        expected = torch.tensor(0.01 * (value - target))
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(log_temp.grad, expected)
        assert entropy.grad is None


def test_reject_invalid_support_and_unstable_training_batch():
    with pytest.raises(ValueError, match="max_n"):
        truncated_zeta_cdf(max_n=0)
    with pytest.raises(ValueError, match="mu"):
        truncated_zeta_cdf(mu=float("nan"))
    with pytest.raises(ValueError, match="sigma"):
        target_entropy(4, target_sigma=0.0)
    sampler = RolloutSampler(8, 2)
    with pytest.raises(ValueError, match="training"):
        sampler.sample(_Actor(), torch.zeros(7, 3), training=True, env_steps=0)
