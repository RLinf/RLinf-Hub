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
from flashsac.distributional import categorical_critic_loss
from flashsac.exploration import RolloutSampler
from flashsac.layers import (
    EnsembleUnitLinear,
    FlashSACActor,
    FlashSACBlock,
    FlashSACDoubleCritic,
    NormalTanhPolicy,
    UnitBatchNorm,
    UnitLinear,
    UnitRMSNorm,
    normalize_parameters,
)


@pytest.fixture(autouse=True)
def fixed_seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield


def test_projection_after_optimizer_step():
    model = torch.nn.ModuleList(
        [
            UnitLinear(3, 5),
            EnsembleUnitLinear(3, 5, heads=2),
            UnitBatchNorm(5),
            UnitBatchNorm(5, heads=2),
            UnitRMSNorm(5),
            UnitRMSNorm(5, heads=2),
        ]
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    for param in model.parameters():
        param.grad = torch.randn_like(param)
    optimizer.step()
    snapshots = [p.clone() for p in model.parameters()]
    normalize_parameters(model)
    for layer in model[:2]:
        norms = layer.weight.norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms))
    for layer in model[2:]:
        sq = layer.weight.square()
        if isinstance(layer, UnitBatchNorm):
            sq = sq + layer.bias.square()
        total = sq.sum(-1)
        torch.testing.assert_close(total, torch.full_like(total, 5.0))
    assert any(
        not torch.equal(p, q)
        for p, q in zip(model.parameters(), snapshots, strict=True)
    )


def test_cross_batch_normalization_and_eval():
    # Treat the first two entries as current states and the last two as next states.
    bn = UnitBatchNorm(1)
    x = torch.tensor([[0.0], [0.0], [10.0], [10.0]])
    result = bn(x, training=True)
    torch.testing.assert_close(result, (x - 5.0) / math.sqrt(25.0 + 1e-5))
    torch.testing.assert_close(bn.running_mean, torch.tensor([0.05]))
    torch.testing.assert_close(bn.running_var, torch.tensor([0.99 + 0.01 * 100 / 3]))
    before = {key: buf.clone() for key, buf in bn.named_buffers()}
    out = bn(x[:1], training=False)
    torch.testing.assert_close(out, (x[:1] - 0.05) / math.sqrt(0.99 + 1 / 3 + 1e-5))
    torch.testing.assert_close(dict(bn.named_buffers()), before, atol=0, rtol=0)


def test_ensemble_statistics_are_independent():
    bn = UnitBatchNorm(2, heads=2)
    x = torch.tensor([[[0.0, 2.0], [2.0, 4.0]], [[13.0, 9.0], [5.0, 15.0]]])
    y = bn(x, training=True)
    for i in range(2):
        single = UnitBatchNorm(2)
        torch.testing.assert_close(y[i], single(x[i], training=True))
        torch.testing.assert_close(bn.running_mean[i], single.running_mean)
        torch.testing.assert_close(bn.running_var[i], single.running_var)
        torch.testing.assert_close(
            bn(x[:, :1], training=False)[i], single(x[i, :1], training=False)
        )
    with pytest.raises(ValueError, match="at least two"):
        bn(x[:, :1], training=True)


def test_rms_and_residual_are_per_sample():
    x = torch.tensor([[3.0, 4.0], [-1.0, -2.0]])
    expected = x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    torch.testing.assert_close(UnitRMSNorm(2)(x), expected)
    torch.testing.assert_close(
        UnitRMSNorm(2, heads=2)(x.repeat(2, 1, 1)), expected.repeat(2, 1, 1)
    )
    block = FlashSACBlock(2)
    assert block.expand.weight.shape == (8, 2)
    with torch.no_grad():
        block.reduce.weight.zero_()
    torch.testing.assert_close(block(x, training=False), x)


def test_tanh_log_probability_includes_change_of_variables():
    head = NormalTanhPolicy(4, 2)
    x = torch.zeros(8, 4)
    mean, std = head.get_mean_and_std(x)
    torch.testing.assert_close(mean, torch.zeros_like(mean))
    torch.testing.assert_close(std, torch.full_like(std, math.exp(-4)))
    actions, logp = head(x)
    raw = actions.atanh()
    base = torch.distributions.Normal(mean, std).log_prob(raw)
    expected = (base - (1 - actions.square()).log()).sum(-1)
    torch.testing.assert_close(logp, expected, atol=2e-6, rtol=1e-6)
    with torch.no_grad():
        head.mean_bias.fill_(40.0)
    saturated, logp = head(x)
    assert (saturated == 1.0).all() and torch.isfinite(logp).all()
    logp.mean().backward()
    assert torch.isfinite(head.mean_bias.grad).all()


def test_actor_critic_gradients_and_rollout():
    actor = FlashSACActor(42, 4, hidden_dim=16, num_blocks=1)
    critic = FlashSACDoubleCritic(42, 4, hidden_dim=32, num_blocks=1)
    assert all("encoder" not in name for name, _ in actor.named_parameters())
    obs = torch.randn(12, 42)
    actions, logp = actor(obs, training=True)
    assert actions.shape == (12, 4) and logp.shape == (12,)
    assert (actions.abs() <= 1).all()
    critic.requires_grad_(False)
    q, log_probs = critic(obs, actions, training=False)
    assert q.shape == (2, 12) and log_probs.shape == (2, 12, 101)
    torch.testing.assert_close(log_probs.exp().sum(-1), torch.ones_like(q))
    actions.retain_grad()
    (-q.min(0).values + 0.01 * logp).mean().backward()
    assert actions.grad.abs().sum() > 0
    assert all(p.grad is None for p in critic.parameters())
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in actor.parameters()
    )

    critic.requires_grad_(True)
    _, log_probs = critic(obs, actions.detach(), training=True)
    target = torch.zeros(12, 101)
    target[:, 50] = 1
    categorical_critic_loss(log_probs, target).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in critic.parameters()
    )

    sampler = RolloutSampler(12, 4, warmup_transitions=0)
    before = {name: buf.clone() for name, buf in actor.named_buffers()}
    sampler.sample(actor, obs, training=True, env_steps=0)
    evaluation = sampler.sample(actor, obs[:1], training=False, env_steps=12)
    mean, _ = actor.get_mean_and_std(obs[:1], training=False)
    torch.testing.assert_close(evaluation, mean.tanh())
    torch.testing.assert_close(dict(actor.named_buffers()), before, atol=0, rtol=0)
