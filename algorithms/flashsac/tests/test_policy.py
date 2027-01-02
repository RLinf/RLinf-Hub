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

"""Policy contracts against the installed RLinf interfaces, without Ray or GPUs."""

from copy import deepcopy

import pytest
import torch


@pytest.fixture
def policy():
    pytest.importorskip("rlinf", reason="Policy interface tests require RLinf")
    from flashsac.policy import FlashSACPolicy

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(53)
        yield FlashSACPolicy(
            42, 4, actor_hidden_dim=16, critic_hidden_dim=32, warmup_transitions=8
        )


def test_sac_routes_and_parameter_ownership(policy):
    from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType

    assert isinstance(policy, BasePolicy)
    params = dict(policy.named_parameters())
    filters = ("encoder", "encoders", "state_proj", "q_head")
    routed = {name for name in params if any(part in name for part in filters)}
    assert routed == {f"q_head.{name}" for name, _ in policy.q_head.named_parameters()}
    assert params.keys() - routed == {
        f"actor_net.{name}" for name, _ in policy.actor_net.named_parameters()
    }

    obs = {"states": torch.randn(8, 42)}
    actions, logp, feature = policy(ForwardType.SAC, obs=obs, training=True)
    assert actions.shape == (8, 4) and logp.shape == (8,) and feature is None
    frozen = {name: value.clone() for name, value in policy.q_head.named_buffers()}
    q = policy(
        ForwardType.SAC_Q, obs=obs, actions=actions, training=False, detach_encoder=True
    )
    assert q.shape == (8, 2)
    values, log_probs = policy(
        ForwardType.SAC_Q,
        obs=obs,
        actions=actions,
        training=False,
        return_distribution=True,
    )
    assert log_probs.shape == (2, 8, 101)
    torch.testing.assert_close(q, values.T)
    torch.testing.assert_close(dict(policy.q_head.named_buffers()), frozen)
    (-q.min(-1).values + 0.01 * logp).mean().backward()
    assert policy.actor_net.embed.weight.grad.abs().sum() > 0
    assert policy.env_steps.item() == 0


def test_rollout_warmup_eval_and_weight_sync(policy):
    from rlinf.utils.utils import collect_param_names_need_sync

    learner = deepcopy(policy)
    policy.eval()
    obs = {"states": torch.randn(4, 42)}
    with torch.random.fork_rng(devices=[]):
        expected = torch.empty(4, 4).uniform_(-1, 1)
    train, info = policy.predict_action_batch(obs, temperature=1.0)
    assert train.shape == (4, 1, 4)
    torch.testing.assert_close(train[:, 0], expected)
    torch.testing.assert_close(info["forward_inputs"]["action"], expected)
    assert "prev_logprobs" not in info and "prev_values" not in info
    assert policy.env_steps.item() == 4

    evaluation = {"states": obs["states"][:1]}
    state = torch.get_rng_state()
    deterministic, _ = policy.predict_action_batch(evaluation, temperature=0.0)
    mean, _ = policy.actor_net.get_mean_and_std(evaluation["states"], training=False)
    torch.testing.assert_close(deterministic[:, 0], mean.tanh())
    assert torch.equal(torch.get_rng_state(), state)
    assert policy.env_steps.item() == 4

    learner.set_env_steps(8)
    learner.actor_net.input_norm.running_mean.fill_(0.5)
    policy.load_state_dict(learner.state_dict())
    assert policy.env_steps.item() == 8
    torch.testing.assert_close(
        policy.actor_net.input_norm.running_mean, torch.full((42,), 0.5)
    )
    policy.predict_action_batch(obs, mode="train")
    assert policy.env_steps.item() == 12 and policy.sampler.cur_count == 1
    cached = policy.sampler.noise.clone()
    synced = set(collect_param_names_need_sync(policy))
    assert "env_steps" in synced and "actor_net.input_norm.running_mean" in synced
    assert not any("sampler" in key for key in policy.state_dict())
    learner.set_env_steps(12)
    learner.actor_net.input_norm.running_var.fill_(1.5)
    policy.load_state_dict(learner.state_dict())
    torch.testing.assert_close(
        policy.actor_net.input_norm.running_var, torch.full((42,), 1.5)
    )
    policy.predict_action_batch(evaluation, mode="eval")
    torch.testing.assert_close(policy.sampler.noise, cached, atol=0, rtol=0)
    assert policy.sampler.cur_count == 1 and policy.env_steps.item() == 12


def test_policy_rejects_ambiguous_and_unsupported_calls(policy):
    obs = {"states": torch.zeros(4, 42)}
    with pytest.raises(ValueError, match="mode"):
        policy.predict_action_batch(obs)
    with pytest.raises(ValueError, match="temperature"):
        policy.predict_action_batch(obs, mode="eval", temperature=1.0)
    with pytest.raises(ValueError, match="states"):
        policy.predict_action_batch({"states": torch.randn(4, 41)}, mode="eval")
    with pytest.raises(NotImplementedError):
        policy.predict_action_batch(obs, mode="eval", calculate_values=True)
    with pytest.raises(NotImplementedError):
        policy(obs=obs)
    assert policy.env_steps.item() == 0
