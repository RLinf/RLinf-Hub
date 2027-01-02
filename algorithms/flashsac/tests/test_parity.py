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

"""Optional comparisons against a local Holiday-Robot/FlashSAC checkout."""

import os
from copy import deepcopy
from inspect import unwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from flashsac.distributional import (
    categorical_critic_loss,
    categorical_expectation,
    project_categorical_td_target,
    select_min_q_log_probs,
)
from flashsac.exploration import RolloutSampler, target_entropy, temperature_loss
from flashsac.layers import FlashSACActor, FlashSACDoubleCritic, normalize_parameters
from flashsac.normalization import RewardNormalizer


@pytest.fixture
def reference_path(monkeypatch):
    path = os.environ.get("FLASHSAC_REF_DIR")
    if not path:
        pytest.skip("Set FLASHSAC_REF_DIR to the reference checkout")
    ref = Path(path).resolve()
    monkeypatch.syspath_prepend(str(ref))
    return ref


@pytest.fixture
def reference(reference_path, monkeypatch):
    from flash_rl.agents.flashSAC import network, update
    from flash_rl.agents.utils.network import Network

    for module in (network, update):
        assert Path(module.__file__).resolve().is_relative_to(reference_path)
    # Exercise the original functions in eager mode on CPU.
    for name in ("_select_min_q_log_probs", "_compute_categorical_td_target"):
        monkeypatch.setattr(update, name, unwrap(getattr(update, name)))
    return network, update, Network


def _assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("seed", [7, 29, 2026])
@torch.random.fork_rng(devices=[])
def test_categorical_reference(reference, seed):
    """Compare the math on identical upstream networks and sampled next actions."""
    network, update, Network = reference
    torch.random.default_generator.manual_seed(seed)
    size = 2048
    actor = Network(network.FlashSACActor(1, 42, 32, 4))
    temperature = Network(network.FlashSACTemperature(0.01))
    critic = network.FlashSACDoubleCritic(1, 46, 32, 101, -5.0, 5.0)
    target = deepcopy(critic)
    batch = {
        "observation": torch.randn(size, 42),
        "next_observation": torch.randn(size, 42),
        "action": torch.rand(size, 4) * 2 - 1,
        "reward": 3 * torch.randn(size),
        "terminated": torch.randint(2, (size,)).float(),
    }
    batch["actor_next_observation"] = batch["next_observation"]

    # The actor needs gradients through the expected Q of its actions.
    actions = batch["action"].clone().requires_grad_()
    ref_q, info = critic(batch["observation"], actions, training=False)
    q = categorical_expectation(info["log_prob"], critic.predictor.bin_values)
    _assert_close(q, ref_q)
    grad = torch.autograd.grad(q.sum(), actions, retain_graph=True)[0]
    ref_grad = torch.autograd.grad(ref_q.sum(), actions)[0]
    _assert_close(grad, ref_grad)

    # The reference only exposes its cross-entropy inside update_critic.
    ref_critic = deepcopy(critic)
    optimizer = torch.optim.Adam(ref_critic.parameters(), lr=3e-4)
    with torch.random.fork_rng(devices=[]):
        result = update.update_critic(
            actor=actor,
            critic=Network(
                ref_critic, optimizer=optimizer, use_weight_normalization=True
            ),
            target_critic=Network(deepcopy(target)),
            temperature=temperature,
            batch=batch,
            min_v=-5.0,
            max_v=5.0,
            num_bins=101,
            gamma=0.99,
            n_step=1,
            device=torch.device("cpu"),
            use_amp=False,
            grad_scaler=None,
        )

    # Replay the same draw and concatenate both halves for cross-batch normalization.
    with torch.no_grad():
        next_actions, info = actor(batch["next_observation"], training=False)
        alpha_log_prob = temperature() * info["log_prob"]
        obs = torch.cat([batch["observation"], batch["next_observation"]])
        joint_actions = torch.cat([batch["action"], next_actions])
        ref_q, info = target(obs, joint_actions, training=True)
        log_probs = info["log_prob"][:, size:]
        q = categorical_expectation(log_probs, target.predictor.bin_values)
        selected = select_min_q_log_probs(q, log_probs)
        ref_selected = update._select_min_q_log_probs(ref_q[:, size:], log_probs)
        _assert_close(selected, ref_selected)
        probs = project_categorical_td_target(
            selected, batch["reward"], batch["terminated"].bool(), alpha_log_prob, 0.99
        )
        ref_probs = update._compute_categorical_td_target(
            ref_selected,
            batch["reward"],
            batch["terminated"],
            alpha_log_prob,
            0.99,
            101,
            -5.0,
            5.0,
        )
        _assert_close(probs, ref_probs)
        _assert_close(probs.sum(-1), torch.ones(size))

    _, info = critic(obs, joint_actions, training=True)
    loss = categorical_critic_loss(info["log_prob"][:, :size], probs)
    loss.backward()
    _assert_close(loss, result["critic/loss"])
    for param, ref_param in zip(
        critic.parameters(), ref_critic.parameters(), strict=True
    ):
        assert param.grad is not None
        _assert_close(param.grad, ref_param.grad)


def test_reward_normalization_reference(reference_path, monkeypatch):
    """Compare chunked updates with the official one-step implementation."""
    from flash_rl.agents.utils import reward_normalization as upstream

    assert Path(upstream.__file__).resolve().is_relative_to(reference_path)
    for name in (
        "_update_reward_stats",
        "_update_mean_var_count_from_moments",
        "_scale_reward",
    ):
        monkeypatch.setattr(upstream, name, unwrap(getattr(upstream, name)))

    envs = 1024
    norm = RewardNormalizer(num_envs=envs, gamma=0.9)
    ref = upstream.RewardNormalizer(
        gamma=0.9, G_max=5.0, load_rms=False, device=torch.device("cpu")
    )
    rng = torch.Generator().manual_seed(29)
    rewards = torch.rand(120, envs, generator=rng)
    terminated = torch.zeros_like(rewards, dtype=torch.bool)
    truncated = torch.zeros_like(terminated)
    truncated[49::50] = True
    # Exercise asynchronous true terminals as well as the shared time limit.
    terminated[73, ::3] = True
    replay = torch.randn(2048, generator=rng, requires_grad=True)
    for start in range(0, len(rewards), 8):
        steps = slice(start, start + 8)
        norm.update(rewards[steps], terminated[steps], truncated[steps])
        for t in range(start, start + 8):
            ref.update_reward_stats(rewards[t], terminated[t], truncated[t])
        _assert_close(norm.returns, ref.G_r)
        _assert_close(norm.max_abs_return, ref.G_r_max)
        _assert_close(norm.rms.mean, ref.G_rms.mean)
        _assert_close(norm.rms.var, ref.G_rms.var)
        _assert_close(norm.rms.count, ref.G_rms.count)
        scaled = norm.normalize_rewards(replay)
        ref_scaled = ref.normalize_rewards(replay)
        _assert_close(scaled, ref_scaled)
        _assert_close(
            torch.autograd.grad(scaled.sum(), replay)[0],
            torch.autograd.grad(ref_scaled.sum(), replay)[0],
        )


@torch.no_grad()
@torch.random.fork_rng(devices=[])
def test_rollout_reference(reference_path, reference, monkeypatch):
    """Replay the same random stream through the reference actor and both samplers."""
    from flash_rl.agents.flashSAC import agent

    assert Path(agent.__file__).resolve().is_relative_to(reference_path)
    monkeypatch.setattr(
        agent, "_sample_integer_from_cdf", unwrap(agent._sample_integer_from_cdf)
    )
    network, _, Network = reference
    torch.random.default_generator.manual_seed(29)
    actor = Network(network.FlashSACActor(1, 42, 32, 4))
    sampler = RolloutSampler(32, 4, warmup_transitions=0)
    cdf = unwrap(agent._build_truncated_zeta_cdf)(2.0, 16)
    _assert_close(sampler.cdf, cdf)
    noise = torch.zeros(32, 4)
    count = torch.tensor(0, dtype=torch.int32)
    length = torch.tensor(1, dtype=torch.int32)
    held = False
    for step in range(64):
        training = step % 7 != 3
        obs = torch.randn(32 if training else 5, 42)
        with torch.random.fork_rng(devices=[]):
            noise, expected, count, length = agent._sample_flashsac_actions(
                actor, noise, obs, float(training), count, length, cdf
            )
            expected_rng = torch.get_rng_state()
        actual = sampler.sample(
            actor.network, obs, training=training, env_steps=step * 32
        )
        _assert_close(actual, expected)
        _assert_close(sampler.noise, noise)
        assert sampler.cur_count == count and sampler.cur_n == length
        assert torch.equal(torch.get_rng_state(), expected_rng)
        held |= count.item() > 1
    assert held


def test_temperature_reference(reference):
    """Compare the detached entropy loss, gradient and successive Adam steps."""
    network, update, Network = reference
    model = network.FlashSACTemperature(0.01)
    ref = Network(model, optimizer=torch.optim.Adam(model.parameters(), lr=3e-4))
    log_temp = torch.nn.Parameter(model.log_temp.detach().clone().squeeze())
    optimizer = torch.optim.Adam([log_temp], lr=3e-4)
    target = target_entropy(4)
    for value in (-3.0, -1.0, -2.5, 0.25):
        entropy = torch.tensor(value, requires_grad=True)
        expected = update.update_temperature(ref, entropy, target)
        optimizer.zero_grad()
        loss = temperature_loss(log_temp, entropy, target)
        loss.backward()
        _assert_close(loss, expected["temperature/loss"].squeeze())
        _assert_close(log_temp.grad, model.log_temp.grad.squeeze())
        assert entropy.grad is None
        optimizer.step()
        _assert_close(log_temp, model.log_temp.squeeze())
        _assert_close(log_temp.exp(), model().squeeze())


def _check_network(actual, expected, *, check_grads=False):
    # Match the construction order because RLinf uses distinct parameter names.
    for param, ref_param in zip(
        actual.parameters(), expected.parameters(), strict=True
    ):
        _assert_close(param, ref_param)
        if check_grads:
            assert param.grad is not None
            _assert_close(param.grad, ref_param.grad)
    for buffer, ref_buffer in zip(actual.buffers(), expected.buffers(), strict=True):
        _assert_close(buffer, ref_buffer)


@torch.random.fork_rng(devices=[])
def test_flashsac_networks_reference(reference):
    """Check both BN modes, action gradients and projected Adam updates."""
    network, _, Network = reference
    torch.random.default_generator.manual_seed(37)
    with torch.random.fork_rng(devices=[]):
        ref_actor = Network(
            network.FlashSACActor(2, 42, 32, 4), use_weight_normalization=True
        )
        ref_critic = Network(
            network.FlashSACDoubleCritic(2, 46, 64, 101, -5.0, 5.0),
            use_weight_normalization=True,
        )
    actor = FlashSACActor(42, 4, hidden_dim=32)
    critic = FlashSACDoubleCritic(42, 4, hidden_dim=64)
    pairs = [(actor, ref_actor), (critic, ref_critic)]
    for model, ref in pairs:
        ref.normalize_parameters()
        _check_network(model, ref.network)

    observations = torch.randn(128, 42)
    for training in (True, False):
        states = observations if training else observations[:1]
        with torch.random.fork_rng(devices=[]):
            ref_actions, ref_info = ref_actor(states, training=training)
        actions, logp = actor(states, training=training)
        _assert_close(actions, ref_actions)
        _assert_close(logp, ref_info["log_prob"])
        ref_q, ref_dist = ref_critic(states, ref_actions, training=training)
        q, log_probs = critic(states, actions, training=training)
        _assert_close(q, ref_q)
        _assert_close(log_probs, ref_dist["log_prob"])
        if training:
            actions.retain_grad()
            ref_actions.retain_grad()
            (q.mean() + 0.01 * logp.mean()).backward()
            (ref_q.mean() + 0.01 * ref_info["log_prob"].mean()).backward()
            _assert_close(actions.grad, ref_actions.grad)
        for model, ref in pairs:
            _check_network(model, ref.network, check_grads=True)

    for model, ref in pairs:
        torch.optim.Adam(model.parameters(), lr=3e-4).step()
        torch.optim.Adam(ref.network.parameters(), lr=3e-4).step()
        normalize_parameters(model)
        ref.normalize_parameters()
        _check_network(model, ref.network)


@pytest.fixture
def parity_device():
    """Use identical reduction order and isolate both device RNG streams."""
    device = torch.device(os.environ.get("FLASHSAC_TEST_DEVICE", "cpu"))
    platform = torch.get_device_module(device)
    devices = [] if device.type == "cpu" else [platform.current_device()]
    rng_state = torch.get_rng_state if not devices else platform.get_rng_state
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(37)
        if devices:
            platform.manual_seed(37)
            torch.use_deterministic_algorithms(True)
        try:
            yield device, devices, rng_state
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def test_policy_updates_reference(reference, reference_path, parity_device):
    """Replay four full batches, updating actor and temperature every other step."""
    pytest.importorskip("rlinf", reason="The policy adapter requires RLinf")
    from flash_rl.agents.flashSAC import agent
    from flashsac.policy import FlashSACPolicy
    from flashsac.update import FlashSACUpdate, build_optimizers
    from rlinf.models.embodiment.modules.entropy_tunning import EntropyTemperature

    assert Path(agent.__file__).resolve().is_relative_to(reference_path)
    network, _, Network = reference
    cfg = SimpleNamespace(
        actor_bc_alpha=0.0,
        temp_target_entropy=target_entropy(4),
        use_amp=False,
        critic_min_v=-5.0,
        critic_max_v=5.0,
        critic_num_bins=101,
        gamma=0.9,
        n_step=1,
    )

    def adam(model):
        return torch.optim.Adam(model.parameters(), lr=3e-4)

    device, devices, rng_state = parity_device
    with torch.random.fork_rng(devices=[]):
        actor = network.FlashSACActor(2, 42, 128, 4)
        critic = network.FlashSACDoubleCritic(2, 46, 256, 101, -5.0, 5.0)
        temp = network.FlashSACTemperature(0.01)
        # Both implementations initialize and project on CPU before transfer.
        for module in (actor, critic):
            Network(module, use_weight_normalization=True).normalize_parameters()
        for module in (actor, critic, temp):
            module.to(device)
        ref_actor = Network(actor, optimizer=adam(actor), use_weight_normalization=True)
        ref_critic = Network(
            critic, optimizer=adam(critic), use_weight_normalization=True
        )
        ref_temp = Network(temp, optimizer=adam(temp))
        ref_target = Network(
            deepcopy(critic),
            ema_source=ref_critic,
            ema_tau=0.01,
            use_weight_normalization=True,
        )

    policy = FlashSACPolicy(42, 4).to(device)
    target = deepcopy(policy).requires_grad_(False)
    alpha = EntropyTemperature(initial_alpha=0.01, alpha_type="exp", device=device)
    updater = FlashSACUpdate(
        policy,
        target,
        alpha,
        *build_optimizers(policy, 3e-4, 3e-4),
        adam(alpha),
        cfg.temp_target_entropy,
        cfg.gamma,
        0.01,
        cfg.critic_num_bins,
        cfg.critic_max_v,
    )
    _check_network(policy.actor_net, actor)
    _check_network(policy.q_head, critic)
    _check_network(target.q_head, ref_target.network)
    size = 2048
    for step in range(4):
        obs, nxt = (
            torch.randn(size, 42, device=device),
            torch.randn(size, 42, device=device),
        )
        actions = torch.rand(size, 4, device=device) * 2 - 1
        rewards = 0.5 * torch.randn(size, device=device)
        terminated = (torch.rand(size, device=device) < 0.1).float()
        batch = {
            "observation": obs,
            "next_observation": nxt,
            "actor_observation": obs,
            "actor_next_observation": nxt,
            "action": actions,
            "reward": rewards,
            "terminated": terminated,
        }
        update_actor = step % 2 == 0
        with torch.random.fork_rng(devices=devices):
            ref = agent._update_networks(
                batch=batch,
                actor=ref_actor,
                critic=ref_critic,
                target_critic=ref_target,
                temperature=ref_temp,
                cfg=cfg,
                do_actor_update=update_actor,
                device=device,
                grad_scaler=None,
            )
            ref_rng = rng_state()

        metrics = updater.step(
            obs, nxt, actions, rewards, terminated, update_actor=update_actor
        )
        if update_actor:
            _assert_close(metrics["actor_loss"], ref["actor/loss"])
            _assert_close(metrics["alpha_loss"], ref["temperature/loss"].squeeze())
        _assert_close(metrics["critic_loss"], ref["critic/loss"])
        assert torch.equal(rng_state(), ref_rng)
        _check_network(policy.actor_net, actor, check_grads=True)
        _check_network(policy.q_head, critic, check_grads=True)
        _check_network(target.q_head, ref_target.network)
        _assert_close(alpha.base_alpha, temp.log_temp.squeeze())
        _assert_close(alpha.compute_alpha(), temp().squeeze())
