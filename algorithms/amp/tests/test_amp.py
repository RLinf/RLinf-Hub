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

"""CPU checks for the discriminator, reward and training entry point."""

import copy
import json
import os
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

# isort: split
import rlinf_amp
from rlinf_amp.reward import StyleDiscriminator, mix_rewards, update_discriminator

CONFIG = Path(__file__).parents[1] / "configs/h1.yaml"


@pytest.fixture
def reward(monkeypatch):
    from rlinf.algorithms.rewards import get_rule_based_reward_class
    from rlinf.scheduler.cluster.utils import load_user_extension_module

    monkeypatch.setenv("RLINF_EXT_MODULE", "rlinf_amp")
    cfg = OmegaConf.load(CONFIG)
    load_user_extension_module()
    reward_cls = get_rule_based_reward_class(cfg.reward_type)
    rlinf_amp.register()
    assert get_rule_based_reward_class(cfg.reward_type) is reward_cls
    return reward_cls(cfg)


def test_registration(reward):
    assert isinstance(reward.discriminator, StyleDiscriminator)
    pairs = torch.randn(4, 98)
    flags = torch.zeros(4, dtype=torch.bool)
    style = reward.get_reward(pairs, flags)
    assert not style.requires_grad
    torch.testing.assert_close(style, reward.discriminator.style(pairs))


def test_invalid_reward_inputs(reward):
    with pytest.raises(TypeError, match="transition tensors"):
        reward.get_reward(["text"], ["answer"])
    with pytest.raises(ValueError, match="boolean reset"):
        reward.get_reward(torch.ones(2, 98), torch.zeros(2))
    with pytest.raises(ValueError, match="finite H1"):
        reward.get_reward(torch.ones(2, 49), torch.zeros(2, dtype=torch.bool))


@pytest.mark.parametrize(
    "data",
    [
        torch.empty(0, 98),
        torch.ones(1, 98),
        torch.zeros(3, 49),
        torch.full((3, 98), float("nan")),
    ],
)
def test_bad_expert(data):
    with pytest.raises(ValueError, match="finite H1"):
        StyleDiscriminator().fit_normalizer(data)


def test_constant_motion_and_terminal_mask(reward):
    model = reward.discriminator
    x = torch.ones(3, 98)
    model.fit_normalizer(x)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    task = torch.tensor([1.0, 0.0, 1.0])
    style = reward.get_reward(x, torch.tensor([False, False, True]))
    mixed = mix_rewards(task, style, 0.5)
    torch.testing.assert_close(style, torch.tensor([0.75, 0.75, 0.0]))
    torch.testing.assert_close(mixed, torch.tensor([0.875, 0.375, 0.5]))


def test_update_and_reload():
    torch.manual_seed(123)
    model = StyleDiscriminator()
    expert = torch.randn(32, 98)
    model.fit_normalizer(expert)
    before = model.style(expert).detach()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    loss, penalty = update_discriminator(model, opt, expert, torch.randn(16, 98))
    assert loss > 0 and penalty > 0
    assert not torch.equal(before, model.style(expert))
    clone = StyleDiscriminator()
    clone.load_state_dict(model.state_dict())
    torch.testing.assert_close(clone.style(expert), model.style(expert), atol=0, rtol=0)


def verify_optimizer(
    original: torch.optim.Optimizer, restored: torch.optim.Optimizer
) -> None:
    """Check all per-parameter moments, counters and group settings."""
    expected, actual = original.state_dict(), restored.state_dict()
    if not expected["state"] or expected["param_groups"] != actual["param_groups"]:
        raise RuntimeError("Missing optimizer state or changed parameter groups")
    torch.testing.assert_close(actual["state"], expected["state"], rtol=0, atol=0)


def test_corrupt_optimizer_moment():

    param = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.Adam([param])
    param.sum().backward()
    opt.step()
    restored = torch.optim.Adam([param])
    restored.load_state_dict(copy.deepcopy(opt.state_dict()))
    verify_optimizer(opt, restored)
    restored.state[param]["exp_avg"].zero_()
    with pytest.raises(AssertionError):
        verify_optimizer(opt, restored)


@pytest.mark.parametrize("task", [torch.ones(2, 1), torch.tensor([1.0, torch.nan])])
def test_invalid_task_reward(task):
    with pytest.raises(ValueError, match="task reward"):
        mix_rewards(task, torch.zeros(2), 0.5)


@pytest.mark.parametrize(
    "bad", [torch.empty(0, 98), torch.full((2, 98), torch.inf), torch.zeros(2, 49)]
)
def test_bad_policy_pairs(bad):
    model = StyleDiscriminator()
    with pytest.raises(ValueError, match="finite policy"):
        update_discriminator(
            model, torch.optim.Adam(model.parameters()), torch.zeros(2, 98), bad
        )


@pytest.mark.skipif(
    os.environ.get("AMP_LIVE") != "1", reason="requires H1 assets and local Ray"
)
def test_real_ppo(tmp_path):
    import ray
    from loco_mujoco_hub import train as h1
    from rlinf_amp.reward import H1StyleReward
    from rlinf_amp.train import discriminator_optimizer, train
    from rsl_rl.runners import OnPolicyRunner

    cfg = OmegaConf.load(CONFIG)
    cfg.output_dir = str(tmp_path)
    try:
        algo, discriminator, optimizer, env, expert = train(cfg)
        config = Path(h1.__file__).resolve().parents[1] / "configs/unitreeh1_walk.yaml"
        checkpoint = torch.load(
            tmp_path / "checkpoint.pt", map_location="cpu", weights_only=True
        )
        again = OnPolicyRunner(
            env,
            OmegaConf.to_container(OmegaConf.load(config).ppo, resolve=True),
            device="cpu",
        ).alg
        again.load(checkpoint["ppo"], load_cfg=None, strict=True)
        restored = H1StyleReward(cfg).discriminator
        restored.load_state_dict(checkpoint["discriminator"])
        restored_optimizer = discriminator_optimizer(restored, cfg.discriminator_lr)
        restored_optimizer.load_state_dict(checkpoint["discriminator_optimizer"])
        verify_optimizer(optimizer, restored_optimizer)
        verify_optimizer(algo.optimizer, again.optimizer)
        for original, loaded in (
            (algo.actor, again.actor),
            (algo.critic, again.critic),
            (discriminator, restored),
        ):
            torch.testing.assert_close(
                loaded.state_dict(), original.state_dict(), rtol=0, atol=0
            )
        with torch.no_grad():
            torch.testing.assert_close(
                restored.style(expert), discriminator.style(expert), rtol=0, atol=0
            )
    finally:
        ray.shutdown()
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["ppo_steps"] == 24
    assert all(v > 0 for v in result["parameter_l2_change"].values())
    assert 0 < result["style_reward_mean"] <= 1


@pytest.mark.parametrize("pairs", [torch.empty(0, 98), torch.full((2, 98), torch.nan)])
def test_bad_reference_and_reward_pairs(reward, pairs):
    model = reward.discriminator
    with pytest.raises(ValueError, match="finite H1"):
        reward.get_reward(pairs, torch.zeros(len(pairs), dtype=torch.bool))
    with pytest.raises(ValueError, match="finite expert"):
        update_discriminator(
            model, torch.optim.Adam(model.parameters()), pairs, torch.ones(2, 98)
        )


@pytest.mark.parametrize(
    "style, weight",
    [(torch.tensor([torch.inf]), 0.5), (torch.ones(1), 1.1), (torch.empty(0), 0.5)],
)
def test_invalid_style_reward(style, weight):
    with pytest.raises(ValueError, match="style"):
        mix_rewards(torch.zeros_like(style), style, weight)


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_precision_and_input_isolation(reward, precision):
    from rlinf_amp.reward import H1StyleReward

    cfg = OmegaConf.load(CONFIG)
    cfg.discriminator.precision = precision
    obj = H1StyleReward(cfg)
    model = obj.discriminator
    x = torch.randn(8, 98, requires_grad=True)
    y = torch.randn(8, 98, requires_grad=True)
    model.fit_normalizer(x)
    scores = obj.get_reward(y, torch.zeros(8, dtype=torch.bool))
    assert scores.dtype == y.dtype and torch.isfinite(scores).all()
    from rlinf_amp.train import discriminator_optimizer

    update_discriminator(
        model, discriminator_optimizer(model, cfg.discriminator_lr), x, y
    )
    assert torch.isfinite(model.style(x)).all()
    assert x.grad is None and y.grad is None


def test_repair_registries(reward, monkeypatch):
    from rlinf.algorithms.rewards import reward_registry
    from rlinf.models import _MODEL_REGISTRY, EMBODIED_MODEL, SupportedModel

    assert SupportedModel("amp_h1") not in EMBODIED_MODEL
    for registry in (_MODEL_REGISTRY, reward_registry):
        original = registry["amp_h1"]
        monkeypatch.delitem(registry, "amp_h1")
        rlinf_amp.register()
        assert registry["amp_h1"] is original
        monkeypatch.setitem(registry, "amp_h1", object())
        with pytest.raises(ValueError, match="Conflicting"):
            rlinf_amp.register()
        registry["amp_h1"] = original


def test_invalid_model_and_weight(reward):
    from rlinf_amp.reward import H1StyleReward
    from rlinf_amp.train import train

    cfg = OmegaConf.load(CONFIG)
    cfg.discriminator.model_type = "unknown"
    with pytest.raises(TypeError, match="StyleDiscriminator"):
        H1StyleReward(cfg)
    cfg.style_weight = True
    with pytest.raises(ValueError, match="style_weight"):
        train(cfg)
    with pytest.raises(ValueError, match="weight"):
        mix_rewards(torch.ones(1), torch.ones(1), True)
