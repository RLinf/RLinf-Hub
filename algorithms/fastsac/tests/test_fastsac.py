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
"""Offline checks for the Hopper recipe and optional simulator test."""

import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from rlinf.algorithms.registry import LOSS_REGISTRY, get_policy_loss

# isort: split
from rlinf_fastsac import checked_loss, register
from rlinf_fastsac.learning import Learner, soft_targets
from rlinf_fastsac.session import Session
from rlinf_fastsac.train import train, validate


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv("RLINF_EXT_MODULE", "rlinf_fastsac")
    with initialize_config_dir(
        version_base=None,
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
    ):
        return compose(config_name="train")


def test_registration_and_actor_gradient(cfg, monkeypatch):
    validate(cfg)
    register()
    loss = get_policy_loss("fastsac")
    assert checked_loss() is loss
    q = torch.tensor([[1.0], [5.0]], requires_grad=True)
    alpha = torch.tensor(0.2, requires_grad=True)
    lp = torch.tensor([-1.0], requires_grad=True)
    objective, _ = loss(twin_q_values=q, log_prob=lp, alpha=alpha)
    assert objective.item() == pytest.approx(-3.2)
    objective.backward()
    assert alpha.grad is None
    torch.testing.assert_close(lp.grad, alpha.detach().reshape(1))
    torch.testing.assert_close(q.grad, torch.full_like(q, -0.5))
    with pytest.raises(ValueError):
        loss(twin_q_values=q, log_prob=lp[:, None], alpha=alpha)
    with pytest.raises(ValueError):
        loss(twin_q_values=q, log_prob=lp, alpha=torch.tensor(0.0))
    with pytest.raises(FloatingPointError):
        loss(twin_q_values=q * torch.nan, log_prob=lp, alpha=alpha)
    monkeypatch.setitem(LOSS_REGISTRY, "fastsac", object())
    with pytest.raises(RuntimeError):
        register()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("batch", 0),
        ("initial_alpha", float("nan")),
        ("gamma", 1.01),
        ("tau", 0),
        ("capacity", 1),
        ("atoms", 1),
        ("entropy_ratio", -1),
        ("width", True),
    ],
)
def test_bad_config(cfg, name, value):
    cfg.training[name] = value
    with pytest.raises(ValueError):
        validate(cfg)


def test_separate_targets():
    z = torch.tensor([-1.0, 0.0, 1.0])
    logits = torch.tensor([[[8.0, 0.0, 0.0]], [[0.0, 0.0, 8.0]]]).expand(2, 3, 3)
    target = soft_targets(
        logits,
        z,
        torch.tensor([0.0, 0.5, 2.0]),
        torch.tensor([0.5, 0.0, 1.0]),
        torch.tensor([-1.0, -2.0, 0.0]),
        torch.tensor(0.25),
    )
    torch.testing.assert_close(target.sum(-1), torch.ones(2, 3))
    torch.testing.assert_close(
        target[:, 0] @ z, 0.125 + 0.5 * (logits[:, 0].softmax(-1) @ z)
    )
    torch.testing.assert_close(
        target[:, 1], torch.tensor([[0.0, 0.5, 0.5]]).expand(2, 3)
    )
    torch.testing.assert_close(target[:, 2, 2], torch.ones(2))


class Hopper:
    obs_dim = 2
    action_space = SimpleNamespace(low=np.array([-1.0]), high=np.array([1.0]))

    def __init__(self):
        self._np_generator = np.random.default_rng(42)

    def reset(self):
        return {"states": torch.full((4, 2), 0.25)}, {}

    def step(self, action):
        assert action.shape == (4, 1) and action.abs().max() <= 1
        term = torch.tensor([False, True, False, True])
        timeout = torch.tensor([True, False, False, True])
        return (
            {"states": torch.full((4, 2), 0.25)},
            torch.ones(4),
            term,
            timeout,
            {
                "_final_observation": term | timeout,
                "final_observation": {"states": torch.ones(4, 2)},
            },
        )


def test_timeout_and_resume(cfg, tmp_path):
    c = replace(validate(cfg), capacity=2)
    run = Session(c, Hopper())
    before = [
        p.detach().clone()
        for p in (
            next(run.agent.actor.parameters()),
            next(run.agent.q.parameters()),
            run.agent.temperature.base_alpha,
        )
    ]
    assert "actor_loss" not in run.step()
    torch.testing.assert_close(
        run.replay[3][:4], torch.tensor([c.gamma, 0.0, c.gamma, 0.0])
    )
    torch.testing.assert_close(
        run.replay[4][:4, 0], torch.tensor([1.0, 1.0, 0.25, 1.0])
    )
    for _ in range(3):
        run.step()
    for prev, p in zip(
        before,
        (
            next(run.agent.actor.parameters()),
            next(run.agent.q.parameters()),
            run.agent.temperature.base_alpha,
        ),
        strict=True,
    ):
        assert torch.isfinite(p).all() and not torch.equal(prev, p)
    path = tmp_path / "model.pt"
    run.save(path)
    restored = Session(c, Hopper(), str(path))
    assert run.step() == restored.step()
    assert run.agent.updates == restored.agent.updates == 4
    for name, obj in run._components().items():
        torch.testing.assert_close(
            obj.state_dict(), restored._components()[name].state_dict(), rtol=0, atol=0
        )
    with pytest.raises(ValueError, match="Incompatible"):
        Session(replace(c, seed=12), Hopper(), str(path))
    bad = torch.load(path, weights_only=True)
    bad["replay"][0][0, 0] = torch.nan
    with pytest.raises(ValueError, match="replay"):
        restored.restore(bad)


def test_squashed_log_prob(cfg):
    agent = Learner(validate(cfg), 2, torch.tensor([-1.0]), torch.tensor([1.0]))
    x = torch.zeros(4, 2)
    actions, lp = agent.sample(x)
    mean, raw = agent.actor(x).chunk(2, -1)
    dist = torch.distributions.TransformedDistribution(
        torch.distributions.Normal(mean, (-1.5 + 3.5 * raw.tanh()).exp()),
        [torch.distributions.TanhTransform()],
    )
    torch.testing.assert_close(lp, dist.log_prob(actions).sum(-1), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(os.getenv("FASTSAC_LIVE") != "1", reason="requires MuJoCo Warp")
def test_hopper(cfg, tmp_path):
    cfg.worker = False
    cfg.checkpoint = str(tmp_path / "hopper.pt")
    result = train(cfg)
    assert (result["transitions"], result["updates"]) == (24, 5)
    cfg.resume, cfg.checkpoint, cfg.steps = cfg.checkpoint, None, 3
    result = train(cfg)
    assert (result["transitions"], result["updates"]) == (36, 8)


def test_backend_validation(cfg, tmp_path):
    cfg.backend = "cuda"
    with pytest.raises(ValueError, match="worker=false"):
        validate(cfg)
    cfg.worker = False
    cfg.backend = "unsupported"
    with pytest.raises(ValueError, match="backend"):
        validate(cfg)
    cfg.backend = "cpu"
    recipe = validate(cfg)
    session = Session(recipe, Hopper())
    path = tmp_path / "model.pt"
    session.save(path)
    state = torch.load(path, weights_only=True)
    state["backend"] = "cuda"
    with pytest.raises(ValueError, match="backend"):
        session.restore(state)
    del state["backend"]
    session.restore(state)


@pytest.mark.skipif(
    os.getenv("FASTSAC_CUDA") != "1", reason="requires CUDA and MuJoCo Warp"
)
def test_cuda_restore(cfg, tmp_path):
    from contextlib import closing

    from rlinf.envs.sim.mujoco_warp.mujoco_warp_env import MujocoWarpEnv
    from rlinf_fastsac.train import execution

    cfg.backend = "cuda"
    cfg.worker = False
    cfg.checkpoint = str(tmp_path / "hopper.pt")
    result = train(cfg)
    assert (result["transitions"], result["updates"]) == (24, 5)
    state = torch.load(cfg.checkpoint, weights_only=True, map_location="cpu")
    assert state["backend"] == "cuda"
    recipe = validate(cfg)
    with (
        execution(cfg.backend) as device,
        closing(
            MujocoWarpEnv(
                {
                    "task_name": "hopper",
                    "device": str(device),
                    "max_episode_steps": recipe.horizon,
                    "seed": recipe.seed,
                },
                num_envs=recipe.worlds,
            )
        ) as env,
    ):
        run = Session(recipe, env, cfg.checkpoint, device=device)
        assert torch.equal(run.agent.rng.get_state(), state["generator"])
        for buf, old in zip(run.replay, state["replay"], strict=True):
            assert buf.device == device and torch.equal(buf.cpu(), old)
        for key, obj in run._components().items():
            torch.testing.assert_close(
                obj.state_dict(),
                state["components"][key],
                rtol=0,
                atol=0,
                check_device=False,
            )
            if isinstance(obj, torch.optim.Optimizer):
                for moments in obj.state.values():
                    for field in ("exp_avg", "exp_avg_sq"):
                        assert moments[field].device == device
            else:
                assert all(p.device == device for p in obj.parameters())
        for _ in range(3):
            stats = run.step()
            assert all(torch.isfinite(value) for value in stats.values())
        assert (run.steps, run.agent.updates) == (9, 8)
        for key in ("actor", "critics", "target", "temperature"):
            now = run._components()[key].state_dict()
            assert any(
                not torch.equal(p.cpu(), state["components"][key][k])
                for k, p in now.items()
            )


def test_temperature_uses_current_states(cfg, monkeypatch):
    agent = Session(validate(cfg), Hopper()).agent
    current = torch.zeros(4, 2)
    future = torch.ones_like(current)
    sample = agent.sample

    def controlled(obs):
        action, lp = sample(obs)
        return action, lp * 0 + (3.0 if obs is future else -2.0)

    monkeypatch.setattr(agent, "sample", controlled)
    stats = agent.update(
        [current, torch.zeros(4, 1), torch.ones(4), torch.zeros(4), future]
    )
    assert stats["alpha_loss"] == pytest.approx(0.3)
    assert stats["alpha"] < 0.1


@pytest.mark.parametrize(
    "key,value",
    [
        ("worker", 1),
        ("steps", False),
        ("steps", 0),
        ("checkpoint", " "),
        ("resume", 2),
        ("training", []),
        ("training", {"seed": 1}),
    ],
)
def test_bad_entry_config(cfg, key, value):
    from omegaconf import OmegaConf

    plain = OmegaConf.create(OmegaConf.to_container(cfg))
    plain[key] = value
    with pytest.raises(ValueError):
        validate(plain)


def test_worker_and_loss_contract(cfg):
    from rlinf_fastsac.worker import FastSACWorker

    validate(cfg)
    cfg.backend = "cuda"
    with pytest.raises(ValueError, match="backend=cpu"):
        FastSACWorker.fit(None, cfg)
    with pytest.raises(NotImplementedError):
        checked_loss()(logprobs=torch.zeros(1))


@pytest.mark.parametrize(
    "mask",
    [
        None,
        torch.ones(1, dtype=torch.bool),
        torch.ones(4, 1, dtype=torch.bool),
        torch.ones(4),
        torch.zeros(4, dtype=torch.bool),
        "no_states",
    ],
)
def test_invalid_final_observation(cfg, mask):
    class BadHopper(Hopper):
        def step(self, action):
            result = super().step(action)
            info = result[-1]
            if mask is None:
                del info["_final_observation"]
            elif isinstance(mask, str):
                del info["final_observation"]
            else:
                info["_final_observation"] = mask
            return result

    with pytest.raises(ValueError, match="final observation"):
        Session(validate(cfg), BadHopper()).step()


def test_restore_transaction(cfg, tmp_path):
    run = Session(validate(cfg), Hopper())
    run.step()
    path = tmp_path / "model.pt"
    run.save(path)
    state = torch.load(path, weights_only=True)
    state["replay"][0].fill_(9)
    original = run.replay[0].clone()
    state["replay"][-1][0, 0] = torch.nan
    with pytest.raises(ValueError, match="replay"):
        run.restore(state)
    assert torch.equal(original, run.replay[0])
    state["replay"][-1].zero_()
    del state["components"]["target"]
    with pytest.raises(KeyError):
        run.restore(state)
    assert torch.equal(original, run.replay[0])


def test_bounds(cfg):
    recipe = validate(cfg)
    for obs, low, high in [
        (0, [-1], [1]),
        (2, [], []),
        (2, [-1], [1, 1]),
        (2, [[-1]], [[1]]),
    ]:
        with pytest.raises(ValueError):
            Learner(recipe, obs, torch.tensor(low), torch.tensor(high))
