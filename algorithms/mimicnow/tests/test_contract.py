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

"""Offline contracts and opt-in checks for a completed run."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from rlinf_mimicnow import (
    actor_loss,
    checked_loss,
    imagined_return,
    load_loss,
    register,
)
from rlinf_mimicnow.checkpoint import restore, save
from rlinf_mimicnow.train import validate, verify


@pytest.fixture
def config(tmp_path):
    cfg = OmegaConf.load(Path(__file__).parents[1] / "configs/g1.yaml")
    cfg.source = str(tmp_path)
    cfg.output = str(tmp_path / "run")
    return cfg


def test_registration(monkeypatch):
    from rlinf.algorithms.registry import LOSS_REGISTRY

    monkeypatch.setenv("RLINF_EXT_MODULE", "rlinf_mimicnow")
    fn = load_loss()
    register()
    assert checked_loss() is fn
    monkeypatch.setitem(LOSS_REGISTRY, "mimicnow", lambda: None)
    with pytest.raises(RuntimeError, match="conflicting"):
        register()


@pytest.mark.parametrize("size", [1, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gradient(size, dtype):
    register()
    x = torch.linspace(-1, 2, size, dtype=dtype, requires_grad=True)
    loss, stats = checked_loss()(imagined_returns=x.square())
    torch.testing.assert_close(loss, -x.square().mean(), atol=0, rtol=0)
    assert not stats["actor_loss"].requires_grad
    loss.backward()
    torch.testing.assert_close(x.grad, -2 * x.detach() / size)


@pytest.mark.parametrize("x", [torch.empty(0), torch.ones(2, 1)])
def test_bad_shape(x):
    with pytest.raises(ValueError):
        actor_loss(imagined_returns=x)


def test_dtype_and_mask():
    with pytest.raises(TypeError):
        actor_loss(imagined_returns=torch.ones(3, dtype=torch.long))
    with pytest.raises(NotImplementedError):
        actor_loss(
            imagined_returns=torch.ones(3), loss_mask=torch.ones(3, dtype=torch.bool)
        )


@pytest.mark.parametrize(
    "key,value",
    [("seed", -1), ("iterations", True), ("max_wall_seconds", 0), ("evaluate", 1)],
)
def test_config(config, key, value):
    config[key] = value
    with pytest.raises(ValueError, match=key):
        validate(config)


def test_output_guard(config):
    Path(config.output).mkdir()
    with pytest.raises(FileExistsError):
        validate(config)


def test_budget_miss(config, tmp_path):
    (tmp_path / "timing.json").write_text(json.dumps({"iteration": 250}))
    with pytest.raises(RuntimeError, match="iteration"):
        verify(tmp_path, config)


@pytest.mark.skipif(not os.getenv("MIMICNOW_SOURCE"), reason="Requires prepared source")
def test_source(config):
    config.source = os.environ["MIMICNOW_SOURCE"]
    validate(config)


@pytest.mark.skipif(
    not os.getenv("MIMICNOW_RUN"), reason="Requires training and evaluation artifacts"
)
def test_completed(config):
    report = verify(Path(os.environ["MIMICNOW_RUN"]), config)
    assert report["evaluated_clips"] == 129514
    assert 0 <= report["n_failed"] <= 129514


def test_mismatched_policy(config, tmp_path):
    (tmp_path / "timing.json").write_text(
        json.dumps(
            {"iteration": 5027, "seed": 0, "sim_steps": 1, "process_to_checkpoint_s": 1}
        )
    )
    (tmp_path / "final.pt").write_bytes(b"test")
    (tmp_path / "final_evaluation.json").write_text(
        json.dumps({"per_clip_precise": {}, "checkpoint_sha256": "wrong"})
    )
    with pytest.raises(RuntimeError, match="Mismatched policy"):
        verify(tmp_path, config)


def test_discounted_objective():
    rewards = torch.tensor([[2.0, 4.0], [1.0, 2.0]], requires_grad=True)
    alive = torch.tensor([[1.0, 0.0], [0.5, 0.0]])
    bootstrap = torch.tensor([8.0, 7.0], requires_grad=True)
    returns, _ = imagined_return(rewards, alive, bootstrap, 0.5)
    torch.testing.assert_close(returns, torch.tensor([3.5, 4.0]))
    actor_loss(imagined_returns=returns)[0].backward()
    torch.testing.assert_close(rewards.grad, torch.tensor([[-0.5, -0.5], [-0.25, 0.0]]))
    torch.testing.assert_close(bootstrap.grad, torch.tensor([-0.0625, 0.0]))


def test_bad_horizon():
    with pytest.raises(ValueError):
        imagined_return(torch.ones(2, 2), torch.ones(2), torch.ones(2), 0.99)


def test_hydra():
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(Path(__file__).parents[1] / "configs")):
        cfg = compose(config_name="g1", overrides=["source=checkout", "iterations=301"])
    assert cfg.iterations == 301 and cfg.save_at == 300 and cfg.resume is None


def test_restore(config, tmp_path):
    def make():
        net = torch.nn.Linear(2, 1)
        opt = torch.optim.Adam(net.parameters())
        opt.steps = 0
        learner = SimpleNamespace(
            policy_average=SimpleNamespace(updates=3, averaged_updates=2),
            opt_pi=opt,
            _gn_ring=torch.ones(3),
            _gn_pos=1,
        )
        return {"actor": net, "actor_opt": opt}, learner

    models, learner = make()
    models["actor"](torch.ones(1, 2)).sum().backward()
    learner.opt_pi.step()
    learner.opt_pi.steps = 1
    config.resume = str(tmp_path / "learner.pt")
    save(Path(config.resume), models, learner, 300, 123, {"peak": 4}, 0, 12.0)
    other, loaded = make()
    loaded._gn_ring.zero_()
    assert restore(config, other, loaded) == (300, 123, {"peak": 4}, 12.0)
    for k, obj in models.items():
        torch.testing.assert_close(
            obj.state_dict(), other[k].state_dict(), atol=0, rtol=0
        )
    assert loaded.opt_pi.steps == 1 and loaded._gn_ring.sum() == 3
    for key in ("seed", "iterations"):
        config[key] = 1
        with pytest.raises(ValueError):
            restore(config, other, loaded)
        config.seed = 0


def test_ppo_arguments():
    with pytest.raises(NotImplementedError):
        actor_loss(
            logprobs=torch.zeros(1),
            old_logprobs=torch.zeros(1),
            advantages=torch.ones(1),
        )


@pytest.mark.parametrize("key,value", [("gpu_rank", True), ("save_at", -2)])
def test_worker_config(config, key, value):
    config[key] = value
    with pytest.raises(ValueError, match=key):
        validate(config)


def test_missing_resume(config, tmp_path):
    config.resume = str(tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError):
        validate(config)


def test_survival_gradient():
    rewards = torch.tensor([[2.0], [3.0]])
    alive = torch.tensor([[0.3], [0.2]], requires_grad=True)
    returns, _ = imagined_return(rewards, alive, torch.tensor([4.0]), 0.5)
    returns.sum().backward()
    torch.testing.assert_close(alive.grad, torch.tensor([[1.5], [1.0]]))
