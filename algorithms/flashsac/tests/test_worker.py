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


"""Offline contracts for the synchronous FlashSAC adapter."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def cfg(monkeypatch):
    rlinf = pytest.importorskip("rlinf")
    from hydra import compose, initialize_config_dir

    examples = Path(rlinf.__file__).resolve().parents[1] / "examples/embodiment"
    monkeypatch.setenv("EMBODIED_PATH", str(examples))
    monkeypatch.setenv("REPO_PATH", str(examples.parents[1]))
    folder = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(folder)):
        return compose(config_name="maniskill_flashsac")


def test_extension_and_hydra(cfg, monkeypatch):
    from flashsac.exploration import target_entropy
    from flashsac.policy import FlashSACPolicy
    from flashsac.worker import validate_flashsac
    from rlinf.models import get_model
    from rlinf.scheduler.cluster.utils import load_user_extension_module

    monkeypatch.setenv("RLINF_EXT_MODULE", "flashsac")
    load_user_extension_module()
    load_user_extension_module()
    validate_flashsac(cfg)
    assert isinstance(get_model(cfg.actor.model), FlashSACPolicy)
    assert cfg.algorithm.entropy_tuning.target_entropy == pytest.approx(
        target_entropy(4)
    )
    assert (
        cfg.env.train.total_num_envs * cfg.env.train.max_steps_per_rollout_epoch == 8192
    )
    assert cfg.algorithm.replay_buffer.sample_window_size == 1221
    cfg.actor.fsdp_config.use_orig_params = False
    with pytest.raises(ValueError, match="use_orig_params"):
        validate_flashsac(cfg)
    cfg.actor.fsdp_config.use_orig_params = True
    cfg.actor.micro_batch_size //= 2
    with pytest.raises(ValueError, match="micro_batch_size"):
        validate_flashsac(cfg)


def test_partition_and_scheduler(cfg):
    from flashsac import build_model
    from flashsac.update import build_optimizers, build_schedule

    policy = build_model(cfg.actor.model, torch.float32)
    actor, critic = build_optimizers(policy, 3e-4, 3e-4)
    for opt, module in ((actor, policy.actor_net), (critic, policy.q_head)):
        assert type(opt) is torch.optim.Adam
        assert opt.param_groups[0]["weight_decay"] == 0
        assert set(opt.param_groups[0]["params"]) == set(module.parameters())
    policy.extra = torch.nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match="partition"):
        build_optimizers(policy, 3e-4, 3e-4)

    cfg.algorithm.schedule.update(initial_lr=0.0, warmup_steps=2, decay_steps=4)
    scheduler = build_schedule(actor, cfg.algorithm.schedule)
    for value in (0.0, 1.5e-4, 3e-4, 2.25e-4, 1.5e-4, 1.5e-4):
        assert scheduler.get_last_lr() == pytest.approx([value])
        actor.step()
        scheduler.step()


def test_ingest_across_warmup_and_time_limit(cfg):
    from flashsac.normalization import RewardNormalizer
    from flashsac.worker import FlashSACFSDPPolicy, update_credit

    for chunk in (1024, 8192):
        credit = sum(
            update_credit(n, chunk, 100000, 2) for n in range(0, 1024000, chunk)
        )
        assert divmod(credit, 1024) == (1804, 704)
    assert update_credit(0, 99000, 100000, 2) == 0
    cfg.actor.model.warmup_transitions = 5
    worker = SimpleNamespace(
        cfg=cfg,
        device="cpu",
        total_env_steps=3,
        update_budget=0,
        normalizer=RewardNormalizer(2, 0.9),
        model=Mock(),
        replay_buffer=Mock(),
    )
    raw = torch.tensor([[[1.0], [3.0]], [[2.0], [4.0]]])
    trajectory = SimpleNamespace(
        rewards=raw.clone(),
        terminations=torch.zeros(3, 2, 1, dtype=torch.bool),
        truncations=torch.tensor(
            [[[True], [True]], [[False], [False]], [[True], [False]]]
        ),
    )
    FlashSACFSDPPolicy._ingest(worker, trajectory)
    torch.testing.assert_close(worker.normalizer.returns, torch.tensor([2.0, 6.7]))
    worker.replay_buffer.add_trajectories.assert_called_once_with([trajectory])
    torch.testing.assert_close(trajectory.rewards, raw)
    worker.model.set_env_steps.assert_called_once_with(7)
    assert worker.update_budget == 4


def test_terminal_obs_without_extra_action(cfg):
    from rlinf.data.schema.embodied_types import EnvPart, EnvTransition
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

    final = {"states": torch.ones(2, 42)}
    reset = {"states": torch.zeros(2, 42)}
    part = EnvPart(
        sources=[],
        transition=EnvTransition(truncations=torch.ones(2, 1, dtype=torch.bool)),
        next_obs=final,
        requires_inference=cfg.rollout.collect_final_values,
    )
    channel = Mock()
    rollout = SimpleNamespace(
        prefix_runtime=None,
        enable_prefix=False,
        enable_rlt=False,
        collect_raw_transition_obs=cfg.rollout.collect_transitions,
        _predict_bootstrap=Mock(
            side_effect=AssertionError("unexpected extra prediction")
        ),
    )
    MultiStepRolloutWorker._publish_env_part(rollout, part, reset, None, channel)
    published = channel.put.call_args.args[0]
    torch.testing.assert_close(published.next_obs, final)
    assert published.final_prev_values is None
    rollout._predict_bootstrap.assert_not_called()


def test_actor_gradient_isolation_and_bn_modes(cfg):
    from flashsac import build_model
    from flashsac.update import FlashSACUpdate, build_optimizers
    from rlinf.models.embodiment.modules.entropy_tunning import EntropyTemperature

    policy = build_model(cfg.actor.model, torch.float32)
    target = deepcopy(policy).requires_grad_(False)
    alpha = EntropyTemperature(0.01, "exp")
    actor, critic = build_optimizers(policy, 3e-4, 3e-4)
    updater = FlashSACUpdate(
        policy,
        target,
        alpha,
        actor,
        critic,
        torch.optim.Adam(alpha.parameters(), lr=3e-4),
        cfg.algorithm.entropy_tuning.target_entropy,
        0.9,
        0.01,
        101,
        5.0,
    )
    calls = []

    def record(model, args, kwargs):
        calls.append(
            (
                model is target,
                args[0].name,
                kwargs["training"],
                kwargs["obs"]["states"].size(0),
            )
        )

    for net in (policy, target):
        net.register_forward_pre_hook(record, with_kwargs=True)

    def check_actor(*args):
        assert all(p.grad is None for p in policy.q_head.parameters())
        assert any(p.grad is not None for p in policy.actor_net.parameters())

    actor.register_step_pre_hook(check_actor)
    metrics = updater.step(
        torch.randn(8, 42),
        torch.randn(8, 42),
        torch.rand(8, 4),
        torch.randn(8),
        torch.zeros(8),
        update_actor=True,
    )
    assert all(torch.isfinite(v) and not v.requires_grad for v in metrics.values())
    assert calls == [
        (False, "SAC", True, 16),
        (False, "SAC_Q", False, 8),
        (False, "SAC", False, 8),
        (True, "SAC_Q", True, 16),
        (False, "SAC_Q", True, 16),
    ]


@torch.random.fork_rng(devices=[])
def test_flashsac_checkpoint_survives_a_smaller_replay_window(
    cfg, tmp_path, monkeypatch
):
    """Test the extension state independently of RLinf's distributed checkpoint."""
    from flashsac.normalization import RewardNormalizer
    from flashsac.worker import FlashSACFSDPPolicy
    from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy

    monkeypatch.setattr(EmbodiedSACFSDPPolicy, "save_checkpoint", Mock())
    monkeypatch.setattr(EmbodiedSACFSDPPolicy, "load_checkpoint", Mock())
    (tmp_path / "sac_components").mkdir()
    worker = object.__new__(FlashSACFSDPPolicy)
    worker.cfg = cfg
    worker.device = torch.device("cpu")
    worker.model = Mock()
    worker.logger = Mock()
    worker.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
    worker.qf_lr_scheduler = Mock()
    worker.qf_lr_scheduler.get_last_lr.return_value = [3e-4]
    device_rng = torch.Generator().manual_seed(11)
    worker.torch_platform = SimpleNamespace(
        get_rng_state=lambda device: device_rng.get_state(),
        set_rng_state=lambda state, device: device_rng.set_state(state),
    )
    replay_rng = torch.Generator().manual_seed(12)
    worker.replay_buffer = SimpleNamespace(
        buffers={None: SimpleNamespace(random_generator=replay_rng)},
        total_samples=49152,
    )
    worker.normalizer = RewardNormalizer(2, 0.9)
    worker.normalizer.update(torch.tensor([1.0, 3.0]), torch.zeros(2), torch.zeros(2))
    expected = deepcopy(worker.normalizer.state_dict())
    worker.total_env_steps, worker.update_step, worker.update_budget = 114688, 28, 704
    worker.save_checkpoint(tmp_path, 14)
    streams = (None, device_rng, replay_rng)
    samples = [torch.rand(4, generator=g) for g in streams]

    worker.update_step = worker.total_env_steps = worker.update_budget = 0
    worker.normalizer.reset_returns()
    worker._restore(tmp_path, restart_simulator=False)
    torch.testing.assert_close(worker.normalizer.state_dict(), expected)
    for stream, sample in zip(streams, samples, strict=True):
        torch.testing.assert_close(
            torch.rand(4, generator=stream), sample, rtol=0, atol=0
        )

    worker.load_checkpoint(tmp_path)
    assert (worker.total_env_steps, worker.update_step, worker.update_budget) == (
        114688,
        28,
        704,
    )
    worker.model.set_env_steps.assert_called_with(114688)
    expected["returns"].zero_()
    torch.testing.assert_close(worker.normalizer.state_dict(), expected)
    cfg.algorithm.gamma = 0.7
    with pytest.raises(ValueError, match=r"differs.*algorithm\.gamma"):
        worker.load_checkpoint(tmp_path)


@torch.random.fork_rng(devices=[])
def test_projection_ablation_and_diagnostics(cfg):
    from flashsac import build_model
    from flashsac.update import FlashSACUpdate, build_optimizers
    from flashsac.worker import validate_flashsac
    from omegaconf import open_dict
    from rlinf.models.embodiment.modules.entropy_tunning import EntropyTemperature

    with open_dict(cfg.algorithm):
        cfg.algorithm.project_after_step = "false"
        with pytest.raises(ValueError, match="project_after_step"):
            validate_flashsac(cfg)
        cfg.algorithm.project_after_step = False
        cfg.algorithm.collect_diagnostics = True
    validate_flashsac(cfg)
    torch.random.default_generator.manual_seed(177)
    base = build_model(cfg.actor.model, torch.float32)
    batch = (
        torch.randn(16, 42),
        torch.randn(16, 42),
        torch.rand(16, 4),
        torch.linspace(-7.0, 7.0, 16),
        torch.ones(16),
    )

    def run(project, diagnostics):
        model = deepcopy(base)
        target = deepcopy(model).requires_grad_(False)
        alpha = EntropyTemperature(0.01, "exp")
        step = FlashSACUpdate(
            model,
            target,
            alpha,
            *build_optimizers(model, 3e-4, 3e-4),
            torch.optim.Adam(alpha.parameters(), lr=3e-4),
            cfg.algorithm.entropy_tuning.target_entropy,
            0.9,
            0.01,
            101,
            5.0,
            project_after_step=project,
            collect_diagnostics=diagnostics,
        )
        with torch.random.fork_rng(devices=[]):
            metrics = step.step(*batch, update_actor=True)
        return model, metrics

    baseline, plain = run(True, False)
    observed, metrics = run(True, True)
    ablated, _ = run(False, True)
    torch.testing.assert_close(
        baseline.state_dict(), observed.state_dict(), rtol=0, atol=0
    )
    assert metrics.keys() - plain.keys() == {
        "actor_weight_norm",
        "actor_grad_norm",
        "critic_weight_norm",
        "critic_grad_norm",
        "target_mass_low",
        "target_mass_high",
    }
    for k, v in metrics.items():
        assert v.ndim == 0 and not v.requires_grad and torch.isfinite(v)
        if k.endswith("_norm"):
            assert v > 0
    for edge in ("low", "high"):
        assert 0 < metrics[f"target_mass_{edge}"] < 1
    for name in ("actor_net", "q_head"):
        w = getattr(observed, name).embed.weight
        norm = w.norm(dim=-1)
        torch.testing.assert_close(norm, torch.ones_like(norm))
        other = getattr(ablated, name).embed.weight.norm(dim=-1)
        assert (other - 1).abs().max() > 1e-5


def test_single_step_noise_refresh():
    from flashsac.exploration import RolloutSampler

    actor = Mock()
    actor.get_mean_and_std.return_value = (torch.zeros(5, 4), torch.ones(5, 4))
    sampler = RolloutSampler(5, 4, warmup_transitions=0, max_n=1)
    obs = torch.ones(5, 42)
    for step in range(4):
        prev = sampler.noise.clone()
        sampler.sample(actor, obs, training=True, env_steps=step * 5)
        assert sampler.cur_count.item() == sampler.cur_n.item() == 1
        assert not torch.equal(sampler.noise, prev)


def test_register_after_registry_reset(cfg, monkeypatch):
    from flashsac import build_model, register
    from rlinf.config import ObsContract, SupportedModel
    from rlinf.models import _MODEL_REGISTRY, MODEL_OBS_CONTRACT, get_model

    name = cfg.actor.model.model_type
    register()
    for reset_type in (False, True):
        monkeypatch.delitem(_MODEL_REGISTRY, name)
        if reset_type:
            monkeypatch.delitem(SupportedModel.models, name)
        register()
        register()
        assert _MODEL_REGISTRY[name] is build_model
        assert MODEL_OBS_CONTRACT[SupportedModel(name)] == ObsContract.STATE
        assert get_model(cfg.actor.model) is not None

    kind = SupportedModel(name)
    monkeypatch.delitem(MODEL_OBS_CONTRACT, kind)
    register()
    assert MODEL_OBS_CONTRACT[kind] == ObsContract.STATE

    foreign = Mock()
    monkeypatch.setitem(_MODEL_REGISTRY, name, foreign)
    with pytest.raises(ValueError, match=name):
        register()
    assert _MODEL_REGISTRY[name] is foreign


def test_invalid_update_rates_and_flags(cfg):
    from flashsac.worker import validate_flashsac
    from omegaconf import OmegaConf

    for key, invalid in [
        ("algorithm.actor_update_period", [True, False, 1.5, 0, -1, "2"]),
        ("algorithm.updates_per_1024", [True, False, 1.5, 0, -1, "2"]),
        ("rollout.sampling_params.do_sample", [1, "true"]),
        ("rollout.sampling_params.temperature_eval", [False, 0.1]),
        ("rollout.pipeline_stage_num", [True, 1.0, 2]),
        ("actor.fsdp_config.use_orig_params", [1, "false"]),
    ]:
        for value in invalid:
            bad = deepcopy(cfg)
            OmegaConf.update(bad, key, value)
            with pytest.raises(ValueError, match=key) as exc:
                validate_flashsac(bad)
            assert repr(value) in str(exc.value)
