# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Focused new boundary checks; no repeated accepted environment experiment."""

import pytest
import torch
from gigpo.math import ContractError
from gigpo.runtime.adapter import compute_gigpo_advantages
from gigpo.runtime.alfworld import build_alfworld_batch
from rlinf.algorithms.utils import build_dynamic_advantage_kwargs


def bounded():
    rows = []
    manifest = []
    for e in ["a", "b"]:
        for turn in range(2):
            rows.append(
                {
                    "group": "task",
                    "episode": e,
                    "turn": turn,
                    "raw_observation": "raw",
                    "anchor": "raw",
                    "next_raw_observation": "raw",
                    "next_anchor": "raw",
                    "prompt_text": "prompt",
                    "response_text": "response",
                    "action": "look",
                    "is_action_valid": True,
                    "response_format_valid": True,
                    "environment_action_valid": True,
                    "action_admissible": True,
                    "reward": 0.0,
                    "done": turn == 1,
                    "won": False,
                    "gamefile": "task",
                    "prompt_token_ids": [600, 601],
                    "response_token_ids": [602, 50256],
                    "sequence_end": True,
                    "model_generated": True,
                    "rollout_logprobs": [-0.5, 0.0],
                    "allowed_token_ids": [[602, 603], [50256]],
                }
            )
        manifest.append(
            {
                "group": "task",
                "episode": e,
                "turns": 2,
                "outcome": 0.0,
                "termination_code": 3,
                "rollout_step_cap": 2,
            }
        )
    return rows, manifest


def invoke(batch, version=2):
    config = {
        "adv_type": "gigpo",
        "group_size": 2,
        "gamma": 0.9,
        "gigpo_mode": "mean_norm",
        "step_advantage_w": 0.5,
        "gigpo_manifest_version": version,
        "normalize_advantages": False,
    }
    return compute_gigpo_advantages(
        **build_dynamic_advantage_kwargs(batch, config, task_type="reasoning")
    )


def test_opt_in_prefix_and_native_token_boundaries():
    rows, manifest = bounded()
    batch, _ids, _catalog = build_alfworld_batch(rows, manifest, rollout_step_cap=2)
    assert batch["extra:gigpo_manifest"].shape == (4, 2, 4)
    assert batch["is_end"].all()  # model EOS, independent of env_done at turn zero
    assert not bool(batch["extra:env_done"][0])
    assert batch["input_ids"][0].tolist() == [600, 601, 602, 50256]
    assert batch["response_mask"][0].tolist() == [False, False, True, True]
    assert batch["rollout_logprobs"][0].tolist() == [0.0, 0.0, -0.5, 0.0]
    result, returns = invoke(batch)
    assert returns is None and all(not row.any() for row in result)
    with pytest.raises(ContractError):
        invoke(batch, 1)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_turn",
        "wrong_cap",
        "interrupted",
        "early_done",
        "fake_won",
        "token_missing",
        "logprob_missing",
    ],
)
def test_reject_incomplete_or_untrusted_prefix(fault):
    rows, manifest = bounded()
    if fault == "missing_turn":
        rows.pop()
    elif fault == "wrong_cap":
        manifest[0]["rollout_step_cap"] = 3
    elif fault == "interrupted":
        manifest[0]["termination_code"] = 4
    elif fault == "early_done":
        rows[0]["done"] = True
    elif fault == "fake_won":
        rows[0]["won"] = True
    elif fault == "token_missing":
        del rows[0]["response_token_ids"]
    else:
        rows[0]["rollout_logprobs"] = []
    with pytest.raises(ContractError):
        build_alfworld_batch(rows, manifest, rollout_step_cap=2)


def test_v1_still_refuses_truncation():
    rows, manifest = bounded()
    with pytest.raises(ContractError):
        build_alfworld_batch(rows, manifest)


@pytest.mark.parametrize(
    "fault", ["missing_action", "none_action", "illegal_action_type", "empty_response"]
)
def test_malformed_action_observation_is_rejected(fault):
    rows, manifest = bounded()
    if fault == "missing_action":
        del rows[0]["action"]
    elif fault == "none_action":
        rows[0]["action"] = None
    elif fault == "illegal_action_type":
        rows[0]["action"] = ["look"]
    else:
        del rows[0]["response_text"]
    with pytest.raises(ContractError):
        build_alfworld_batch(rows, manifest, rollout_step_cap=2)


def test_mixed_success_and_failed_action_batch_preserves_policy_evidence():
    rows, manifest = bounded()
    from agent_system.environments.env_package.alfworld import alfworld_projection

    response = "plain response without action tags"
    projected, valid = alfworld_projection([response], [[]])
    rows[0].update(
        response_text=response,
        action=projected[0],
        is_action_valid=bool(valid[0]),
        response_format_valid=False,
        environment_action_valid=False,
        action_admissible=False,
    )
    rows[3].update(reward=10.0, won=True, done=True)
    manifest[1].update(outcome=10.0, termination_code=1)
    batch, identities, catalog = build_alfworld_batch(
        rows, manifest, rollout_step_cap=2, invalid_action_penalty_coef=0.1
    )
    assert len(identities) == 4
    assert batch["rewards"].tolist() == [0.0, 0.0, 10.0, 10.0]
    assert batch["extra:raw_step_rewards"].tolist() == [0.0, 0.0, 0.0, 10.0]
    assert batch["extra:step_rewards"].tolist() == pytest.approx([0.0, 0.0, 0.0, 10.0])
    assert batch["extra:invalid_action_penalty"].tolist() == pytest.approx(
        [0.1, 0.0, 0.0, 0.0]
    )
    assert batch["response_mask"][0].tolist() == [False, False, True, True]
    assert batch["input_ids"][0].tolist() == [600, 601, 602, 50256]
    assert batch["rollout_logprobs"][0].tolist() == [0.0, 0.0, -0.5, 0.0]
    assert not batch["extra:response_format_valid"][0]
    assert catalog["projected_actions"][0] == projected[0]
    from gigpo.runtime.production import to_rollout_result

    result = to_rollout_result(batch, catalog, 2)
    transported = result.to_actor_batch()
    assert transported["extra:response_format_valid"][0].item() is False
    assert (
        result.extra_fields_group["gigpo_catalog"]["projected_actions"][0]
        == projected[0]
    )
    advantages, _ = invoke(batch)
    assert any(advantages[0][batch["response_mask"][0]].abs() > 0)


def test_explicit_empty_projection_is_distinct_from_legacy_action_string():
    from agent_system.environments.env_package.alfworld import alfworld_projection
    from gigpo.runtime.producer import MetadataProducer, ObservedAction

    projected, valid = alfworld_projection(
        ["<think>reason</think><action></action>"], [[]]
    )
    assert projected == [""] and valid == [1]
    rows, manifest = bounded()
    rows[0].update(
        response_text="<think>reason</think><action></action>",
        action=projected[0],
        is_action_valid=True,
        response_format_valid=True,
        environment_action_valid=True,
        action_admissible=False,
    )
    batch, _, catalog = build_alfworld_batch(rows, manifest, rollout_step_cap=2)
    assert catalog["projected_actions"][0] == ""
    assert batch["extra:invalid_action_penalty"][0].item() == 0.0

    producer = MetadataProducer("g", ("a", "b"), rollout_step_cap=1)
    producer.begin_episode("a", (1,))
    with pytest.raises(ContractError, match="action must be explicit"):
        producer.observe_action("a", 0, (1,), "", (1,), (2,))
    assert isinstance(ObservedAction(projected[0], True, True, False), ObservedAction)


def test_invalid_response_tokens_receive_native_policy_gradient():
    from rlinf.algorithms.losses import compute_decoupled_ppo_actor_loss

    logprobs = torch.zeros((1, 2), dtype=torch.float32, requires_grad=True)
    old_logprobs = torch.zeros_like(logprobs)
    advantages = torch.full_like(logprobs, -0.1)
    loss, _ = compute_decoupled_ppo_actor_loss(
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        advantages=advantages,
        loss_mask=torch.ones_like(logprobs, dtype=torch.bool),
    )
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logprobs.grad).all()
    assert torch.all(logprobs.grad != 0)


def test_worker_failure_is_observed_before_channel_receive():
    from gigpo.scripts.online_alfworld import wait_worker_result

    class Failed:
        def done(self):
            return True

        def wait(self):
            raise ContractError("injected worker failure")

    with pytest.raises(ContractError, match="injected worker failure"):
        wait_worker_result(Failed(), 1)


def test_worker_wait_is_bounded():
    from gigpo.scripts.online_alfworld import wait_worker_result

    class Hung:
        def done(self):
            return False

    with pytest.raises(TimeoutError):
        wait_worker_result(Hung(), 0)


def test_serialized_worker_failure_is_raised_with_original_traceback():
    from gigpo.scripts.online_alfworld import raise_worker_failure

    envelope = {
        "__gigpo_worker_error__": True,
        "exception_type": "AttributeError",
        "message": "list has no tolist",
        "traceback": "worker traceback",
    }
    with pytest.raises(RuntimeError, match="AttributeError: list has no tolist") as exc:
        raise_worker_failure({"status": "FAILED", "worker_error": True}, envelope)
    assert "worker traceback" in str(exc.value)


def test_actor_phase_failure_is_raised_without_dashboard_dependency():
    from gigpo.scripts.online_alfworld import wait_phase

    class Failed:
        def wait(self):
            return [
                {
                    "__gigpo_phase_error__": True,
                    "stage": "run_inference",
                    "exception_type": "ModuleNotFoundError",
                    "message": "No module named flash_attn",
                    "traceback": "actor traceback",
                }
            ]

    with pytest.raises(
        RuntimeError, match="run_inference failed: ModuleNotFoundError"
    ) as exc:
        wait_phase(Failed(), "run_inference")
    assert "actor traceback" in str(exc.value)


def test_online_config_selects_supported_torch_logprob_path():
    from pathlib import Path

    from omegaconf import OmegaConf

    cfg = OmegaConf.load(Path(__file__).parents[1] / "configs" / "online_alfworld.yaml")
    assert cfg.algorithm.entropy_op_type == "torch"


def test_bounded_natural_failure_preserves_lost_evidence_through_dispatch():
    from gigpo.runtime import register
    from rlinf.algorithms.registry import calculate_adv_and_returns

    rows, manifest = bounded()
    rows[1]["lost"] = True
    manifest[0]["termination_code"] = 2
    rows[3].update(reward=10.0, won=True, done=True)
    manifest[1].update(outcome=10.0, termination_code=1)
    batch, _, _ = build_alfworld_batch(rows, manifest, rollout_step_cap=2)
    assert batch["extra:env_lost"].dtype == torch.bool
    assert batch["extra:env_lost"].tolist() == [False, True, False, False]
    register()
    config = {
        "adv_type": "gigpo",
        "group_size": 2,
        "gamma": 0.9,
        "gigpo_mode": "mean_norm",
        "step_advantage_w": 0.5,
        "gigpo_manifest_version": 2,
        "normalize_advantages": False,
    }
    advantages, returns = calculate_adv_and_returns(
        **build_dynamic_advantage_kwargs(batch, config, task_type="reasoning")
    )
    assert returns is None
    assert len(advantages) == 4
    for row, mask in zip(advantages, batch["response_mask"]):
        assert torch.isfinite(row).all() and not row[~mask].any()
    assert all(advantages[i][batch["response_mask"][i]].lt(0).all() for i in (0, 1))
    assert all(advantages[i][batch["response_mask"][i]].gt(0).all() for i in (2, 3))
    del rows[1]["lost"]
    with pytest.raises(ContractError, match="independent lost evidence"):
        build_alfworld_batch(rows, manifest, rollout_step_cap=2)


def test_online_preflight_accepts_shipped_configs_on_cpu_and_gpu(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from gigpo.scripts.online_alfworld import load_config, prepare_online_config

    monkeypatch.setenv("GIGPO_WORKSPACE", "/tmp/gigpo-ws")
    monkeypatch.setenv("GIGPO_MODEL_PATH", "/tmp/gigpo-model")
    monkeypatch.setenv("GIGPO_GAMEFILE", "/tmp/game.tw-pddl")
    monkeypatch.delenv("RLINF_EXT_MODULE", raising=False)

    configs_dir = Path(__file__).parents[1] / "configs"
    for name in ("online_alfworld.yaml", "grpo_comparison.yaml"):
        cfg_cpu = load_config(str(configs_dir / name))
        optim_cpu = prepare_online_config(
            cfg_cpu,
            updates=0,
            expected_gpus=1,
            device_type=None,
            torch_platform=None,
        )
        assert optim_cpu["lr"] > 0
        assert cfg_cpu.gigpo.rollout_device == "cpu"
        assert cfg_cpu.gigpo.cpu_threads == 4

        fake_cuda = SimpleNamespace(
            device_count=lambda: 1,
            current_device=lambda: 0,
        )
        cfg_gpu = load_config(str(configs_dir / name))
        optim_gpu = prepare_online_config(
            cfg_gpu,
            updates=1,
            expected_gpus=1,
            precision="bf16",
            device_type="cuda",
            torch_platform=fake_cuda,
        )
        assert optim_gpu["lr"] > 0
        assert cfg_gpu.gigpo.rollout_device == "auto"

    cfg_fail = load_config(str(configs_dir / "online_alfworld.yaml"))
    with pytest.raises(RuntimeError, match="expected 1 accelerator devices"):
        prepare_online_config(
            cfg_fail,
            updates=1,
            expected_gpus=1,
            device_type=None,
            torch_platform=None,
        )

    cfg_two_gpu = load_config(str(configs_dir / "online_alfworld.yaml"))
    with pytest.raises(NotImplementedError, match="expected_gpus=1"):
        prepare_online_config(
            cfg_two_gpu,
            updates=1,
            expected_gpus=2,
            device_type="cuda",
            torch_platform=SimpleNamespace(
                device_count=lambda: 2, current_device=lambda: 0
            ),
        )


def test_resolve_worker_device_handles_cuda_auto_and_cpu_only():
    from types import SimpleNamespace

    from gigpo.runtime.rollout_worker import resolve_worker_device

    fake_cuda = SimpleNamespace(current_device=lambda: 0)
    assert resolve_worker_device("auto", "cuda", fake_cuda) == torch.device("cuda", 0)
    assert resolve_worker_device("auto", None, None) == torch.device("cpu")
    assert resolve_worker_device("cpu", None, None) == torch.device("cpu")


def test_rollout_owner_records_distinct_sampling_seed_per_episode():
    from types import SimpleNamespace

    from gigpo.runtime.online import AlfworldRolloutOwner
    from gigpo.runtime.seeds import derive_seed

    gamefile = "task-seed-check"
    episodes = ("worker-0", "worker-1", "worker-2")
    admissible = [["look", "inventory"] for _ in episodes]

    class FakeManager:
        envs = SimpleNamespace(get_admissible_commands=admissible)

        def reset(self, _kwargs):
            obs = {
                "anchor": [f"obs-{i}-0" for i in range(len(episodes))],
                "text": [f"prompt-{i}-0" for i in range(len(episodes))],
            }
            infos = [
                {"observation_text": f"obs-{i}-0", "extra.gamefile": gamefile}
                for i in range(len(episodes))
            ]
            return obs, infos

        def step(self, responses):
            n = len(responses)
            obs = {
                "anchor": [f"obs-{i}-1" for i in range(n)],
                "text": [f"prompt-{i}-1" for i in range(n)],
            }
            rewards = [0.0] * n
            dones = [False] * n
            infos = [
                {
                    "observation_text": f"obs-{i}-1",
                    "extra.gamefile": gamefile,
                    "won": False,
                    "is_action_valid": True,
                }
                for i in range(n)
            ]
            return obs, rewards, dones, infos

    recorded_policy_seeds = []

    class FakePolicy:
        def respond(self, _prompt, commands, seed):
            recorded_policy_seeds.append(seed)
            return {
                "response_text": "<think>check</think><action>look</action>",
                "environment_admissible_commands": list(commands),
                "prompt_token_ids": [1, 2],
                "response_token_ids": [3, 4],
                "rollout_logprobs": [-0.1, -0.2],
                "sequence_end": True,
                "model_generated": True,
            }

    owner = AlfworldRolloutOwner(
        FakeManager(),
        FakePolicy(),
        gamefile,
        episodes,
        rollout_step_cap=2,
        seed_offset=12345,
    )
    rows, _manifest = owner.collect()
    assert len(rows) == 6
    for idx, row in enumerate(rows):
        expected = derive_seed(12345, "model", row["episode"], row["turn"])
        assert row["sampling_seed"] == expected
        assert row["sampling_seed"] == recorded_policy_seeds[idx]
        assert row["sampling_seed_identity"] == ["model", row["episode"], row["turn"]]
    turn0_seeds = [row["sampling_seed"] for row in rows if row["turn"] == 0]
    assert len(set(turn0_seeds)) == len(episodes)


@pytest.mark.parametrize("base_seed", [0, 1, 42, 2**63 - 1])
def test_environment_seed_fits_numpy_randomstate_and_is_repeatable(base_seed):
    import numpy as np
    from gigpo.runtime.seeds import derive_environment_seed

    seed = derive_environment_seed(base_seed, "step", 3, "environment")
    repeated = derive_environment_seed(base_seed, "step", 3, "environment")
    assert 0 <= seed < 2**32
    assert seed == repeated
    first = np.random.RandomState(seed).randint(0, 2**31, size=4)
    second = np.random.RandomState(repeated).randint(0, 2**31, size=4)
    np.testing.assert_array_equal(first, second)


def test_environment_seed_remains_domain_separated():
    from gigpo.runtime.seeds import derive_environment_seed

    assert derive_environment_seed(7, "environment") != derive_environment_seed(
        7, "sampling"
    )


def test_native_preflight_sets_ext_module_and_validates_config(monkeypatch):
    import os
    from pathlib import Path

    from gigpo.scripts.native_alfworld import preflight_native_config
    from gigpo.scripts.online_alfworld import load_config

    monkeypatch.setenv("GIGPO_WORKSPACE", "/tmp/gigpo-ws")
    monkeypatch.setenv("GIGPO_MODEL_PATH", "/tmp/gigpo-model")
    monkeypatch.setenv("GIGPO_GAMEFILE", "/tmp/game.tw-pddl")
    monkeypatch.setenv("GIGPO_OUTPUT_DIR", "/tmp/gigpo-out")
    monkeypatch.delenv("RLINF_EXT_MODULE", raising=False)
    monkeypatch.delenv("GIGPO_ESTIMATOR", raising=False)

    native_yaml = Path(__file__).parents[1] / "configs/native_alfworld.yaml"
    cfg = load_config(str(native_yaml))
    optim = preflight_native_config(cfg)
    assert optim["lr"] > 0
    assert os.environ.get("RLINF_EXT_MODULE") == "gigpo"

    monkeypatch.setenv("GIGPO_ESTIMATOR", "grpo")
    cfg_grpo = load_config(str(native_yaml))
    preflight_native_config(cfg_grpo)
    assert cfg_grpo.algorithm.adv_type == "grpo_dynamic"
    assert cfg_grpo.algorithm.advantage_mode == "trajectory"

    monkeypatch.delenv("GIGPO_ESTIMATOR", raising=False)
    monkeypatch.setenv("RLINF_EXT_MODULE", "unrelated.ext")
    cfg_bad_ext = load_config(str(native_yaml))
    with pytest.raises(RuntimeError, match="RLINF_EXT_MODULE"):
        preflight_native_config(cfg_bad_ext)
    assert os.environ.get("RLINF_EXT_MODULE") == "unrelated.ext"

    monkeypatch.delenv("RLINF_EXT_MODULE", raising=False)
    cfg_bad_temp = load_config(str(native_yaml))
    cfg_bad_temp.algorithm.sampling_params.temperature = 0.7
    with pytest.raises(ValueError, match="temperature"):
        preflight_native_config(cfg_bad_temp)
    assert "RLINF_EXT_MODULE" not in os.environ

    cfg_bad_steps = load_config(str(native_yaml))
    cfg_bad_steps.runner.max_steps = 0
    with pytest.raises(ValueError, match=r"1\.\.20 updates"):
        preflight_native_config(cfg_bad_steps)


def test_online_actor_optimizer_step_handles_zero_and_nonzero_gradients(monkeypatch):
    from gigpo.runtime.worker import GiGPOMAFSDPActor
    from gigpo.scripts.online_actor import GiGPOOnlineActor

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
            self.second = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))

    def make_actor(grad_first, grad_second):
        actor = object.__new__(GiGPOOnlineActor)
        actor.model = TinyModel()
        actor.model.first.grad = torch.full((4,), grad_first, dtype=torch.float32)
        actor.model.second.grad = torch.full((4,), grad_second, dtype=torch.float32)
        actor.online_steps = []
        actor.logprob_checks = []
        actor._alignment_tokens = 0
        actor._alignment_max = 0.0
        actor._alignment_sum = 0.0
        actor._alignment_worst = None
        return actor

    def fake_super_step(self):
        with torch.no_grad():
            total_sq = 0.0
            for p in self.model.parameters():
                if p.grad is not None:
                    total_sq += float(p.grad.pow(2).sum())
                    p.add_(p.grad, alpha=-1e-5)
        return (total_sq**0.5,)

    monkeypatch.setattr(
        GiGPOMAFSDPActor, "optimizer_step", fake_super_step, raising=False
    )

    # Zero-gradient homogeneous batch must not raise; records delta == 0.0
    zero_actor = make_actor(0.0, 0.0)
    zero_actor.optimizer_step()
    assert len(zero_actor.online_steps) == 1
    assert zero_actor.online_steps[0]["gradient_norm"] == 0.0
    assert zero_actor.online_steps[0]["sampled_parameter_delta"] == 0.0
    assert zero_actor.online_steps[0]["finite_gradients"] is True

    # Nonzero gradient in second param must be chosen over ULP-underflow first param
    nz_actor = make_actor(1e-12, 1.0)
    nz_actor.optimizer_step()
    assert len(nz_actor.online_steps) == 1
    assert nz_actor.online_steps[0]["gradient_norm"] > 0.0
    assert nz_actor.online_steps[0]["sampled_parameter_delta"] == pytest.approx(
        1e-5, abs=1e-7
    )
