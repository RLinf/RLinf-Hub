# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Native estimator routing and cumulative online-evidence regression."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from gigpo_math import ContractError
from gigpo_runtime.adapter import build_math_batch
from gigpo_runtime.estimator import (
    advantage_evidence,
    configure_estimator,
    estimator_batch,
    step_evidence,
)
from omegaconf import OmegaConf
from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor


def test_grpo_uses_native_dynamic_actor_dispatch():
    cfg = OmegaConf.create({"adv_type": "grpo", "group_size": 2})
    configure_estimator(cfg)
    assert cfg.adv_type == "grpo_dynamic"
    assert cfg.advantage_mode == "trajectory"
    batch = {
        "rewards": torch.tensor([10.0, 0.0, 10.0, 0.0, 0.0]),
        "idx_to_traj": [0, 1, 0, 1, 1],
        "response_mask": [torch.tensor([False, True])] * 5,
        "extra:invalid_action_penalty": torch.tensor([0.1, 0.0, 0.0, 0.1, 0.0]),
    }
    expected = torch.tensor([9.9, -0.1])
    expected = (expected - expected.mean()) / (expected.std() + 1e-6)
    evidence = advantage_evidence(batch, cfg)
    assert evidence["advantage_function"] == "rlinf.algorithms.advantages"
    assert evidence["joint_advantage"] == pytest.approx(
        expected[[0, 1, 0, 1, 1]].tolist()
    )
    # Run the actual native Actor method without a GPU or a Worker lifecycle.
    state = SimpleNamespace(
        cfg=SimpleNamespace(algorithm=cfg),
        task_type="reasoning",
        worker_timer=nullcontext,
        reinpp_kl_beta=0.0,
        kl_penalty_type="low_var_kl",
        torch_platform=SimpleNamespace(current_device=lambda: "cpu"),
    )
    result = MAFSDPActor.compute_advantages_and_returns(
        state, estimator_batch(batch, cfg)
    )
    for row, value in zip(result["advantages"], evidence["joint_advantage"]):
        assert row[0] == 0
        assert row[1] == pytest.approx(value)
    assert batch["rewards"].tolist() == [10.0, 0.0, 10.0, 0.0, 0.0]


def test_grpo_does_not_relax_gigpo_adapter_contract():
    with pytest.raises(ContractError, match="adv_type must be gigpo"):
        build_math_batch(
            rewards=torch.zeros(2),
            loss_mask=[torch.tensor([False, True])] * 2,
            group_size=2,
            idx_to_traj=[0, 1],
            extra_fields={},
            prompt_lengths=torch.ones(2, dtype=torch.int32),
            is_end=torch.ones(2, dtype=torch.bool),
            gamma=0.9,
            algorithm_cfg={"adv_type": "grpo"},
        )


def test_ten_variable_length_updates_preserve_each_rank_history():
    states = [
        {"optimizer_steps": 0, "steps": [], "dispatch": [], "logprob_checks": []}
        for _ in range(2)
    ]
    recorded = []
    for version in range(1, 11):
        before = [
            {k: list(v) if isinstance(v, list) else v for k, v in s.items()}
            for s in states
        ]
        for rank, state in enumerate(states):
            state["optimizer_steps"] = version
            state["steps"].append({"version": version})
            state["dispatch"].append(
                {
                    "joint_advantage": [version] * (version + rank),
                    "policy_versions": [version - 1],
                }
            )
            state["logprob_checks"].append({"version": version})
        delta = step_evidence(before, states, version)
        assert [len(r["dispatch"]) for r in delta] == [1, 1]
        assert [len(r["steps"]) for r in delta] == [1, 1]
        assert (
            sum(len(r["dispatch"][0]["joint_advantage"]) for r in delta)
            == 2 * version + 1
        )
        recorded.append(delta)
    assert len(states[0]["dispatch"]) == 10
    assert recorded[0][0]["steps"] == [{"version": 1}]


def test_missing_rank_step_and_shrinking_history_are_rejected():
    before = [
        {"optimizer_steps": 1, "steps": [{}], "dispatch": [{}], "logprob_checks": [{}]}
    ]
    after = [
        {
            "optimizer_steps": 2,
            "steps": [{}, {}],
            "dispatch": [{}, {}],
            "logprob_checks": [],
        }
    ]
    with pytest.raises(RuntimeError, match="history shrank"):
        step_evidence(before, after, 2)
    with pytest.raises(RuntimeError, match="exactly one"):
        step_evidence(before, before, 2)


def test_grpo_comparison_config_composes_the_same_training_recipe():
    from pathlib import Path

    from gigpo_runtime.train import load_config

    root = Path(__file__).parents[1] / "configs"
    gigpo = load_config(str(root / "online_alfworld.yaml"))
    grpo = load_config(str(root / "grpo_comparison.yaml"))
    assert grpo.algorithm.adv_type == "grpo_dynamic"
    assert grpo.algorithm.advantage_mode == "trajectory"
    for key in ("actor", "rollout", "gigpo", "data"):
        assert OmegaConf.to_container(
            gigpo[key], resolve=False
        ) == OmegaConf.to_container(grpo[key], resolve=False)
    for key in gigpo.algorithm:
        if key != "adv_type":
            assert gigpo.algorithm[key] == grpo.algorithm[key]
