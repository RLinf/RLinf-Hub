# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Native estimator routing and cumulative online-evidence regression."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from gigpo.math import ContractError
from gigpo.runtime.adapter import build_math_batch
from gigpo.runtime.estimator import (
    configure_estimator,
    estimator_batch,
)
from gigpo.scripts.estimator_evidence import advantage_evidence, step_evidence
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

    from gigpo.scripts.online_alfworld import load_config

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


@pytest.mark.parametrize("coefficient", [0.0, 0.1, 0.7])
@pytest.mark.parametrize("counts", [(1, 0, 0, 0, 0, 0, 0, 0), (2, 1, 0, 3, 1, 0, 2, 0)])
def test_online_actor_shapes_grpo_once(coefficient, counts):
    """Real subclass chain; independent expected returns and sample std."""
    import copy
    import math

    from gigpo.scripts.online_actor import GiGPOOnlineActor

    cfg = OmegaConf.create(
        {
            "algorithm": {
                "adv_type": "grpo_dynamic",
                "advantage_mode": "trajectory",
                "group_size": 4,
            }
        }
    )
    raw = [10.0, 10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 10.0]
    trajectory_ids = list(range(8)) * 3
    penalties = [
        coefficient if turn < counts[trajectory] else 0.0
        for turn in range(3)
        for trajectory in range(8)
    ]
    batch = {
        "rewards": torch.tensor(raw * 3),
        "idx_to_traj": trajectory_ids,
        "response_mask": [torch.tensor([False, True])] * 24,
        "extra:invalid_action_penalty": torch.tensor(penalties),
        "extra:policy_version": torch.zeros(24, dtype=torch.int64),
        "is_end": torch.tensor([False] * 16 + [True] * 8),
    }
    original = copy.deepcopy(batch)
    actor = object.__new__(GiGPOOnlineActor)
    actor.cfg = cfg
    actor.optimizer_steps = 0
    actor.online_dispatch = []
    actor.task_type = "reasoning"
    actor.reinpp_kl_beta = 0.0
    actor.kl_penalty_type = "low_var_kl"
    actor._timer_metrics = {}
    actor.torch_platform = torch.get_device_module("cpu")
    result = actor.compute_advantages_and_returns(batch)
    shaped = [reward - coefficient * count for reward, count in zip(raw, counts)]
    expected = []
    for start in (0, 4):
        group = shaped[start : start + 4]
        mean = sum(group) / 4
        std = math.sqrt(sum((value - mean) ** 2 for value in group) / 3)
        expected.extend((value - mean) / (std + 1e-6) for value in group)
    assert result["rewards"].tolist() == pytest.approx(shaped * 3, abs=1e-6)
    actual = [float(row[1]) for row in result["advantages"]]
    assert actual == pytest.approx(expected * 3, abs=1e-6)
    assert actor.online_dispatch[0]["joint_advantage"] == pytest.approx(
        expected * 3, abs=1e-6
    )
    assert torch.equal(batch["rewards"], original["rewards"])
    assert torch.equal(result["is_end"], original["is_end"])
    if coefficient == 0.1 and counts[0] == 1:
        assert result["rewards"][0].item() == pytest.approx(9.9)
        assert actual[0] == pytest.approx(0.8572998046875, abs=1e-6)


def test_gigpo_shaping_remains_owned_by_math_adapter():
    batch = {
        "rewards": torch.tensor([10.0]),
        "extra:invalid_action_penalty": torch.tensor([0.1]),
    }
    assert estimator_batch(batch, {"adv_type": "gigpo"}) is batch
