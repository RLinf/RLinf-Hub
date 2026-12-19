# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""New cap and production transport contracts; genuine reward proof is separate."""

import pytest
import torch
from gigpo.math import ContractError
from gigpo.runtime.adapter import compute_gigpo_advantages
from gigpo.runtime.alfworld import build_alfworld_batch
from gigpo.runtime.production import merge_rollout_results, to_rollout_result
from rlinf.algorithms.utils import build_dynamic_advantage_kwargs
from rlinf.utils.data_iter_utils import get_iterator_k_split

from integration_tests.test_online import bounded


def mixed():
    rows, manifest = bounded()
    # Structural fixture only; no success/reward claims.
    rows.pop(1)
    manifest[0]["turns"] = 1
    manifest[0]["rollout_step_cap"] = 1
    for row in rows:
        if row["episode"] == "a":
            row["done"] = True
    return rows, manifest


def invoke(batch):
    cfg = {
        "adv_type": "gigpo",
        "group_size": 2,
        "gamma": 0.9,
        "gigpo_mode": "mean_norm",
        "step_advantage_w": 0.5,
        "gigpo_manifest_version": 2,
        "normalize_advantages": False,
    }
    return compute_gigpo_advantages(
        **build_dynamic_advantage_kwargs(batch, cfg, task_type="reasoning")
    )


def test_independent_caps_roundtrip():
    rows, manifest = mixed()
    caps = {("task", "a"): 1, ("task", "b"): 2}
    b, _, _ = build_alfworld_batch(rows, manifest, episode_step_caps=caps)
    assert b["extra:gigpo_manifest"][0].tolist() == [[0, 1, 3, 1], [1, 2, 3, 2]]
    assert len(invoke(b)[0]) == 3


@pytest.mark.parametrize(
    "fault", ["missing", "extra", "wrong", "simultaneous", "bool", "incomplete"]
)
def test_caps_fail_closed(fault):
    rows, manifest = mixed()
    caps = {("task", "a"): 1, ("task", "b"): 2}
    kw = {}
    if fault == "missing":
        caps.pop(("task", "a"))
    if fault == "extra":
        caps["task", "c"] = 1
    if fault == "wrong":
        caps["task", "a"] = 2
    if fault == "simultaneous":
        kw["rollout_step_cap"] = 2
    if fault == "bool":
        caps["task", "a"] = True
    if fault == "incomplete":
        manifest[0]["rollout_step_cap"] = 2
        caps["task", "a"] = 2
    with pytest.raises(ContractError):
        build_alfworld_batch(rows, manifest, episode_step_caps=caps, **kw)


def test_native_multigroup_transport():
    rows, manifest = bounded()
    b, _, cat = build_alfworld_batch(rows, manifest, rollout_step_cap=2)
    # The production Rollout worker stamps every generated row with the frozen version.
    b["extra:policy_version"] = torch.zeros(len(b["input_ids"]), dtype=torch.int64)
    a = to_rollout_result(b, cat, 2)
    c = to_rollout_result(b, cat, 2)
    merged = merge_rollout_results([a, c], 2)
    assert merged["idx_to_traj"] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert merged["extra:gigpo_manifest"][0, :, 0].tolist() == [0, 1, 2, 3]
    assert len(invoke(merged)[0]) == 8
    assert torch.equal(merged["gigpo_constraints"][0], merged["gigpo_constraints"][4])
    # Native shuffling keeps the legal-token matrices aligned with each row.
    merged["row_identity"] = torch.arange(8)
    for micro in get_iterator_k_split(merged, 4, shuffle=True, shuffle_seed=23):
        for i, row in enumerate(micro["gigpo_constraints"]):
            assert row.shape == (2, 2) and row[0].tolist() == [602, 603]


def test_reject_missing_support():
    rows, manifest = bounded()
    b, _, cat = build_alfworld_batch(rows, manifest, rollout_step_cap=2)
    cat["constraints"][0] = None
    with pytest.raises(ContractError):
        merge_rollout_results([to_rollout_result(b, cat, 2)], 2)


def test_real_actor_class_import_and_native_methods():
    from gigpo.runtime.worker import GiGPOMAFSDPActor
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor
    from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

    assert issubclass(GiGPOMAFSDPActor, MAFSDPActor)
    assert GiGPOMAFSDPActor.run_training is MAFSDPActor.run_training
    assert GiGPOMAFSDPActor.forward_backward_batch is MAFSDPActor.forward_backward_batch
    assert GiGPOMAFSDPActor.training_step is FSDPActor.training_step
    assert GiGPOMAFSDPActor.init_worker is FSDPActor.init_worker


def test_native_alfworld_reward_worker_records_compute_rewards_timer():
    from gigpo.runtime.native_runner import AlfworldRewardWorker

    wrapped = AlfworldRewardWorker.compute_rewards
    assert wrapped.__name__ == "compute_rewards"
    assert wrapped.__wrapped__.__name__ == "compute_rewards"


def test_selected_production_config_is_resolved_and_policy_only(monkeypatch, tmp_path):
    import os
    from pathlib import Path

    from omegaconf import OmegaConf

    selected = os.environ.get("GIGPO_PRODUCTION_CONFIG")
    if selected:
        cfg = OmegaConf.load(Path(selected))
    else:
        from gigpo.scripts.online_alfworld import load_config

        # Config contract only: this does not instantiate a model or simulator.
        for name in (
            "GIGPO_MODEL_PATH",
            "GIGPO_GAMEFILE",
            "GIGPO_WORKSPACE",
            "GIGPO_REFERENCE_ROOT",
        ):
            monkeypatch.setenv(name, str(tmp_path / name.lower()))
        cfg = load_config(
            str(Path(__file__).parents[1] / "configs/online_alfworld.yaml")
        )
    _resolved = OmegaConf.to_container(cfg, resolve=True)
    assert cfg.actor.fsdp_config.strategy == "fsdp2"
    assert cfg.actor.training_backend == "fsdp" and cfg.actor.pack_traj is False
    assert cfg.algorithm.entropy_bonus == 0 and cfg.algorithm.kl_beta == 0
    assert (
        cfg.algorithm.calculate_entropy is False and cfg.actor.optim.weight_decay == 0
    )
    assert cfg.actor.optim.optimizer == "sgd" and cfg.algorithm.loss_scales == []
