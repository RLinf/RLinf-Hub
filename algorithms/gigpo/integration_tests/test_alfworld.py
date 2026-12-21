# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Real-trajectory/native-Core parity; no mocked Core or GiGPO implementation."""

import copy
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from gigpo.math import ContractError
from gigpo.runtime.alfworld import build_alfworld_batch, canonical_observation
from rlinf.algorithms.registry import calculate_adv_and_returns
from rlinf.algorithms.utils import build_dynamic_advantage_kwargs
from rlinf.scheduler.cluster.utils import load_user_extension_module


def byte_codec(text):
    """Explicit CPU fixture encoding, not a pretrained model tokenizer."""
    return tuple(b + 1 for b in text.encode("utf-8"))


@pytest.fixture(scope="module")
def real_data():
    path = os.environ.get("GIGPO_SUCCESS_ARTIFACT")
    if path:
        source = Path(path)
        summary = json.loads((source / "summary.json").read_text())
        rows = [
            json.loads(x)
            for x in (source / "trajectories.jsonl").read_text().splitlines()
        ]
    else:
        source = Path(__file__).parents[1] / "tests/fixtures/alfworld_success.json"
        fixture = json.loads(source.read_text())
        summary, rows = fixture["summary"], fixture["trajectories"]
    assert summary["status"] == "PASS" and summary["wins"] == 4
    return rows, summary["episodes"]


@pytest.fixture
def real_batch(real_data):
    rows, manifest = real_data
    batch, identities, catalog = build_alfworld_batch(rows, manifest, byte_codec)
    return batch, identities, catalog


def cfg(mode="mean_norm", gamma=0.9):
    return {
        "adv_type": "gigpo",
        "group_size": 2,
        "gamma": gamma,
        "gigpo_mode": mode,
        "step_advantage_w": 0.5,
        "gigpo_manifest_version": 1,
        "normalize_advantages": False,
    }


def dispatch(batch, config):
    if os.environ.get("RLINF_EXT_MODULE"):
        load_user_extension_module()
    else:
        from gigpo import register

        register()
    return calculate_adv_and_returns(
        **build_dynamic_advantage_kwargs(
            batch,
            config,
            task_type="reasoning",
            device="cpu",
            normalize_advantages=False,
        )
    )


def official_reference(batch, config, catalog=None):
    """Actual DataProto and unchanged pinned reference, chronology restored."""
    from tests.reference_oracle import (
        _load_official_module,
        reference_source_available,
    )

    if not reference_source_available(dependencies=("tensordict", "verl")):
        pytest.skip(
            "optional reference source or TensorDict/DataProto dependency unavailable"
        )

    reference = _load_official_module()
    compute_gigpo_outcome_advantage = reference.compute_gigpo_outcome_advantage
    compute_step_discounted_returns = reference.compute_step_discounted_returns
    from tensordict import TensorDict
    from verl import DataProto

    n = len(batch["idx_to_traj"])
    order = sorted(
        range(n),
        key=lambda i: (batch["idx_to_traj"][i], int(batch["extra:turn_index"][i])),
    )
    inverse = np.argsort(order).tolist()
    width = max(batch["response_mask"][i].numel() for i in order)
    mask = torch.zeros((n, width), dtype=torch.bool)
    outcomes = torch.zeros((n, width), dtype=torch.float32)
    for j, i in enumerate(order):
        row = batch["response_mask"][i]
        mask[j, : row.numel()] = row
        valid = torch.where(row)[0]
        assert valid.numel()
        outcomes[j, valid[-1]] = batch["rewards"][i]
    tr = np.array([str(batch["idx_to_traj"][i]) for i in order], dtype=object)
    data = DataProto(
        batch=TensorDict(
            {"input_ids": torch.zeros((n, 1), dtype=torch.int64)}, batch_size=[n]
        ),
        non_tensor_batch={
            "rewards": batch["extra:step_rewards"][order].numpy(),
            "traj_uid": tr,
            "active_masks": np.ones(n, dtype=bool),
        },
    )
    step_returns = compute_step_discounted_returns(data, config["gamma"])
    adv, _ = compute_gigpo_outcome_advantage(
        token_level_rewards=outcomes,
        step_rewards=step_returns,
        response_mask=mask,
        anchor_obs=(
            np.array(
                [
                    catalog["observations"][int(batch["extra:raw_observation_id"][i])]
                    for i in order
                ],
                dtype=object,
            )
            if catalog
            else batch["extra:anchor_state_id"][order].numpy().astype(object)
        ),
        index=np.array([batch["idx_to_traj"][i] // 2 for i in order], dtype=object),
        traj_index=tr,
        mode=config["gigpo_mode"],
        step_advantage_w=config["step_advantage_w"],
    )
    return [adv[j, : batch["response_mask"][i].numel()] for i, j in enumerate(inverse)]


@pytest.mark.parametrize("mode", ["mean_norm", "mean_std_norm"])
@pytest.mark.parametrize("gamma", [0.5, 0.9, 1.0])
def test_real_reference_parity(real_batch, mode, gamma):
    batch, _ids, catalog = real_batch
    before = copy.deepcopy(batch)
    out, returns = dispatch(batch, cfg(mode, gamma))
    expected = official_reference(batch, cfg(mode, gamma), catalog)
    assert returns is None
    destination = os.environ.get("GIGPO_PARITY_LOG")
    if destination:
        metric = {
            "kind": "real_trajectory",
            "mode": mode,
            "gamma": gamma,
            "rows": len(out),
            "max_abs_error": max(
                float((a - b).abs().max()) for a, b in zip(out, expected)
            ),
            "nonzero_rows": sum(bool(a.abs().max() > 0) for a in out),
            "advantages": [float(a[m][0]) for a, m in zip(out, batch["response_mask"])],
            "reference": [
                float(a[m][0]) for a, m in zip(expected, batch["response_mask"])
            ],
            "tokenization": "controlled reversible UTF-8 byte fixture; not pretrained model tokens",
        }
        with open(destination, "a") as f:
            f.write(json.dumps(metric) + "\n")
    for got, want, mask in zip(out, expected, batch["response_mask"]):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=2e-6)
        assert not got[~mask].any()
    for k, v in batch.items():
        if torch.is_tensor(v):
            assert torch.equal(v, before[k])
        elif isinstance(v, list) and v and torch.is_tensor(v[0]):
            assert all(torch.equal(a, b) for a, b in zip(v, before[k]))


def test_nonzero_success_and_metadata(real_data, real_batch):
    rows, manifest = real_data
    batch, ids, catalog = real_batch
    assert len(ids) == sum(m["turns"] for m in manifest)
    assert int(batch["extra:env_done"].sum()) == 4
    assert int(batch["extra:env_won"].sum()) == 4
    assert sorted(set(batch["extra:step_rewards"].tolist())) == [0.0, 10.0]
    assert set(batch["rewards"].tolist()) == {10.0}
    lookup = {(r["group"], r["episode"], r["turn"]): r for r in rows}
    for i, identity in enumerate(ids):
        record = lookup[identity]
        assert catalog["tasks"][int(batch["extra:task_id"][i])] == record["group"]
        assert (
            catalog["observations"][int(batch["extra:raw_observation_id"][i])]
            == record["raw_observation"]
        )
        assert (
            catalog["observations"][int(batch["extra:next_observation_id"][i])]
            == record["next_raw_observation"]
        )
        assert record["gamefile"] == record["group"]
        assert batch["extra:step_rewards"][i].item() == record["reward"]
        assert batch["extra:env_done"][i].item() == record["done"]
        assert batch["extra:env_won"][i].item() == record["won"]
        assert batch["extra:turn_index"][i].item() == record["turn"]
    out, _ = dispatch(batch, cfg())
    assert any(bool(x.abs().max() > 0) for x in out), "real parity must not be all-zero"


def test_holey_masks_padding_and_reordering(real_batch):
    batch, ids, catalog = real_batch
    for i, row in enumerate(batch["response_mask"]):
        row[int(batch["prompt_lengths"][i]) + 1] = False
        batch["response_mask"][i] = torch.cat(
            [row, torch.zeros(i % 3, dtype=torch.bool)]
        )
    permutation = list(reversed(range(len(ids))))
    moved = {
        k: ([v[i] for i in permutation] if isinstance(v, list) else v[permutation])
        for k, v in batch.items()
    }
    got, _ = dispatch(moved, cfg("mean_std_norm", 0.9))
    for a, b in zip(got, official_reference(moved, cfg("mean_std_norm", 0.9), catalog)):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)


def test_group_isolation(real_batch):
    batch, _, _ = real_batch
    before, _ = dispatch(batch, cfg())
    for i, traj in enumerate(batch["idx_to_traj"]):
        if traj // 2 == 1:
            batch["rewards"][i] += 5
            batch["extra:step_rewards"][i] += 2
    after, _ = dispatch(batch, cfg())
    for i, traj in enumerate(batch["idx_to_traj"]):
        if traj // 2 == 0:
            torch.testing.assert_close(before[i], after[i])


def test_native_cpu_actor_padding(real_batch):
    from rlinf.data.schema.actor_batch import pad_actor_batch_rows

    batch, ids, _ = real_batch
    out, _ = dispatch(batch, cfg())
    batch["advantages"] = out
    original = len(ids)
    # Native collective, real one-rank Gloo; never mock torch.distributed.
    with tempfile.TemporaryDirectory(prefix="gigpo-gloo-") as d:
        torch.distributed.init_process_group(
            "gloo", init_method="file://" + d + "/rendezvous", rank=0, world_size=1
        )
        try:
            padded = pad_actor_batch_rows(
                batch, 8, torch.distributed.group.WORLD, "cpu"
            )
        finally:
            torch.distributed.destroy_process_group()
    target = ((original + 7) // 8) * 8
    assert len(padded["input_ids"]) == target
    for key in [
        "extra:env_done",
        "extra:env_won",
        "extra:task_id",
        "extra:raw_observation_id",
        "extra:next_observation_id",
        "extra:gigpo_manifest",
    ]:
        assert len(padded[key]) == target
        assert torch.equal(padded[key][:original], batch[key])
    for row, adv in zip(
        padded["response_mask"][original:], padded["advantages"][original:]
    ):
        assert not row.any() and not adv.any()


@pytest.mark.parametrize("mode", ["mean_norm", "mean_std_norm"])
def test_controlled_numeric_fixture_against_original(mode):
    from .fixture import fixture

    batch, _, _, _ = fixture(unequal=True)
    actual, _ = dispatch(batch, cfg(mode, 0.5))
    reference = official_reference(batch, cfg(mode, 0.5))
    for a, b in zip(actual, reference):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_turn",
        "duplicate_turn",
        "wrong_anchor",
        "wrong_next_anchor",
        "wrong_game",
        "fake_reward",
        "ambiguous_failure",
        "truncated_manifest",
        "wrong_outcome",
        "missing_episode",
    ],
)
def test_real_ingress_rejects_corruption(real_data, fault):
    rows, manifest = copy.deepcopy(real_data)
    if fault == "missing_turn":
        rows.pop(0)
    elif fault == "duplicate_turn":
        rows.append(copy.deepcopy(rows[0]))
    elif fault == "wrong_anchor":
        rows[0]["anchor"] += "changed"
    elif fault == "wrong_next_anchor":
        rows[0]["next_anchor"] += "changed"
    elif fault == "wrong_game":
        rows[0]["gamefile"] = "other-task"
    elif fault == "fake_reward":
        rows[0]["reward"] = 10.0
    elif fault == "truncated_manifest":
        manifest[0]["termination_code"] = 3
    elif fault == "wrong_outcome":
        manifest[0]["outcome"] = 0.0
    elif fault == "missing_episode":
        rows = [r for r in rows if r["episode"] != manifest[0]["episode"]]
    else:
        end = [r for r in rows if r["episode"] == manifest[0]["episode"]][-1]
        end["won"] = False
        end["reward"] = 0.0
        manifest[0]["outcome"] = 0.0
        manifest[0]["termination_code"] = 2
    with pytest.raises(ContractError):
        build_alfworld_batch(rows, manifest, byte_codec)


def test_raw_text_identity_has_no_normalization():
    assert canonical_observation("room") != canonical_observation("room ")
    assert canonical_observation("Room") != canonical_observation("room")
    assert canonical_observation("room\n") != canonical_observation("room")


def test_native_batch_split_preserves_all_columns(real_batch):
    from rlinf.utils.data_iter_utils import get_iterator_k_split

    batch, _ids, _ = real_batch
    batch["advantages"], _ = dispatch(batch, cfg())
    parts = list(get_iterator_k_split(copy.deepcopy(batch), 3))
    assert len(parts) == 3
    for key, value in batch.items():
        if torch.is_tensor(value):
            assert torch.equal(torch.cat([part[key] for part in parts]), value)
        else:
            joined = [row for part in parts for row in part[key]]
            if value and torch.is_tensor(value[0]):
                assert all(torch.equal(a, b) for a, b in zip(joined, value))
            else:
                assert joined == value
