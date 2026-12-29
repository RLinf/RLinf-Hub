# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Actual Core dispatch/loader integration and boundary tests; no Core mocks."""

import copy
import signal
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from gigpo.math import ContractError, compute_gigpo
from gigpo.runtime import register
from gigpo.runtime.adapter import compute_gigpo_advantages
from rlinf.algorithms.registry import calculate_adv_and_returns, get_advantage_spec
from rlinf.algorithms.utils import build_dynamic_advantage_kwargs

from .fixture import fixture


def test_sigusr1_before_stage_is_recorded_as_startup():
    from gigpo.scripts.online_alfworld import _raise_worker_failure_signal

    evidence = {}
    with pytest.raises(RuntimeError, match="stage startup"):
        _raise_worker_failure_signal(signal.SIGUSR1, evidence, None)
    assert evidence["worker_signal"] == {
        "signal": int(signal.SIGUSR1),
        "stage": "startup",
        "remote_error_type": None,
        "remote_error": None,
    }


def invoke(batch, cfg):
    return compute_gigpo_advantages(
        **build_dynamic_advantage_kwargs(batch, cfg, task_type="reasoning")
    )


@pytest.mark.parametrize("unequal", [False, True])
@pytest.mark.parametrize("mode", ["mean_norm", "mean_std_norm"])
def test_equivalence_projection_nonmutation(unequal, mode):
    batch, cfg, expected, math_cfg = fixture(unequal)
    cfg["gigpo_mode"] = mode
    before = copy.deepcopy(batch)
    actual, returns = invoke(batch, cfg)
    want = compute_gigpo(expected, replace(math_cfg, normalization_mode=mode))
    assert returns is None
    for i, (got, target) in enumerate(zip(actual, want.advantages)):
        torch.testing.assert_close(got, target, rtol=1e-5, atol=1e-6)
        assert got.dtype == torch.float32 and got.device.type == "cpu"
        assert got.shape == batch["response_mask"][i].shape
        assert not got[~batch["response_mask"][i]].any()
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            assert torch.equal(v, before[k])
        elif isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
            assert all(torch.equal(x, y) for x, y in zip(v, before[k]))
        else:
            assert v == before[k]


def test_permutation_and_holey_masks():
    b, c, _, _ = fixture()
    b["response_mask"][1][2] = False
    original, _ = invoke(b, c)
    order = [7, 2, 5, 0, 6, 1, 4, 3]
    shuffled = {
        k: ([v[i] for i in order] if isinstance(v, list) else v[order])
        for k, v in b.items()
    }
    actual, _ = invoke(shuffled, c)
    for i, j in enumerate(order):
        torch.testing.assert_close(actual[i], original[j], rtol=1e-5, atol=1e-6)


def test_group_locality():
    b, c, _, _ = fixture()
    original, _ = invoke(b, c)
    b["rewards"][4:] = 17
    b["extra:step_rewards"][4:] = 10
    changed, _ = invoke(b, c)
    for x, y in zip(original[:4], changed[:4]):
        torch.testing.assert_close(x, y)
    assert b["extra:anchor_state_id"][0] == b["extra:anchor_state_id"][2]


def test_real_registration_dispatch_and_fresh_process(monkeypatch):
    from rlinf.scheduler.cluster.utils import load_user_extension_module

    monkeypatch.setenv("RLINF_EXT_MODULE", "gigpo.runtime")
    load_user_extension_module()
    spec = get_advantage_spec("gigpo")
    assert spec.dynamic and not spec.requires_critic and spec.requires_group_baseline
    assert spec.fn.__wrapped__ is compute_gigpo_advantages
    load_user_extension_module()
    register()
    assert get_advantage_spec("gigpo").fn is spec.fn
    b, c, expected, mc = fixture()
    out, ret = calculate_adv_and_returns(
        **build_dynamic_advantage_kwargs(b, c, task_type="reasoning")
    )
    assert ret is None
    for x, y in zip(out, compute_gigpo(expected, mc).advantages):
        torch.testing.assert_close(x, y)
    script = "from rlinf.scheduler.cluster.utils import load_user_extension_module;load_user_extension_module();from rlinf.algorithms.registry import get_advantage_spec;assert get_advantage_spec('gigpo').dynamic;from integration_tests.fixture import fixture;from integration_tests.test_runtime import invoke;b,c,_,_=fixture();assert len(invoke(b,c)[0])==8"
    p = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert p.returncode == 0, p.stderr


def test_provenance():
    import rlinf
    from gigpo.runtime.provenance import verify_rlinf_provenance
    from rlinf.algorithms import registry

    receipt = verify_rlinf_provenance(rlinf, registry)
    assert Path(receipt["package_module"]).is_file()
    assert Path(receipt["worker_module"]).is_file()
    assert receipt["actual_sha"] is None or len(receipt["actual_sha"]) == 40


@pytest.mark.parametrize(
    "case",
    [
        "episode",
        "turn",
        "duplicate",
        "metadata",
        "alignment",
        "anchor",
        "outcome",
        "terminal",
        "manifest",
        "truncated",
        "dtype",
        "float_id",
        "mask",
        "prompt",
        "mode",
        "kl",
        "normalization",
        "unknown",
        "values",
        "empty",
    ],
)
def test_rejection(case):
    b, c, _, _ = fixture()
    if case in ("episode", "turn"):
        keep = [i for i in range(8) if i not in ([2, 3] if case == "episode" else [0])]
        b = {
            k: ([v[i] for i in keep] if isinstance(v, list) else v[keep])
            for k, v in b.items()
        }
    elif case == "duplicate":
        b["extra:turn_index"][1] = 0
    elif case == "metadata":
        del b["extra:step_rewards"]
    elif case == "alignment":
        b["rewards"] = b["rewards"][:-1]
    elif case == "anchor":
        b["extra:anchor_state_id"][0] += 100
    elif case == "outcome":
        b["rewards"][1] = 0.5
    elif case == "terminal":
        b["extra:termination_code"][0] = 3
    elif case == "manifest":
        b["extra:gigpo_manifest"][0, 0, 1] += 1
    elif case == "truncated":
        b["extra:gigpo_manifest"][:, :, 2] = 3
    elif case == "dtype":
        b["rewards"] = b["rewards"].double()
    elif case == "float_id":
        b["extra:anchor_state_id"] = b["extra:anchor_state_id"].float()
    elif case == "mask":
        b["response_mask"][0] = b["response_mask"][0].float()
    elif case == "prompt":
        b["response_mask"][0][0] = True
    elif case == "mode":
        c["gigpo_mode"] = "bad"
    elif case == "kl":
        c["reinpp_kl_beta"] = 0.1
    elif case == "normalization":
        c["normalize_advantages"] = True
    elif case == "unknown":
        c["gigpo_unknown"] = 1
    elif case == "values":
        b["values"] = [
            torch.zeros_like(x, dtype=torch.float32) for x in b["response_mask"]
        ]
    elif case == "empty":
        b["response_mask"] = []
    with pytest.raises(ContractError):
        invoke(b, c)


def test_independent_oracle():
    from tests.differential_support import independent_result_for_batch

    b, c, expected, mc = fixture(True)
    oracle = independent_result_for_batch(expected, mc)
    actual, _ = invoke(b, c)
    for got, want in zip(actual, oracle.advantages):
        torch.testing.assert_close(
            got, torch.tensor(want, dtype=torch.float32), rtol=1e-5, atol=1e-6
        )


def test_registration_conflict():
    from rlinf.algorithms.registry import ADV_REGISTRY, register_advantage

    register()
    saved = ADV_REGISTRY["gigpo"]
    try:
        register_advantage("gigpo")(lambda **kw: None)
        with pytest.raises(RuntimeError, match="conflicts"):
            register()
    finally:
        ADV_REGISTRY["gigpo"] = saved


@pytest.mark.parametrize(
    "case",
    [
        "all_group_missing",
        "duplicate_manifest",
        "manifest_count",
        "incomplete_manifest_group",
        "prompt_dtype",
        "anchor_missing",
        "negative_anchor",
        "nan_step",
        "empty_mask",
        "unsupported_task",
        "unsupported_group",
    ],
)
def test_additional_boundaries(case):
    b, c, _, _ = fixture()
    if case == "all_group_missing":
        b = {
            k: (v[:4] if isinstance(v, (list, torch.Tensor)) else v)
            for k, v in b.items()
        }
    elif case == "duplicate_manifest":
        b["extra:gigpo_manifest"][:, 1, :] = b["extra:gigpo_manifest"][:, 0, :]
    elif case == "manifest_count":
        b["extra:gigpo_manifest"][:, 0, 1] = 3
    elif case == "incomplete_manifest_group":
        b["extra:gigpo_manifest"] = b["extra:gigpo_manifest"][:, :3, :]
    elif case == "prompt_dtype":
        b["prompt_lengths"] = b["prompt_lengths"].float()
    elif case == "anchor_missing":
        del b["extra:anchor_state_id"]
    elif case == "negative_anchor":
        b["extra:anchor_state_id"][0] = -1
        b["extra:anchor_reference"][0] = -1
    elif case == "nan_step":
        b["extra:step_rewards"][0] = float("nan")
    elif case == "empty_mask":
        b["response_mask"][0][:] = False
    elif case == "unsupported_group":
        c["group_size"] = 1
    kwargs = build_dynamic_advantage_kwargs(
        b, c, task_type="embodied" if case == "unsupported_task" else "reasoning"
    )
    with pytest.raises(ContractError):
        compute_gigpo_advantages(**kwargs)
