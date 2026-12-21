# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Native Runner, HF bucket sync and metadata transport regression contracts."""

import copy
import tempfile
from pathlib import Path

import pytest
import torch
from gigpo.math import ContractError
from gigpo.runtime.alfworld import build_alfworld_batch
from gigpo.runtime.native_runner import GiGPOReasoningRunner
from gigpo.runtime.production import (
    merge_rollout_results,
    to_rollout_result,
    validate_rollout_alignment,
)
from gigpo.runtime.weight_sync import apply_actor_buckets
from rlinf.data.schema.actor_batch import pad_actor_batch_rows
from rlinf.data.schema.reasoning_results import DynamicRolloutResult
from rlinf.runners.reasoning_runner import ReasoningRunner
from rlinf.utils.data_iter_utils import get_iterator_k_split

from .test_online import bounded


def result(version=3):
    rows, manifest = bounded()
    batch, _, catalog = build_alfworld_batch(rows, manifest, rollout_step_cap=2)
    batch["extra:policy_version"] = torch.full((len(rows),), version, dtype=torch.int64)
    batch["rollout_logprobs"] = [
        torch.cat((torch.zeros(int(p)), torch.arange(int(r)).float() - 4 - i))
        for i, (p, r) in enumerate(
            zip(batch["prompt_lengths"], batch["response_lengths"])
        )
    ]
    return to_rollout_result(batch, catalog, 2)


def test_runner_keeps_native_execution_and_initialization():
    assert GiGPOReasoningRunner.run is ReasoningRunner.run
    assert GiGPOReasoningRunner.init_workers is ReasoningRunner.init_workers
    assert (
        GiGPOReasoningRunner.init_actor_critic_workers
        is ReasoningRunner.init_actor_critic_workers
    )


def test_bucket_sync_matches_real_hf_forward():
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(n_layer=1, n_head=1, n_embd=8, vocab_size=20, n_positions=16)
    torch.manual_seed(41)
    source = GPT2LMHeadModel(config).eval()
    receiver = GPT2LMHeadModel(config).eval()
    state = source.state_dict()
    names = list(state)
    first = {k: state[k] for k in names[:5]}
    first["bucket_length"] = torch.tensor([2])
    second = {k: state[k] for k in names[5:]}
    receipt = apply_actor_buckets(receiver, iter([first, second]))
    assert receipt["state_tensors"] == len(state) and receipt["buckets"] == 2
    inputs = torch.tensor([[1, 2, 3, 4]])
    with torch.inference_mode():
        torch.testing.assert_close(
            source(inputs).logits, receiver(inputs).logits, rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "fault", ["missing", "duplicate", "shape", "nan", "count", "extra"]
)
def test_bucket_sync_rejects_incomplete_or_corrupt_policy(fault):
    model = torch.nn.Linear(2, 3)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    buckets = [state]
    if fault == "missing":
        state.pop("bias")
    elif fault == "duplicate":
        state["bucket_length"] = 2
        buckets.append({"bias": state["bias"]})
    elif fault == "shape":
        state["bias"] = torch.zeros(2)
    elif fault == "nan":
        state["bias"].fill_(float("nan"))
    elif fault == "count":
        state["bucket_length"] = 2
    elif fault == "extra":
        state["unknown"] = torch.zeros(2)
    with pytest.raises(ValueError):
        apply_actor_buckets(model, buckets)


@pytest.mark.parametrize("fault", ["extras", "version", "logprobs", "tokens", "mixed"])
def test_alignment_rejects_row_or_policy_drift(fault):
    item = result()
    if fault == "extras":
        item.extra_fields_train["turn_index"].pop()
    elif fault == "version":
        item.version_end[0] += 1
    elif fault == "logprobs":
        item.rollout_logprobs[0].pop()
    elif fault == "tokens":
        item.input_ids[0].pop()
    elif fault == "mixed":
        item.extra_fields_train["policy_version"][0] += 1
    with pytest.raises(ContractError):
        validate_rollout_alignment(item)


@pytest.mark.parametrize(
    "key", ["turn_index", "anchor_state_id", "policy_version", "gigpo_manifest"]
)
def test_native_merge_rejects_missing_or_misaligned_gigpo_metadata(key):
    item = result()
    item.extra_fields_train.pop(key)
    with pytest.raises(
        ContractError, match=f"extra:{key} must contain integer metadata"
    ):
        merge_rollout_results([item], 2)

    item = result()
    item.extra_fields_train[key].pop()
    with pytest.raises(
        ContractError, match=f"extra:{key} must be a row-aligned int64 tensor"
    ):
        merge_rollout_results([item], 2)


def test_native_merge_split_padding_shuffle_preserves_tokens_and_extras():
    items = [result(), result()]
    merged_result = DynamicRolloutResult.merge_result_list(items)
    parts = DynamicRolloutResult.split_results(
        merged_result, [item.num_sequence for item in items]
    )
    assert len(parts) == 2
    for part, source in zip(parts, items):
        # Core splits training fields; raw group catalogs stay in the owner sidecar.
        part.extra_fields_group = copy.deepcopy(source.extra_fields_group)
        validate_rollout_alignment(part)
    batch = merge_rollout_results(parts, 2)
    original = copy.deepcopy(batch)
    for key in ("turn_index", "anchor_state_id", "policy_version", "gigpo_manifest"):
        value = batch["extra:" + key]
        trace = batch["gigpo_trace_" + key]
        assert value.dtype == trace.dtype == torch.int64
        assert value.shape == trace.shape
        assert value.data_ptr() != trace.data_ptr()
    batch["row_id"] = torch.arange(len(batch["input_ids"]))
    with tempfile.TemporaryDirectory() as directory:
        torch.distributed.init_process_group(
            "gloo", init_method=f"file://{Path(directory) / 'pg'}", rank=0, world_size=1
        )
        try:
            padded = pad_actor_batch_rows(batch, 6, None, "cpu")
        finally:
            torch.distributed.destroy_process_group()
    assert len(padded["input_ids"]) == 12
    active_rows = 0
    for micro in get_iterator_k_split(padded, 3, shuffle=True, shuffle_seed=17):
        for i, mask in enumerate(micro["response_mask"]):
            if not mask.any():
                continue
            active_rows += 1
            row = int(micro["row_id"][i])
            for key in (
                "input_ids",
                "rollout_logprobs",
                "extra:turn_index",
                "extra:anchor_state_id",
                "extra:policy_version",
                "extra:gigpo_manifest",
            ):
                torch.testing.assert_close(
                    micro[key][i], original[key][row], rtol=0, atol=0
                )
    assert active_rows == 8


def test_native_runner_worker_duration_contracts():
    """Every custom worker method consumed by Runner must record its own tag."""
    import inspect

    from gigpo.runtime.native_runner import AlfworldRewardWorker
    from gigpo.runtime.rollout_worker import GiGPOAlfworldRolloutWorker

    source = inspect.getsource(ReasoningRunner.run)
    for handle, cls, method in (
        ("rollout_handle", GiGPOAlfworldRolloutWorker, "rollout"),
        ("reward_handle", AlfworldRewardWorker, "compute_rewards"),
    ):
        assert f"{handle}.consume_duration()" in source
        wrapped = getattr(cls, method)
        assert wrapped.__name__ == method
        assert wrapped.__wrapped__.__name__ == method
        assert f'@Worker.timer("{method}")' in inspect.getsource(wrapped)


def test_apply_actor_buckets_measures_downcast_precision_error():
    import torch

    receiver = torch.nn.Linear(2, 2, bias=False).to(dtype=torch.bfloat16)
    source = torch.full((2, 2), 1.0001, dtype=torch.float32)
    receipt = apply_actor_buckets(
        receiver, iter([{"bucket_length": 1, "weight": source}])
    )
    expected = float((receiver.weight.detach().float() - source).abs().max())
    assert expected > 0.0
    assert receipt["max_weight_error"] == pytest.approx(expected)
