# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Online transport guards: group splitting, sampling precision and empty batches."""

import unittest

import torch
from gigpo.math import ContractError
from gigpo.runtime.production import (
    finalize_worker_batch,
    merge_rollout_results,
    require_group_split,
    require_matching_attention,
    require_matching_precision,
    require_sampling_distribution,
    resolve_rollout_precision,
    to_rollout_result,
)
from omegaconf import OmegaConf


def group_batch(group_size, turns=2):
    """One complete local prompt group with a v2 manifest and free-form catalog."""
    rows = group_size * turns
    idx_to_traj = [trajectory for trajectory in range(group_size) for _ in range(turns)]
    manifest = torch.tensor(
        [[trajectory, turns, 1, turns] for trajectory in range(group_size)],
        dtype=torch.int64,
    ).unsqueeze(0)
    batch = {
        "input_ids": [torch.arange(1, 6) for _ in range(rows)],
        "idx_to_traj": idx_to_traj,
        "prompt_lengths": torch.full((rows,), 2, dtype=torch.int32),
        "response_lengths": torch.full((rows,), 3, dtype=torch.int32),
        "rollout_logprobs": [
            torch.tensor([0.0, 0.0, -0.5, -0.5, -0.5]) for _ in range(rows)
        ],
        "is_end": torch.tensor(
            [turn == turns - 1 for _ in range(group_size) for turn in range(turns)],
            dtype=torch.bool,
        ),
        "rewards": torch.zeros(rows),
        "extra:gigpo_manifest": manifest.expand(rows, -1, -1),
        "extra:turn_index": torch.tensor(
            [turn for _trajectory in range(group_size) for turn in range(turns)],
            dtype=torch.int64,
        ),
        "extra:anchor_state_id": torch.tensor(
            [
                trajectory * 10 + turn
                for trajectory in range(group_size)
                for turn in range(turns)
            ],
            dtype=torch.int64,
        ),
        "extra:policy_version": torch.zeros(rows, dtype=torch.int64),
    }
    catalog = {"generation_mode": "free_form", "constraints": [None] * group_size}
    return batch, catalog


def cfg_with(param_dtype, requested="auto"):
    return OmegaConf.create(
        {
            "actor": {"fsdp_config": {"mixed_precision": {"param_dtype": param_dtype}}},
            "gigpo": {"rollout_precision": requested},
        }
    )


class SamplingDistributionTests(unittest.TestCase):
    def test_supported_sampling_configuration(self):
        for temperature in (1, 1.0):
            require_sampling_distribution(
                OmegaConf.create({"sampling_params": {"temperature": temperature}})
            )

    def test_mismatched_or_missing_temperature_is_rejected(self):
        for temperature in (0.5, 2.0, 0, None, True, "1", float("nan")):
            with (
                self.subTest(temperature=temperature),
                self.assertRaisesRegex(ValueError, "sampling_params.temperature=1.0"),
            ):
                require_sampling_distribution(
                    OmegaConf.create({"sampling_params": {"temperature": temperature}})
                )
        with self.assertRaisesRegex(ValueError, "sampling_params.temperature"):
            require_sampling_distribution({})

    def test_nonunit_repetition_penalty_is_rejected(self):
        for penalty in (0.9, 1.1, 0, None, True, "1", float("nan")):
            with (
                self.subTest(penalty=penalty),
                self.assertRaisesRegex(
                    ValueError, "sampling_params.repetition_penalty=1.0"
                ),
            ):
                require_sampling_distribution(
                    OmegaConf.create(
                        {
                            "sampling_params": {
                                "temperature": 1.0,
                                "repetition_penalty": penalty,
                            }
                        }
                    )
                )


class PrecisionResolutionTests(unittest.TestCase):
    def test_auto_follows_actor_compute_precision(self):
        self.assertEqual(resolve_rollout_precision(cfg_with("bf16")), "bf16")
        self.assertEqual(resolve_rollout_precision(cfg_with("fp32")), "fp32")

    def test_explicit_value_overrides_actor(self):
        self.assertEqual(resolve_rollout_precision(cfg_with("fp32", "bf16")), "bf16")
        self.assertEqual(resolve_rollout_precision(cfg_with("bf16", "float32")), "fp32")

    def test_unknown_precision_is_rejected(self):
        for value in ("fp16", "auto", "", 16):
            with self.assertRaises(ValueError):
                resolve_rollout_precision(cfg_with("unknown", value))

    def test_replay_requires_the_same_numerical_policy(self):
        require_matching_precision("bf16", "bf16")
        with self.assertRaises(ValueError):
            require_matching_precision("fp32", "bf16")
        with self.assertRaises(ValueError):
            require_matching_precision(None, "fp32")


class GroupSplitTests(unittest.TestCase):
    def test_one_complete_group_per_data_parallel_rank(self):
        for groups, ranks in ((1, 1), (2, 1), (2, 2), (4, 2)):
            require_group_split(groups, ranks)

    def test_rank_without_a_complete_group_is_rejected(self):
        for groups, ranks in ((1, 2), (3, 2), (0, 1), (2, 0)):
            with self.assertRaises(ValueError) as caught:
                require_group_split(groups, ranks)
            self.assertIn("rollout_batch_size", str(caught.exception))
        for groups, ranks in ((True, 1), (1.0, 1), (1, 1.0)):
            with self.assertRaises(ValueError):
                require_group_split(groups, ranks)


class EmptyBatchTests(unittest.TestCase):
    def test_no_received_group_names_the_split_contract(self):
        batch = {"input_ids": [torch.arange(1, 6)]}
        with self.assertRaises(ContractError) as caught:
            finalize_worker_batch(batch, [], 2)
        message = str(caught.exception)
        self.assertIn("rollout_batch_size", message)
        self.assertNotIn("manifest versions", message)


class MultiGroupRebaseTests(unittest.TestCase):
    def test_each_group_keeps_complete_trajectory_identities(self):
        results = []
        for _ in range(2):
            batch, catalog = group_batch(2)
            results.append(to_rollout_result(batch, catalog, 2))
        merged = merge_rollout_results(results, 2)
        table = merged["extra:gigpo_manifest"][0]
        self.assertEqual(table.shape, (4, 4))
        self.assertEqual(sorted(table[:, 0].tolist()), [0, 1, 2, 3])
        self.assertEqual({int(t) // 2 for t in table[:, 0]}, {0, 1})
        self.assertEqual(len(merged["input_ids"]), 8)


class AttentionBackendTests(unittest.TestCase):
    def test_replay_rejects_different_backend(self):
        require_matching_attention("sdpa", "sdpa")
        with self.assertRaisesRegex(ValueError, "attention backend"):
            require_matching_attention("eager", "sdpa")

    def test_trace_survives_native_microbatch_split(self):
        from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

        batch, catalog = group_batch(2)
        result = to_rollout_result(batch, catalog, 2)
        batch = finalize_worker_batch(result.to_actor_batch(), [result], 2)
        batch = {
            k: v
            for k, v in batch.items()
            if k != "idx_to_traj" and not k.startswith("extra:")
        }
        iterator, count, _ = MAFSDPActor._split_to_micro_batch(
            batch, False, split_num=2
        )
        pieces = list(iterator)
        self.assertEqual(count, 2)
        self.assertEqual(
            torch.cat([x["gigpo_trace_trajectory_index"] for x in pieces]).tolist(),
            [0, 0, 1, 1],
        )
        self.assertNotIn("idx_to_traj", pieces[0])


class BoundedAlignmentTests(unittest.TestCase):
    def test_training_forward_is_compared_with_recorded_behavior(self):
        from gigpo.scripts.online_actor import GiGPOOnlineActor

        state = type("State", (), {})()
        state._alignment_max, state._alignment_sum, state._alignment_tokens = (
            0.0,
            0.0,
            0,
        )
        state._alignment_worst = None
        logprobs = [torch.tensor([0.0, 1.0, 2.0]), torch.tensor([0.0, 3.0])]
        batch = {
            "rollout_logprobs": [
                torch.tensor([0.0, 0.5, 2.5]),
                torch.tensor([0.0, 1.0]),
            ],
            "response_mask": [
                torch.tensor([False, True, True]),
                torch.tensor([False, True]),
            ],
            "input_ids": [torch.tensor([4, 5, 6]), torch.tensor([7, 8])],
            "gigpo_trace_trajectory_index": torch.tensor([0, 1]),
            "gigpo_trace_turn_index": torch.tensor([2, 3]),
            "gigpo_trace_policy_version": torch.tensor([6, 6]),
            "prompt_lengths": torch.tensor([1, 1]),
        }
        GiGPOOnlineActor._measure_behavior_alignment(state, logprobs, batch)
        self.assertAlmostEqual(state._alignment_max, 2.0)
        self.assertAlmostEqual(state._alignment_sum, 3.0)
        self.assertEqual(state._alignment_tokens, 3)
        self.assertEqual(state._alignment_worst["trajectory_index"], 1)
        self.assertEqual(state._alignment_worst["turn_index"], 3)
        self.assertEqual(state._alignment_worst["policy_version"], 6)
        self.assertEqual(state._alignment_worst["token_id"], 8)
        self.assertEqual(state._alignment_worst["token_position"], 1)
        self.assertEqual(state._alignment_worst["response_position"], 0)
        self.assertTrue(state._alignment_worst["mask_value"])
        self.assertEqual(state._alignment_worst["actor_logprob"], 3.0)
        self.assertEqual(state._alignment_worst["behavior_logprob"], 1.0)
        # Masked prompt outliers must not displace the real response maximum.
        masked = {k: v for k, v in batch.items()}
        masked["response_mask"] = [
            torch.tensor([False, True, False]),
            torch.tensor([False, True]),
        ]
        GiGPOOnlineActor._measure_behavior_alignment(
            state, [torch.tensor([1e9, 0.5, 1e9]), torch.tensor([1e9, 1.0])], masked
        )
        self.assertEqual(state._alignment_worst["token_id"], 8)
        self.assertEqual(state._alignment_max, 2.0)

    def test_padding_only_microbatch_keeps_alignment_counters(self):
        from types import SimpleNamespace

        from gigpo.scripts.online_actor import GiGPOOnlineActor

        state = SimpleNamespace(
            _alignment_max=0.5, _alignment_sum=1.0, _alignment_tokens=2
        )
        GiGPOOnlineActor._measure_behavior_alignment(
            state,
            [torch.zeros(1, requires_grad=True)],
            {
                "rollout_logprobs": [torch.zeros(1)],
                "response_mask": [torch.zeros(1, dtype=torch.bool)],
            },
        )
        self.assertEqual(
            (state._alignment_max, state._alignment_sum, state._alignment_tokens),
            (0.5, 1.0, 2),
        )


class LogprobNormalizationTests(unittest.TestCase):
    def test_bf16_scores_use_generation_float32_normalization(self):
        from types import SimpleNamespace

        from gigpo.runtime.worker import GiGPOMAFSDPActor

        logits = torch.tensor(
            [[[0.1, 1.2, -0.7]]], dtype=torch.bfloat16, requires_grad=True
        )
        labels = torch.tensor([[1]])
        actual = GiGPOMAFSDPActor.compute_logprobs(
            SimpleNamespace(entropy_op_type="torch"), logits, labels
        )
        expected = (
            logits.float().log_softmax(-1).gather(-1, labels[..., None]).squeeze(-1)
        )
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=0)
        actual.sum().backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))


class BoundedUpdateTests(unittest.TestCase):
    def test_the_update_envelope_admits_ten_to_twenty_updates(self):
        from gigpo.scripts.online_alfworld import check_limits

        check_limits(1, 10, 50)
        check_limits(16, 20, 50)
        with self.assertRaises(ValueError):
            check_limits(1, 21, 50)
        with self.assertRaises(ValueError):
            check_limits(1, 0, 51)


if __name__ == "__main__":
    unittest.main()
