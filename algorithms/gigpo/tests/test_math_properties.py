# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic properties derived from the audited source-first contract."""

import unittest
from dataclasses import replace

import torch
from gigpo.math import GiGPOConfig
from gigpo.math.core import compute_gigpo

from .fixtures import golden_batch


def _by_row(output, field):
    values = getattr(output, field)
    return {row_id: values[index] for index, row_id in enumerate(output.row_ids)}


def _same_value(test_case, left, right):
    if torch.is_tensor(left):
        test_case.assertTrue(torch.equal(left, right))
    else:
        test_case.assertEqual(left, right)


class MathPropertyTests(unittest.TestCase):
    def test_prompt_and_anchor_groups_are_local(self):
        batch = golden_batch()
        config = GiGPOConfig(gamma=0.5, step_advantage_weight=0.5)
        baseline = compute_gigpo(batch, config)

        # Group 1 deliberately reuses group 0's anchor ID and episode ID.
        # Its values change, while group 0 outputs must remain unaffected.
        anchors = batch.anchor_state_id.clone()
        anchors[3] = 5
        outcomes = batch.episode_outcome.clone()
        outcomes[3] = 101.0
        rewards = batch.raw_step_reward.clone()
        rewards[3] = -71.0
        changed = replace(
            batch,
            anchor_state_id=anchors,
            episode_outcome=outcomes,
            raw_step_reward=rewards,
        )
        actual = compute_gigpo(changed, config)

        for field in (
            "discounted_step_return",
            "episode_advantage",
            "step_advantage",
            "joint_advantage",
            "advantages",
            "returns",
        ):
            before = _by_row(baseline, field)
            after = _by_row(actual, field)
            for row_id in batch.row_ids[:3]:
                _same_value(self, before[row_id], after[row_id])

    def test_bijective_id_renaming_preserves_results(self):
        batch = golden_batch()
        renamed = replace(
            batch,
            prompt_group_id=tuple(
                {0: 31, 1: 97}[value] for value in batch.prompt_group_id
            ),
            episode_id=tuple({0: 41, 1: 83}[value] for value in batch.episode_id),
            anchor_state_id=torch.tensor(
                [{5: 101, 8: 307}[value] for value in batch.anchor_state_id.tolist()],
                dtype=torch.int64,
            ),
            episode_manifests=tuple(
                replace(
                    item,
                    prompt_group_id={0: 31, 1: 97}[item.prompt_group_id],
                    episode_id={0: 41, 1: 83}[item.episode_id],
                )
                for item in batch.episode_manifests
            ),
            prompt_group_manifests=tuple(
                replace(
                    item,
                    prompt_group_id={0: 31, 1: 97}[item.prompt_group_id],
                    expected_episode_ids=tuple(
                        {0: 41, 1: 83}[value] for value in item.expected_episode_ids
                    ),
                )
                for item in batch.prompt_group_manifests
            ),
        )
        config = GiGPOConfig(
            gamma=0.95,
            normalization_mode="mean_std_norm",
            epsilon=1e-6,
            step_advantage_weight=0.25,
        )
        original_output = compute_gigpo(batch, config)
        renamed_output = compute_gigpo(renamed, config)
        self.assertEqual(original_output.row_ids, renamed_output.row_ids)
        for field in (
            "discounted_step_return",
            "episode_advantage",
            "step_advantage",
            "joint_advantage",
            "advantages",
            "returns",
        ):
            left, right = (
                _by_row(original_output, field),
                _by_row(renamed_output, field),
            )
            for row_id in batch.row_ids:
                _same_value(self, left[row_id], right[row_id])

    def test_row_reorder_preserves_values_when_compared_by_row_id(self):
        batch = golden_batch()
        order = torch.tensor([3, 1, 0, 2], dtype=torch.int64)
        reordered = replace(
            batch,
            row_ids=tuple(batch.row_ids[index] for index in order.tolist()),
            episode_outcome=batch.episode_outcome[order],
            raw_step_reward=batch.raw_step_reward[order],
            prompt_group_id=tuple(
                batch.prompt_group_id[index] for index in order.tolist()
            ),
            episode_id=tuple(batch.episode_id[index] for index in order.tolist()),
            turn_index=batch.turn_index[order],
            anchor_state_id=batch.anchor_state_id[order],
            response_masks=tuple(
                batch.response_masks[index] for index in order.tolist()
            ),
            row_lengths=tuple(batch.row_lengths[index] for index in order.tolist()),
        )
        config = GiGPOConfig(
            gamma=0.5,
            normalization_mode="mean_std_norm",
            epsilon=1e-6,
            step_advantage_weight=0.75,
        )
        original_output = compute_gigpo(batch, config)
        reordered_output = compute_gigpo(reordered, config)
        for field in (
            "discounted_step_return",
            "episode_advantage",
            "step_advantage",
            "joint_advantage",
            "advantages",
            "returns",
        ):
            left, right = (
                _by_row(original_output, field),
                _by_row(reordered_output, field),
            )
            for row_id in batch.row_ids:
                _same_value(self, left[row_id], right[row_id])

    def test_zero_weight_linear_combination_and_response_projection(self):
        batch = golden_batch()
        episode_only = compute_gigpo(
            batch, GiGPOConfig(gamma=0.5, step_advantage_weight=0.0)
        )
        self.assertTrue(
            torch.equal(episode_only.joint_advantage, episode_only.episode_advantage)
        )
        for row_index, (row, mask) in enumerate(
            zip(episode_only.advantages, batch.response_masks)
        ):
            self.assertTrue(torch.equal(row[~mask], torch.zeros_like(row[~mask])))
            self.assertTrue(
                torch.equal(
                    row[mask],
                    torch.full_like(row[mask], episode_only.joint_advantage[row_index]),
                )
            )
        self.assertTrue(
            all(
                torch.equal(left, right)
                for left, right in zip(episode_only.advantages, episode_only.returns)
            )
        )

        unit = compute_gigpo(batch, GiGPOConfig(gamma=0.5, step_advantage_weight=1.0))
        quarter = compute_gigpo(
            batch, GiGPOConfig(gamma=0.5, step_advantage_weight=0.25)
        )
        self.assertTrue(torch.equal(unit.episode_advantage, quarter.episode_advantage))
        self.assertTrue(torch.equal(unit.step_advantage, quarter.step_advantage))
        self.assertTrue(
            torch.allclose(
                quarter.joint_advantage,
                quarter.episode_advantage + 0.25 * quarter.step_advantage,
                rtol=1e-6,
                atol=1e-7,
            )
        )

    def test_singleton_zero_variance_determinism_and_input_immutability(self):
        batch = golden_batch()
        config = GiGPOConfig(gamma=0.5, step_advantage_weight=0.5)
        before = (
            batch.episode_outcome.clone(),
            batch.raw_step_reward.clone(),
            batch.turn_index.clone(),
            batch.anchor_state_id.clone(),
            tuple(mask.clone() for mask in batch.response_masks),
            batch.row_ids,
            batch.prompt_group_id,
            batch.episode_id,
            batch.row_lengths,
            batch.episode_manifests,
            batch.prompt_group_manifests,
        )
        first = compute_gigpo(batch, config)
        second = compute_gigpo(batch, config)
        for field in (
            "discounted_step_return",
            "episode_advantage",
            "step_advantage",
            "joint_advantage",
            "advantages",
            "returns",
        ):
            left, right = getattr(first, field), getattr(second, field)
            if torch.is_tensor(left):
                self.assertTrue(torch.equal(left, right))
            else:
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(left, right)))
        self.assertTrue(torch.equal(batch.episode_outcome, before[0]))
        self.assertTrue(torch.equal(batch.raw_step_reward, before[1]))
        self.assertTrue(torch.equal(batch.turn_index, before[2]))
        self.assertTrue(torch.equal(batch.anchor_state_id, before[3]))
        self.assertTrue(
            all(torch.equal(a, b) for a, b in zip(batch.response_masks, before[4]))
        )
        self.assertEqual(
            (
                batch.row_ids,
                batch.prompt_group_id,
                batch.episode_id,
                batch.row_lengths,
                batch.episode_manifests,
                batch.prompt_group_manifests,
            ),
            before[5:],
        )


class DifferentialOracleTests(unittest.TestCase):
    def test_oracle_agrees_with_hand_checked_source_first_fixture(self):
        from .differential_support import (
            assert_outputs_close,
            independent_result_for_batch,
        )

        batch = golden_batch()
        config = GiGPOConfig(gamma=0.5, step_advantage_weight=0.5)
        actual = compute_gigpo(batch, config)
        expected = independent_result_for_batch(batch, config)

        self.assertEqual(expected.row_ids, batch.row_ids)
        self.assertEqual(expected.discounted_step_return, (1.0, 2.0, 3.0, 9.0))
        for actual_value, hand_value in zip(
            expected.episode_advantage, (1.0 / 3.0, 1.0 / 3.0, -2.0 / 3.0, 7.0)
        ):
            self.assertAlmostEqual(actual_value, hand_value, delta=1e-15)
        self.assertEqual(expected.step_advantage, (-1.0, 0.0, 1.0, 0.0))
        self.assertEqual(expected.returns, expected.advantages)
        assert_outputs_close(self, actual, expected, "Hub vs independent oracle")

    def test_fixed_seed_cases_match_independent_oracle(self):
        from .differential_support import (
            RANDOM_CASES,
            assert_outputs_close,
            independent_result_for_batch,
            randomized_cases,
        )

        case_count = 0
        for name, batch, config in randomized_cases():
            with self.subTest(case=name):
                actual = compute_gigpo(batch, config)
                expected = independent_result_for_batch(batch, config)
                assert_outputs_close(
                    self, actual, expected, f"{name} Hub vs float64 oracle"
                )
                case_count += 1
        self.assertEqual(case_count, RANDOM_CASES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
