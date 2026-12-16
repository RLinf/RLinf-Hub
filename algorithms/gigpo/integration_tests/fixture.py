# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic navigation producer and independent expected math inputs."""

import torch
from gigpo_math import EpisodeManifest, GiGPOBatch, GiGPOConfig, PromptGroupManifest
from rlinf.data.schema.reasoning_results import DynamicRolloutResult


def fixture(unequal=False):
    """Produce closed episodes from predeclared scripts, not retained-row counts."""
    scripts = [[[1, 1], [0, -1]], [[1, 1], [0, -1]]]
    starts = [0, 0]
    if unequal:
        scripts = [[[1, 1], [1, -1, -1]], [[1], [-1, -1]]]
        starts = [0, 1]
    manifest = [
        (2 * g + e, len(script), 1 if e == 0 else 2)
        for g, group in enumerate(scripts)
        for e, script in enumerate(group)
    ]
    groups = []
    expected_rows = []
    for g, group in enumerate(scripts):
        ids = []
        prompts = []
        responses = []
        trajs = []
        outcomes = []
        steps = []
        turns = []
        states = []
        codes = []
        for ep, script in enumerate(group):
            x = starts[g]
            for turn, action in enumerate(script):
                state = (x, 4 - turn)
                states.append(state)
                x += action
                terminal = x in (-1, 2)
                assert terminal == (turn == len(script) - 1)
                prompt = [2, 2, 3, 1][len(ids) % 4]
                response = 1 + len(ids) % 3
                ids.append(list(range(prompt + response)))
                prompts.append(prompt)
                responses.append(response)
                trajs.append(ep)
                outcomes.append(float(ep == 0))
                steps.append(1.0 if x == 2 else -0.125)
                turns.append(turn)
                codes.append(1 if ep == 0 else 2)
        state_map = {state: i for i, state in enumerate(sorted(set(states)))}
        anchors = [state_map[s] for s in states]
        result = DynamicRolloutResult(
            num_sequence=len(ids),
            group_size=2,
            idx_to_traj=trajs,
            input_ids=ids,
            prompt_lengths=prompts,
            response_lengths=responses,
            is_end=[False] * len(ids),
            rewards=outcomes,
            extra_fields_train={
                "step_rewards": steps,
                "turn_index": turns,
                "anchor_state_id": anchors,
                "anchor_reference": anchors,
                "termination_code": codes,
            },
        )
        batch = result.to_actor_batch()
        groups.append(batch)
        for i, ep in enumerate(trajs):
            expected_rows.append(
                (
                    g,
                    2 * g + ep,
                    turns[i],
                    outcomes[i],
                    steps[i],
                    anchors[i],
                    batch["response_mask"][i].clone(),
                )
            )
    batch = DynamicRolloutResult.merge_batches(groups, 2)
    batch["extra:gigpo_manifest"] = (
        torch.tensor(manifest, dtype=torch.int64)
        .unsqueeze(0)
        .repeat(len(expected_rows), 1, 1)
    )
    cfg = {
        "adv_type": "gigpo",
        "group_size": 2,
        "gamma": 1.0,
        "gigpo_mode": "mean_norm",
        "step_advantage_w": 0.5,
        "gigpo_manifest_version": 1,
        "normalize_advantages": False,
    }
    expected = GiGPOBatch(
        row_ids=tuple(f"traj{x[1]}_turn{x[2]}" for x in expected_rows),
        episode_outcome=torch.tensor(
            [x[3] for x in expected_rows], dtype=torch.float32
        ),
        raw_step_reward=torch.tensor(
            [x[4] for x in expected_rows], dtype=torch.float32
        ),
        prompt_group_id=tuple(x[0] for x in expected_rows),
        episode_id=tuple(x[1] for x in expected_rows),
        turn_index=torch.tensor([x[2] for x in expected_rows]),
        anchor_state_id=torch.tensor([x[5] for x in expected_rows]),
        response_masks=tuple(x[6] for x in expected_rows),
        row_lengths=tuple(x[6].numel() for x in expected_rows),
        episode_manifests=tuple(
            EpisodeManifest(traj // 2, traj, count, True)
            for traj, count, code in manifest
        ),
        prompt_group_manifests=tuple(
            PromptGroupManifest(g, (g * 2, g * 2 + 1)) for g in range(2)
        ),
    )
    return batch, cfg, expected, GiGPOConfig(step_advantage_weight=0.5)
