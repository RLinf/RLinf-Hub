# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Small deterministic and seeded fixtures for GiGPO math tests."""

import random

import torch
from gigpo_math.contract import EpisodeManifest, GiGPOBatch, PromptGroupManifest


def make_batch(group_specs, row_order=None):
    rows = []
    episode_manifests = []
    group_manifests = []
    for group in group_specs:
        group_id = group["group_id"]
        episodes = group["episodes"]
        expected_ids = tuple(
            group.get(
                "expected_episode_ids", tuple(ep["episode_id"] for ep in episodes)
            )
        )
        group_manifests.append(
            PromptGroupManifest(
                prompt_group_id=group_id,
                expected_episode_ids=expected_ids,
                closed=group.get("closed", True),
            )
        )
        for episode in episodes:
            episode_id = episode["episode_id"]
            rewards = episode["rewards"]
            anchors = episode.get("anchors", [turn % 2 for turn in range(len(rewards))])
            masks = episode.get("masks")
            if masks is None:
                masks = [
                    [False] + [True] * (2 + turn % 3) for turn in range(len(rewards))
                ]
            if len(anchors) != len(rewards) or len(masks) != len(rewards):
                raise ValueError("fixture fields must have matching turn counts")
            episode_manifests.append(
                EpisodeManifest(
                    prompt_group_id=group_id,
                    episode_id=episode_id,
                    expected_turn_count=episode.get(
                        "expected_turn_count", len(rewards)
                    ),
                    terminal_observed=episode.get("terminal_observed", True),
                    status=episode.get("status", "complete"),
                )
            )
            for turn, (reward, anchor, mask) in enumerate(zip(rewards, anchors, masks)):
                rows.append(
                    {
                        "row_id": f"g{group_id}_e{episode_id}_t{turn}",
                        "group": group_id,
                        "episode": episode_id,
                        "turn": turn,
                        "outcome": episode["outcome"],
                        "reward": reward,
                        "anchor": anchor,
                        "mask": torch.tensor(mask, dtype=torch.bool),
                    }
                )
    if row_order is not None:
        rows = [rows[index] for index in row_order]
    return batch_from_rows(rows, episode_manifests, group_manifests)


def batch_from_rows(rows, episode_manifests, group_manifests):
    return GiGPOBatch(
        row_ids=tuple(row["row_id"] for row in rows),
        episode_outcome=torch.tensor(
            [row["outcome"] for row in rows], dtype=torch.float32
        ),
        raw_step_reward=torch.tensor(
            [row["reward"] for row in rows], dtype=torch.float32
        ),
        prompt_group_id=tuple(row["group"] for row in rows),
        episode_id=tuple(row["episode"] for row in rows),
        turn_index=torch.tensor([row["turn"] for row in rows], dtype=torch.int64),
        anchor_state_id=torch.tensor(
            [row["anchor"] for row in rows], dtype=torch.int64
        ),
        response_masks=tuple(row["mask"] for row in rows),
        row_lengths=tuple(row["mask"].numel() for row in rows),
        episode_manifests=tuple(episode_manifests),
        prompt_group_manifests=tuple(group_manifests),
    )


def golden_batch():
    return make_batch(
        [
            {
                "group_id": 0,
                "episodes": [
                    {
                        "episode_id": 0,
                        "outcome": 1.0,
                        "rewards": [0.0, 2.0],
                        "anchors": [5, 8],
                        "masks": [[False, True], [False, True, True]],
                    },
                    {
                        "episode_id": 1,
                        "outcome": 0.0,
                        "rewards": [3.0],
                        "anchors": [5],
                        "masks": [[False, False, True]],
                    },
                ],
            },
            {
                "group_id": 1,
                "episodes": [
                    {
                        "episode_id": 0,
                        "outcome": 7.0,
                        "rewards": [9.0],
                        "anchors": [5],
                        "masks": [[False, True]],
                    },
                ],
            },
        ]
    )


def seeded_batch(seed):
    rng = random.Random(seed)
    groups = []
    group_count = rng.randint(1, 3)
    for group_id in range(group_count):
        episode_count = rng.randint(1, 4)
        episodes = []
        for episode_id in range(episode_count):
            turn_count = rng.randint(1, 5)
            outcome = rng.choice([-2.0, -0.25, 0.0, 0.5, 1.0, 3.0])
            rewards = [
                rng.choice([-1.0, -0.125, 0.0, 0.25, 1.0, 2.0])
                for _ in range(turn_count)
            ]
            anchors = [rng.randint(0, 3) for _ in range(turn_count)]
            masks = []
            for _ in range(turn_count):
                prefix = [False] * rng.randint(0, 3)
                response_count = rng.randint(1, 5)
                response = [rng.random() > 0.15 for _ in range(response_count)]
                if not any(response):
                    response[-1] = True
                masks.append(prefix + response)
            episodes.append(
                {
                    "episode_id": episode_id,
                    "outcome": outcome,
                    "rewards": rewards,
                    "anchors": anchors,
                    "masks": masks,
                }
            )
        groups.append({"group_id": group_id, "episodes": episodes})
    batch = make_batch(groups)
    order = list(range(len(batch.row_ids)))
    rng.shuffle(order)
    rows = []
    for index in order:
        rows.append(
            {
                "row_id": batch.row_ids[index],
                "group": batch.prompt_group_id[index],
                "episode": batch.episode_id[index],
                "turn": int(batch.turn_index[index].item()),
                "outcome": float(batch.episode_outcome[index].item()),
                "reward": float(batch.raw_step_reward[index].item()),
                "anchor": int(batch.anchor_state_id[index].item()),
                "mask": batch.response_masks[index],
            }
        )
    return batch_from_rows(rows, batch.episode_manifests, batch.prompt_group_manifests)
