# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed real ALFWorld trajectory ingress for the existing GiGPO producer.

The trusted manifest is independently finalized by the environment event owner,
not reconstructed from filtered training rows. Tokenization is caller-supplied.
Raw text equivalence is preserved exactly; no observation normalization/hash.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from typing import Any

    from rlinf.data.schema.actor_batch import DynamicActorBatch

import math
from collections import defaultdict

from .producer import MetadataProducer, ObservedAction, export_core_batch
from .validation import require


def canonical_observation(value: str) -> tuple[int, ...]:
    """Lossless codepoint tuple, preserving precisely Python-string equality."""
    require(type(value) is str and bool(value), "raw observation must be nonempty text")
    return tuple(map(ord, value))


def build_alfworld_batch(
    records: Sequence[Mapping[str, Any]],
    trusted_manifest: Sequence[Mapping[str, Any]],
    encode: Callable[[str], Sequence[int]] | None = None,
    *,
    rollout_step_cap: int | None = None,
    episode_step_caps: Mapping[tuple[str, str], int] | None = None,
    invalid_action_penalty_coef: float = 0.1,
) -> tuple[DynamicActorBatch, tuple[tuple[str, str, int], ...], dict[str, Any]]:
    """Return actual Core ActorBatch, row identities, and raw metadata catalog.

    records contain observed pre/post-action text, tagged response, reward,
    done/won and actual game identity. The manifest supplies independent group,
    episode, turn count, true-terminal code and accumulated episode outcome.
    Explicit bounded v2 prefixes retain independently declared per-episode caps.
    done alone is never evidence of true failure.

    encode must return real token IDs supplied by the rollout owner, or an
    explicitly labeled controlled codec for CPU-only interface tests.
    """
    require(
        isinstance(records, (list, tuple)) and bool(records),
        "missing trajectory records",
    )
    require(
        isinstance(trusted_manifest, (list, tuple)) and bool(trusted_manifest),
        "independently finalized manifest required",
    )
    require(encode is None or callable(encode), "token encoder must be callable")
    require(
        type(invalid_action_penalty_coef) in (int, float)
        and math.isfinite(invalid_action_penalty_coef)
        and invalid_action_penalty_coef >= 0,
        "invalid action penalty coefficient must be finite and nonnegative",
    )
    require(
        rollout_step_cap is None
        or (type(rollout_step_cap) is int and rollout_step_cap > 0),
        "explicit positive rollout cap required for v2",
    )
    require(
        episode_step_caps is None
        or (
            rollout_step_cap is None
            and type(episode_step_caps) is dict
            and all(
                type(k) is tuple and len(k) == 2 and type(v) is int and v > 0
                for k, v in episode_step_caps.items()
            )
        ),
        "invalid per-episode caps",
    )
    bounded = rollout_step_cap is not None or episode_step_caps is not None
    groups = {}
    expected = {}
    for entry in trusted_manifest:
        group, episode = entry["group"], entry["episode"]
        require(
            type(group) is str
            and bool(group)
            and type(episode) is str
            and bool(episode),
            "manifest identities must be explicit strings",
        )
        require((group, episode) not in expected, "duplicate manifest episode")
        require(
            type(entry["turns"]) is int and entry["turns"] > 0,
            "invalid trusted turn count",
        )
        require(
            entry["termination_code"] in ((1, 2, 3) if bounded else (1, 2)),
            "truncated/interrupted manifest is unsupported",
        )
        cap = (
            episode_step_caps.get((group, episode))
            if episode_step_caps is not None
            else rollout_step_cap
        )
        if bounded:
            require(
                type(cap) is int
                and cap > 0
                and entry.get("rollout_step_cap") == cap
                and entry["turns"] <= cap,
                "manifest cap is not independently declared",
            )
            require(
                entry["termination_code"] != 3 or entry["turns"] == cap,
                "truncated prefix is incomplete",
            )
        require(
            type(entry["outcome"]) in (int, float) and math.isfinite(entry["outcome"]),
            "invalid manifest outcome",
        )
        groups.setdefault(group, []).append(episode)
        expected[group, episode] = entry
    require(
        episode_step_caps is None or set(episode_step_caps) == set(expected),
        "per-episode cap roster differs from trusted manifest",
    )
    require(
        all(len(v) > 1 for v in groups.values()), "each task needs multiple episodes"
    )
    require(len({len(v) for v in groups.values()}) == 1, "group sizes must match")
    by_episode = defaultdict(list)
    identities = {}
    for row in records:
        key = row["group"], row["episode"]
        require(key in expected, "unexpected task/episode")
        require(type(row["turn"]) is int and row["turn"] >= 0, "invalid turn index")
        identity = key + (row["turn"],)
        require(identity not in identities, "duplicate turn")
        identities[identity] = row
        by_episode[key].append(row)
    require(set(by_episode) == set(expected), "missing episode")
    producers = []
    for group, episodes in groups.items():
        producer = MetadataProducer(
            group,
            tuple(episodes),
            rollout_step_cap=rollout_step_cap,
            episode_step_caps=(
                {e: episode_step_caps[group, e] for e in episodes}
                if episode_step_caps is not None
                else None
            ),
        )
        for episode in episodes:
            entry = expected[group, episode]
            rows = sorted(by_episode[group, episode], key=lambda r: r["turn"])
            require(
                len(rows) == entry["turns"],
                "received turns differ from trusted manifest",
            )
            require(
                [r["turn"] for r in rows] == list(range(entry["turns"])), "turn gap"
            )
            producer.begin_episode(
                episode, canonical_observation(rows[0]["raw_observation"])
            )
            total = 0.0
            for row in rows:
                require("action" in row, "missing projected action")
                require(type(row["action"]) is str, "projected action must be text")
                require(
                    type(row.get("response_text")) is str,
                    "raw model response must be text",
                )
                response_format_valid = row.get(
                    "response_format_valid", row.get("is_action_valid", True)
                )
                environment_action_valid = row.get(
                    "environment_action_valid", row.get("is_action_valid", True)
                )
                action_admissible = row.get("action_admissible", False)
                require(
                    type(response_format_valid) is bool
                    and type(environment_action_valid) is bool
                    and type(action_admissible) is bool,
                    "action validity fields must be explicit bools",
                )
                action_observation = ObservedAction(
                    projected_action=row["action"],
                    response_format_valid=response_format_valid,
                    environment_action_valid=environment_action_valid,
                    action_admissible=action_admissible,
                )
                require(row["gamefile"] == group, "gamefile/task identity mismatch")
                require(
                    row["anchor"] == row["raw_observation"],
                    "pre-action Anchor mismatch",
                )
                require(
                    row["next_anchor"] == row["next_raw_observation"],
                    "next Anchor mismatch",
                )
                require(
                    type(row["done"]) is bool and type(row["won"]) is bool,
                    "done/won must be observed bools",
                )
                require(
                    type(row["reward"]) in (float, int)
                    and math.isfinite(row["reward"]),
                    "invalid observed reward",
                )
                require(
                    row["reward"] == 10.0 * int(row["won"]),
                    "original 10 * won mapping violated",
                )
                require(
                    not row["done"] or row["turn"] == entry["turns"] - 1,
                    "action after terminal",
                )
                require(not row["won"] or row["done"], "won without terminal")
                if "prompt_token_ids" in row or "response_token_ids" in row:
                    require(
                        "prompt_token_ids" in row and "response_token_ids" in row,
                        "native model token boundary is incomplete",
                    )
                    prompt = tuple(row["prompt_token_ids"])
                    response = tuple(row["response_token_ids"])
                    if encode is not None:
                        require(
                            prompt == tuple(encode(row["prompt_text"]))
                            and response == tuple(encode(row["response_text"])),
                            "native token IDs differ from independently tokenized text",
                        )
                else:
                    require(callable(encode), "explicit rollout token encoder required")
                    prompt = tuple(encode(row["prompt_text"]))
                    response = tuple(encode(row["response_text"]))
                producer.observe_action(
                    episode,
                    row["turn"],
                    canonical_observation(row["raw_observation"]),
                    action_observation,
                    prompt,
                    response,
                    sequence_end=row.get("sequence_end", False),
                )
                producer.record_transition(
                    episode,
                    row["turn"],
                    float(row["reward"]),
                    canonical_observation(row["next_raw_observation"]),
                )
                total += row["reward"]
            last = rows[-1]
            if entry["termination_code"] == 3:
                require(
                    bounded
                    and entry["turns"] == producer.declared_cap(episode)
                    and not last["won"],
                    "window cap is not an observed complete prefix",
                )
            else:
                require(last["done"], "episode has no observed terminal")
                if entry["termination_code"] == 1:
                    require(last["won"], "goal manifest lacks real won=True")
                else:
                    require(
                        last.get("lost") is True and not last["won"],
                        "true failure needs independent lost evidence; done alone is ambiguous",
                    )
            require(
                total == entry["outcome"],
                "accumulated reward differs from trusted outcome",
            )
            producer.end_episode(episode, entry["termination_code"])
            producer.finalize_reward(episode, entry["outcome"])
        producer.finalize()
        producers.append(producer)
    batch, order = export_core_batch(producers)
    import torch

    observations = tuple(
        sorted(
            {r[k] for r in records for k in ("raw_observation", "next_raw_observation")}
        )
    )
    observation_ids = {value: i for i, value in enumerate(observations)}
    tasks = tuple(groups)
    task_ids = {value: i for i, value in enumerate(tasks)}
    ordered = [identities[i] for i in order]
    raw_step_rewards = batch["extra:step_rewards"].clone()
    response_format_valid = torch.tensor(
        [
            r.get("response_format_valid", r.get("is_action_valid", True))
            for r in ordered
        ],
        dtype=torch.bool,
    )
    penalty = (~response_format_valid).to(torch.float32) * float(
        invalid_action_penalty_coef
    )
    batch["extra:raw_step_rewards"] = raw_step_rewards
    batch["extra:invalid_action_penalty"] = penalty
    # Keep the environment feedback raw; the GiGPO math adapter applies the
    # configured penalty to its local episode and step reward views.
    batch["extra:step_rewards"] = raw_step_rewards
    batch["extra:response_format_valid"] = response_format_valid
    batch["extra:env_done"] = torch.tensor(
        [r["done"] for r in ordered], dtype=torch.bool
    )
    batch["extra:env_won"] = torch.tensor([r["won"] for r in ordered], dtype=torch.bool)
    batch["extra:env_lost"] = torch.tensor(
        [r.get("lost") is True for r in ordered], dtype=torch.bool
    )
    batch["extra:environment_action_valid"] = torch.tensor(
        [
            bool(r.get("environment_action_valid", r.get("is_action_valid", True)))
            for r in ordered
        ],
        dtype=torch.bool,
    )
    batch["extra:action_admissible"] = torch.tensor(
        [bool(r.get("action_admissible", False)) for r in ordered], dtype=torch.bool
    )
    batch["extra:raw_observation_id"] = torch.tensor(
        [observation_ids[r["raw_observation"]] for r in ordered], dtype=torch.int64
    )
    batch["extra:next_observation_id"] = torch.tensor(
        [observation_ids[r["next_raw_observation"]] for r in ordered], dtype=torch.int64
    )
    batch["extra:task_id"] = torch.tensor(
        [task_ids[r["group"]] for r in ordered], dtype=torch.int64
    )
    batch["extra:model_generated"] = torch.tensor(
        [r.get("model_generated", False) for r in ordered], dtype=torch.bool
    )
    if all("rollout_logprobs" in r for r in ordered):
        batch["rollout_logprobs"] = [
            torch.cat(
                [
                    torch.zeros(int(batch["prompt_lengths"][i])),
                    torch.tensor(r["rollout_logprobs"], dtype=torch.float32),
                ]
            )
            for i, r in enumerate(ordered)
        ]
        require(
            all(
                len(r["rollout_logprobs"]) == int(batch["response_lengths"][i])
                for i, r in enumerate(ordered)
            ),
            "behavior logprobs lost token alignment",
        )
    batch["extra:constraint_id"] = torch.arange(len(ordered), dtype=torch.int64)
    catalog = {
        "observations": observations,
        "tasks": tasks,
        "constraints": [r.get("allowed_token_ids") for r in ordered],
        "projected_actions": [r["action"] for r in ordered],
    }
    return batch, order, catalog
