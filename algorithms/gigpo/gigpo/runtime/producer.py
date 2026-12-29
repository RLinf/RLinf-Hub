# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Event-owned episode ledger and pinned-Core export; no reward/state inference."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rlinf.data.schema.actor_batch import DynamicActorBatch

import math
from dataclasses import dataclass, replace

from gigpo.math import ContractError


def check(condition: bool, message: str) -> None:
    """Reject an invalid event without changing the ledger."""
    if not condition:
        raise ContractError(message)


def state_key(state: tuple[int, ...]) -> tuple[int, ...]:
    """Require an immutable, explicit canonical state supplied by its owner."""
    check(
        type(state) is tuple and bool(state) and all(type(x) is int for x in state),
        "canonical state must be a nonempty integer tuple",
    )
    return state


@dataclass(frozen=True)
class ObservedAction:
    """Explicit ALFWorld projection state; raw response remains separate."""

    projected_action: str
    response_format_valid: bool
    environment_action_valid: bool
    action_admissible: bool

    def __post_init__(self):
        check(type(self.projected_action) is str, "projected action must be text")
        check(
            type(self.response_format_valid) is bool, "response validity must be bool"
        )
        check(
            type(self.environment_action_valid) is bool,
            "environment validity must be bool",
        )
        check(type(self.action_admissible) is bool, "action admissibility must be bool")


@dataclass(frozen=True)
class Turn:
    """One observed action and its separately received transition event."""

    index: int
    state: tuple[int, ...]
    action: str
    prompt: tuple[int, ...]
    response: tuple[int, ...]
    reward: float | None = None
    next_state: tuple[int, ...] | None = None
    sequence_end: bool = False
    action_observation: ObservedAction | None = None


@dataclass(frozen=True)
class Episode:
    """Immutable snapshot; turn count is determined by the event ledger."""

    identity: str
    initial_state: tuple[int, ...]
    turns: tuple[Turn, ...] = ()
    termination: int | None = None
    outcome: float | None = None


class MetadataProducer:
    """Own a predeclared prompt group independently of filtered consumer rows."""

    def __init__(
        self,
        group: str,
        expected_episodes: tuple[str, ...],
        *,
        rollout_step_cap: int | None = None,
        episode_step_caps=None,
    ):
        check(isinstance(group, str) and bool(group), "group identity must be nonempty")
        check(
            type(expected_episodes) is tuple
            and len(expected_episodes) > 1
            and all(type(x) is str and x for x in expected_episodes)
            and len(set(expected_episodes)) == len(expected_episodes),
            "register unique expected episodes before interactions",
        )
        check(
            rollout_step_cap is None
            or (type(rollout_step_cap) is int and rollout_step_cap > 0),
            "rollout_step_cap must be an explicit positive integer",
        )
        check(
            episode_step_caps is None
            or (
                rollout_step_cap is None
                and type(episode_step_caps) is dict
                and set(episode_step_caps) == set(expected_episodes)
                and all(type(v) is int and v > 0 for v in episode_step_caps.values())
            ),
            "episode_step_caps must independently declare every episode; scalar cap is mutually exclusive",
        )
        self.episode_step_caps = (
            dict(episode_step_caps) if episode_step_caps is not None else None
        )
        self.rollout_step_cap = rollout_step_cap
        self.group = group
        self.expected_episodes = expected_episodes
        self._episodes: dict[str, Episode] = {}
        self._finalized = False

    def declared_cap(self, identity: str) -> int | None:
        return (
            self.episode_step_caps[identity]
            if self.episode_step_caps is not None
            else self.rollout_step_cap
        )

    @property
    def bounded(self) -> bool:
        return self.rollout_step_cap is not None or self.episode_step_caps is not None

    def snapshot(self) -> tuple[Episode, ...]:
        """Return immutable episode records in declared roster order."""
        return tuple(
            self._episodes[x] for x in self.expected_episodes if x in self._episodes
        )

    def begin_episode(self, identity: str, initial_state: tuple[int, ...]) -> None:
        """Initialize one declared episode before observing its first action."""
        check(
            not self._finalized
            and identity in self.expected_episodes
            and identity not in self._episodes,
            "unexpected or duplicate episode initialization",
        )
        self._episodes[identity] = Episode(identity, state_key(initial_state))

    def _active(self, identity: str) -> Episode:
        check(
            not self._finalized and identity in self._episodes, "episode is not active"
        )
        ep = self._episodes[identity]
        check(ep.termination is None, "episode already terminated")
        return ep

    def observe_action(
        self,
        identity: str,
        index: int,
        state: tuple[int, ...],
        action: str | ObservedAction,
        prompt: tuple[int, ...],
        response: tuple[int, ...],
        *,
        sequence_end: bool = False,
    ) -> None:
        """Record an explicit sequential action event and its token row."""
        ep = self._active(identity)
        check(
            type(index) is int and index == len(ep.turns),
            "missing or duplicate turn event",
        )
        check(
            not ep.turns or ep.turns[-1].reward is not None,
            "previous transition reward is missing",
        )
        canonical = state_key(state)
        expected = ep.turns[-1].next_state if ep.turns else ep.initial_state
        check(canonical == expected, "state/action event breaks transition continuity")
        observation = action if isinstance(action, ObservedAction) else None
        action_text = (
            observation.projected_action if observation is not None else action
        )
        check(
            type(action_text) is str and (bool(action_text) or observation is not None),
            "action must be explicit",
        )
        for tokens in (prompt, response):
            check(
                type(tokens) is tuple
                and bool(tokens)
                and all(type(x) is int and x >= 0 for x in tokens),
                "tokens must be nonempty integer tuples",
            )
        check(
            type(sequence_end) is bool, "sequence_end must describe observed model EOS"
        )
        turn = Turn(
            index,
            canonical,
            action_text,
            prompt,
            response,
            sequence_end=sequence_end,
            action_observation=observation,
        )
        self._episodes[identity] = replace(ep, turns=ep.turns + (turn,))

    def record_transition(
        self, identity: str, index: int, reward: float, next_state: tuple[int, ...]
    ) -> None:
        """Record a finite raw reward supplied by the environment, once."""
        ep = self._active(identity)
        check(
            type(index) is int and bool(ep.turns) and index == len(ep.turns) - 1,
            "transition does not match pending action",
        )
        check(ep.turns[-1].reward is None, "duplicate transition reward")
        check(
            type(reward) in (int, float) and math.isfinite(reward),
            "step reward must be finite",
        )
        turn = replace(
            ep.turns[-1], reward=float(reward), next_state=state_key(next_state)
        )
        self._episodes[identity] = replace(ep, turns=ep.turns[:-1] + (turn,))

    def end_episode(self, identity: str, code: int) -> None:
        """Record 1=goal, 2=true failure, 3=truncation, 4=interruption."""
        ep = self._active(identity)
        check(type(code) is int and code in (1, 2, 3, 4), "unknown termination reason")
        check(
            bool(ep.turns) and ep.turns[-1].reward is not None,
            "cannot close an incomplete transition",
        )
        self._episodes[identity] = replace(ep, termination=code)

    def finalize_reward(self, identity: str, outcome: float) -> None:
        """Store the independently supplied episode outcome after termination."""
        check(
            not self._finalized and identity in self._episodes, "episode is not active"
        )
        ep = self._episodes[identity]
        check(
            ep.termination is not None and ep.outcome is None,
            "outcome requires ended episode and one finalization",
        )
        check(
            type(outcome) in (float, int) and math.isfinite(outcome),
            "episode outcome must be finite",
        )
        self._episodes[identity] = replace(ep, outcome=float(outcome))

    def finalize(self) -> None:
        """Seal natural episodes, or explicitly configured complete bounded prefixes."""
        check(not self._finalized, "group already finalized")
        check(
            set(self._episodes) == set(self.expected_episodes),
            "expected episode is missing",
        )
        check(
            all(
                e.outcome is not None
                and (
                    e.termination in (1, 2)
                    or (
                        e.termination == 3
                        and self.declared_cap(e.identity) is not None
                        and len(e.turns) == self.declared_cap(e.identity)
                    )
                )
                for e in self.snapshot()
            ),
            "group has incomplete/truncated/interrupted episodes",
        )
        check(
            not self.bounded
            or all(
                len(e.turns) <= self.declared_cap(e.identity) for e in self.snapshot()
            ),
            "episode exceeds declared rollout cap",
        )
        self._finalized = True


def export_core_batch(
    producers: list[MetadataProducer],
    keep_rows: Sequence[tuple[str, str, int]] | None = None,
    row_order: Sequence[tuple[str, str, int]] | None = None,
) -> tuple[DynamicActorBatch, tuple[tuple[str, str, int], ...]]:
    """Export real Core rows/merge, then optionally filter/reorder aligned rows.

    Manifest records come from the sealed unfiltered ledgers. keep_rows and
    row_order use immutable (group, episode, turn) identities; dropped rows
    remain in the manifest and the Adapter must reject their incompleteness.
    Returns the CPU ActorBatch and the tuple of row identities, without
    mutating producers. No rebalance/worker/process-group operation occurs.
    """
    import torch
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    check(
        type(producers) is list and bool(producers), "expected nonempty producer list"
    )
    check(
        len({p.group for p in producers}) == len(producers), "duplicate group identity"
    )
    size = len(producers[0].expected_episodes)
    check(
        all(p._finalized and len(p.expected_episodes) == size for p in producers),
        "all groups must be sealed with equal group_size",
    )
    bounded = producers[0].bounded
    check(
        all(p.bounded == bounded for p in producers),
        "cannot mix v1 natural manifests and v2 bounded-prefix manifests",
    )
    batches, manifest, identities = [], [], []
    for group_index, producer in enumerate(producers):
        episodes = producer.snapshot()
        anchors = {
            s: i
            for i, s in enumerate(
                sorted({t.state for ep in episodes for t in ep.turns})
            )
        }
        rows = [
            (ep_index, ep, turn)
            for ep_index, ep in enumerate(episodes)
            for turn in ep.turns
        ]
        for ep_index, ep in enumerate(episodes):
            entry = (group_index * size + ep_index, len(ep.turns), ep.termination)
            manifest.append(
                entry + (producer.declared_cap(ep.identity),) if bounded else entry
            )
        identities.extend((producer.group, ep.identity, t.index) for _, ep, t in rows)
        result = DynamicRolloutResult(
            num_sequence=len(rows),
            group_size=size,
            idx_to_traj=[i for i, _, _ in rows],
            input_ids=[list(t.prompt + t.response) for _, _, t in rows],
            prompt_lengths=[len(t.prompt) for _, _, t in rows],
            response_lengths=[len(t.response) for _, _, t in rows],
            is_end=[t.sequence_end for _, _, t in rows],
            rewards=[ep.outcome for _, ep, _ in rows],
            extra_fields_train={
                "turn_index": [t.index for _, _, t in rows],
                "step_rewards": [t.reward for _, _, t in rows],
                "anchor_state_id": [anchors[t.state] for _, _, t in rows],
                "response_format_valid": [
                    t.action_observation.response_format_valid
                    if t.action_observation
                    else True
                    for _, _, t in rows
                ],
                "environment_action_valid": [
                    t.action_observation.environment_action_valid
                    if t.action_observation
                    else True
                    for _, _, t in rows
                ],
                "action_admissible": [
                    t.action_observation.action_admissible
                    if t.action_observation
                    else True
                    for _, _, t in rows
                ],
                "termination_code": [ep.termination for _, ep, _ in rows],
            },
        )
        batches.append(result.to_actor_batch())
    batch = DynamicRolloutResult.merge_batches(batches, size)
    n = len(identities)
    batch["extra:gigpo_manifest"] = (
        torch.tensor(manifest, dtype=torch.int64).unsqueeze(0).repeat(n, 1, 1)
    )
    selected = list(identities)
    if keep_rows is not None:
        check(
            type(keep_rows) in (tuple, list)
            and len(set(keep_rows)) == len(keep_rows)
            and set(keep_rows) <= set(identities),
            "invalid filtering identities",
        )
        selected = [identity for identity in identities if identity in set(keep_rows)]
    if row_order is not None:
        check(
            type(row_order) in (tuple, list)
            and len(row_order) == len(selected)
            and set(row_order) == set(selected),
            "row_order must be an exact permutation",
        )
        selected = list(row_order)
    lookup = {identity: i for i, identity in enumerate(identities)}
    indices = [lookup[identity] for identity in selected]
    batch = {
        k: ([v[i] for i in indices] if isinstance(v, list) else v[indices])
        for k, v in batch.items()
    }
    return batch, tuple(selected)
