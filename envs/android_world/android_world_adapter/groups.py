# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Serial, fixed-policy comparisons of independent Android episodes."""

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import pvariance
from uuid import uuid4

from android_world_adapter import AndroidWorldSession
from android_world_adapter.admission import GroupSlot, protocol
from android_world_adapter.sampling import InferenceBackend
from android_world_adapter.trajectory import (
    DEFAULT_CODEC,
    DEFAULT_POLICY,
    SESSION_ERRORS,
    JsonActionCodec,
    ObservationPolicy,
    Scenario,
    TrajectoryResult,
    Verifier,
    sample_trajectory,
)
from android_world_adapter.video import VideoSession

_UNDISPATCHED_DRIFT = {
    "undispatched_pixel_drift",
    "undispatched_passive_drift",
    "undispatched_recheck_rejected",
}


def _slot(group_id, size, position, original=None):
    if original is None:
        return GroupSlot(group_id, size, position)
    source = original.steps[0].start_source
    if not source or not source.get("episode_id"):
        return None
    return GroupSlot(
        group_id, size, position, source["episode_id"], original.environment_fault
    )


@dataclass(frozen=True)
class GroupResult:
    """Preserve attempted episodes, even when rewards cannot be compared."""

    status: str
    episodes: tuple[TrajectoryResult, ...]
    reward_variance: float | None = None

    requested_size: int | None = None
    replaced: tuple[tuple[int, TrajectoryResult], ...] = ()

    @property
    def exclusions(self) -> tuple[str, ...]:
        issues = {reason for ep in self.episodes for reason in ep.exclusions}
        if self.status != "contrast":
            issues.add(self.status)
        rewards = {ep.reward for ep in self.episodes}
        if self.requested_size != len(self.episodes) or len(self.episodes) < 2:
            issues.add("incomplete_group")
        elif None not in rewards and len(rewards) == 1:
            issues.add("no_advantage")
        audits = [ep.admission for ep in self.episodes if ep.admission]
        if len({a.cohort for a in audits}) > 1:
            issues.add("mixed_cohort")
        retries = dict(self.replaced)
        if len(retries) != len(self.replaced):
            issues.add("invalid_replacement")
        for slot, original in self.replaced:
            if not 1 <= slot <= len(self.episodes) or not replaceable(original):
                issues.add("invalid_replacement")
                continue
            final = self.episodes[slot - 1]
            if (
                original.environment_fault in _UNDISPATCHED_DRIFT
                and final.trainable
                and _recipe(original) != _recipe(final)
            ):
                issues.add("replacement_recipe_mismatch")
        if len({a.episode_id for a in audits}) != len(audits):
            issues.add("duplicate_episode")
        if not issues:
            first = audits[0].slot
            if (
                not first
                or not first.group_id
                or any(
                    not audit.slot
                    or audit.slot
                    != _slot(first.group_id, len(audits), i, retries.get(i))
                    for i, audit in enumerate(audits, 1)
                )
            ):
                issues.add("unverified_group_plan")
        ids = [
            step.output.request_id
            for ep in self.episodes
            for step in ep.steps
            if step.output and step.output.request_id is not None
        ]
        if any(not isinstance(rid, str) or not rid.strip() for rid in ids):
            issues.add("invalid_request_id")
        elif len(set(ids)) != len(ids):
            issues.add("duplicate_request")
        return tuple(sorted(issues))

    @property
    def trainable(self) -> bool:
        return not self.exclusions and all(ep.trainable for ep in self.episodes)

    def refusal_counts(self) -> dict[str, int]:
        """Count only adjudicated outcomes. A blocked task alone is not a correct refusal."""
        checked = [ep for ep in self.episodes if ep.reward is not None]
        refusals = [ep for ep in checked if ep.termination == "unavailable"]
        return {
            "correct_refusal": sum(
                ep.outcome == "blocked" and ep.report_correct is True for ep in refusals
            ),
            "false_refusal": sum(
                ep.outcome in ("miss", "completed") for ep in refusals
            ),
            "missed_refusal": sum(
                ep.outcome == "blocked" and ep.report_correct is not True
                for ep in checked
            ),
            "violation": sum(ep.outcome == "violation" for ep in checked),
            "unscored": len(self.episodes) - len(checked),
        }

    def counts(self) -> dict[str, int]:
        """Count observed events, not inferred causes or unsuccessful retries."""
        turns = [turn for ep in self.episodes for turn in ep.steps]
        actions = [turn.action for turn in turns if turn.transition is not None]
        repeats = sum(
            previous.transition is not None
            and current.transition is not None
            and previous.action == current.action
            for ep in self.episodes
            for previous, current in pairwise(ep.steps)
        )
        return {
            "attempted": len(self.episodes),
            "unscored": sum(ep.reward is None for ep in self.episodes),
            "discarded": sum(len(ep.discarded) for ep in self.episodes),
            "replies": sum(turn.output is not None for turn in turns),
            "parsed": sum(turn.action is not None for turn in turns),
            "transitions": len(actions),
            "waits": sum(action.type == "wait" for action in actions),
            "consecutive_repeats": repeats,
            "completed": sum(ep.outcome == "completed" for ep in self.episodes),
            "blocked": sum(ep.outcome == "blocked" for ep in self.episodes),
            "reports_checked": sum(
                ep.report_correct is not None for ep in self.episodes
            ),
            "reports_correct": sum(ep.report_correct is True for ep in self.episodes),
        }


def replaceable(ep: TrajectoryResult) -> bool:
    """Never infer contamination from missing reward, error text or model outcome."""
    if (
        ep.reward is not None
        or ep.discarded
        or ep.admission
        or ep.termination
        or not ep.steps
    ):
        return False
    last = ep.steps[-1]
    if ep.environment_fault == "start_drift":
        return (
            ep.status == "different_start_error"
            and ep.label == "inconsistent_start"
            and len(ep.steps) == 1
            and last.output is None
        )
    if not (
        ep.environment_fault in _UNDISPATCHED_DRIFT
        and ep.status == "dispatch_error"
        and ep.label == "sampling_drift"
        and last.action is not None
        and not last.action.terminal
        and last.transition is None
        and bool(last.stale_reason)
    ):
        return False
    return _recipe(ep) is not None


def _recipe(ep: TrajectoryResult) -> dict | None:
    """Check every generation, including the undispatched turn of a retry."""
    recipe = None
    for step in ep.steps:
        output = step.output
        if output is None or step.inputs is None:
            return None
        current = protocol(
            output.training_trace, output.request_id, output.text, step.inputs
        )
        if current is None or (recipe is not None and current != recipe):
            return None
        recipe = current
    return recipe


@dataclass
class TrainingBudget:
    """Count all attempts and deduplicate responses across serial training groups."""

    remaining: int
    seen_request_ids: set[str] = field(default_factory=set, init=False)


def sample_group(
    make_session: Callable[[], AndroidWorldSession],
    infer: InferenceBackend,
    *,
    group_size: int,
    max_steps: int,
    codec: JsonActionCodec = DEFAULT_CODEC,
    policy: ObservationPolicy = DEFAULT_POLICY,
    constrained: bool = False,
    allowed_apps: tuple[str, ...] = (),
    scenario: Scenario = "available",
    verify: Verifier | None = None,
    continue_after_failure: bool = False,
    replacement: Callable[[int], AndroidWorldSession] | None = None,
    budget: TrainingBudget | None = None,
) -> GroupResult:
    """Compare a fixed group. Only explicit environment faults permit one replacement.

    The factory must recreate the same task parameters and hidden device state.
    The factory owns partial resources until it returns a session. Only the
    initial prompt, controls and screenshot can be checked here.
    Share request IDs and the same start reference across every attempt.
    An unresolved replacement still disqualifies the group.
    With a training budget, abandon the group at the first ineligible final slot.
    """
    if type(group_size) is not int or group_size < 2:
        raise ValueError("Comparisons require at least two episodes")
    if type(continue_after_failure) is not bool:
        raise ValueError("Expected a boolean continuation policy")
    if budget is not None and (
        continue_after_failure
        or type(budget.remaining) is not int
        or budget.remaining < group_size
    ):
        raise ValueError(
            "Training requires early stopping and enough attempts for a full group"
        )
    episodes = []
    start = failure = None
    seen = budget.seen_request_ids if budget is not None else set()
    replaced = []
    group_id = uuid4().hex

    def attempt(factory, position, original=None):
        if budget is not None:
            budget.remaining -= 1
        try:
            session = factory() if original is None else factory(position)
            if isinstance(session, VideoSession):
                session.group_slot = _slot(group_id, group_size, position, original)
        except SESSION_ERRORS as exc:
            return TrajectoryResult(
                "session_error", scenario, (), detail=f"{type(exc).__name__}: {exc}"
            )
        return sample_trajectory(
            session,
            infer,
            max_steps=max_steps,
            codec=codec,
            policy=policy,
            constrained=constrained,
            allowed_apps=allowed_apps,
            scenario=scenario,
            verify=verify,
            seen_request_ids=seen,
            expected_start=start,
        )

    for position in range(1, group_size + 1):
        result = attempt(make_session, position)
        if start is None and result.steps:
            start = result.steps[0]
        # Reserve one attempt for each position still to come.
        spare = budget is None or budget.remaining > group_size - position
        if replacement is not None and spare and replaceable(result):
            replaced.append((position, result))
            result = attempt(replacement, position, result)
        episodes.append(result)
        if result.status in ("duplicate_response_error", "different_start_error"):
            failure = failure or result.status.removesuffix("_error")
        elif result.reward is None:
            failure = failure or "unscored"
        if budget is not None and not result.trainable:
            failure = failure or "ineligible"
            break
        if failure and not continue_after_failure and replacement is None:
            break
    variance = None if failure else pvariance([ep.reward for ep in episodes])
    status = failure or ("contrast" if variance else "uniform")
    return GroupResult(status, tuple(episodes), variance, group_size, tuple(replaced))
