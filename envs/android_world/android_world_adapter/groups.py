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

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from statistics import pvariance

import grpc
from android_env.components.errors import AndroidEnvError

from android_world_adapter import AndroidWorldSession
from android_world_adapter.sampling import InferenceBackend
from android_world_adapter.trajectory import (
    JsonActionCodec,
    ObservationPolicy,
    Scenario,
    TrajectoryResult,
    Verifier,
    sample_trajectory,
)

_DEFAULT_CODEC = JsonActionCodec()
_DEFAULT_POLICY = ObservationPolicy()


@dataclass(frozen=True)
class GroupResult:
    """Preserve attempted episodes, even when rewards cannot be compared."""

    status: str
    episodes: tuple[TrajectoryResult, ...]
    reward_variance: float | None = None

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


def sample_group(
    make_session: Callable[[], AndroidWorldSession],
    infer: InferenceBackend,
    *,
    group_size: int,
    max_steps: int,
    codec: JsonActionCodec = _DEFAULT_CODEC,
    policy: ObservationPolicy = _DEFAULT_POLICY,
    constrained: bool = False,
    allowed_apps: tuple[str, ...] = (),
    scenario: Scenario = "available",
    verify: Verifier | None = None,
) -> GroupResult:
    """Compare one fixed group without replacing failed or low-reward episodes.

    The factory must recreate the same task parameters and hidden device state.
    The factory owns partial resources until it returns a session. Only the
    initial prompt, controls and screenshot can be checked here.
    """
    if type(group_size) is not int or group_size < 2:
        raise ValueError("Comparisons require at least two episodes")
    episodes = []
    rewards = []
    seen = set()
    for _ in range(group_size):
        try:
            session = make_session()
        except (
            OSError,
            RuntimeError,
            grpc.RpcError,
            AndroidEnvError,
            subprocess.SubprocessError,
        ) as exc:
            episodes.append(
                TrajectoryResult(
                    "session_error", scenario, (), detail=f"{type(exc).__name__}: {exc}"
                )
            )
            return GroupResult("unscored", tuple(episodes))
        result = sample_trajectory(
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
            expected_start=episodes[0].steps[0] if episodes else None,
        )
        episodes.append(result)
        if result.status == "duplicate_response_error":
            return GroupResult("duplicate_response", tuple(episodes))
        if result.status == "different_start_error":
            return GroupResult("different_start", tuple(episodes))
        if result.reward is None:
            return GroupResult("unscored", tuple(episodes))
        rewards.append(result.reward)
    variance = pvariance(rewards)
    return GroupResult("contrast" if variance else "uniform", tuple(episodes), variance)
