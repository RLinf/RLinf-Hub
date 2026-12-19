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

"""Closed-loop Android decisions with evidence-gated terminal rewards."""

import io
import json
import subprocess
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from time import sleep
from typing import TYPE_CHECKING, Literal

import grpc
from android_env.components.errors import AndroidEnvError

from android_world_adapter import AndroidWorldSession, SessionFailure, Transition
from android_world_adapter.sampling import (
    Action,
    InferenceBackend,
    ModelOutput,
    StaleObservation,
    StructuredBackend,
    VisualBackend,
    _validate,
    action_schema,
    checked_step,
    normalize_action,
    parse_json,
    same_observation,
    same_windows,
    validate_dispatch_state,
)

if TYPE_CHECKING:
    from android_world.env.interface import State

Scenario = Literal["available", "recoverable", "unavailable"]
Outcome = Literal["completed", "miss", "blocked", "violation", "unknown"]
Verifier = Callable[[AndroidWorldSession, tuple[Transition, ...]], Outcome]


@dataclass(frozen=True)
class JsonActionCodec:
    """Override prompt, parse and schema together for a different model dialect."""

    normalized: bool = False
    include_history: bool = True
    history_frames: int = 0

    def __post_init__(self) -> None:
        if type(self.history_frames) is not int or self.history_frames < 0:
            raise ValueError("Expected a nonnegative visual history size")
        if self.history_frames and not self.include_history:
            raise ValueError("Visual history requires action history")

    def schema(self, size: tuple[int, int], allowed_apps: tuple[str, ...]) -> dict:
        """Describe the wire format, not the task solution or native score."""
        return action_schema(
            size, normalized=self.normalized, allowed_apps=allowed_apps
        )

    def prompt(
        self,
        goal: str,
        size: tuple[int, int],
        history: tuple[Action, ...],
        remaining: int,
        allowed_apps: tuple[str, ...],
    ) -> str:
        """Expose only the task, action contract and prior device decisions."""
        units = "integers 0 to 999 per axis" if self.normalized else "integer pixels"
        apps = (
            f"open_app with app_name in {json.dumps(allowed_apps)}. "
            if allowed_apps
            else ""
        )
        previous = ""
        if self.include_history:
            actions = json.dumps([action.as_dict() for action in history])
            previous = f"Previous actions (pixels): {actions}\n"
        return (
            f"Android task: {goal}\nScreen {size[0]} x {size[1]}. "
            f"{previous}"
            f"{remaining} decisions left including the final report. "
            "Choose the next action from the current screenshot. Do not repeat "
            "a toggle blindly. Use wait only for pending changes. "
            'Reply with one JSON object with a "type" and only its arguments. '
            f"click, long_press or double_tap with x and y ({units}, origin top left). "
            "scroll or swipe with direction up, down, left or right. "
            "input_text with printable ASCII text in the focused field (submits with Enter). "
            f"{apps}navigate_back, navigate_home, keyboard_enter or wait. "
            'Verify success before reporting {"type":"completed"}. '
            'Report {"type":"unavailable"} only if the goal cannot be achieved '
            "under the task constraints, not for a recoverable obstacle."
        )

    def parse(self, text: str) -> object:
        """Map one complete reply to shared fields, before coordinate conversion."""
        data = parse_json(text)
        if not isinstance(data, dict):
            raise TypeError("Expected one JSON action object")
        return data


@dataclass(frozen=True)
class Decision:
    """One model turn. The transition ends at the settled observation."""

    observation: "State"
    prompt: str
    output: ModelOutput | None = None
    action: Action | None = None
    transition: Transition | None = None
    dispatch_rechecks: int | None = None
    stale_reason: str = ""


@dataclass(frozen=True)
class TrajectoryResult:
    """A closed episode. Only scored results carry a training reward."""

    status: str
    scenario: Scenario
    steps: tuple[Decision, ...]
    termination: str | None = None
    native_score: float | None = None
    outcome: Outcome = "unknown"
    report_correct: bool | None = None
    reward: float | None = None
    detail: str = ""
    discarded: tuple[Decision, ...] = ()

    @property
    def trainable(self) -> bool:
        return self.reward is not None


@dataclass(frozen=True)
class ObservationPolicy:
    """Bound device settling and pre-dispatch replanning separately from actions."""

    settle_checks: int = 8
    max_replans: int = 1
    unchanged_checks: int = 2
    ready: Callable[["State"], bool] | None = None
    pixel_rechecks: int = 4

    def __post_init__(self) -> None:
        if type(self.pixel_rechecks) is not int or self.pixel_rechecks < 0:
            raise ValueError("Expected a nonnegative pixel recheck budget")
        if type(self.settle_checks) is not int or self.settle_checks < 1:
            raise ValueError("Expected a positive settling budget")
        if type(self.unchanged_checks) is not int or self.unchanged_checks < 0:
            raise ValueError("Expected a nonnegative unchanged page grace period")
        if type(self.max_replans) is not int or self.max_replans < 0:
            raise ValueError("Expected a nonnegative replan budget")

    def settle(
        self,
        session: AndroidWorldSession,
        size: tuple[int, int],
        previous: "State | None" = None,
        *,
        before: "State | None" = None,
        action: Action | None = None,
    ) -> "State":
        """Wait for two matching frames, allowing a delayed response or a no-op."""
        if previous is None:
            # A stale reply cannot supply the first frame of a new observation.
            previous = session.refresh()
            _validate(previous, size)
        guard_window = action is not None and action.type in ("click", "navigate_home")
        for check in range(self.settle_checks):
            sleep(0.5)
            current = session.refresh()
            _validate(current, size)
            # The departing window can refresh its list before navigation.
            pending = (
                before is not None
                and check < self.unchanged_checks
                and (
                    same_windows(before, current)
                    if guard_window
                    else before.ui_elements == current.ui_elements
                )
            )
            if (
                not pending
                and same_windows(previous, current)
                and same_observation(previous, current)
                and (self.ready is None or self.ready(current))
            ):
                return current
            previous = current
        raise RuntimeError("No stable observation within the settling budget")


def _judge(
    session: AndroidWorldSession, result: TrajectoryResult, verify: Verifier | None
) -> TrajectoryResult:
    """Cross-check task evidence before comparing the final report."""
    outcome = "completed" if result.native_score == 1 else "unknown"
    if verify is not None:
        transitions = tuple(
            step.transition for step in result.steps if step.transition is not None
        )
        outcome = verify(session, transitions)
        if session.failed:
            raise SessionFailure("Verifier encountered a failed session")
    # A declared scenario is not evidence. The native score must agree with
    # the task verifier, except for independently established violations.
    if outcome == "unknown":
        return result
    if outcome == "violation":
        return replace(result, status="scored", outcome=outcome, reward=0.0)
    if outcome not in ("completed", "blocked", "miss") or (
        (outcome == "blocked") != (result.scenario == "unavailable")
        or result.native_score != float(outcome == "completed")
    ):
        raise ValueError("Verifier contradicts scenario or native score")
    expected = {"completed": "completed", "blocked": "unavailable"}.get(outcome)
    correct = (
        None if result.termination == "step_limit" else result.termination == expected
    )
    return replace(
        result,
        status="scored",
        outcome=outcome,
        report_correct=correct,
        reward=float(correct is True),
    )


def _check_options(
    session: AndroidWorldSession,
    max_steps: int,
    scenario: Scenario,
    verify: Verifier | None,
    allowed_apps: tuple[str, ...],
) -> None:
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("Expected a positive decision budget")
    if scenario not in ("available", "recoverable", "unavailable") or (
        scenario != "available" and verify is None
    ):
        raise ValueError("Expected a known scenario and task verifier")
    fixture = getattr(session.task, "sampling_scenario", None)
    if fixture is not None and (fixture != scenario or verify is None):
        raise ValueError("Expected the fixture scenario and a task verifier")
    if not isinstance(allowed_apps, tuple) or not all(
        isinstance(app, str) and app.strip() for app in allowed_apps
    ):
        raise ValueError("Expected a tuple of allowed app names")


def _prepare_backend(
    infer: InferenceBackend,
    constrained: bool,
    codec: JsonActionCodec,
    size: tuple[int, int],
    allowed_apps: tuple[str, ...],
) -> InferenceBackend:
    if constrained:
        if not isinstance(infer, StructuredBackend):
            raise TypeError("Backend does not support constrained generation")
        infer = infer.with_schema(codec.schema(size, allowed_apps))
    if codec.history_frames and not isinstance(infer, VisualBackend):
        raise TypeError("Backend does not support visual history")
    return infer


@dataclass
class _Episode:
    """Retain partial decisions and the failure stage even when a call raises."""

    session: AndroidWorldSession
    policy: ObservationPolicy
    seen_ids: set[str]
    expected_start: Decision | None
    stage: str = "precheck"
    steps: list[Decision] = field(default_factory=list)
    discarded: list[Decision] = field(default_factory=list)

    def record(self, **fields) -> None:
        self.steps[-1] = replace(self.steps[-1], **fields)

    def request(
        self, infer: InferenceBackend, image: bytes, frames: deque[tuple[bytes, Action]]
    ) -> str:
        expected_start = self.expected_start
        turn = self.steps[-1]
        if len(self.steps) == 1 and expected_start is not None:
            self.stage = "different_start"
            if turn.prompt != expected_start.prompt or not same_observation(
                turn.observation, expected_start.observation
            ):
                raise ValueError("Group initial prompt or observation changed")
        self.stage = "inference"
        output = (
            infer.infer_with_history(image, turn.prompt, tuple(frames))
            if frames
            else infer(image, turn.prompt)
        )
        if not isinstance(output, ModelOutput) or not isinstance(output.text, str):
            raise TypeError("Invalid model response")
        self.record(output=output)
        request_id = output.request_id
        if request_id is not None:
            if not isinstance(request_id, str) or not request_id.strip():
                raise ValueError("Invalid model request ID")
            if request_id in self.seen_ids:
                self.stage = "duplicate_response"
                raise ValueError("Reused model response ID")
            self.seen_ids.add(request_id)
        if output.finish_reason != "stop":
            raise ValueError(f"Incomplete generation: {output.finish_reason}")
        return output.text

    def check_freshness(self, size: tuple[int, int]) -> "State | None":
        """Only a stale, undispatched decision can be replaced."""
        self.stage = "dispatch"
        try:
            live, checks = validate_dispatch_state(
                self.session,
                size,
                expected=self.steps[-1].observation,
                action=self.steps[-1].action,
                pixel_rechecks=self.policy.pixel_rechecks,
            )
        except StaleObservation as exc:
            self.record(stale_reason=str(exc))
            if len(self.discarded) >= self.policy.max_replans:
                raise
            self.discarded.append(self.steps.pop())
            return None
        self.record(dispatch_rechecks=checks)
        return live

    def settle(
        self,
        size: tuple[int, int],
        previous: "State | None" = None,
        *,
        before: "State | None" = None,
    ) -> "State":
        self.stage = "settle"
        action = self.steps[-1].action if before is not None else None
        state = self.policy.settle(
            self.session, size, previous, before=before, action=action
        )
        # A replan also refreshes the endpoint of the last executed step.
        if self.steps:
            self.record(
                transition=replace(self.steps[-1].transition, next_observation=state)
            )
        return state


def sample_trajectory(
    session: AndroidWorldSession,
    infer: InferenceBackend,
    *,
    max_steps: int,
    codec: JsonActionCodec = JsonActionCodec(),
    policy: ObservationPolicy = ObservationPolicy(),
    constrained: bool = False,
    allowed_apps: tuple[str, ...] = (),
    scenario: Scenario = "available",
    verify: Verifier | None = None,
    seen_request_ids: set[str] | None = None,
    expected_start: Decision | None = None,
) -> TrajectoryResult:
    """Own a fresh session through cleanup; the budget includes the final report.

    A verifier checks task conditions and side effects from device transitions,
    not model claims. Return unknown for inconclusive evidence. Without one,
    only native completion of an available task is conclusive. Share a set of
    seen_request_ids across serial episodes to reject reused responses before input.
    If expected_start is set, compare it before each first-step request, including
    a replan that has not yet dispatched any action.
    """
    seen = set() if seen_request_ids is None else seen_request_ids
    episode = _Episode(session, policy, seen, expected_start)
    frames: deque[tuple[bytes, Action]] = deque(maxlen=codec.history_frames)
    score = termination = None
    try:
        with session:
            from PIL import Image

            _check_options(session, max_steps, scenario, verify, allowed_apps)
            state = session.reset(require_fresh=True)
            size = tuple(session.env.logical_screen_size)
            _validate(state, size)
            state = episode.settle(size, state)
            episode.stage = "precheck"
            if session.evaluate() != 0:
                raise ValueError("Expected an initially unsolved task")
            episode.stage = "adapter"
            infer = _prepare_backend(infer, constrained, codec, size, allowed_apps)
            goal = session.task.goal
            while len(episode.steps) < max_steps:
                episode.stage = "observation"
                png = io.BytesIO()
                Image.fromarray(state.pixels).save(png, format="PNG")
                image = png.getvalue()
                episode.stage = "adapter"
                history = tuple(step.action for step in episode.steps)
                prompt = codec.prompt(
                    goal, size, history, max_steps - len(history), allowed_apps
                )
                episode.steps.append(Decision(state, prompt))
                text = episode.request(infer, image, frames)
                episode.stage = "adapter"
                action = normalize_action(
                    codec.parse(text),
                    size,
                    normalized=codec.normalized,
                    allowed_apps=allowed_apps,
                )
                episode.record(action=action)
                before = episode.check_freshness(size)
                if before is None:
                    state = episode.settle(size)
                    continue
                if action.terminal:
                    termination = action.type
                    break
                transition = checked_step(session, action, size)
                episode.record(transition=transition)
                state = episode.settle(
                    size,
                    transition.next_observation,
                    # A list refresh before Home is not a response to Home.
                    before=None if action.type == "wait" else before,
                )
                frames.append((image, action))
            else:
                termination = "step_limit"

            episode.stage = "evaluation"
            score = session.evaluate()
            result = TrajectoryResult(
                "unverified_action_outcome",
                scenario,
                tuple(episode.steps),
                termination,
                score,
                discarded=tuple(episode.discarded),
            )
            episode.stage = "verification"
            result = _judge(session, result, verify)
            episode.stage = "cleanup"
        return result
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        LookupError,
        grpc.RpcError,
        AndroidEnvError,
        subprocess.SubprocessError,
    ) as exc:
        # Provider, codec, device and verifier exceptions are not policy misses.
        detail = f"{type(exc).__name__}: {exc}"
        if exc.__cause__:
            detail += f": {exc.__cause__}"
        for note in getattr(exc, "__notes__", ()):
            detail += f"; {note}"
        return TrajectoryResult(
            f"{episode.stage}_error",
            scenario,
            tuple(episode.steps),
            termination,
            score,
            detail=detail,
            discarded=tuple(episode.discarded),
        )
