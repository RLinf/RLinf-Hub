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
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from time import sleep
from typing import TYPE_CHECKING, Literal

import grpc
from android_env.components.errors import AndroidEnvError

from android_world_adapter import AndroidWorldSession, SessionFailure, Transition
from android_world_adapter.sampling import (
    VERIFIED_ACTIONS,
    Action,
    InferenceBackend,
    ModelOutput,
    PixelMismatch,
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

from .admission import Admission, Effect, encode, input_record, seal_episode
from .grading import Finding, Outcome, grade
from .start_evidence import capture_start, compare_start, record_comparison
from .video import VideoSession

if TYPE_CHECKING:
    from android_world.env.interface import State

Scenario = Literal["available", "recoverable", "unavailable"]
Verifier = Callable[[AndroidWorldSession, tuple[Transition, ...]], Outcome | Finding]


@dataclass(frozen=True)
class JsonActionCodec:
    """Override prompt, parse and schema together for a different model dialect."""

    normalized: bool = False
    include_history: bool = True
    history_frames: int = 0
    verified_only: bool = False

    def __post_init__(self) -> None:
        if type(self.history_frames) is not int or self.history_frames < 0:
            raise ValueError("Expected a nonnegative visual history size")
        if self.history_frames and not self.include_history:
            raise ValueError("Visual history requires action history")

    def schema(self, size: tuple[int, int], allowed_apps: tuple[str, ...]) -> dict:
        """Describe the wire format, not the task solution or native score."""
        return action_schema(
            size,
            normalized=self.normalized,
            allowed_apps=allowed_apps,
            verified_only=self.verified_only,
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
        touches = (
            "click or long_press"
            if self.verified_only
            else "click, long_press or double_tap"
        )
        extra = (
            ""
            if self.verified_only
            else (
                "scroll or swipe with direction up, down, left or right. "
                "input_text with printable ASCII text in the focused field (submits with Enter). "
            )
        )
        enter = "" if self.verified_only else "keyboard_enter "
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
            f"{touches} with x and y ({units}, origin top left). "
            f"{extra}{apps}navigate_back, navigate_home, {enter}or wait. "
            'Verify success before reporting {"type":"completed"}. '
            'Report {"type":"unavailable"} only if the goal cannot be achieved '
            "under the task constraints, not for a recoverable obstacle."
        )

    def parse(self, text: str) -> object:
        """Map one complete reply to shared fields, before coordinate conversion."""
        data = parse_json(text)
        if not isinstance(data, dict):
            raise TypeError("Expected one JSON action object")
        if self.verified_only and data.get("type") not in VERIFIED_ACTIONS:
            raise ValueError("Unsupported action for verified collection")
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
    start_source: dict | None = field(default=None, compare=False, repr=False)
    inputs: dict | None = field(default=None, compare=False, repr=False)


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

    admission: Admission | None = None
    label: str = "unresolved"
    environment_fault: str | None = None

    @property
    def label_status(self) -> str:
        """Do not equate missing training metadata with an incorrect answer."""
        if self.reward is not None and self.status == "scored":
            return "verified"
        if self.label in (
            "unclear_instruction",
            "partial",
            "unsupported",
            "unconfirmed_report",
        ):
            return "needs_review"
        return "unresolved"

    @property
    def exclusions(self) -> tuple[str, ...]:
        if self.status != "scored" or self.reward is None:
            return (self.status,)
        if self.admission is None:
            return ("missing_audit",)
        return self.admission.reasons

    @property
    def trainable(self) -> bool:
        return not self.exclusions and not self.discarded


@dataclass(frozen=True)
class ObservationPolicy:
    """Bound device settling and pre-dispatch replanning separately from actions."""

    settle_checks: int = 8
    max_replans: int = 1
    unchanged_checks: int = 2
    ready: Callable[["State"], bool] | None = None
    pixel_rechecks: int = 4
    effect: (
        Callable[[AndroidWorldSession, Action, "State", "State"], Effect | None] | None
    ) = None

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
    transitions = tuple(
        step.transition for step in result.steps if step.transition is not None
    )
    answers = []
    recorded = isinstance(session, VideoSession)
    for i in range(2 if recorded else 1):
        if i:
            sleep(0.25)
        raw = (
            verify(session, transitions)
            if verify is not None
            else ("completed" if result.native_score == 1 else "unknown")
        )
        if session.failed:
            raise SessionFailure("Verifier encountered a failed session")
        finding = raw if isinstance(raw, Finding) else Finding(raw, "", {})
        outcome = finding.outcome
        needs_basis = isinstance(raw, Finding) or getattr(
            session, "requires_initial_file", False
        )
        if needs_basis and outcome not in (
            "unknown",
            "unclear_instruction",
            "partial",
            "unsupported",
        ):
            if (
                not isinstance(finding.clause, str)
                or not finding.clause.strip()
                or finding.clause not in session.task.goal
                or not all(finding.clause in step.prompt for step in result.steps)
            ):
                outcome = "unclear_instruction"
            elif (
                not isinstance(finding.facts, dict)
                or not finding.facts
                or any(v is None for v in finding.facts.values())
            ):
                outcome = "unknown"
        proof = {"outcome": outcome, "clause": finding.clause, "facts": finding.facts}
        answers.append(encode(proof))
        if recorded:
            session.log("verifier_read", index=i, **proof)
    if answers[0] != answers[-1]:
        raise ValueError("Conflicting independent verifier reads")
    verdict = grade(outcome, result.termination, result.native_score, result.scenario)
    if verdict.reward is None:
        return replace(result, outcome=outcome, label=verdict.label)
    return replace(
        result,
        status="scored",
        outcome=outcome,
        label=verdict.label,
        report_correct=verdict.report_correct,
        reward=verdict.reward,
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
    retry_error: Exception | None = None
    steps: list[Decision] = field(default_factory=list)
    discarded: list[Decision] = field(default_factory=list)

    def record(self, **fields) -> None:
        self.steps[-1] = replace(self.steps[-1], **fields)

    def request(
        self, infer: InferenceBackend, image: bytes, frames: deque[tuple[bytes, Action]]
    ) -> str:
        expected_start = self.expected_start
        turn = self.steps[-1]
        if len(self.steps) == 1:
            video = isinstance(self.session, VideoSession)
            if video:
                self.stage = "audit"
                self.record(start_source=capture_start(self.session, turn, image))
                turn = self.steps[-1]
            comparison = {"matched": None}
            if expected_start is not None:
                self.stage = "different_start"
                comparison = compare_start(expected_start, turn)
            if video:
                self.stage = "audit"
                record_comparison(self.session, turn, expected_start, comparison)
                self.stage = "initialization"
                self.session.verify_start()
                if (
                    expected_start is not None
                    and expected_start.start_source
                    and (
                        expected_start.start_source["fingerprint"]
                        != turn.start_source["fingerprint"]
                    )
                ):
                    raise ValueError("Group initialization fingerprint changed")
            if comparison["matched"] is False:
                self.stage = "different_start"
                error = ValueError("Group initial prompt or observation changed")
                if comparison["prompt_equal"] and not self.discarded:
                    self.retry_error = error
                raise error
        self.stage = "inference"
        if isinstance(self.session, VideoSession):
            self.session.request_frame(image, turn.prompt, frames)
            inputs = self.session.records[-1]["inputs"]
        else:
            inputs = input_record(image, turn.prompt, frames)
        output = (
            infer.infer_with_history(image, turn.prompt, tuple(frames))
            if frames
            else infer(image, turn.prompt)
        )
        if not isinstance(output, ModelOutput) or not isinstance(output.text, str):
            raise TypeError("Invalid model response")
        if isinstance(self.session, VideoSession):
            self.session.reply_time = time.monotonic()
            self.session.reply(output)
        self.record(output=output, inputs=inputs)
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
        turn = self.steps[-1]
        budget = self.policy.pixel_rechecks
        try:
            live, checks = validate_dispatch_state(
                self.session,
                size,
                expected=turn.observation,
                action=turn.action,
                pixel_rechecks=budget,
            )
        except StaleObservation as exc:
            recovery = None
            if isinstance(self.session, VideoSession):
                recovery = self.session.recover_undispatched(
                    size, turn.observation, turn.action, exc, budget
                )
            if recovery is None:
                self.record(stale_reason=str(exc))
                if len(self.discarded) >= self.policy.max_replans:
                    if isinstance(exc, PixelMismatch) and not self.discarded:
                        self.retry_error = exc
                    raise
                self.discarded.append(self.steps.pop())
                return None
            live, checks = recovery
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
        if isinstance(self.session, VideoSession):
            state = self.session.select_frame(size, before, self.policy, action)
        else:
            state = self.policy.settle(
                self.session, size, previous, before=before, action=action
            )
        # Keep the original verified endpoint if a video reply is discarded.
        if self.steps and (
            before is not None or not isinstance(self.session, VideoSession)
        ):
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
            if isinstance(session, VideoSession) and session.fingerprint is not None:
                episode.stage = "initialization"
                session.initial_fingerprint = session.fingerprint(session)
                session.log("initialization", fingerprint=session.initial_fingerprint)
                # The probe can take time. Never issue a request on its stale input.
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
                if isinstance(session, VideoSession):
                    session.records[-1]["proposed"] = action.as_dict()
                before = episode.check_freshness(size)
                if before is None:
                    state = episode.settle(size)
                    continue
                if isinstance(session, VideoSession):
                    session.prepare(action, before)
                if action.terminal:
                    termination = action.type
                    break
                transition = checked_step(session, action, size)
                episode.record(transition=transition)
                state = episode.settle(
                    size,
                    transition.next_observation,
                    # A list refresh before Home is not a response to Home.
                    before=None
                    if action.type == "wait" and not isinstance(session, VideoSession)
                    else before,
                )
                frames.append((image, action))
            else:
                termination = "step_limit"

            episode.stage = "evaluation"
            if isinstance(session, VideoSession):
                episode.stage = "terminal_consistency"
                score = session.stable_score(state, size)
            else:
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
            if isinstance(session, VideoSession):
                episode.stage = "terminal_consistency"
                session.check_terminal_video(state)
                if verify is None:
                    session.exclusions.add("missing_task_verifier")
                session.log(
                    "evaluation",
                    label=result.label,
                    label_status=result.label_status,
                    outcome=result.outcome,
                    termination=result.termination,
                    native=result.native_score,
                    report_correct=result.report_correct,
                    reward=result.reward,
                )
            episode.stage = "cleanup"
        if isinstance(session, VideoSession):
            episode.stage = "audit"
            result = replace(result, admission=seal_episode(session, result, goal))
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
        # Cleanup can replace the original exception or annotate it. Neither
        # failure may inherit permission to retry a stale observation.
        fault = None
        if episode.retry_error is not None:
            if episode.retry_error is not exc or getattr(exc, "__notes__", ()):
                episode.stage = "cleanup"
            elif not isinstance(session, VideoSession) or not session.recovered:
                fault = (
                    "undispatched_pixel_drift"
                    if isinstance(exc, PixelMismatch)
                    else "start_drift"
                )
        failure_label = {
            "terminal_consistency": "sampling_drift",
            "settle": "unconfirmed_effect",
            "verification": "inconsistent_verification",
            "dispatch": "unconfirmed_dispatch",
            "different_start": "inconsistent_start",
            "inference": "invalid_generation",
            "initialization": "inconsistent_start",
            "cleanup": "cleanup_failure",
            "audit": "unverified_evidence",
            "evaluation": "evaluation_failure",
        }.get(episode.stage, "unresolved")
        if isinstance(exc, StaleObservation):
            failure_label = (
                "ambiguous_target"
                if str(exc).startswith("Unresolved")
                else "sampling_drift"
            )
        if isinstance(session, VideoSession) and session.video.origin is not None:
            try:
                session.log(
                    "quarantined",
                    stage=episode.stage,
                    detail=detail,
                    label=failure_label,
                    reward=None,
                )
            except OSError as log_error:
                fault = None
                detail += f" (audit unavailable {log_error})"
        return TrajectoryResult(
            f"{episode.stage}_error",
            scenario,
            tuple(episode.steps),
            termination,
            score,
            detail=detail,
            label=failure_label,
            environment_fault=fault,
            discarded=tuple(episode.discarded),
        )
