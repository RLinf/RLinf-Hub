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
from dataclasses import asdict, dataclass, field, replace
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
    PassiveControlDrift,
    PixelMismatch,
    StaleObservation,
    StructuredBackend,
    VisualBackend,
    _validate,
    action_schema,
    checked_step,
    normalize_action,
    normalized_point,
    parse_json,
    same_observation,
    same_windows,
    validate_dispatch_state,
)

from .admission import Admission, Effect, encode, input_record, seal_episode
from .grading import Finding, Outcome, grade
from .start_evidence import capture_start, compare_start, record_comparison
from .touch import touch_hints
from .video import HandoffDrift, VideoSession

if TYPE_CHECKING:
    from android_world.env.interface import State

SESSION_ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    grpc.RpcError,
    AndroidEnvError,
    subprocess.SubprocessError,
)
Scenario = Literal["available", "recoverable", "unavailable"]
Verifier = Callable[[AndroidWorldSession, tuple[Transition, ...]], Outcome | Finding]


@dataclass(frozen=True)
class JsonActionCodec:
    """Override prompt, parse and schema together for a different model dialect."""

    normalized: bool = False
    include_history: bool = True
    history_frames: int = 0
    verified_only: bool = False
    experimental_actions: bool = False
    structured_editor: bool = False
    allow_drag: bool = False
    touch_hints: bool = False

    def __post_init__(self) -> None:
        if type(self.touch_hints) is not bool:
            raise ValueError("Expected a boolean touch_hints flag")
        if type(self.experimental_actions) is not bool or (
            self.experimental_actions and not self.verified_only
        ):
            raise ValueError("Experimental actions require the restricted codec")
        if type(self.structured_editor) is not bool or (
            self.structured_editor and not self.experimental_actions
        ):
            raise ValueError("Structured editor requires experimental actions")
        if type(self.allow_drag) is not bool or (
            self.allow_drag and not self.experimental_actions
        ):
            raise ValueError("Drag requires experimental actions")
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
            experimental_actions=self.experimental_actions,
            allow_drag=self.allow_drag,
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
        apps = ""
        if allowed_apps:
            apps = f"open_app with app_name in {json.dumps(allowed_apps)}. "
        touches = "click or long_press"
        extra = enter = ""
        if not self.verified_only:
            touches = "click, long_press or double_tap"
            enter = "keyboard_enter "
            extra = (
                "scroll or swipe with direction up, down, left or right. "
                "input_text with printable ASCII text in the focused field (submits with Enter). "
            )
        if self.experimental_actions:
            hold = (
                "false for swipe, true for long-press drag"
                if self.allow_drag
                else "false for swipe only"
            )
            extra = (
                "scroll with direction up, down, left or right to reveal content along one scrolling path. "
                "input_text with text (1-80 ASCII letters, digits, spaces or ._@+-) edits the focused field "
                "at its selection without pressing Enter. Use input_text with edit instead of text "
                "to select_all or backspace. Click to focus or confirm. "
                "gesture with start and end [x,y], duration_ms (100-2000) and hold "
                f"({hold}) moves one finger. "
                "For a question, finish with answer and text (1-512 printable characters). "
            )
        previous = ""
        if self.include_history:
            actions = [action.as_dict() for action in history]
            if self.normalized:
                for item in actions:
                    if "x" in item:
                        item["x"], item["y"] = normalized_point(
                            (item["x"], item["y"]), size
                        )
                    if "start" in item:
                        for key in ("start", "end"):
                            item[key] = normalized_point(item[key], size)
            previous = f"Previous actions ({units}): {json.dumps(actions)}\n"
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
        if self.experimental_actions:
            from .interaction import EXTRA, check_text

            if (
                data.get("type") == "gesture"
                and data.get("hold")
                and not self.allow_drag
            ):
                raise ValueError("Drag requires a task-specific effect check")
            if data.get("type") == "input_text" and "edit" not in data:
                check_text(data.get("text"))
            if data.get("type") in EXTRA:
                return data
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


def _view_change(previous: Decision, current: "State") -> str:
    """Report visible changes without consulting the task or reward."""
    from .device_evidence import clicked_toggle

    before, action = previous.observation, previous.action
    if not same_windows(before, current):
        return "The visible windows changed."
    if action.type == "click":
        old = clicked_toggle(before, action)
        new = clicked_toggle(current, action)
        if old and new and old[0] == new[0]:
            return f"The tapped switch was {'on' if old[1] else 'off'} and is now {'on' if new[1] else 'off'}."
    return (
        "The view looks unchanged."
        if same_observation(before, current)
        else "The view changed."
    )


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
    regional_rejection: str | None = None

    def assessment(self) -> dict:
        """Fields shared by the evaluation event and the sealed episode."""
        return {
            "label": self.label,
            "label_status": self.label_status,
            "outcome": self.outcome,
            "termination": self.termination,
            "report_correct": self.report_correct,
            "reward": self.reward,
        }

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
        if recorded and session.exclusions.intersection(
            {"experimental_actions", "structured_editor"}
        ):
            # Experimental effects have no independent training witnesses.
            raw = "unsupported"
        elif verify is not None:
            raw = verify(session, transitions)
        else:
            raw = "completed" if result.native_score == 1 else "unknown"
        if session.failed:
            raise SessionFailure("Verifier encountered a failed session")
        finding = raw if isinstance(raw, Finding) else Finding(raw, "", {})
        outcome = finding.outcome
        if (
            isinstance(raw, Finding)
            or recorded
            or getattr(session, "requires_initial_file", False)
        ):
            outcome = finding.supported_by(
                session.task.goal, (step.prompt for step in result.steps)
            )
        proof = {"outcome": outcome, "clause": finding.clause, "facts": finding.facts}
        answers.append(encode(proof))
        if recorded:
            session.log("verifier_read", index=i, **proof)
    if answers[0] != answers[-1]:
        raise ValueError("Conflicting independent verifier reads")
    verdict = grade(outcome, result.termination, result.native_score, result.scenario)
    status = "scored" if verdict.reward is not None else result.status
    return replace(result, status=status, outcome=outcome, **asdict(verdict))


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

    @property
    def recording(self) -> VideoSession | None:
        return self.session if isinstance(self.session, VideoSession) else None

    def record(self, **fields) -> Decision:
        self.steps[-1] = replace(self.steps[-1], **fields)
        return self.steps[-1]

    def check_start(self, image: bytes) -> None:
        turn = self.steps[-1]
        expected = self.expected_start
        video = self.recording
        if video:
            self.stage = "audit"
            turn = self.record(start_source=capture_start(video, turn, image))
        comparison = {"matched": None}
        if expected is not None:
            self.stage = "different_start"
            comparison = compare_start(expected, turn)
        if video:
            self.stage = "audit"
            record_comparison(video, turn, expected, comparison)
            self.stage = "initialization"
            video.verify_start()
            baseline = expected.start_source if expected is not None else None
            if baseline and baseline["fingerprint"] != turn.start_source["fingerprint"]:
                raise ValueError("Group initialization fingerprint changed")
        if comparison["matched"] is False:
            self.stage = "different_start"
            error = ValueError("Group initial prompt or observation changed")
            if comparison["prompt_equal"] and not self.discarded:
                self.retry_error = error
            raise error

    def request(
        self, infer: InferenceBackend, image: bytes, frames: deque[tuple[bytes, Action]]
    ) -> str:
        if len(self.steps) == 1:
            self.check_start(image)
        turn = self.steps[-1]
        self.stage = "inference"
        video = self.recording
        if video:
            video.request_frame(image, turn.prompt, frames)
            inputs = video.records[-1]["inputs"]
        else:
            inputs = input_record(image, turn.prompt, frames)
        output = (
            infer.infer_with_history(image, turn.prompt, tuple(frames))
            if frames
            else infer(image, turn.prompt)
        )
        if not isinstance(output, ModelOutput) or not isinstance(output.text, str):
            raise TypeError("Invalid model response")
        if video:
            video.reply_time = time.perf_counter()
            video.reply(output)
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
            if video := self.recording:
                recovery = video.recover_undispatched(
                    size, turn.observation, turn.action, exc, budget
                )
            if recovery is None:
                self.record(stale_reason=str(exc))
                if len(self.discarded) >= self.policy.max_replans:
                    if (
                        isinstance(exc, (PixelMismatch, PassiveControlDrift))
                        and not self.discarded
                    ):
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
        if video := self.recording:
            state = video.select_frame(size, before, self.policy, action)
            if before is None:
                # A discarded reply must not overwrite the last verified endpoint.
                return state
        else:
            state = self.policy.settle(
                self.session, size, previous, before=before, action=action
            )
        if self.steps:
            self.record(
                transition=replace(self.steps[-1].transition, next_observation=state)
            )
        return state

    def run(
        self,
        state: "State",
        size: tuple[int, int],
        goal: str,
        infer: InferenceBackend,
        codec: JsonActionCodec,
        allowed_apps: tuple[str, ...],
        max_steps: int,
    ) -> tuple["State", str]:
        """Return the last settled state and the reason the decision loop stopped."""
        from PIL import Image

        video = self.recording
        frames: deque[tuple[bytes, Action]] = deque(maxlen=codec.history_frames)
        while len(self.steps) < max_steps:
            self.stage = "adapter"
            history = tuple(step.action for step in self.steps)
            prompt = codec.prompt(
                goal, size, history, max_steps - len(history), allowed_apps
            )
            if codec.touch_hints:
                points = touch_hints(state.forest, size, codec.normalized)
                prompt += (
                    f"\nSuggested touch points [x,y,optional switch state] in reply units: {json.dumps(points)}. "
                    "Prefer a clear target. If targets overlap, choose another route."
                )
                if codec.include_history and self.steps:
                    prompt += (
                        f" {_view_change(self.steps[-1], state)} "
                        "Check its effect before acting. Repeat only when the task calls for it."
                    )
            self.stage = "observation"
            pixels = state.pixels
            if codec.structured_editor:
                pixels, prompt = video.editor_input(state, prompt)
            png = io.BytesIO()
            Image.fromarray(pixels).save(png, format="PNG")
            image = png.getvalue()
            self.stage = "adapter"
            self.steps.append(Decision(state, prompt))
            text = self.request(infer, image, frames)
            self.stage = "adapter"
            action = normalize_action(
                codec.parse(text),
                size,
                normalized=codec.normalized,
                allowed_apps=allowed_apps,
                experimental_actions=codec.experimental_actions,
            )
            self.record(action=action)
            if video:
                video.records[-1]["proposed"] = action.as_dict()
                if action.x is not None:
                    video.records[-1]["normalized"] = codec.normalized
            before = self.check_freshness(size)
            if before is None:
                state = self.settle(size)
                continue
            if video:
                video.prepare(action, before)
            if action.terminal:
                if action.type == "answer":
                    # The native evaluator consumes interaction_cache. Avoid an
                    # on-screen answer overlay that would change the final frame.
                    if getattr(self.session.env, "interaction_cache", ""):
                        raise ValueError("Answer cache already populated")
                    self.session.env.interaction_cache = action.text
                return state, action.type
            try:
                transition = checked_step(self.session, action, size)
            except HandoffDrift as exc:
                self.record(stale_reason=str(exc))
                self.retry_error = exc.drift
                raise exc.drift from None
            self.record(transition=transition)
            state = self.settle(
                size,
                transition.next_observation,
                before=None if action.type == "wait" and not video else before,
            )
            frames.append((image, action))
        return state, "step_limit"

    def failure(self, exc, scenario, termination, score) -> TrajectoryResult:
        recording = self.recording
        detail = f"{type(exc).__name__}: {exc}"
        rejection = None
        if isinstance(exc, StaleObservation) and recording and recording.records:
            rejection = recording.records[-1].get("regional_rejection")
        if exc.__cause__:
            detail += f": {exc.__cause__}"
        notes = getattr(exc, "__notes__", ())
        for note in notes:
            detail += f"; {note}"
        # Cleanup can replace the original exception or annotate it. Neither
        # failure may inherit permission to retry a stale observation.
        fault = None
        if self.retry_error is not None:
            if self.retry_error is not exc or notes:
                self.stage = "cleanup"
            elif recording is None or not recording.recovered:
                if rejection:
                    fault = "undispatched_recheck_rejected"
                elif isinstance(exc, PixelMismatch):
                    fault = "undispatched_pixel_drift"
                elif isinstance(exc, PassiveControlDrift):
                    fault = "undispatched_passive_drift"
                else:
                    fault = "start_drift"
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
        }.get(self.stage, "unresolved")
        if self.stage == "dispatch" and isinstance(exc, StaleObservation):
            failure_label = (
                "ambiguous_target"
                if str(exc).startswith("Unresolved")
                else "sampling_drift"
            )
        if recording is not None and recording.video.origin is not None:
            try:
                recording.log(
                    "quarantined",
                    stage=self.stage,
                    detail=detail,
                    label=failure_label,
                    reward=None,
                )
            except OSError as log_error:
                fault = None
                detail += f" (audit unavailable {log_error})"
        return TrajectoryResult(
            f"{self.stage}_error",
            scenario,
            tuple(self.steps),
            termination,
            score,
            detail=detail,
            label=failure_label,
            environment_fault=fault,
            regional_rejection=rejection,
            discarded=tuple(self.discarded),
        )


DEFAULT_CODEC = JsonActionCodec()
DEFAULT_POLICY = ObservationPolicy()


def sample_trajectory(
    session: AndroidWorldSession,
    infer: InferenceBackend,
    *,
    max_steps: int,
    codec: JsonActionCodec = DEFAULT_CODEC,
    policy: ObservationPolicy = DEFAULT_POLICY,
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
    video = episode.recording
    if video and (codec.structured_editor or video.experimental_recheck):
        video.video.lossless = True
    score = termination = None
    try:
        with session:
            _check_options(session, max_steps, scenario, verify, allowed_apps)
            if codec.experimental_actions:
                if codec.allow_drag and policy.effect is None:
                    raise ValueError("Drag requires a task-specific effect check")
                if video is None or not constrained:
                    raise ValueError(
                        "Experimental actions require constrained video collection"
                    )
                from . import interaction

                video.interaction = interaction
                if codec.structured_editor:
                    video.structured_editor = True
            state = session.reset(require_fresh=True)
            size = tuple(session.env.logical_screen_size)
            _validate(state, size)
            # Bind the device schema before choosing the first model frame.
            episode.stage = "adapter"
            infer = _prepare_backend(infer, constrained, codec, size, allowed_apps)
            goal = session.task.goal
            state = episode.settle(size, state)
            if video and video.fingerprint is not None:
                episode.stage = "initialization"
                video.initial_fingerprint = video.fingerprint(video)
                video.log("initialization", fingerprint=video.initial_fingerprint)
                # The probe can take time. Never issue a request on its stale input.
                state = episode.settle(size, state)
            episode.stage = "precheck"
            if session.evaluate() != 0:
                raise ValueError("Expected an initially unsolved task")
            state, termination = episode.run(
                state, size, goal, infer, codec, allowed_apps, max_steps
            )
            episode.stage = "terminal_consistency" if video else "evaluation"
            score = video.stable_score(state, size) if video else session.evaluate()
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
            if video:
                episode.stage = "terminal_consistency"
                video.check_terminal_video(state)
                if verify is None:
                    video.exclusions.add("missing_task_verifier")
                video.log("evaluation", native=score, **result.assessment())
            episode.stage = "cleanup"
        if video:
            episode.stage = "audit"
            result = replace(result, admission=seal_episode(video, result, goal))
        return result
    except SESSION_ERRORS + (TypeError, LookupError) as exc:
        return episode.failure(exc, scenario, termination, score)
