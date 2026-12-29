# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared action normalization, observation checks and single-step sampling."""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from time import sleep
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import grpc
import numpy as np
from android_env.components.errors import SimulatorError
from android_world.env.json_action import JSONAction

from android_world_adapter import AndroidWorldSession, Transition

from .click_target import resolve_click

if TYPE_CHECKING:
    from android_world.env.interface import State


@dataclass(frozen=True)
class ModelOutput:
    """Normalized transport response shared by model backend adapters."""

    text: str
    finish_reason: str | None = "stop"
    request_id: str | None = None
    training_trace: dict | None = None


class InferenceBackend(Protocol):
    """Any model provider that accepts an image and prompt and returns text."""

    def __call__(self, png: bytes, prompt: str) -> ModelOutput: ...


@runtime_checkable
class StructuredBackend(InferenceBackend, Protocol):
    """A provider that can bind a generation constraint for one episode."""

    def with_schema(self, schema: dict) -> InferenceBackend: ...


_POINT = ("click", "long_press", "double_tap")
_DIRECTION = ("scroll", "swipe")
_DIRECTIONS = ("up", "down", "left", "right")
_NAVIGATION = ("navigate_back", "navigate_home")
_SIMPLE = (*_NAVIGATION, "keyboard_enter", "wait")
_REPORT = ("completed", "unavailable")
VERIFIED_ACTIONS = ("click", "long_press", *_NAVIGATION, "wait", "open_app", *_REPORT)


def action_schema(
    size: tuple[int, int],
    *,
    normalized: bool,
    allowed_apps: tuple[str, ...],
    verified_only: bool = False,
    experimental_actions: bool = False,
    allow_drag: bool = False,
) -> dict:
    """Constrain JSON syntax and arguments, never the choice of a target."""

    allowed = VERIFIED_ACTIONS
    text_pattern = "^[ -~]+$"
    if experimental_actions:
        from .interaction import EDITS, EXTRA, TEXT

        if not verified_only:
            raise ValueError("Experimental actions require the restricted codec")
        allowed += EXTRA
        text_pattern = TEXT
    choices = []

    def add(kinds: tuple[str, ...], **fields: dict) -> None:
        if verified_only:
            kinds = tuple(kind for kind in kinds if kind in allowed)
            if not kinds:
                return
        properties = {"type": {"type": "string", "enum": list(kinds)}, **fields}
        choices.append(
            {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            }
        )

    def coordinate(limit: int) -> dict:
        return {
            "type": "integer",
            "minimum": 0,
            "maximum": 999 if normalized else limit - 1,
        }

    add(_POINT, x=coordinate(size[0]), y=coordinate(size[1]))
    add(_DIRECTION, direction={"type": "string", "enum": list(_DIRECTIONS)})
    add(_SIMPLE + _REPORT)
    add(("input_text",), text={"type": "string", "pattern": text_pattern})
    if experimental_actions:
        pair = {
            "type": "array",
            "prefixItems": [coordinate(n) for n in size],
            "minItems": 2,
            "maxItems": 2,
        }
        add(
            ("gesture",),
            start=pair,
            end=pair,
            duration_ms={"type": "integer", "minimum": 100, "maximum": 2000},
            hold={"type": "boolean"}
            if allow_drag
            else {"type": "boolean", "enum": [False]},
        )
        add(("input_text",), edit={"type": "string", "enum": list(EDITS)})
        add(("answer",), text={"type": "string", "minLength": 1, "maxLength": 512})
    if allowed_apps:
        add(("open_app",), app_name={"type": "string", "enum": list(allowed_apps)})
    return {"anyOf": choices}


@dataclass(frozen=True)
class Action:
    """One device action in logical pixels, or a terminal report."""

    type: str
    x: int | None = None
    y: int | None = None
    direction: str | None = None
    text: str | None = None
    app_name: str | None = None
    edit: str | None = None
    start: tuple[int, int] | None = None
    end: tuple[int, int] | None = None
    duration_ms: int | None = None
    hold: bool | None = None

    @property
    def action_type(self) -> str:
        """Native session interface for commands handled by the experimental adapter."""
        return self.type

    @property
    def terminal(self) -> bool:
        return self.type in _REPORT or self.type == "answer"

    def as_dict(self) -> dict:
        """Return the canonical history representation without unused fields."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    def to_android_world(self) -> "JSONAction | Action":
        """Convert a validated device action. Reports never reach the device."""
        if self.terminal:
            raise ValueError("Terminal reports are not device actions")
        # Keep every argument in the one-shot dispatch permit. AndroidWorld's
        # JSONAction cannot represent a path or an explicit selection edit.
        if self.type == "gesture" or self.edit is not None:
            return self
        fields = self.as_dict()
        return JSONAction(action_type=fields.pop("type"), **fields)


@runtime_checkable
class VisualBackend(InferenceBackend, Protocol):
    """Process earlier device frames paired with actions in logical pixels."""

    def infer_with_history(
        self, png: bytes, prompt: str, history: tuple[tuple[bytes, Action], ...]
    ) -> ModelOutput: ...


@dataclass(frozen=True)
class SampleResult:
    status: str
    output: ModelOutput
    action: Action | None = None
    native_score: float | None = None
    reward: float | None = None
    detail: str = ""

    @property
    def trainable(self) -> bool:
        return self.reward is not None


def parse_json(text: str) -> object:
    """Read a single JSON value, rejecting duplicated fields."""

    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("Duplicate JSON key")
        return obj

    lines = text.strip().splitlines()
    fenced = len(lines) >= 3 and lines[0] == "```json" and lines[-1] == "```"
    return json.loads(
        "\n".join(lines[1:-1]) if fenced else text, object_pairs_hook=unique
    )


def normalized_point(point: tuple[int, int], size: tuple[int, int]) -> tuple[int, int]:
    """Return a canonical 0..999 pair for a previously decoded pixel position."""
    x, y = point
    return ((x + 1) * 1000 - 1) // size[0], ((y + 1) * 1000 - 1) // size[1]


def _point(kind: str, pair: list, size: tuple[int, int], normalized: bool) -> Action:
    values = []
    for value, limit in zip(pair, size, strict=True):
        bound = 1000 if normalized else limit
        if type(value) is not int or not 0 <= value < bound:
            raise ValueError(f"Invalid {kind} coordinate")
        values.append(value * limit // 1000 if normalized else value)
    return Action(kind, *values)


def _click(data: object, size: tuple[int, int], normalized: bool) -> tuple[Action, str]:
    encoding = "click"
    if isinstance(data, dict) and set(data) == {"type", "x", "y"}:
        if data["type"] != "click":
            raise ValueError("Unsupported action type")
        data = [data["x"], data["y"]]
        encoding = "action_object"
    elif isinstance(data, list) and len(data) == 1:
        item = data[0]
        if isinstance(item, list):
            data = item
            encoding = "nested_pair"
        elif isinstance(item, dict) and set(item) == {"x", "y"}:
            data = [item["x"], item["y"]]
            encoding = "xy_object_list"
    if not (isinstance(data, list) and len(data) == 2):
        raise ValueError(
            'Expected {"type":"click","x":int,"y":int} or a supported singleton wrapper'
        )
    return _point("click", data, size, normalized), encoding


def decode_action(
    output: ModelOutput, size: tuple[int, int], *, normalized: bool
) -> tuple[Action, str]:
    """Parse only clicks for the original single-step API."""
    if len(size) != 2 or min(size) <= 0:
        raise ValueError("Invalid screen size")
    if output.finish_reason != "stop":
        raise ValueError(f"Incomplete generation: {output.finish_reason}")
    action, encoding = _click(parse_json(output.text), size, normalized)
    fenced = output.text.lstrip().startswith("```json")
    return action, ("fenced_" if fenced else "") + encoding


def normalize_action(
    data: object,
    size: tuple[int, int],
    *,
    normalized: bool,
    allowed_apps: tuple[str, ...],
    experimental_actions: bool = False,
) -> Action:
    """Validate a codec's output before it can control Android or stop a run."""
    if isinstance(data, list):
        return _click(data, size, normalized)[0]
    if not isinstance(data, dict):
        raise TypeError("Expected one action")
    kind = data.get("type")
    keys = set(data)
    if experimental_actions:
        from .interaction import EDITS, check_text

        if kind == "gesture" and keys == {
            "type",
            "start",
            "end",
            "hold",
            "duration_ms",
        }:
            duration = data["duration_ms"]
            if (
                type(duration) is not int
                or not 100 <= duration <= 2000
                or type(data["hold"]) is not bool
            ):
                raise ValueError("Invalid gesture timing")

            def point(pair):
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError("Invalid gesture endpoint")
                pos = _point(kind, pair, size, normalized)
                return pos.x, pos.y

            start, end = point(data["start"]), point(data["end"])
            if start == end:
                raise ValueError("Use click or long_press for a stationary gesture")
            return Action(
                kind, start=start, end=end, duration_ms=duration, hold=data["hold"]
            )
        if kind == "answer" and keys == {"type", "text"}:
            text = data["text"]
            if (
                not isinstance(text, str)
                or not text.strip()
                or len(text) > 512
                or not text.isprintable()
            ):
                raise ValueError("Invalid answer")
            return Action(kind, text=text)
        if kind == "input_text":
            if keys == {"type", "edit"} and data["edit"] in EDITS:
                return Action(kind, edit=data["edit"])
            check_text(data.get("text"))
    if kind in _POINT and keys == {"type", "x", "y"}:
        return _point(kind, [data["x"], data["y"]], size, normalized)
    if kind in _SIMPLE + _REPORT and keys == {"type"}:
        return Action(kind)
    if (
        kind in _DIRECTION
        and keys == {"type", "direction"}
        and data["direction"] in _DIRECTIONS
    ):
        return Action(kind, direction=data["direction"])
    if (
        kind == "open_app"
        and keys == {"type", "app_name"}
        and data["app_name"] in allowed_apps
    ):
        return Action(kind, app_name=data["app_name"])
    if kind == "input_text" and keys == {"type", "text"}:
        text = data["text"]
        # AndroidWorld strips non-ASCII and Android input expands %s to space.
        if (
            isinstance(text, str)
            and text
            and text.isascii()
            and text.isprintable()
            and "%s" not in text
        ):
            return Action(kind, text=text)
    raise ValueError("Unsupported action or arguments")


def _validate(state: "State", size: tuple[int, int]) -> None:
    if (
        state.forest is None
        or not state.forest.windows
        or state.pixels is None
        or state.pixels.ndim != 3
        or state.pixels.shape[2] != 3
        or state.ui_elements is None
        or state.pixels.shape[1::-1] != size
    ):
        raise ValueError("Invalid observation geometry or accessibility data")
    if any(
        marker in (element.text or "").lower().replace("’", "'")
        for element in state.ui_elements
        if element is not None
        for marker in ("isn't responding", "not responding", "keeps stopping")
    ):
        raise ValueError("Android application error dialog")


class ActionRejected(RuntimeError):
    """AndroidWorld rejected a parsed action before execution."""


def checked_step(
    session: AndroidWorldSession, action: Action, size: tuple[int, int]
) -> Transition:
    """Dispatch once and require a healthy observation before continuing."""
    transition = session.step(action.to_android_world())
    if transition.action_error:
        raise ActionRejected(transition.action_error)
    _validate(transition.next_observation, size)
    return transition


def execute_sample(
    session: AndroidWorldSession,
    output: ModelOutput,
    *,
    normalized: bool = False,
    confirm_miss: Callable[[Transition, Transition], bool] | None = None,
    accept_native_zero: bool = False,
) -> SampleResult:
    """Score a prepared, initially unsolved episode matching the inference frame.

    By default, zero requires independent confirmation. For single-step training,
    accept_native_zero allows a healthy miss unless a supplied confirm_miss vetoes it.
    Discard the result on external uncertainty or cleanup failure.
    """
    if output.finish_reason != "stop" or not isinstance(output.text, str):
        return SampleResult("inference_error", output, detail=str(output.finish_reason))
    action = None
    stage = "precheck"
    try:
        size = tuple(session.env.logical_screen_size)
        state = session.reset()
        if len(size) != 2 or min(size) <= 0 or session.evaluate() != 0:
            raise ValueError("Invalid screen or initial score")
        _validate(state, size)
        try:
            action, _ = decode_action(output, size, normalized=normalized)
        except ValueError as exc:
            return SampleResult("model_format_error", output, detail=str(exc))
        validate_dispatch_state(session, size, expected=state, action=action)
        stage = "click"
        click = checked_step(session, action, size)
        stage = "wait"
        settled = checked_step(session, Action("wait"), size)
        stage = "evaluate"
        score = session.evaluate()
        stage = "confirm"
        if score == 0:
            if confirm_miss is not None:
                accept_native_zero = confirm_miss(click, settled) is True
            if not accept_native_zero:
                return SampleResult("unverified_action_outcome", output, action, score)
        return SampleResult("scored", output, action, score, score)
    except ActionRejected as exc:
        return SampleResult("execution_error", output, action, detail=f"{stage}: {exc}")
    except (OSError, RuntimeError, ValueError) as exc:
        return SampleResult(
            "environment_error", output, action, detail=f"{stage}: {exc}"
        )


class StaleObservation(ValueError):
    """The model has not acted yet, but its source frame is obsolete."""


class ControlMismatch(StaleObservation):
    """The accessible controls differ within the same context."""


class PassiveControlDrift(ControlMismatch):
    """Discard this decision. Only a fresh episode may replace it."""


class PixelMismatch(StaleObservation):
    """Only pixels differed during all pre-dispatch checks."""


def same_windows(left: "State", right: "State") -> bool:
    return [w.id for w in left.forest.windows] == [w.id for w in right.forest.windows]


def same_observation(left: "State", right: "State") -> bool:
    """Require agreement of both the visible image and accessible controls."""
    return left.ui_elements == right.ui_elements and np.array_equal(
        left.pixels, right.pixels
    )


def _live_state(session: AndroidWorldSession, size: tuple[int, int]) -> "State":
    """Read without replacing the cached frame that produced the decision."""
    import time

    begin = time.perf_counter()
    current_size = tuple(session.env.logical_screen_size)
    if current_size != size:
        raise ValueError("Screen size changed before dispatch")
    try:
        state = session.env.get_state(wait_to_stabilize=False)
    except (SimulatorError, grpc.RpcError) as exc:
        raise RuntimeError(
            f"Live Android observation failed ({type(exc).__name__}): {exc}"
        ) from exc
    _validate(state, current_size)
    if hasattr(type(session), "capture_state"):
        session.capture_state(state, begin, "pre_dispatch")
    return state


def validate_dispatch_state(
    session: AndroidWorldSession,
    size: tuple[int, int],
    *,
    expected: "State | None" = None,
    action: Action | None = None,
    pixel_rechecks: int = 4,
) -> tuple["State", int]:
    """Return the live pre-dispatch frame and number of extra reads.

    On a pixel-only mismatch, require two consecutive exact matches with the
    original frame. Only Home is independent of content inside the same windows.
    """
    if type(pixel_rechecks) is not int or pixel_rechecks < 0:
        raise ValueError("Expected a nonnegative pixel recheck budget")
    matched = False
    for check in range(pixel_rechecks + 1):
        if check:
            sleep(0.25)
        state = _live_state(session, size)
        if expected is None:
            return state, check
        if not same_windows(state, expected):
            raise StaleObservation("Observation changed during inference: windows")
        if action is not None and hasattr(type(session), "validate_target"):
            session.validate_target(expected, state, action)
        elif action is not None and action.type == "navigate_home":
            return state, check
        if action is not None and action.type in _POINT:
            original = resolve_click(expected.forest, action.x, action.y)
            if original is None or original != resolve_click(
                state.forest, action.x, action.y
            ):
                raise StaleObservation("Unresolved or changed touch target")
        if state.ui_elements != expected.ui_elements:
            # Classify only the first read. Never ignore a prior pixel conflict.
            if not check and action is not None and action.type == "click":
                from .regional import tap_region

                region = tap_region(expected.forest, [state.forest], action, size)
                if (
                    region
                    and region.passive
                    and region.compare(expected.pixels, state.pixels)
                    in ("same", "passive")
                ):
                    raise PassiveControlDrift("Passive system label changed before tap")
            raise ControlMismatch("Observation changed during inference: controls")
        same_pixels = (
            session.video.same_pixels(state.pixels, expected.pixels)
            if getattr(session, "structured_editor", False)
            else np.array_equal(state.pixels, expected.pixels)
        )
        if same_pixels and (not check or matched):
            return state, check
        matched = same_pixels
    raise PixelMismatch(
        "Observation changed during inference: pixels did not stabilize on the original frame"
    )
