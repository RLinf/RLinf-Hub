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
) -> dict:
    """Constrain JSON syntax and arguments, never the choice of a target."""

    choices = []

    def add(kinds: tuple[str, ...], **fields: dict) -> None:
        if verified_only:
            kinds = tuple(kind for kind in kinds if kind in VERIFIED_ACTIONS)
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
    add(("input_text",), text={"type": "string", "pattern": "^[ -~]+$"})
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

    @property
    def terminal(self) -> bool:
        return self.type in _REPORT

    def as_dict(self) -> dict:
        """Return the canonical history representation without unused fields."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    def to_android_world(self) -> JSONAction:
        """Convert a validated device action. Reports never reach the device."""
        if self.terminal:
            raise ValueError("Terminal reports are not device actions")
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
) -> Action:
    """Validate a codec's output before it can control Android or stop a run."""
    if isinstance(data, list):
        return _click(data, size, normalized)[0]
    if not isinstance(data, dict):
        raise TypeError("Expected one action")
    kind = data.get("type")
    keys = set(data)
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
        validate_dispatch_state(session, size, expected=state)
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

    begin = time.monotonic()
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
        if state.ui_elements != expected.ui_elements:
            raise ControlMismatch("Observation changed during inference: controls")
        same_pixels = np.array_equal(state.pixels, expected.pixels)
        if same_pixels and (not check or matched):
            return state, check
        matched = same_pixels
    raise PixelMismatch(
        "Observation changed during inference: pixels did not stabilize on the original frame"
    )
