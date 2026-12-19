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

"""Model independent single step output normalization and Android execution."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import grpc
from android_env.components.errors import SimulatorError
from android_world.env.json_action import JSONAction

from android_world_adapter import AndroidWorldSession, Transition


@dataclass(frozen=True)
class ModelOutput:
    """Normalized transport response shared by model backend adapters."""

    text: str
    finish_reason: str | None = "stop"
    request_id: str | None = None


class InferenceBackend(Protocol):
    """Any model provider that accepts an image and prompt and returns text."""

    def __call__(self, png: bytes, prompt: str) -> ModelOutput: ...


@dataclass(frozen=True)
class Action:
    """Provider independent Android action in logical pixel coordinates."""

    type: str
    x: int
    y: int

    def to_android_world(self) -> JSONAction:
        if self.type != "click":
            raise ValueError(f"Unsupported action type: {self.type}")
        return JSONAction(action_type="click", x=self.x, y=self.y)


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


def _parse_pair(data: list, size: tuple[int, int], *, normalized: bool) -> Action:
    if len(data) != 2:
        raise ValueError("Expected exactly two coordinates")
    values = []
    for value, limit in zip(data, size, strict=True):
        bound = 1000 if normalized else limit
        if type(value) is not int or not 0 <= value < bound:
            raise ValueError("Invalid click coordinate")
        values.append(value * limit // 1000 if normalized else value)
    return Action("click", *values)


def decode_action(
    output: ModelOutput, size: tuple[int, int], *, normalized: bool
) -> tuple[Action, str]:
    """Parse the shared click schema and unambiguous singleton legacy wrappers."""
    if len(size) != 2 or min(size) <= 0:
        raise ValueError("Invalid screen size")
    if output.finish_reason != "stop":
        raise ValueError(f"Incomplete generation: {output.finish_reason}")

    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("Duplicate JSON key")
        return obj

    raw = output.text
    lines = raw.strip().splitlines()
    fenced = len(lines) >= 3 and lines[0] == "```json" and lines[-1] == "```"
    data = json.loads(
        "\n".join(lines[1:-1]) if fenced else raw, object_pairs_hook=unique
    )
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
    parsed = _parse_pair(data, size, normalized=normalized)
    return parsed, ("fenced_" if fenced else "") + encoding


def _validate(state, size):
    if (
        state.forest is None
        or not state.forest.ByteSize()
        or state.pixels is None
        or state.pixels.ndim != 3
        or state.pixels.shape[2] != 3
        or state.ui_elements is None
        or state.pixels.shape[1::-1] != size
        or any(
            marker in (element.text or "").lower().replace("’", "'")
            for element in state.ui_elements
            if element is not None
            for marker in ("isn't responding", "not responding", "keeps stopping")
        )
    ):
        raise ValueError("Invalid observation or application error dialog")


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
        validate_dispatch_state(session, size)
        stage = "click"
        click = session.step(action.to_android_world())
        if click.action_error:
            return SampleResult(
                "execution_error", output, action, detail=f"click: {click.action_error}"
            )
        _validate(click.next_observation, size)
        stage = "wait"
        settled = session.step(JSONAction(action_type="wait"))
        if settled.action_error:
            return SampleResult(
                "execution_error",
                output,
                action,
                detail=f"wait: {settled.action_error}",
            )
        _validate(settled.next_observation, size)
        stage = "evaluate"
        score = session.evaluate()
        stage = "confirm"
        if score == 0:
            if confirm_miss is not None:
                accept_native_zero = confirm_miss(click, settled) is True
            if not accept_native_zero:
                return SampleResult("unverified_action_outcome", output, action, score)
        return SampleResult("scored", output, action, score, score)
    except (OSError, RuntimeError, ValueError) as exc:
        return SampleResult(
            "environment_error", output, action, detail=f"{stage}: {exc}"
        )


def validate_dispatch_state(
    session: AndroidWorldSession, size: tuple[int, int]
) -> None:
    """Read and validate the live UI immediately before a pixel click."""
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
