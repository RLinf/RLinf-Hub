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

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from android_world.env.interface import AsyncEnv, State
    from android_world.env.json_action import JSONAction
    from android_world.task_evals.task_eval import TaskEval


_CLICK_ERRORS = (
    "Invalid element index:",
    "Bbox is not present on element.",
    "Invalid click action:",
)


class SessionFailure(RuntimeError):
    """Discard this episode and its rollout group, including earlier steps."""


@dataclass(frozen=True)
class Transition:
    """One decision with both AndroidWorld observations."""

    observation: "State"
    action: "JSONAction"
    next_observation: "State"
    action_error: str | None = None


class AndroidWorldSession:
    """Own one AsyncEnv and one TaskEval for a single episode."""

    def __init__(
        self, env: "AsyncEnv", task: "TaskEval", *, wait_to_stabilize: bool = True
    ):
        self.env = env
        self.task = task
        self.wait_to_stabilize = wait_to_stabilize
        self._state = None
        self._started = False
        self._closed = False
        self.failed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            self.close()
        except SessionFailure as cleanup:
            if exc is None:
                raise
            exc.add_note(f"AndroidWorld cleanup failed: {cleanup.__cause__}")

    def _step_call(self, execute, call, check):
        response = execute(call)
        check(response)
        return response

    @contextmanager
    def _operation(self, name: str, *, requires_reset: bool = True) -> Iterator[None]:
        if self.failed:
            raise SessionFailure("Discard the failed session and its group")
        if self._closed:
            raise RuntimeError("Session closed")
        if requires_reset and self._state is None:
            raise RuntimeError("Call reset first")
        try:
            controller = self.env.controller
            # The upstream action/task helpers sometimes discard failed responses.
            from android_world.env import adb_utils

            execute = controller.execute_adb_call

            def checked(adb_call):
                # AndroidWorld allows only five seconds for a cold app launch.
                # Wait for the original request instead of repeating it.
                if name == "step" and adb_call.HasField("start_activity"):
                    adb_call.timeout_sec = max(adb_call.timeout_sec, 30)
                if name == "step":
                    response = self._step_call(execute, adb_call, adb_utils.check_ok)
                else:
                    response = execute(adb_call)
                    adb_utils.check_ok(response)
                args = adb_call.generic.args
                if (
                    list(args[:3]) == ["shell", "settings", "get"]
                    and not response.generic.output.strip()
                ):
                    raise RuntimeError("Empty settings response")
                if list(args) == [
                    "shell",
                    "settings",
                    "get",
                    "global",
                    "wifi_on",
                ] and response.generic.output.strip() not in (b"0", b"1", b"2", b"3"):
                    raise RuntimeError("Invalid Wi-Fi state")
                return response

            inherited = "execute_adb_call" not in vars(controller)
            controller.execute_adb_call = checked
            try:
                yield
            finally:
                if inherited:
                    del controller.execute_adb_call
                else:
                    controller.execute_adb_call = execute
        except Exception as error:
            self.failed = True
            raise SessionFailure(f"AndroidWorld {name} failed") from error

    def _observe(self) -> "State":
        state = self.env.get_state(wait_to_stabilize=self.wait_to_stabilize)
        pixels = state.pixels
        if (
            pixels is None
            or pixels.ndim != 3
            or pixels.shape[2] != 3
            or not pixels.size
            or state.ui_elements is None
        ):
            raise ValueError("Expected nonempty RGB screenshot and UI elements")
        if state.forest is None or not state.forest.windows:
            raise ValueError("Missing accessibility forest windows")
        return state

    def _initialize_task(self):
        self.task.initialize_task(self.env)

    def reset(self, *, require_fresh: bool = False) -> "State":
        """Initialize once. Optionally reject a previously started episode."""
        if require_fresh and self._started:
            raise RuntimeError("Sampling requires a fresh session")
        with self._operation("reset", requires_reset=False):
            if not self._started:
                self.env.reset(go_home=self.task.start_on_home_screen)
                self._started = True
                self.env.hide_automation_ui()
                from android_world.task_evals.single.system import SystemWifiTurnOn

                self._initialize_task()
                if isinstance(self.task, SystemWifiTurnOn) and self.task.is_successful(
                    self.env
                ):
                    raise RuntimeError("Wi-Fi still enabled after initialization")
                self._state = self._observe()
            return self._state

    def refresh(self) -> "State":
        """Refresh the cached observation without executing a device action."""
        with self._operation("observation"):
            self._state = self._observe()
            return self._state

    def _execute_action(self, action: "JSONAction") -> None:
        self.env.execute_action(action)

    def step(self, action: "JSONAction") -> Transition:
        """Execute one parsed action and retain even identical frames."""
        with self._operation("step"):
            before = self._state
            action_error = None
            try:
                kind = action.action_type
                index = getattr(action, "index", None)
                edit = getattr(action, "edit", None)
                if kind == "gesture" or edit is not None:
                    adapter = getattr(self, "interaction", None)
                    if not adapter or (edit is not None and edit not in adapter.EDITS):
                        raise ValueError("Experimental device action is disabled")
                if kind == "input_text" and not action.text and edit is None:
                    action_error = "Missing text"
                elif kind in ("scroll", "swipe") and not action.direction:
                    action_error = "Missing direction"
                elif kind == "scroll" and index == 0:
                    # Upstream treats zero as an unscoped full-screen scroll.
                    action_error = "Unsupported scroll index=0"
                elif index is not None and kind in (
                    "click",
                    "double_tap",
                    "long_press",
                    "input_text",
                    "scroll",
                ):
                    current = self._observe()
                    elements = current.ui_elements
                    if not 0 <= index < min(len(elements), len(before.ui_elements)) or (
                        elements[index] != before.ui_elements[index]
                        or elements[index] is None
                        or elements[index].bbox_pixels is None
                    ):
                        self._state = current
                        return Transition(
                            before, action, current, "Stale element index"
                        )
                    from android_world.env import actuation

                    actuation.execute_adb_action(
                        action,
                        elements,
                        self.env.logical_screen_size,
                        self.env.controller,
                    )
                else:
                    self._execute_action(action)
            except ValueError as error:
                # AndroidWorld resolves click indices against a fresh UI tree.
                # Only these pre-dispatch rejections are safe to recover from.
                click = action.action_type in ("click", "double_tap", "long_press")
                if not click or not str(error).startswith(_CLICK_ERRORS):
                    raise
                action_error = str(error)
            self._state = self._observe()
            return Transition(before, action, self._state, action_error)

    def evaluate(self) -> float:
        """Return the upstream score, including partial credit."""
        with self._operation("evaluation"):
            score = float(self.task.is_successful(self.env))
            if not 0 <= score <= 1:
                raise ValueError(f"Invalid task score {score}")
            return score

    def close(self) -> None:
        """Attempt both cleanup operations once, even after a failed step."""
        if self._closed:
            return
        self._closed = True
        try:
            try:
                if self._started:
                    self.task.tear_down(self.env)
            finally:
                self.env.close()
        except Exception as error:
            self.failed = True
            raise SessionFailure("AndroidWorld cleanup failed") from error
