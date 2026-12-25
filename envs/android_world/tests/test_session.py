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

"""Offline SystemWifiTurnOn scenarios with a simplified Android settings UI."""

from types import SimpleNamespace

import numpy as np
import pytest
from android_world.env.json_action import JSONAction
from android_world_adapter import AndroidWorldSession, SessionFailure


class WifiDevice:
    def __init__(self):
        self.wifi = True
        self.screen = "Home"
        self.closed = False
        self.pointer_visible = True
        self.controller = self
        self.logical_screen_size = (100, 100)
        self.target = "Wi-Fi"
        self.taps = []
        self.fail = False
        self.empty = False
        self.ignore_disable = False
        self.wifi_output = None

    def hide_automation_ui(self):
        self.pointer_visible = False

    def reset(self, go_home):
        if go_home:
            self.screen = "Home"
        return self.get_state()

    def get_state(self, wait_to_stabilize=False):
        # Synthetic RGB marker for the switch, not an emulator screenshot.
        pixels = np.zeros((8, 16, 3), dtype=np.uint8)
        if self.screen == "Internet" and self.wifi:
            pixels[:, 8:, 1] = 255
        from android_env.proto.a11y.android_accessibility_forest_pb2 import (
            AndroidAccessibilityForest,
        )

        forest = AndroidAccessibilityForest()
        window = forest.windows.add(id=1)
        window.bounds_in_screen.right = pixels.shape[1]
        window.bounds_in_screen.bottom = pixels.shape[0]
        switch = window.tree.nodes.add(
            text=self.target,
            is_visible_to_user=True,
            is_enabled=True,
            is_clickable=True,
        )
        switch.bounds_in_screen.CopyFrom(window.bounds_in_screen)
        center = (10, 20) if self.target == "Wi-Fi" else (80, 90)
        element = SimpleNamespace(
            text=f"{self.target} {self.wifi}",
            bbox_pixels=SimpleNamespace(center=center),
        )
        return SimpleNamespace(
            pixels=pixels,
            forest=forest,
            ui_elements=[element],
        )

    def execute_action(self, action):
        if action.action_type == "wait":
            return
        from android_world.env import actuation

        actuation.execute_adb_action(
            action, self.get_state().ui_elements, self.logical_screen_size, self
        )

    def execute_adb_call(self, adb_call):
        from android_env.proto.adb_pb2 import AdbResponse

        if adb_call.HasField("tap"):
            self.taps.append((adb_call.tap.x, adb_call.tap.y))
            if not self.fail:
                self.wifi = not self.wifi
        if (
            "wifi" in adb_call.generic.args
            and "disable" in adb_call.generic.args
            and not self.ignore_disable
            and not self.fail
        ):
            self.wifi = False
        response = AdbResponse(
            status=AdbResponse.INTERNAL_ERROR if self.fail else AdbResponse.OK
        )

        if (
            list(adb_call.generic.args)
            == ["shell", "settings", "get", "global", "wifi_on"]
            and not self.empty
        ):
            response.generic.output = b"1" if self.wifi else b"0"
            if self.wifi_output is not None:
                response.generic.output = self.wifi_output
        return response

    def close(self):
        self.closed = True


class WifiTask:
    start_on_home_screen = True

    def initialize_task(self, env):
        env.wifi = False
        # Start the offline replay on the switch screen for a short trace.
        env.screen = "Internet"

    def is_successful(self, env):
        return float(env.wifi)

    def tear_down(self, env):
        env.screen = "Home"


def test_wifi_turn_on():
    device = WifiDevice()
    with AndroidWorldSession(device, WifiTask()) as session:
        initial = session.reset()
        assert not device.pointer_visible
        assert initial.ui_elements[0].text == "Wi-Fi False"
        wait = session.step(SimpleNamespace(action_type="wait"))
        assert wait.observation is initial
        np.testing.assert_array_equal(initial.pixels, wait.next_observation.pixels)
        assert session.evaluate() == 0.0
        click = session.step(JSONAction(action_type="click", index=0))
        score = session.evaluate()
        assert click.observation is wait.next_observation
        assert click.next_observation.ui_elements[0].text == "Wi-Fi True"
        assert not np.array_equal(initial.pixels, click.next_observation.pixels)
        assert score == 1.0
    assert device.closed and device.screen == "Home"


def test_stale_click_can_be_corrected():
    with AndroidWorldSession(WifiDevice(), WifiTask()) as session:
        device = session.env
        session.reset()
        device.target = "Other"
        click = JSONAction(action_type="click", index=0)
        rejected = session.step(click)
        assert rejected.action_error and not device.taps
        assert rejected.next_observation.ui_elements[0].text == "Other False"
        device.target = "Wi-Fi"
        session.step(JSONAction(action_type="wait"))
        session.step(click)
        assert device.taps == [(10, 20)]
        assert session.evaluate() == 1.0


def test_connection_lost_after_click(monkeypatch):
    device = WifiDevice()
    with AndroidWorldSession(device, WifiTask()) as session:
        session.reset()

        def disconnected(wait_to_stabilize):
            if device.taps:
                raise ConnectionError("Device offline")
            return WifiDevice.get_state(device)

        monkeypatch.setattr(device, "get_state", disconnected)
        with pytest.raises(SessionFailure) as failure:
            session.step(JSONAction(action_type="click", index=0))
        assert isinstance(failure.value.__cause__, ConnectionError)
        assert device.wifi
        with pytest.raises(SessionFailure):
            session.evaluate()
    assert device.closed


def test_cleanup_preserves_original_failure(monkeypatch):
    device = WifiDevice()
    task = WifiTask()

    def disconnect(env):
        raise ConnectionError("offline during cleanup")

    def invalid(action):
        raise ValueError("dispatch failed")

    monkeypatch.setattr(device, "execute_action", invalid)
    monkeypatch.setattr(task, "tear_down", disconnect)
    with (
        pytest.raises(SessionFailure, match="step failed") as error,
        AndroidWorldSession(device, task) as session,
    ):
        session.reset()
        session.step(JSONAction(action_type="wait"))
    assert isinstance(error.value.__cause__, ValueError)
    assert "offline during cleanup" in str(error.value.__notes__)
    assert device.closed
    session.close()


def test_bad_initial_observation_closes_device(monkeypatch):
    device = WifiDevice()
    monkeypatch.setattr(device, "get_state", lambda **kw: SimpleNamespace(pixels=None))
    with (
        pytest.raises(SessionFailure, match="reset failed"),
        AndroidWorldSession(device, WifiTask()) as session,
    ):
        session.reset()
    assert device.closed


def test_upstream_action_round_trip():
    with AndroidWorldSession(WifiDevice(), WifiTask()) as session:
        initial = session.reset()
        click = JSONAction(action_type="click", index="0")
        transition = session.step(click)
        assert transition.observation is initial
        assert transition.action.index == 0
        assert session.evaluate() == 1
        with pytest.raises(ValueError):
            JSONAction(action_type="click", index=0, x=1, y=2)


@pytest.mark.parametrize("kind", ["input_text", "scroll", "swipe"])
def test_missing_argument(kind):
    with AndroidWorldSession(WifiDevice(), WifiTask()) as session:
        session.reset()
        assert session.step(JSONAction(action_type=kind)).action_error
        assert session.step(JSONAction(action_type="wait")).action_error is None


def test_scroll_zero_does_not_dispatch():
    class Device(WifiDevice):
        def execute_adb_call(self, adb_call):
            pytest.fail(f"Unexpected gesture: {adb_call}")

    with AndroidWorldSession(Device(), WifiTask()) as session:
        session.reset()
        result = session.step(
            JSONAction(action_type="scroll", index=0, direction="down")
        )
        assert "index=0" in result.action_error
        assert session.evaluate() == 0.0


@pytest.mark.parametrize(
    "phase",
    ["reset", "step", "evaluation", "empty", "normal", "ignored", "null", "airplane"],
)
def test_native_wifi_adb_results(phase):
    from android_world.task_evals.single.system import SystemWifiTurnOn

    class Task(SystemWifiTurnOn):
        def initialize_device_time(self, env):
            pass

        def _initialize_apps(self, env):
            pass

    device = WifiDevice()
    with AndroidWorldSession(device, Task(Task.generate_random_params())) as session:
        if phase == "airplane":
            device.wifi_output = b"3\n"
            session.reset()
            assert session.evaluate() == 0.0
            assert not session.failed
            return
        if phase in ("ignored", "null"):
            device.ignore_disable = phase == "ignored"
            if not device.ignore_disable:
                session.reset()
                device.wifi_output = b"null\n"
            with pytest.raises(SessionFailure) as error:
                if device.ignore_disable:
                    session.reset()
                else:
                    session.evaluate()
            assert "Wi-Fi" in str(error.value.__cause__)
            assert session.failed
            return
        if phase != "reset":
            session.reset()
            assert session.evaluate() == 0.0
            if phase == "normal":
                session.step(JSONAction(action_type="click", index=0))
                assert session.evaluate() == 1.0
                return
        device.empty = phase == "empty"
        device.fail = not device.empty
        with pytest.raises(SessionFailure) as failure:
            if phase == "reset":
                session.reset()
            elif phase == "step":
                session.step(JSONAction(action_type="click", index=0))
            else:
                session.evaluate()
        expected = "Empty settings response" if device.empty else "ADB command failed"
        assert expected in str(failure.value.__cause__)
        assert session.failed
        assert device.taps == ([(10, 20)] if phase == "step" else [])


@pytest.mark.parametrize("missing", [True, False])
def test_missing_forest(monkeypatch, missing):
    device = WifiDevice()
    state = device.get_state()
    state.forest.Clear()
    if missing:
        state.forest = None
    monkeypatch.setattr(device, "get_state", lambda **kw: state)
    with (
        AndroidWorldSession(device, WifiTask()) as session,
        pytest.raises(SessionFailure, match="reset failed"),
    ):
        session.reset()
