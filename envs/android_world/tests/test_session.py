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
from android_world_adapter import AndroidWorldSession, SessionFailure


class WifiDevice:
    def __init__(self):
        self.wifi = True
        self.screen = "Home"
        self.banner = False
        self.closed = False
        self.reads = 0

    def reset(self, go_home):
        if go_home:
            self.screen = "Home"
        return self.get_state()

    def get_state(self, wait_to_stabilize=False):
        self.reads += 1
        # Synthetic RGB marker for the switch, not an emulator screenshot.
        pixels = np.zeros((8, 16, 3), dtype=np.uint8)
        if self.screen == "Internet" and self.wifi:
            pixels[:, 8:, 1] = 255
        ui = {"Home": ["Settings"], "Internet": [f"Wi-Fi {self.wifi}"]}
        return SimpleNamespace(
            pixels=pixels,
            ui_elements=(["Notification"] if self.banner else []) + ui[self.screen],
        )

    def execute_action(self, action):
        if action.action_type == "wait":
            return
        if action.action_type != "click":
            raise ValueError("Unsupported action")
        if action.index != 0:
            raise ValueError(
                f"Invalid element index: {action.index}, must be between 0 and 0."
            )
        if self.screen == "Internet":
            self.wifi = not self.wifi
        else:
            raise ValueError("Expected Internet settings")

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
        assert initial.ui_elements == ["Wi-Fi False"]
        reads = device.reads
        wait = session.step(SimpleNamespace(action_type="wait"))
        assert wait.observation is initial
        np.testing.assert_array_equal(initial.pixels, wait.next_observation.pixels)
        assert session.evaluate() == 0.0
        click = session.step(SimpleNamespace(action_type="click", index=0))
        score = session.evaluate()
        assert click.observation is wait.next_observation
        assert click.next_observation.ui_elements == ["Wi-Fi True"]
        assert not np.array_equal(initial.pixels, click.next_observation.pixels)
        assert device.reads - reads == 2
        assert score == 1.0
    assert device.closed and device.screen == "Home"


def test_stale_click_can_be_corrected():
    with AndroidWorldSession(WifiDevice(), WifiTask()) as session:
        device = session.env
        device.banner = True
        initial = session.reset()
        assert initial.ui_elements[1] == "Wi-Fi False"
        device.banner = False
        rejected = session.step(SimpleNamespace(action_type="click", index=1))
        assert rejected.action_error and rejected.next_observation.ui_elements == [
            "Wi-Fi False"
        ]
        session.step(SimpleNamespace(action_type="click", index=0))
        assert session.evaluate() == 1.0


def test_connection_lost_after_click(monkeypatch):
    device = WifiDevice()
    with AndroidWorldSession(device, WifiTask()) as session:
        session.reset()

        def disconnected(wait_to_stabilize):
            raise ConnectionError("Device offline")

        monkeypatch.setattr(device, "get_state", disconnected)
        with pytest.raises(SessionFailure) as failure:
            session.step(SimpleNamespace(action_type="click", index=0))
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

    monkeypatch.setattr(task, "tear_down", disconnect)
    with (
        pytest.raises(SessionFailure, match="step failed") as error,
        AndroidWorldSession(device, task) as session,
    ):
        session.reset()
        session.step(SimpleNamespace(action_type="invalid"))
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
    action = pytest.importorskip("android_world.env.json_action").JSONAction
    with AndroidWorldSession(WifiDevice(), WifiTask()) as session:
        initial = session.reset()
        click = action(action_type="click", index="0")
        transition = session.step(click)
        assert transition.observation is initial
        assert transition.action.index == 0
        assert session.evaluate() == 1
        with pytest.raises(ValueError):
            action(action_type="click", index=0, x=1, y=2)
