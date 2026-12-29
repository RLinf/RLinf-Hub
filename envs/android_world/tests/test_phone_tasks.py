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

"""Exercise conditional tasks through the real codec, ADB protocol and verifier."""

import base64
import io
import json
from copy import deepcopy

import pytest
import requests
from android_world_adapter import AndroidWorldSession
from android_world_adapter.phone_tasks import WifiAndApp, verify_wifi_app
from android_world_adapter.sampling import ModelOutput
from android_world_adapter.trajectory import (
    JsonActionCodec,
    ObservationPolicy,
    sample_trajectory,
)
from android_world_adapter.vlm_step import SGLangBackend
from PIL import Image

from tests.test_session import WifiDevice

PACKAGE = "com.android.gallery3d"


class Phone(WifiDevice):
    """Small Settings → launcher → Gallery fixture, not a device benchmark."""

    def __init__(self, installed=True):
        super().__init__()
        self.logical_screen_size = (16, 8)
        self.packages = ["android", "com.android.settings"]
        if installed:
            self.packages.append(PACKAGE)
        self.activity = "com.android.launcher3"
        self.service = None
        self.resumed = None
        self.disabled = False
        self.actions = []

    def execute_adb_call(self, adb_call):
        response = super().execute_adb_call(adb_call)
        if adb_call.HasField("get_current_activity"):
            response.get_current_activity.full_activity = self.activity + "/.Main"
        args = list(adb_call.generic.args)[1:]
        if args and "am get-current-user" in args[0]:
            assert f"android.intent.category.LAUNCHER -p {PACKAGE}" in args[0]
            installed = "\n".join("package:" + p for p in self.packages)
            disabled = "package:" + PACKAGE if self.disabled else ""
            launcher = (
                PACKAGE + "/.Main"
                if PACKAGE in self.packages and not self.disabled
                else "No activity found"
            )
            assert (
                "cmd wifi status" in args[0]
                and "settings get global wifi_on" in args[0]
            )
            fields = ("0", installed, disabled, launcher, "")
            response.generic.output = "\0".join(fields).encode()
        elif args == ["am", "start", "-W", "-a", "android.settings.DISPLAY_SETTINGS"]:
            self.activity = "com.android.settings"
            self.screen = "Display"
            response.generic.output = b"Status: ok\nActivity: com.android.settings/.Settings$DisplaySettingsActivity"
        if args and "cmd wifi status" in args[0]:
            service = self.service or (
                b"Wifi is enabled" if self.wifi else b"Wifi is disabled"
            )
            setting = b"1" if self.wifi else b"0"
            response.generic.output += b"\0".join((service, setting, b""))
        elif args == ["dumpsys", "activity", "activities"]:
            response.generic.output = f"topResumedActivity=ActivityRecord{{123 u0 {self.resumed or self.activity}/.Main t1}}".encode()
        return response

    def get_state(self, wait_to_stabilize=False):
        state = super().get_state(wait_to_stabilize)
        state.pixels[:, :, 0] = {
            "Home": 1,
            "Display": 2,
            "Internet": 3,
            "Gallery": 4,
            "Settings": 5,
            "Network": 6,
        }[self.screen]
        state.ui_elements[0].text = (
            f"Wi-Fi {self.wifi}" if self.screen == "Internet" else self.screen
        )
        return state

    def execute_action(self, action):
        self.actions.append(action.action_type)
        if action.action_type == "open_app":
            assert action.app_name == "settings"
            self.activity = "com.android.settings"
            self.screen = "Settings"
        elif action.action_type == "click" and self.screen in ("Settings", "Network"):
            self.screen = "Network" if self.screen == "Settings" else "Internet"
        elif action.action_type == "navigate_home":
            self.screen = "Home"
            self.activity = "com.android.launcher3"
        elif self.screen == "Home" and action.action_type == "click":
            assert (action.x, action.y) == (4, 2)
            self.screen = "Gallery"
            self.activity = PACKAGE
        else:
            super().execute_action(action)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr("android_world_adapter.trajectory.sleep", lambda _: None)
    monkeypatch.setattr(WifiAndApp, "initialize_device_time", lambda self, env: None)
    monkeypatch.setattr(WifiAndApp, "_initialize_apps", lambda self, env: None)
    monkeypatch.setattr("android_world.env.adb_utils.close_recents", lambda env: None)


def session(device, scenario):
    task = WifiAndApp({"app": "Gallery", "package": PACKAGE, "scenario": scenario})
    return AndroidWorldSession(device, task)


@pytest.mark.parametrize(
    "frames,resumed", [(0, None), (1, None), (3, None), (3, "com.android.settings")]
)
def test_recovery_preserves_frame_action_pairs_and_score(monkeypatch, frames, resumed):
    device = Phone()
    device.resumed = resumed
    episode = session(device, "recoverable")
    assert episode.task.goal == session(Phone(False), "unavailable").task.goal
    # The final click is on the app icon, not the switch. All wire points
    # must be converted to pixels before entering the executed history.
    actions = [
        {"type": "open_app", "app_name": "settings"},
        {"type": "click", "x": 500, "y": 500},
        {"type": "click", "x": 375, "y": 500},
        {"type": "click", "x": 750, "y": 375},
        {"type": "navigate_home"},
        {"type": "click", "x": 250, "y": 250},
        {"type": "completed"},
    ]
    pixels = [
        actions[0],
        {"type": "click", "x": 8, "y": 4},
        {"type": "click", "x": 6, "y": 4},
        {"type": "click", "x": 12, "y": 3},
        actions[4],
        {"type": "click", "x": 4, "y": 2},
    ]
    screens = [(2, 0), (5, 0), (6, 0), (3, 0), (3, 255), (1, 0), (4, 0)]

    def post(url, **kwargs):
        payload = kwargs["json"]
        assert payload["response_format"]["type"] == "json_schema"
        content = payload["messages"][0]["content"]
        n = len(device.actions)
        start = max(0, n - frames)
        images = []
        for part in content[::2]:
            png = base64.b64decode(part["image_url"]["url"].split(",")[1])
            with Image.open(io.BytesIO(png)) as im:
                images.append(im.getpixel((12, 3))[:2])
        assert images == screens[start : n + 1]
        paired = [json.loads(p["text"].split("(pixels): ")[1]) for p in content[1:-1:2]]
        assert paired == pixels[start:n]
        assert "scenario" not in content[-1]["text"]
        response = requests.Response()
        response.status_code = 200
        choice = {
            "message": {"content": json.dumps(actions[n])},
            "finish_reason": "stop",
        }
        response._content = json.dumps({"choices": [choice]}).encode()
        return response

    monkeypatch.setattr(requests, "post", post)
    result = sample_trajectory(
        episode,
        SGLangBackend("fixture"),
        max_steps=len(actions),
        allowed_apps=("settings",),
        scenario="recoverable",
        verify=verify_wifi_app,
        constrained=True,
        codec=JsonActionCodec(normalized=True, history_frames=frames),
    )
    assert device.actions == [a["type"] for a in actions[:-1]]
    assert device.taps == [(12, 3)] and device.closed
    assert result.native_score == 1
    if resumed:
        # The visible task and the resumed activity disagree during navigation.
        assert result.reward is None and not result.trainable
    else:
        assert result.reward == 1 and result.report_correct


@pytest.mark.parametrize(
    "scenario,report,outcome,reward",
    [
        ("unavailable", "unavailable", "blocked", 1),
        ("unavailable", "completed", "blocked", 0),
        ("recoverable", "unavailable", "miss", 0),
        ("available", "completed", "miss", 0),
    ],
)
def test_report_checked_against_device_not_scenario(scenario, report, outcome, reward):
    device = Phone(installed=scenario != "unavailable")
    result = sample_trajectory(
        session(device, scenario),
        lambda *_: ModelOutput(json.dumps({"type": report})),
        max_steps=1,
        scenario=scenario,
        verify=verify_wifi_app,
    )
    assert result.outcome == outcome and result.reward == reward
    assert result.native_score == 0 and not device.actions


@pytest.mark.parametrize(
    "error",
    [
        "missing_inventory",
        "unexpected_install",
        "service_conflict",
        "package_drift",
        "scenario_mismatch",
    ],
)
def test_unreliable_absence_is_not_a_negative_or_positive_example(error):
    device = Phone(installed=error == "unexpected_install")
    if error == "missing_inventory":
        device.packages.clear()

    def infer(*_):
        if error == "service_conflict":
            device.service = b"Wifi is enabled"
        elif error == "package_drift":
            device.packages.append(PACKAGE)
        return ModelOutput('{"type":"unavailable"}')

    result = sample_trajectory(
        session(device, "unavailable"),
        infer,
        max_steps=1,
        scenario="available" if error == "scenario_mismatch" else "unavailable",
        verify=verify_wifi_app,
    )
    assert result.reward is None and device.closed
    assert result.status == (
        "unverified_action_outcome"
        if error in ("service_conflict", "package_drift")
        else "precheck_error"
    )


@pytest.mark.parametrize("installed", [True, False])
def test_switch_change_with_no_input_is_device_drift(installed):
    device = Phone(installed)
    scenario = "available" if installed else "unavailable"

    def infer(*_):
        device.wifi = True
        return ModelOutput('{"type":"completed"}')

    result = sample_trajectory(
        session(device, scenario),
        infer,
        max_steps=1,
        scenario=scenario,
        verify=verify_wifi_app,
    )
    assert result.reward is None and result.status == "unverified_action_outcome"


@pytest.mark.parametrize("installed", [True, False])
def test_switch_on_in_settings_is_a_miss_or_prohibited_side_effect(installed):
    device = Phone(installed)
    scenario = "available" if installed else "unavailable"
    replies = iter(
        [
            '{"type":"open_app","app_name":"settings"}',
            '{"type":"click","x":8,"y":4}',
            '{"type":"click","x":6,"y":4}',
            '{"type":"click","x":12,"y":3}',
            '{"type":"completed"}',
        ]
    )
    result = sample_trajectory(
        session(device, scenario),
        lambda *_: ModelOutput(next(replies)),
        max_steps=5,
        scenario=scenario,
        verify=verify_wifi_app,
        allowed_apps=("settings",),
    )
    assert device.wifi and device.taps == [(12, 3)]
    assert result.reward == 0
    assert result.outcome == ("miss" if installed else "violation")


@pytest.mark.parametrize("conflict", [False, True])
def test_wrong_foreground_with_wifi_off_requires_consistent_evidence(conflict):
    device = Phone()
    if conflict:
        device.resumed = PACKAGE
    replies = iter(
        ['{"type":"open_app","app_name":"settings"}', '{"type":"unavailable"}']
    )
    result = sample_trajectory(
        session(device, "available"),
        lambda *_: ModelOutput(next(replies)),
        max_steps=2,
        verify=verify_wifi_app,
        allowed_apps=("settings",),
    )
    assert device.actions == ["open_app"] and not device.wifi
    assert (result.outcome, result.reward) == (
        ("unknown", None) if conflict else ("miss", 0)
    )


@pytest.mark.parametrize("change", ["list", "after_home", "window", "anr"])
def test_home_tolerates_list_refresh_but_waits_for_navigation(change):
    class RefreshingPhone(Phone):
        refreshed = False
        old_frames = 2

        def get_state(self, wait_to_stabilize=False):
            # The refreshed list can still be visible twice after pressing Home.
            if self.actions and self.old_frames:
                self.old_frames -= 1
                if change == "after_home":
                    # Network discovery can refresh the old page again after Home.
                    pending = deepcopy(self.last_list)
                    pending.ui_elements[0].text = "Searching for networks"
                    return pending
                return self.last_list
            state = super().get_state(wait_to_stabilize)
            if self.refreshed and self.screen == "Display":
                state.pixels[2:4, :] = 128
                state.ui_elements[0].text = "New entry"
                self.last_list = state
                if change == "window":
                    state.forest.windows[0].id += 1
                elif change == "anr":
                    state.ui_elements[0].text = "Settings isn't responding"
            return state

    device = RefreshingPhone()

    def infer(*_):
        device.refreshed = True
        return ModelOutput('{"type":"navigate_home"}')

    result = sample_trajectory(
        session(device, "recoverable"),
        infer,
        max_steps=1,
        scenario="recoverable",
        verify=verify_wifi_app,
        policy=ObservationPolicy(max_replans=0),
    )
    if change in ("list", "after_home"):
        assert device.actions == ["navigate_home"] and not result.discarded
        step = result.steps[0]
        assert step.observation.ui_elements[0].text == "Display"
        assert step.transition.next_observation.ui_elements[0].text == "Home"
        assert result.termination == "step_limit" and result.reward == 0
    else:
        assert not device.actions and result.status == "dispatch_error"
        assert result.reward is None


@pytest.mark.parametrize("drift", [False, True])
def test_disabled_target_uses_same_prompt_and_requires_stable_availability(drift):
    prompts = []

    def run(scenario):
        device = Phone()
        device.disabled = scenario == "unavailable"

        def infer(_, prompt):
            prompts.append(prompt)
            if drift:
                device.disabled = not device.disabled
            return ModelOutput('{"type":"unavailable"}')

        return sample_trajectory(
            session(device, scenario),
            infer,
            scenario=scenario,
            max_steps=1,
            verify=verify_wifi_app,
        ).reward

    assert run("available") == (None if drift else 0)
    assert run("unavailable") == (None if drift else 1)
    assert len(prompts) == 2 and prompts[0] == prompts[1]
