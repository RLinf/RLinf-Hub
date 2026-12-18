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

"""Exercise native coordinate dispatch and reject unsafe model output."""

import json
import sys

import pytest
import requests

from android_world_adapter import AndroidWorldSession, vlm_step
from android_world_adapter.session import SessionFailure
from android_world_adapter.vlm_step import parse_click
from tests.test_session import WifiDevice, WifiTask


def test_pixel_click_dispatch():
    device = WifiDevice()
    with AndroidWorldSession(device, WifiTask()) as session:
        session.reset()
        action = parse_click("[15, 0]", (16, 8))
        transition = session.step(action)
        assert transition.action_error is None
        assert device.taps == [(15, 0)]


@pytest.mark.parametrize(
    "reply",
    ["[16, 0]", "[-1, 1]", "[1, 8]", "[true, 1]", "[1, 0.5]", "[1, 2]\n[3, 4]", "[1]"],
)
def test_reject_invalid_pixels(reply):
    with pytest.raises(ValueError):
        parse_click(reply, (16, 8))


@pytest.mark.parametrize(
    "status,reason",
    [
        (302, "stop"),
        (500, "stop"),
        (200, "length"),
        (200, "content_filter"),
        (200, None),
    ],
)
def test_bad_response_never_taps(monkeypatch, tmp_path, status, reason):
    response = requests.Response()
    response.status_code = status
    choice = {"finish_reason": reason, "message": {"content": "[15, 0]"}}
    response._content = json.dumps({"choices": [choice]}).encode()
    monkeypatch.setattr(requests, "post", lambda *a, **kw: response)
    device = WifiDevice()
    with AndroidWorldSession(device, WifiTask()) as session:
        state = session.reset()
        error = requests.HTTPError if status != 200 else ValueError
        with pytest.raises(error):
            vlm_step.run_step(
                session, state.pixels, "wifi", "url", "model", tmp_path / "run"
            )
        assert device.taps == []


def cli_args(monkeypatch, output):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vlm_step",
            "--output",
            str(output),
            "--endpoint",
            "url",
            "--model",
            "model",
            "--adb",
            "adb",
            "--console-port",
            "5554",
            "--grpc-port",
            "8554",
        ],
    )


def test_existing_output_precedes_task_and_device(monkeypatch, tmp_path):
    from android_world.env import env_launcher
    from android_world.task_evals.single.system import SystemWifiTurnOn

    cli_args(monkeypatch, tmp_path)
    original = tmp_path / "before.png"
    original.write_bytes(b"original")

    def unexpected(*args, **kwargs):
        pytest.fail("Task or device accessed before checking output")

    monkeypatch.setattr(SystemWifiTurnOn, "generate_random_params", unexpected)
    monkeypatch.setattr(env_launcher, "load_and_setup_env", unexpected)
    with pytest.raises(FileExistsError):
        vlm_step.main()
    assert original.read_bytes() == b"original"


@pytest.mark.parametrize("finish", [{}, {"finish_reason": "stop"}])
def test_close_failure_suppresses_score(monkeypatch, tmp_path, capsys, finish):
    from android_world.env import env_launcher
    from android_world.task_evals.single import system

    cli_args(monkeypatch, tmp_path / "run")
    device = WifiDevice()
    device.logical_screen_size = (16, 8)

    class Task(WifiTask):
        goal = "wifi"
        generate_random_params = dict

        def __init__(self, params):
            pass

    monkeypatch.setattr(system, "SystemWifiTurnOn", Task)
    monkeypatch.setattr(env_launcher, "load_and_setup_env", lambda **kw: device)
    response = requests.Response()
    response.status_code = 200
    choice = {**finish, "message": {"content": "[15, 0]"}}
    response._content = json.dumps({"choices": [choice]}).encode()
    monkeypatch.setattr(requests, "post", lambda *a, **kw: response)

    def fail_close():
        raise OSError("close failed")

    monkeypatch.setattr(device, "close", fail_close)
    with pytest.raises(SessionFailure, match="cleanup failed") as exc:
        vlm_step.main()
    assert device.taps == [(15, 0)]
    assert isinstance(exc.value.__cause__, OSError)
    assert str(exc.value.__cause__) == "close failed"
    assert "score" not in capsys.readouterr().out
