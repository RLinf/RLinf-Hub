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
from android_world_adapter import AndroidWorldSession, SessionFailure, vlm_step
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


def test_coordinate_units_are_explicit():
    pixels = parse_click("[400, 500]", (480, 854))
    scaled = parse_click("[400, 500]", (480, 854), normalized=True)
    assert (pixels.x, pixels.y) == (400, 500)
    assert (scaled.x, scaled.y) == (192, 427)
    with pytest.raises(ValueError):
        parse_click("[856,551]", (480, 854))


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("[856,551]", [(13, 4)]),
        ("```json\n[856,551]\n```", [(13, 4)]),
        ("```json\n[1000,551]\n```", []),
        ("[1000,551]", []),
        ("[-1,551]", []),
        ("[true,551]", []),
    ],
)
def test_normalized_dispatch(monkeypatch, tmp_path, reply, expected):
    def post(url, **kwargs):
        assert "\n" not in kwargs["json"].get("stop", [])
        assert "0 to 999" in kwargs["json"]["messages"][0]["content"][1]["text"]
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(
            {"choices": [{"message": {"content": reply}}]}
        ).encode()
        return response

    monkeypatch.setattr(requests, "post", post)
    device = WifiDevice()
    device.logical_screen_size = (16, 8)
    with AndroidWorldSession(device, WifiTask()) as session:
        state = session.reset()

        def run():
            return vlm_step.run_step(
                session,
                state.pixels,
                "wifi",
                "url",
                "model",
                tmp_path / "run",
                normalized=True,
            )

        if expected:
            run()
        else:
            with pytest.raises(ValueError, match="Invalid click coordinate"):
                run()
        assert device.taps == expected


@pytest.mark.parametrize("reply", ["```json\n", "```json\n[1,2]\n[3,4]\n```"])
def test_incomplete_or_multiple_clicks_are_rejected(reply):
    with pytest.raises(json.JSONDecodeError):
        parse_click(reply, (16, 8), normalized=True)


@pytest.mark.parametrize("reason", ["stop", "length"])
def test_backend_result_controls_dispatch(tmp_path, reason):
    output = tmp_path / "run"
    device = WifiDevice()
    device.logical_screen_size = (16, 8)

    def infer(png, prompt):
        assert png == (output / "before.png").read_bytes()
        assert "wifi" in prompt and "0 to 999" in prompt
        return vlm_step.ModelOutput("[856,551]", reason)

    with AndroidWorldSession(device, WifiTask()) as session:
        state = session.reset()

        def run():
            vlm_step.run_visual_step(
                session, state.pixels, "wifi", infer, output, normalized=True
            )

        if reason == "stop":
            run()
            assert device.taps == [(13, 4)]
        else:
            with pytest.raises(ValueError, match="length"):
                run()
            assert device.taps == []
        assert (output / "reply.txt").read_text() == "[856,551]"


def test_sglang_sampling(monkeypatch):
    def post(url, **kwargs):
        assert url == "http://127.0.0.1:30000/v1/chat/completions"
        request = kwargs["json"]
        assert request["temperature"] == 0.8
        assert request["top_p"] == 0.95
        assert request["model"] == "served-model"
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"choices":[{"message":{"content":"[867,548]"},"finish_reason":"length"}]}'
        return response

    monkeypatch.setattr(requests, "post", post)
    infer = vlm_step.SGLangBackend("served-model", temperature=0.8, top_p=0.95)
    assert infer(b"image", "tap") == vlm_step.ModelOutput("[867,548]", "length")


def test_anr_during_inference_stops_before_dispatch(tmp_path):
    device = WifiDevice()
    device.logical_screen_size = (16, 8)

    def infer(png, prompt):
        device.target = "Settings isn’t responding"
        return vlm_step.ModelOutput("[15, 0]")

    with AndroidWorldSession(device, WifiTask()) as session:
        state = session.reset()
        with pytest.raises(ValueError, match="application error dialog"):
            vlm_step.run_visual_step(
                session, state.pixels, "wifi", infer, tmp_path / "run"
            )

    assert device.taps == []


def test_single_step_does_not_tap_a_changed_page(tmp_path):
    device = WifiDevice()
    device.logical_screen_size = (16, 8)

    def infer(png, prompt):
        device.target = "Network details"
        return vlm_step.ModelOutput("[12, 3]")

    with AndroidWorldSession(device, WifiTask()) as session:
        state = session.reset()
        with pytest.raises(ValueError, match="Observation changed"):
            vlm_step.run_visual_step(
                session, state.pixels, "wifi", infer, tmp_path / "run"
            )
    assert not device.taps
