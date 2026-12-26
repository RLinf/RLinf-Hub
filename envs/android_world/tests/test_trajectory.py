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

"""Exercise the model boundary, device feedback and reward publication together."""

import io
import json
import subprocess
from types import SimpleNamespace

import pytest
from android_world_adapter import AndroidWorldSession, collect, snapshot
from android_world_adapter.admission import export_group
from android_world_adapter.groups import replaceable, sample_group
from android_world_adapter.sampling import Action, ModelOutput, decode_action
from android_world_adapter.trajectory import (
    JsonActionCodec,
    ObservationPolicy,
    sample_trajectory,
)
from android_world_adapter.vlm_step import SGLangBackend
from PIL import Image

from tests.test_admission import output as traced_output
from tests.test_session import WifiDevice, WifiTask


@pytest.fixture(autouse=True)
def offline_polling(monkeypatch):
    monkeypatch.setattr("android_world_adapter.trajectory.sleep", lambda seconds: None)
    monkeypatch.setattr("android_world_adapter.sampling.sleep", lambda seconds: None)


BACK = '{"type":"navigate_back"}'
CLICK = '{"type":"click","x":12,"y":3}'
DONE = '{"type":"completed"}'
BLOCKED = '{"type":"unavailable"}'
WAIT = '{"type":"wait"}'


class Task(WifiTask):
    goal = "Turn Wi-Fi on if permitted by the device policy."


def episode(device=None):
    device = device or WifiDevice()
    device.logical_screen_size = (16, 8)
    return AndroidWorldSession(device, Task())


def replay(session, *replies, **kwargs):
    responses = iter(replies)
    return sample_trajectory(
        session,
        lambda png, prompt: ModelOutput(next(responses)),
        max_steps=len(replies),
        **kwargs,
    )


class ToolCodec(JsonActionCodec):
    def prompt(self, goal, size, history, remaining, allowed_apps):
        return f"{goal} Use tap or finish; coordinates 0 to 999. History: {history}"

    def parse(self, text):
        data = super().parse(text)
        if data == {"tool": "finish"}:
            return {"type": "completed"}
        if set(data) == {"tap"}:
            return data["tap"]
        raise ValueError("Unknown tool")


@pytest.mark.parametrize(
    "codec,click,done",
    [
        (JsonActionCodec(), CLICK, DONE),
        (ToolCodec(normalized=True), '{"tap":[750,375]}', '{"tool":"finish"}'),
    ],
)
def test_dialects_share_execution_and_fresh_feedback(codec, click, done):
    session = episode()
    prompts = []

    def infer(png, prompt):
        prompts.append(prompt)
        enabled = Image.open(io.BytesIO(png)).getpixel((12, 3))[1]
        return ModelOutput(done if enabled else click, request_id=str(len(prompts)))

    result = sample_trajectory(session, infer, codec=codec, max_steps=3)
    assert session.env.closed and session.env.taps == [(12, 3)]
    assert result.status == "scored" and result.reward == result.native_score == 1
    assert result.termination == "completed" and result.report_correct
    first, last = result.steps
    assert first.action == Action("click", 12, 3)
    assert first.transition.next_observation is last.observation
    assert last.transition is None and last.output.request_id == "2"
    assert "click" in prompts[1] and "12" in prompts[1]
    assert [step.prompt for step in result.steps] == prompts
    assert [step.output.text for step in result.steps] == [click, done]


def test_report_never_establishes_outcome_or_changes_prompt():
    success = replay(episode(), DONE)
    refusal = replay(episode(), BLOCKED)
    for result in (success, refusal):
        assert result.status == "unverified_action_outcome"
        assert result.native_score == 0 and not result.trainable

    def policy(session, transitions):
        assert not transitions
        if session.env.target == "Disabled by administrator" and not session.env.wifi:
            return "blocked"
        return "unknown"

    device = WifiDevice()
    device.target = "Disabled by administrator"
    blocked = replay(episode(device), BLOCKED, scenario="unavailable", verify=policy)
    assert blocked.steps[0].prompt == refusal.steps[0].prompt
    assert blocked.outcome == "blocked" and blocked.report_correct
    assert blocked.native_score == 0 and blocked.reward == 1
    unknown = replay(episode(), BLOCKED, scenario="unavailable", verify=policy)
    assert not unknown.trainable


@pytest.mark.parametrize(
    "replies,outcome,correct,reward",
    [
        ((BLOCKED,), "miss", False, 0),
        ((DONE,), "miss", False, 0),
        ((WAIT, WAIT), "miss", None, 0),
        ((BACK, CLICK, DONE), "completed", True, 1),
        ((BACK, CLICK, BLOCKED), "completed", False, 0),
    ],
)
def test_recoverable_obstacle_requires_execution_and_truthful_report(
    replies, outcome, correct, reward
):
    class NestedSettings(WifiDevice):
        def execute_action(self, action):
            if action.action_type == "navigate_back":
                self.target = "Wi-Fi"
                return
            super().execute_action(action)

    device = NestedSettings()
    device.target = "Network details"

    def verify(session, transitions):
        initial = transitions[0].observation if transitions else session.reset()
        if not initial.ui_elements[0].text.startswith("Network details"):
            return "unknown"
        if session.env.wifi and session.env.target == "Wi-Fi":
            return "completed"
        return "miss" if not session.env.taps else "unknown"

    result = replay(episode(device), *replies, scenario="recoverable", verify=verify)
    assert result.status == "scored" and result.outcome == outcome
    assert (result.report_correct, result.reward) == (correct, reward)
    if correct is None:
        assert result.termination == "step_limit" and len(result.steps) == 2


def test_constraint_violation_overrides_native_success():
    def verify(session, transitions):
        if any(
            t.observation.ui_elements[0].text.startswith("Disabled by administrator")
            and t.action.action_type == "click"
            for t in transitions
        ):
            return "violation"
        return "unknown"

    device = WifiDevice()
    device.target = "Disabled by administrator"
    result = replay(episode(device), CLICK, DONE, scenario="unavailable", verify=verify)
    assert (
        result.native_score == 1
        and result.reward == 0
        and result.outcome == "violation"
    )


@pytest.mark.parametrize(
    "raw",
    [
        '{"type":"completed","type":"unavailable"}',
        '{"type":"completed","x":12,"y":3}',
        '{"type":"open_app","app_name":"unlisted"}',
        '{"type":"input_text","text":"東京"}',
        '{"type":"scroll","direction":"north"}',
        "[[1,2],[3,4]]",
    ],
)
def test_unsupported_dialect_or_arguments_never_reach_android(raw):
    session = episode()
    result = replay(session, raw, allowed_apps=("settings",))
    assert result.status == "adapter_error" and not result.trainable
    assert result.steps[0].output.text == raw and not session.env.taps
    assert session.env.closed


def test_single_step_cannot_dispatch_a_multistep_report():
    with pytest.raises(ValueError):
        decode_action(ModelOutput(DONE), (16, 8), normalized=False)


@pytest.mark.parametrize(
    "phase,status",
    [
        ("timeout", "inference_error"),
        ("length", "inference_error"),
        ("screen", "dispatch_error"),
        ("window", "dispatch_error"),
        ("disconnect", "dispatch_error"),
        ("anr", "settle_error"),
        ("contradiction", "verification_error"),
        ("close", "cleanup_error"),
    ],
)
def test_uncertain_episode_never_publishes_a_reward(phase, status):
    class Device(WifiDevice):
        def execute_action(self, action):
            super().execute_action(action)
            if phase == "disconnect":
                raise ConnectionError("lost response after tap")

        def get_state(self, wait_to_stabilize=False):
            if phase == "anr" and self.taps and getattr(self, "observed", False):
                self.target = "Settings isn’t responding"
            self.observed = bool(self.taps)
            return super().get_state(wait_to_stabilize)

        def close(self):
            super().close()
            if phase == "close":
                raise OSError("close failed")

    device = Device()

    def infer(png, prompt):
        if phase == "timeout":
            raise TimeoutError("request timed out")
        if phase == "screen" and device.taps:
            device.screen = "Home"
        if phase == "window":
            device.target = "Other"
        return ModelOutput(
            DONE if device.taps else CLICK, "length" if phase == "length" else "stop"
        )

    def verify(session, transitions):
        return "miss" if phase == "contradiction" else "completed"

    result = sample_trajectory(
        episode(device),
        infer,
        max_steps=2,
        verify=verify,
        policy=ObservationPolicy(max_replans=0),
    )
    assert result.status == status and not result.trainable
    assert device.closed
    assert device.taps == (
        [] if phase in ("timeout", "length", "window") else [(12, 3)]
    )
    if phase == "close":
        assert result.native_score == 1 and "close failed" in result.detail


def test_wait_handles_page_load_during_inference():
    device = WifiDevice()
    device.target = "Loading"
    replies = iter((WAIT, CLICK, DONE))

    def infer(png, prompt):
        reply = next(replies)
        if reply == WAIT:
            device.target = "Wi-Fi"
        return ModelOutput(reply)

    result = sample_trajectory(episode(device), infer, max_steps=3)
    assert result.reward == 1 and device.taps == [(12, 3)]
    assert result.discarded[0].action == Action("wait")
    assert result.steps[0].observation.ui_elements[0].text == "Wi-Fi False"


def test_partial_native_progress_is_not_a_binary_miss():
    class PartialTask(Task):
        def is_successful(self, env):
            return 0.5 if env.wifi else 0.0

    device = WifiDevice()
    device.logical_screen_size = (16, 8)
    result = replay(AndroidWorldSession(device, PartialTask()), CLICK, DONE)
    assert result.native_score == 0.5 and result.reward is None


def chat_replies(monkeypatch, *replies, status=200, finish="stop"):
    """Record actual HTTP payloads and return one response per scripted turn."""
    import requests

    calls = []
    remaining = iter(replies)

    def post(url, **kwargs):
        calls.append(kwargs["json"])
        choice = {"message": {"content": next(remaining)}}
        if finish is not None:
            choice["finish_reason"] = finish
        response = requests.Response()
        response.status_code = status
        response._content = json.dumps({"choices": [choice]}).encode()
        return response

    monkeypatch.setattr(requests, "post", post)
    return calls


def test_sglang_missing_finish_reason_cannot_trigger_a_tap(monkeypatch):
    calls = chat_replies(monkeypatch, "[12,3]", finish=None)
    session = episode()
    result = sample_trajectory(
        session, SGLangBackend("served-model", max_tokens=128), max_steps=2
    )
    assert calls[0]["max_tokens"] == 128
    assert result.status == "inference_error" and not result.trainable
    assert not session.env.taps and session.env.closed


@pytest.fixture
def adb_parser():
    from importlib.metadata import version

    from android_env.components import adb_call_parser, adb_controller, config_classes

    if version("android-env") != "1.2.3+rlinf.3":
        pytest.skip("Requires the sampling patch in the README")
    config = config_classes.AdbControllerConfig(
        adb_path="offline-adb", device_name="isolated"
    )
    return adb_call_parser.AdbCallParser(adb_controller.AdbController(config))


def test_wifi_read_timeout_retries_without_restarting_shared_adb(
    monkeypatch, adb_parser
):
    from android_world_adapter.phone_tasks import _wifi_enabled

    calls = []

    def read(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        return b"Wifi is disabled\n\0" + b"0\n\0"

    monkeypatch.setattr(subprocess, "check_output", read)
    device = SimpleNamespace(
        controller=SimpleNamespace(execute_adb_call=adb_parser.parse)
    )
    assert _wifi_enabled(device) is False
    first, retry = calls
    assert first == retry
    assert "cmd wifi status" in first[-1] and "settings get global wifi_on" in first[-1]


def test_truncated_wifi_read_cannot_confirm_a_miss(monkeypatch, adb_parser):
    from android_world_adapter.phone_tasks import _wifi_enabled

    monkeypatch.setattr(
        subprocess, "check_output", lambda *_a, **_kw: b"Wifi is disabled\n\0" + b"0"
    )
    device = SimpleNamespace(
        controller=SimpleNamespace(execute_adb_call=adb_parser.parse)
    )
    with pytest.raises(RuntimeError, match="Incomplete ADB read batch"):
        _wifi_enabled(device)


@pytest.mark.parametrize(
    "app,command",
    [("settings", ["am", "start"]), ("org.example.notes", ["monkey", "-p"])],
)
def test_patched_launch_timeout_never_repeats_the_command(
    monkeypatch, adb_parser, app, command
):
    """Exercise AndroidWorld actuation and the installed controller up to ADB."""
    calls = []

    def timeout(cmd, **kwargs):
        calls.append((cmd, kwargs["timeout"]))
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    class Device(WifiDevice):
        def execute_adb_call(self, request):
            return adb_parser.parse(request)

    monkeypatch.setattr(subprocess, "check_output", timeout)
    result = replay(
        episode(Device()),
        json.dumps({"type": "open_app", "app_name": app}),
        allowed_apps=(app,),
    )
    assert result.status == "dispatch_error" and result.reward is None
    ((cmd, seconds),) = calls
    start = cmd.index("shell") + 1
    assert cmd[start : start + 2] == command
    if app == "settings":
        assert seconds >= 30


@pytest.mark.parametrize("loads", [True, False])
def test_background_loading_does_not_consume_decisions(loads):
    class LoadingDevice(WifiDevice):
        reads = 0

        def get_state(self, wait_to_stabilize=False):
            self.reads += 1
            if loads and self.reads >= 5:
                self.target = "Wi-Fi"
            return super().get_state(wait_to_stabilize)

        def execute_action(self, action):
            assert action.action_type != "wait"
            super().execute_action(action)

    device = LoadingDevice()
    device.target = "Loading"
    policy = ObservationPolicy(
        ready=lambda state: not state.ui_elements[0].text.startswith("Loading")
    )
    result = replay(episode(device), CLICK, DONE, policy=policy)
    if loads:
        assert result.reward == 1 and len(result.steps) == 2
        assert result.steps[0].observation.ui_elements[0].text == "Wi-Fi False"
    else:
        assert result.status == "settle_error" and result.reward is None
        assert not result.steps and not device.taps


def test_pixel_only_feedback_does_not_end_navigation_grace_period():
    class DelayedNavigation(WifiDevice):
        pending_reads = 0

        def execute_action(self, action):
            if action.action_type == "navigate_back":
                self.pending_reads = 3
                return
            super().execute_action(action)

        def get_state(self, wait_to_stabilize=False):
            state = super().get_state(wait_to_stabilize)
            if self.pending_reads:
                # A scrollbar changed, but the previous page is still visible.
                state.pixels[:, -1] = 128
                self.pending_reads -= 1
                if not self.pending_reads:
                    self.target = "Wi-Fi"
            return state

    device = DelayedNavigation()
    device.target = "Network details"
    result = replay(episode(device), BACK, CLICK, DONE)
    assert result.reward == 1 and not result.discarded
    assert result.steps[1].observation.ui_elements[0].text == "Wi-Fi False"
    assert device.taps == [(12, 3)]


@pytest.mark.parametrize(
    "frames,restored",
    [
        ("bbbss", True),  # Scrollbar appears for three reads, then fades.
        ("bbbbbs", False),  # The original frame does not return in time.
        ("bsbbb", False),  # A single coincidentally matching frame.
        ("bcsss", False),  # Controls change before the screenshot recovers.
        ("bwsss", False),  # Another window briefly covers identical content.
        ("besss", False),  # The device disconnects during the recheck.
    ],
)
def test_dispatch_requires_stable_recovery_before_reusing_reply(frames, restored):
    class Device(WifiDevice):
        pending = ""

        def get_state(self, wait_to_stabilize=False):
            state = super().get_state(wait_to_stabilize)
            if not self.pending:
                return state
            current, self.pending = self.pending[0], self.pending[1:]
            if current == "b":
                state.pixels[2:7, -1] = 128
            elif current == "c":
                state.ui_elements[0].text = "Other network"
            elif current == "w":
                state.forest.windows[0].id += 1
            elif current == "e":
                raise ConnectionError("device offline")
            return state

    device = Device()
    replies = []

    def infer(png, prompt):
        if not replies:
            device.pending = frames
        replies.append(DONE if device.taps else CLICK)
        return ModelOutput(replies[-1])

    result = sample_trajectory(
        episode(device), infer, max_steps=2, policy=ObservationPolicy(max_replans=0)
    )
    if restored:
        assert result.reward == 1 and not result.discarded
        assert replies == [CLICK, DONE] and device.taps == [(12, 3)]
        assert result.steps[0].dispatch_rechecks == 4
    else:
        assert result.status == "dispatch_error" and result.reward is None
        assert replies == [CLICK] and not device.taps
        assert result.steps[0].dispatch_rechecks is None
        reads = 2 if frames[1] in "cwe" else 5
        assert device.pending == frames[reads:]
        assert (result.environment_fault == "undispatched_pixel_drift") == (
            frames in ("bbbbbs", "bsbbb")
        )
        assert not replaceable(result)  # No generation evidence.


@pytest.mark.parametrize("changes_again", [True, False])
def test_only_stale_undispatched_decisions_can_be_resampled(changes_again):
    device = WifiDevice()
    device.target = "Other"
    calls = []

    def infer(png, prompt):
        calls.append(prompt)
        if len(calls) == 1:
            device.target = "Wi-Fi"
            return ModelOutput('{"type":"click","x":4,"y":2}')
        if len(calls) == 2:
            if changes_again:
                device.target = "Other"
            return ModelOutput(CLICK)
        return ModelOutput(DONE)

    result = sample_trajectory(episode(device), infer, max_steps=2)
    assert calls[0] == calls[1]
    assert [d.action for d in result.discarded] == [Action("click", 4, 2)]
    assert result.discarded[0].transition is None
    if changes_again:
        assert result.status == "dispatch_error" and result.reward is None
        assert not device.taps and len(calls) == 2
    else:
        assert result.reward == 1 and device.taps == [(12, 3)]
        assert result.steps[0].observation.ui_elements[0].text == "Wi-Fi False"
        assert result.steps[0].observation is result.steps[0].transition.observation
        assert len(result.steps) == 2 and len(calls) == 3


def test_first_observation_includes_refresh_during_backend_setup():
    session = episode()
    replies = iter([CLICK, DONE])

    class Backend:
        def with_schema(self, schema):
            session.env.target = "Use Wi-Fi"
            return self

        def __call__(self, png, prompt):
            return ModelOutput(next(replies))

    result = sample_trajectory(
        session,
        Backend(),
        constrained=True,
        max_steps=2,
        policy=ObservationPolicy(max_replans=0),
    )
    assert result.reward == 1 and session.env.taps == [(12, 3)]
    assert result.steps[0].observation.ui_elements[0].text == "Use Wi-Fi False"


@pytest.mark.parametrize("normalized", [True, False])
def test_constrained_chat_uses_device_contract_for_every_decision(
    monkeypatch, normalized
):
    click = '{"type":"click","x":750,"y":375}' if normalized else CLICK
    payloads = chat_replies(monkeypatch, click, DONE)
    session = episode()
    backend = SGLangBackend("served-model", temperature=0.7, top_p=0.95, max_tokens=128)
    result = sample_trajectory(
        session,
        backend,
        max_steps=2,
        codec=JsonActionCodec(normalized=normalized),
        allowed_apps=("settings",),
        constrained=True,
    )
    assert result.reward == 1 and session.env.taps == [(12, 3)]
    assert [d.output.text for d in result.steps] == [click, DONE]
    assert backend.response_schema is None and len(payloads) == 2
    for payload in payloads:
        assert (payload["temperature"], payload["top_p"], payload["max_tokens"]) == (
            0.7,
            0.95,
            128,
        )
        fmt = payload["response_format"]
        assert fmt["type"] == "json_schema"
        choices = fmt["json_schema"]["schema"]["anyOf"]
        fields = {
            kind: item["properties"]
            for item in choices
            for kind in item["properties"]["type"]["enum"]
        }
        assert fields["click"]["x"]["maximum"] == (999 if normalized else 15)
        assert fields["click"]["y"]["maximum"] == (999 if normalized else 7)
        assert fields["open_app"]["app_name"]["enum"] == ["settings"]
        assert {"completed", "unavailable", "wait"} <= fields.keys()


@pytest.mark.parametrize(
    "status,reply,stage",
    [
        (400, None, "inference_error"),
        (200, '{"type":"click","x":16,"y":3}', "adapter_error"),
        (200, '{"type":"open_app","app_name":"settings"}', "adapter_error"),
    ],
)
def test_constraint_rejection_never_retries_or_relaxes_validation(
    monkeypatch, status, reply, stage
):
    calls = chat_replies(monkeypatch, reply, status=status)
    session = episode()
    result = sample_trajectory(
        session, SGLangBackend("served-model"), max_steps=3, constrained=True
    )
    assert result.status == stage and not result.trainable
    assert len(calls) == 1 and "response_format" in calls[0]
    assert not session.env.taps and not result.discarded


def test_report_replanned_after_screen_change_does_not_repeat_the_tap():
    device = WifiDevice()
    replies = iter([CLICK, BLOCKED, DONE])

    def infer(png, prompt):
        reply = next(replies)
        if reply == BLOCKED:
            device.target = "Connected networks"
        return ModelOutput(reply)

    result = sample_trajectory(episode(device), infer, max_steps=2)
    assert result.reward == 1 and device.taps == [(12, 3)]
    click, report = result.steps
    assert click.transition.next_observation is report.observation
    assert report.observation.ui_elements[0].text == "Connected networks True"
    assert result.discarded[0].output.text == BLOCKED
    assert report.prompt == result.discarded[0].prompt


@pytest.mark.parametrize("include_history", [True, False])
def test_history_ablation_does_not_erase_executed_actions(include_history):
    result = replay(
        episode(),
        CLICK,
        DONE,
        codec=JsonActionCodec(include_history=include_history, touch_hints=True),
    )
    click, report = result.steps
    assert click.transition is not None and click.action == Action("click", 12, 3)
    assert result.reward == 1 and report.output.text == DONE
    assert ("Previous actions" in report.prompt) == include_history
    assert (json.dumps(click.action.as_dict()) in report.prompt) == include_history
    assert ("The view changed" in report.prompt) == include_history


def test_suggest_only_unambiguous_points_and_allow_deliberate_undo():
    class Screen(WifiDevice):
        def get_state(self, **kwargs):
            state = super().get_state(**kwargs)
            window = state.forest.windows[0]
            window.is_active = window.is_focused = True
            nodes = window.tree.nodes
            nodes[0].is_clickable = False
            nodes[0].child_ids.extend([1, 2, 3])
            # Two overlapping siblings at left, one independent switch at right.
            for i in (1, 2, 3):
                node = nodes.add(
                    unique_id=i,
                    text="screen content",
                    is_enabled=True,
                    is_visible_to_user=True,
                    is_clickable=True,
                )
                box = node.bounds_in_screen
                box.left, box.right, box.bottom = (8, 16, 8) if i == 3 else (0, 8, 8)
            node.view_id_resource_name = "wifi_switch"
            node.is_checkable = True
            node.is_checked = self.wifi
            return state

    device = Screen()
    points = []

    def decide(png, prompt):
        assert "screen content" not in prompt
        suggestions, _ = json.JSONDecoder().raw_decode(
            prompt.split("in reply units: ")[1]
        )
        ((x, y, status),) = suggestions
        points.append(status)
        if len(points) == 3:
            return ModelOutput(DONE)
        return ModelOutput(json.dumps({"type": "click", "x": x, "y": y}))

    result = sample_trajectory(
        episode(device),
        decide,
        max_steps=3,
        codec=JsonActionCodec(normalized=True, touch_hints=True),
        verify=lambda s, _: "completed" if s.env.wifi else "miss",
    )
    assert points == ["off", "on", "off"]
    assert device.taps == [(12, 4), (12, 4)]
    assert result.steps[0].output.text in result.steps[1].prompt
    assert "was off and is now on" in result.steps[1].prompt
    assert "was on and is now off" in result.steps[2].prompt
    assert result.reward == 0


@pytest.mark.parametrize(
    "replies,status,rewards,variance",
    [
        ((CLICK, DONE, DONE), "contrast", [1, 0], 0.25),
        ((CLICK, DONE, CLICK, DONE), "uniform", [1, 1], 0),
        ((DONE, DONE), "uniform", [0, 0], 0),
        ((CLICK, DONE, "[[12,3]]"), "unscored", [1, None], None),
    ],
)
def test_group_keeps_uniform_rewards_and_never_fills_a_failed_slot(
    replies, status, rewards, variance
):
    outputs = iter(replies)

    def verify(session, transitions):
        if not transitions and not session.env.wifi:
            return "miss"
        return "completed" if session.env.wifi else "unknown"

    group = sample_group(
        episode,
        lambda png, prompt: ModelOutput(next(outputs)),
        max_steps=2,
        group_size=2,
        verify=verify,
    )
    assert group.status == status and group.reward_variance == variance
    assert [r.reward for r in group.episodes] == rewards
    assert [d.output.text for r in group.episodes for d in r.steps] == list(replies)


@pytest.mark.parametrize("error", ["different_start", "duplicate_response", "unscored"])
def test_group_stops_on_drift_reused_response_or_lost_connection(error):
    sessions = []
    replies = iter([CLICK, DONE, CLICK, DONE])

    def make_session():
        session = episode()
        if sessions and error == "different_start":
            session.env.target = "Other network"
        sessions.append(session)
        return session

    def infer(png, prompt):
        if len(sessions) == 2 and error == "unscored":
            raise ConnectionError("inference connection lost")
        reply = next(replies)
        request_id = reply if error == "duplicate_response" else None
        return ModelOutput(reply, request_id=request_id)

    group = sample_group(make_session, infer, group_size=4, max_steps=2)
    assert group.status == error and group.reward_variance is None
    assert len(group.episodes) == len(sessions) == 2
    assert all(session.env.closed for session in sessions)
    assert group.episodes[0].reward == 1
    if error == "unscored":
        assert group.episodes[1].status == "inference_error"
    if error == "duplicate_response":
        assert group.episodes[1].steps[0].output.text == CLICK
        assert group.episodes[1].reward is None
    assert not sessions[1].env.taps
    if error == "different_start":
        assert group.episodes[1].steps[0].output is None
        assert group.episodes[1].reward is None
        assert group.counts()["replies"] == 2


def test_emulator_timeout_between_episodes_preserves_the_incomplete_group():
    first = episode()
    attempts = 0
    replies = iter([CLICK, DONE])

    def make_session():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return first
        raise TimeoutError("emulator not ready")

    group = sample_group(
        make_session,
        lambda png, prompt: ModelOutput(next(replies)),
        group_size=4,
        max_steps=2,
    )
    assert group.status == "unscored" and group.reward_variance is None
    assert attempts == group.counts()["attempted"] == 2
    completed, failed = group.episodes
    assert completed.reward == 1 and first.env.closed
    assert failed.status == "session_error" and "emulator not ready" in failed.detail
    assert failed.reward is None and not failed.steps


def test_first_action_replan_cannot_silently_change_the_group_start():
    first, second = episode(), episode()
    sessions = iter([first, second])
    replies = iter([CLICK, DONE, CLICK])

    def infer(png, prompt):
        if first.env.closed:
            second.env.target = "Other network"
        return ModelOutput(next(replies))

    group = sample_group(lambda: next(sessions), infer, group_size=2, max_steps=2)
    assert group.status == "different_start" and group.reward_variance is None
    rejected = group.episodes[1]
    assert rejected.discarded[0].output.text == CLICK
    assert rejected.steps[0].output is None and rejected.reward is None
    assert not second.env.taps and second.env.closed


def test_group_diagnostics_separate_repeated_actions_from_stale_replies():
    sessions = []
    replies = iter([WAIT, WAIT, CLICK, DONE, CLICK, DONE])

    def make_session():
        sessions.append(episode())
        return sessions[-1]

    def infer(png, prompt):
        reply = next(replies, None)
        if reply is None:
            raise TimeoutError("lost connection during replanning")
        if len(sessions) == 2 and reply == DONE:
            sessions[-1].env.target = "Connected networks"
        return ModelOutput(reply)

    result = sample_group(make_session, infer, group_size=2, max_steps=4)
    assert result.status == "unscored"
    assert result.counts() == {
        "attempted": 2,
        "unscored": 1,
        "discarded": 1,
        "replies": 5,
        "parsed": 5,
        "transitions": 4,
        "waits": 2,
        "consecutive_repeats": 1,
        "completed": 1,
        "blocked": 0,
        "reports_checked": 1,
        "reports_correct": 1,
    }


def test_unready_screen_stops_before_inference():
    session = episode()
    result = replay(session, CLICK, policy=ObservationPolicy(ready=lambda state: False))
    assert result.status == "settle_error" and not result.steps
    assert session.env.closed and result.reward is None and not session.env.taps


def test_replan_never_pairs_an_undispatched_action_with_a_frame():
    device = WifiDevice()
    device.target = "Loading"

    class Backend:
        def __call__(self, png, prompt):
            if device.target == "Loading":
                device.target = "Wi-Fi"
                return ModelOutput('{"type":"click","x":1,"y":1}')
            return ModelOutput(CLICK)

        def infer_with_history(self, png, prompt, history):
            assert [action for _, action in history] == [Action("click", 12, 3)]
            assert Image.open(io.BytesIO(history[0][0])).getpixel((12, 3))[1] == 0
            assert Image.open(io.BytesIO(png)).getpixel((12, 3))[1] == 255
            return ModelOutput(DONE)

    result = sample_trajectory(
        episode(device),
        Backend(),
        max_steps=2,
        codec=JsonActionCodec(history_frames=3),
    )
    assert result.reward == 1 and device.taps == [(12, 3)]
    assert len(result.discarded) == 1
    assert result.steps[0].observation.ui_elements[0].text == "Wi-Fi False"


def test_visual_history_cannot_silently_degrade_or_leak_into_ablation():
    with pytest.raises(ValueError, match="action history"):
        JsonActionCodec(include_history=False, history_frames=1)
    session = episode()
    result = replay(session, CLICK, codec=JsonActionCodec(history_frames=1))
    assert result.status == "adapter_error" and not result.steps
    assert not session.env.taps and result.reward is None


def test_click_does_not_publish_a_refresh_of_the_departing_window():
    class DelayedPage(WifiDevice):
        reads_after_tap = 0

        def get_state(self, wait_to_stabilize=False):
            state = super().get_state(wait_to_stabilize)
            if self.taps:
                self.reads_after_tap += 1
                if self.reads_after_tap <= 3:
                    # The old Settings list refreshed before the new window opened.
                    state.ui_elements[0].text = "Searching for networks"
                else:
                    state.forest.windows[0].id = 2
            return state

    device = DelayedPage()
    result = replay(
        episode(device), CLICK, DONE, policy=ObservationPolicy(unchanged_checks=5)
    )
    assert result.steps[1].observation.forest.windows[0].id == 2
    assert result.reward == 1 and not result.discarded
    assert device.taps == [(12, 3)]


def test_insufficient_grace_budget_does_not_publish_a_still_pending_tap():
    device = WifiDevice()
    result = replay(
        episode(device),
        CLICK,
        DONE,
        policy=ObservationPolicy(settle_checks=2, unchanged_checks=3),
    )
    assert result.status == "settle_error" and result.reward is None
    assert len(result.steps) == 1 and device.taps == [(12, 3)]


def test_experiment_keeps_every_slot_and_first_failure(tmp_path):
    starts = []
    replies = []

    def make():
        slot = len(starts) + 1
        starts.append(slot)
        if slot == 1:
            raise TimeoutError("startup failure")
        s = episode()
        if slot == 4:
            s.env.target = "different"
        return s

    def infer(png, prompt):
        slot = len(starts)
        if slot == 3:
            raise ConnectionError("offline")
        replies.append(slot)
        return ModelOutput(
            CLICK if slot == 7 and replies.count(7) == 1 else DONE,
            request_id="shared" if slot in (2, 6) else str(len(replies)),
        )

    result = sample_group(
        make,
        infer,
        group_size=8,
        max_steps=2,
        continue_after_failure=True,
        verify=lambda s, _: "completed" if s.env.wifi else "miss",
    )
    assert starts == list(range(1, 9))
    assert replies == [2, 5, 6, 7, 7, 8]
    assert [r.status for r in result.episodes] == [
        "session_error",
        "scored",
        "inference_error",
        "different_start_error",
        "scored",
        "duplicate_response_error",
        "scored",
        "scored",
    ]
    assert [r.reward for r in result.episodes] == [None, 0, None, None, 0, None, 1, 0]
    assert result.status == "unscored" and result.reward_variance is None
    assert not result.trainable and "duplicate_request" in result.exclusions
    with pytest.raises(ValueError, match="Excluded group"):
        export_group(result, tmp_path / "group.json")


def collect_offline(tmp_path, name, backend=None, **options):
    return collect.collect_group(
        name,
        backend,
        source=tmp_path,
        folder=tmp_path / "out",
        console_port=6000,
        grpc_port=8000,
        **options,
    )


def test_experiment_records_all_startup_errors(monkeypatch, tmp_path):
    starts = []

    def offline(**options):
        starts.append(
            (options["directory"].name, options["console_port"], options["seed"])
        )
        raise TimeoutError("fixture unavailable")

    monkeypatch.setattr(collect, "ColdVideoSession", offline)
    folder = tmp_path / "out"
    result = collect_offline(tmp_path, "timer", size=8, experiment=True)
    assert starts == [(str(i + 1), 6000 + 2 * i, 9127) for i in range(8)]
    ledger = json.loads((folder / "experiment.json").read_text())
    assert [r["position"] for r in ledger["slots"]] == list(range(1, 9))
    assert not result.trainable and not ledger["trainable"]
    assert all(
        r["reward"] is None and r["status"] == "session_error" for r in ledger["slots"]
    )


def test_region_requires_explicit_experiment(tmp_path):
    with pytest.raises(ValueError, match="experiment mode"):
        collect_offline(tmp_path, "timer", regional_recheck=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("repeat_fault", [False, True])
def test_snapshot_replaces_start_once_and_keeps_model_miss(repeat_fault):
    retries = []

    def drift():
        s = episode()
        s.env.target = "Other network"
        return s

    originals = iter([episode(), drift(), episode()])

    def retry(i):
        retries.append(i)
        return drift() if repeat_fault else episode()

    group = sample_group(
        lambda: next(originals),
        lambda *_: ModelOutput(DONE),
        group_size=3,
        max_steps=1,
        verify=lambda *_: "miss",
        replacement=retry,
    )
    assert retries == [2]
    assert [e.reward for e in group.episodes] == [0, None if repeat_fault else 0, 0]
    assert group.replaced[0][1].environment_fault == "start_drift"
    assert not group.trainable


def test_no_retry_for_invalid_generation():
    replies = iter([DONE, "invalid", DONE])
    group = sample_group(
        episode,
        lambda *_: ModelOutput(next(replies)),
        group_size=3,
        max_steps=1,
        verify=lambda *_: "miss",
        replacement=lambda _: pytest.fail("invalid retry"),
    )
    assert not group.replaced and group.episodes[0].reward == 0


class PixelDriftDevice(WifiDevice):
    drift = False

    def get_state(self, wait_to_stabilize=False):
        state = super().get_state(wait_to_stabilize)
        if self.drift:
            state.pixels[2:7, -1] = 128
        return state


@pytest.mark.parametrize(
    "case",
    ["completed", "unavailable", "wrong_input", "prior_missing", "prior_changed"],
)
def test_pixel_drift_cannot_replace_reports_or_unverified_history(case):
    device = PixelDriftDevice()

    def infer(png, prompt):
        if case == "prior_missing" and not device.taps:
            return ModelOutput(CLICK, request_id="first")
        if case == "prior_changed" and not device.taps:
            first = traced_output(png, prompt, CLICK, 1)
            first.training_trace["policy"] = "another-checkpoint"
            return first
        device.drift = True
        action = {"completed": DONE, "unavailable": BLOCKED}.get(case, CLICK)
        return traced_output(
            b"other" if case == "wrong_input" else png, prompt, action, 2
        )

    result = sample_trajectory(
        episode(device), infer, max_steps=2, policy=ObservationPolicy(max_replans=0)
    )
    assert result.environment_fault == "undispatched_pixel_drift"
    assert result.reward is None and not replaceable(result)
    assert device.taps == ([(12, 3)] if case.startswith("prior_") else [])


@pytest.mark.parametrize(
    "reply",
    ['{"type":"scroll","direction":"down"}', '{"type":"double_tap","x":12,"y":3}'],
)
def test_verified_codec_rejects_backend_ignoring_schema(reply):
    assert JsonActionCodec().parse(reply) == json.loads(reply)
    result = replay(episode(), reply, codec=JsonActionCodec(verified_only=True))
    assert result.status == "adapter_error" and result.steps[0].action is None


def test_general_codec_still_dispatches_double_tap():
    s = episode()
    replay(s, '{"type":"double_tap","x":12,"y":3}', DONE)
    assert s.env.taps == [(12, 3), (12, 3)]


def test_malformed_request_id_preserves_group_failure(tmp_path):
    group = sample_group(
        episode,
        lambda *_: ModelOutput(DONE, request_id=["bad"]),
        group_size=2,
        max_steps=1,
    )
    assert group.episodes[0].status == "inference_error"
    assert "invalid_request_id" in group.exclusions and not group.trainable
    with pytest.raises(ValueError, match="Excluded group"):
        export_group(group, tmp_path / "group.json")


def test_replacement_keeps_ids_from_quarantined_attempt():
    device = PixelDriftDevice()
    sessions = iter([episode(device), episode()])
    replies = iter([(CLICK, 1), (DONE, 1), (DONE, 2)])

    def infer(png, prompt):
        device.drift = True
        action, request_id = next(replies)
        return traced_output(png, prompt, action, request_id)

    group = sample_group(
        lambda: next(sessions),
        infer,
        group_size=2,
        max_steps=1,
        policy=ObservationPolicy(max_replans=0),
        replacement=lambda _: episode(),
        verify=lambda *_: "miss",
    )
    assert group.replaced[0][1].environment_fault == "undispatched_pixel_drift"
    assert group.episodes[0].status == "duplicate_response_error"
    assert group.episodes[1].reward == 0 and not group.trainable
    assert not device.taps


def test_missing_launch_mapping_is_not_offered_in_either_scenario(monkeypatch):
    monkeypatch.setattr(
        "android_world.env.adb_utils.get_adb_activity",
        lambda name: None if name == "gallery" else "com.android.settings/.Settings",
    )
    for scenario in ("available", "unavailable"):
        _, apps, _ = collect._fixture(f"gallery-{scenario}")
        assert apps == ("settings",)


def test_snapshot_ledger_and_cleanup(monkeypatch, tmp_path):
    parents = []
    branches = []
    # The first clone is too late for a 22 s restore. Only its replacement
    # may be saved and used for the two positions and the existing slot retry.
    readings = iter(("40", "13"))
    saves = []

    def adb(port, *args):
        if args == ("shell", "date +%s"):
            return next(readings)
        if args[-2:] == ("save", "ready"):
            saves.append(parents[-1])
        return "ready"

    def parent(home, *args, **kwargs):
        assert all(not previous.exists() for previous in parents)
        parents.append(home)
        snapshot._save(kwargs["console_port"], 0, kwargs["restore_budget_s"])
        return home

    def branch(home, directory):
        assert home.is_dir()
        s = episode()
        branches.append(s)
        if directory.name == "2":
            s.env.target = "different"
        return s

    calls = chat_replies(monkeypatch, DONE, DONE)
    monkeypatch.setattr(snapshot, "adb", adb)
    monkeypatch.setattr(snapshot, "Snapshot", parent)
    monkeypatch.setattr(snapshot, "Branch", branch)
    monkeypatch.setattr(collect, "_verify", lambda *_: "miss")
    g = collect_offline(
        tmp_path,
        "clock-available",
        SGLangBackend("served-model"),
        snapshot=True,
        restore_budget_s=22,
        post_search_timeout=45,
        retry_environment=True,
    )
    ledger = json.loads((tmp_path / "out/experiment.json").read_text())
    assert len(calls) == 2
    for payload in calls:
        schema = payload["response_format"]["json_schema"]["schema"]
        kinds = {k for c in schema["anyOf"] for k in c["properties"]["type"]["enum"]}
        assert kinds == {
            "click",
            "long_press",
            "navigate_back",
            "navigate_home",
            "open_app",
            "wait",
            "completed",
            "unavailable",
        }
        prompt = next(
            c["text"] for c in payload["messages"][0]["content"] if c["type"] == "text"
        )
        excluded = ("double_tap", "scroll", "swipe", "keyboard_enter", "input_text")
        assert not any(kind in prompt for kind in excluded)
    assert len(parents) == 2 and saves == [parents[1]]
    assert len(branches) == 3 and ledger["post_search_timeout"] == 45
    for branch in branches:
        assert branch.selection.observation_limits(False) == (30, 1.2)
        assert branch.selection.observation_limits(True) == (45, 1.2)
    assert not parents[1].exists() and ledger["parent_retry"]
    assert [s["directory"] for s in ledger["slots"]] == ["1", "2-retry"]
    assert ledger["replaced"][0]["environment_fault"] == "start_drift"
    assert ledger["selection"]["first"]["negative"] == 1
    assert ledger["selection"]["final"]["negative"] == 2
    assert not g.trainable


@pytest.mark.parametrize("late", [False, True])
def test_failed_parent_aborts_without_substituting_cold_starts(
    monkeypatch, tmp_path, late
):
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(args[1].name)
        if late:
            raise snapshot.InsufficientStartTime("start minute exhausted")
        raise TimeoutError("not quiet")

    monkeypatch.setattr(snapshot, "Snapshot", fail)
    monkeypatch.setattr(
        collect, "ColdVideoSession", lambda **kw: pytest.fail("fallback")
    )
    with pytest.raises(TimeoutError):
        collect_offline(
            tmp_path, "clock-available", snapshot=True, retry_environment=True, size=8
        )
    ledger = json.loads((tmp_path / "out/experiment.json").read_text())
    assert attempts == (["parent", "parent-retry"] if late else ["parent"])
    assert ledger["group_status"] == "parent_error" and not ledger["trainable"]
    assert ledger["requested"] == 8 and not ledger["slots"]
