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

import grpc
import pytest
from android_env.components.simulators.emulator.emulator_simulator import (
    EmulatorBootError,
)
from android_world_adapter import AndroidWorldSession
from android_world_adapter.sampling import (
    Action,
    ModelOutput,
    StaleObservation,
    decode_action,
    execute_sample,
)
from android_world_adapter.vlm_step import run_visual_step

from tests.test_session import WifiDevice, WifiTask


def test_shared_action_contract_and_legacy_wrappers():
    cases = [
        ('{"type":"click","x":875,"y":551}', "action_object", (420, 470)),
        ("```json\n[\n  [875, 551]\n]\n```", "fenced_nested_pair", (420, 470)),
        (
            '```json\n[\n  {"x": 862, "y": 551}\n]\n```',
            "fenced_xy_object_list",
            (413, 470),
        ),
        ("[875,551]", "click", (420, 470)),
    ]
    for raw, encoding, point in cases:
        action, actual = decode_action(ModelOutput(raw), (480, 854), normalized=True)
        assert action == Action("click", *point)
        assert actual == encoding


def test_reject_ambiguous_or_unsafe_output():
    for raw in [
        '[{"x":875,"y":551},{"x":1,"y":2}]',
        "[1000,551]",
        '["875",551]',
        '{"type":"swipe","x":2,"y":3}',
    ]:
        try:
            decode_action(ModelOutput(raw), (480, 854), normalized=True)
        except ValueError:
            pass
        else:
            raise AssertionError(raw)


def test_incomplete_generation_is_not_an_action():
    try:
        decode_action(
            ModelOutput("[875,551]", finish_reason="length"),
            (480, 854),
            normalized=True,
        )
    except ValueError as exc:
        assert "Incomplete" in str(exc)
    else:
        raise AssertionError("truncated response accepted")


@pytest.mark.parametrize(
    "phase,status,reward",
    [
        ("normal", "scored", 1),
        ("miss", "unverified_action_outcome", None),
        ("native_miss", "scored", 0),
        ("verified", "scored", 0),
        ("anr", "environment_error", None),
        ("late_anr", "environment_error", None),
        ("disconnect", "environment_error", None),
        ("disconnect_wait", "environment_error", None),
        ("truncated", "inference_error", None),
        ("invalid", "model_format_error", None),
    ],
)
def test_attribution(phase, status, reward):
    class Device(WifiDevice):
        def execute_action(self, action):
            super().execute_action(action)
            if phase == "disconnect" and action.action_type == "click":
                raise ConnectionError("lost after dispatch")
            if phase == "disconnect_wait" and action.action_type == "wait":
                raise ConnectionError("lost after dispatch")
            if phase in ("miss", "native_miss", "verified"):
                self.wifi = False
            if phase == "anr" or (phase == "late_anr" and action.action_type == "wait"):
                self.target = "Settings isn’t responding"

    device = Device()
    device.logical_screen_size = (16, 8)
    output = ModelOutput(
        "[]" if phase == "invalid" else "[[12,3]]",
        "length" if phase == "truncated" else "stop",
    )

    def evidence(click, settled):
        return device.taps == [(12, 3)] and not settled.next_observation.pixels.any()

    with AndroidWorldSession(device, WifiTask()) as session:
        result = execute_sample(
            session,
            output,
            confirm_miss=evidence if phase == "verified" else None,
            accept_native_zero=phase not in ("miss", "verified"),
        )
    assert (result.status, result.reward) == (status, reward)
    assert device.taps == ([] if phase in ("invalid", "truncated") else [(12, 3)])
    if phase in ("disconnect", "disconnect_wait"):
        assert result.detail.startswith("click:" if phase == "disconnect" else "wait:")
    if phase == "native_miss":
        assert result.native_score == 0 and result.trainable
    if phase == "miss":
        assert result.native_score == 0 and not result.trainable


@pytest.mark.parametrize("visual", [False, True])
def test_overlapping_siblings_block_single_step_even_on_a_static_screen(
    tmp_path, visual
):
    class Launcher(WifiDevice):
        def get_state(self, **kwargs):
            state = super().get_state(**kwargs)
            nodes = state.forest.windows[0].tree.nodes
            root = nodes[0]
            root.is_clickable = False
            for i, label in enumerate(("Home", "Phone"), 1):
                root.child_ids.append(i)
                child = nodes.add(
                    unique_id=i,
                    text=label,
                    is_visible_to_user=True,
                    is_enabled=True,
                    is_clickable=label == "Phone",
                )
                child.bounds_in_screen.CopyFrom(root.bounds_in_screen)
            return state

    device = Launcher()
    device.logical_screen_size = (16, 8)
    output = ModelOutput("[12,3]")
    with AndroidWorldSession(device, WifiTask()) as session:
        if visual:
            with pytest.raises(StaleObservation, match="touch target"):
                run_visual_step(
                    session,
                    session.reset().pixels,
                    "Open Phone",
                    lambda *_: output,
                    tmp_path / "run",
                )
        else:
            result = execute_sample(session, output, accept_native_zero=True)
            assert result.reward is None and "touch target" in result.detail
    assert device.taps == []


def test_anr_after_cached_reset_stops_before_dispatch():
    device = WifiDevice()
    device.logical_screen_size = (16, 8)
    with AndroidWorldSession(device, WifiTask()) as session:
        session.reset()
        device.target = "Settings isn’t responding"
        result = execute_sample(session, ModelOutput("[12,3]"))

    assert result.status == "environment_error"
    assert result.reward is None
    assert result.action == Action("click", 12, 3)
    assert "precheck" in result.detail
    assert device.taps == []


@pytest.mark.parametrize(
    "failure",
    [
        EmulatorBootError("emulator reconnection timed out"),
        grpc.RpcError("screenshot RPC failed after reconnect"),
    ],
    ids=["emulator-reconnect-timeout", "screenshot-rpc-retry-failed"],
)
def test_precheck_screenshot_failures_return_unscored_sample(failure):
    class Device(WifiDevice):
        def __init__(self):
            super().__init__()
            self.fail_next_state_read = False
            self.executed_actions = []

        def get_state(self, wait_to_stabilize=False):
            if self.fail_next_state_read:
                self.fail_next_state_read = False
                raise failure
            return super().get_state(wait_to_stabilize=wait_to_stabilize)

        def execute_action(self, action):
            self.executed_actions.append(action.action_type)
            super().execute_action(action)

    device = Device()
    device.logical_screen_size = (16, 8)
    output = ModelOutput("[12,3]")

    with AndroidWorldSession(device, WifiTask()) as session:
        session.reset()
        device.fail_next_state_read = True
        result = execute_sample(session, output)

    assert result.status == "environment_error"
    assert result.detail.startswith("precheck:")
    assert type(failure).__name__ in result.detail
    assert result.output is output
    assert result.action == Action("click", 12, 3)
    assert result.native_score is None
    assert result.reward is None
    assert not result.trainable
    assert device.taps == []
    assert device.executed_actions == []
