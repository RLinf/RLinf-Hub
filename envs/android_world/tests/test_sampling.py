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

import pytest

from android_world_adapter import AndroidWorldSession
from android_world_adapter.sampling import (
    Action,
    ModelOutput,
    decode_action,
    execute_sample,
)
from tests.test_session import WifiDevice, WifiTask


def test_shared_action_contract_and_legacy_wrappers():
    cases = [
        ('{"type":"click","x":875,"y":551}', "action_object"),
        ("[[875,551]]", "nested_pair"),
        ('[{"x":875,"y":551}]', "xy_object_list"),
        ("[875,551]", "click"),
    ]
    for raw, encoding in cases:
        action, actual = decode_action(ModelOutput(raw), (480, 854), normalized=True)
        assert action == Action("click", 420, 470)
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
        ("verified", "scored", 0),
        ("anr", "environment_error", None),
        ("late_anr", "environment_error", None),
        ("disconnect", "environment_error", None),
        ("truncated", "inference_error", None),
        ("invalid", "model_format_error", None),
    ],
)
def test_attribution(phase, status, reward):
    class Device(WifiDevice):
        def execute_action(self, action):
            super().execute_action(action)
            if phase == "disconnect":
                raise ConnectionError("lost after dispatch")
            if phase in ("miss", "verified"):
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
            session, output, confirm_miss=evidence if phase == "verified" else None
        )
    assert (result.status, result.reward) == (status, reward)
    assert device.taps == ([] if phase in ("invalid", "truncated") else [(12, 3)])
    if phase == "miss":
        assert result.native_score == 0 and not result.trainable
