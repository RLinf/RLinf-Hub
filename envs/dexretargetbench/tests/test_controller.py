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

from unittest.mock import Mock, call

import pytest
from dexretargetbench_hub import controller
from dexretargetbench_hub.controller import FINGER, probe_targets


@pytest.fixture
def hello() -> dict:
    return {
        "protocol": "h2r-evaluation-v2",
        "task_id": "cuboid",
        "joint_names": ["left_wrist_joint", FINGER, "right_wrist_joint"],
        "joint_controls": ["pose", "position", "pose"],
        "ctrl_limited": [False, True, False],
        "ctrl_range": [None, [0, 1.7453], None],
        "environment": {"table": {"pos_m": [0.1, 0, 0.7]}},
        "object": {"parts": {"cube": "cube_body"}},
    }


def test_floating_wrists_and_finger_column(hello: dict) -> None:
    targets, bodies, finger_column = probe_targets(hello, "cuboid")
    assert targets["left_wrist_joint"] == pytest.approx([0.1, -0.15, 1.05, 1, 0, 0, 0])
    assert targets["right_wrist_joint"] == pytest.approx([0.1, 0.15, 1.05, 1, 0, 0, 0])
    assert targets[FINGER] == 0
    assert bodies == ["cube_body"]
    assert finger_column == 7


def test_wrong_task(hello: dict) -> None:
    with pytest.raises(ValueError, match="task ID"):
        probe_targets(hello, "other")


def test_out_of_range_finger_target(hello: dict) -> None:
    hello["ctrl_range"][1] = [0, 0.4]
    with pytest.raises(ValueError, match=FINGER):
        probe_targets(hello, "cuboid")


def test_duplicate_joint_names_rejected(hello: dict) -> None:
    hello["joint_names"].append(FINGER)
    with pytest.raises(ValueError, match="Duplicate joint names"):
        probe_targets(hello, "cuboid")


@pytest.mark.parametrize(
    ("frame", "error"),
    [
        ({"tick": 0, "seed": 0}, "state tick"),
        ({"tick": 1, "seed": 0, "episode_id": "other"}, "episode ID"),
    ],
)
def test_probe_retries_startup_and_rejects_bad_frames(
    hello: dict, monkeypatch: pytest.MonkeyPatch, frame: dict, error: str
) -> None:
    hello.update(episodes=[{"episode_id": "test", "seed": 0}], dt_s=1 / 30, end_tick=4)
    state = {
        "type": "frames",
        "done": False,
        "episodes": [{"done": False, "tick": 0, "seed": 0}],
    }
    stream = Mock()
    stream.connect.side_effect = [ConnectionRefusedError, None]
    monkeypatch.setattr(controller.socket, "socket", lambda *_: stream)
    stream.__enter__ = Mock(return_value=stream)
    stream.__exit__ = Mock(return_value=False)
    recv = Mock(
        side_effect=[hello, state, {**state, "episodes": [{"done": False, **frame}]}]
    )
    monkeypatch.setattr(controller.client, "receive", recv)
    monkeypatch.setattr(controller.client, "start_request", Mock())
    send = Mock()
    monkeypatch.setattr(controller.client, "send", send)
    with pytest.raises(ValueError, match=error):
        controller.run_probe("probe.sock", "cuboid")
    assert stream.connect.call_args_list == [call("probe.sock"), call("probe.sock")]
    assert send.call_count == 2
