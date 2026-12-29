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
