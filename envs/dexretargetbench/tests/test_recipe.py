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

from copy import deepcopy

import pytest
from dexretargetbench_hub.recipe import CUBOID_TASK_ID, compare


@pytest.fixture
def trace() -> dict:
    return {
        "seed": 0,
        "episode_id": "seed-0",
        "initial_targets": {"left_index_PIP": 0.0},
        "step_targets": {"left_index_PIP": 0.5},
        "finger_column": 0,
        "body_names": ["cube"],
        "tick_stride": 1,
        "end_tick": 2,
        "joint_layout": [("left_index_PIP", "position")],
        "frames": [
            {
                "seed": 0,
                "tick": tick,
                "done": False,
                "robot_q": [finger],
                "robot_dq": [0.0],
                "object_q": [],
                "object_dq": [],
                "bodies": {"cube": [0.0] * 13},
            }
            for tick, finger in enumerate((0.0, 0.5))
        ]
        + [{"seed": 0, "tick": 2, "done": True, "reason": "target_end"}],
    }


def test_compare_valid_trace(trace: dict) -> None:
    score = official_score()
    result = compare(trace, deepcopy(trace), score, deepcopy(score))
    assert result["terminal_reason"] == "target_end"
    assert result["state_max_abs"] == 0
    assert result["finger_response_rad"] == pytest.approx(0.5)


def official_score() -> dict:
    return {
        "task_id": CUBOID_TASK_ID,
        "seed": 0,
        "complete_valid_rollout": True,
        "termination_reason": "target_end",
        "n_frames": 3,
        "metrics": {
            key: {"value": 0.0, "status": "valid", "n_valid": 1}
            for key in (
                "object_position_error_cm",
                "object_orientation_error_deg",
                "success_rate_pct",
            )
        },
    }


@pytest.mark.parametrize(("field", "value"), [("reason", "error"), ("tick", 2.0)])
def test_compare_rejects_malformed_terminal(trace: dict, field: str, value) -> None:
    trace["frames"][-1][field] = value
    with pytest.raises(ValueError, match="target_end|state tick"):
        compare(trace, deepcopy(trace), official_score(), official_score())


@pytest.mark.parametrize("metrics", ["unavailable", {"success": None}])
def test_compare_rejects_malformed_reports(trace: dict, metrics) -> None:
    report = {**official_score(), "metrics": metrics}
    with pytest.raises(ValueError, match="official score"):
        compare(trace, deepcopy(trace), report, report)


@pytest.mark.parametrize("side", [0, 1])
def test_compare_rejects_conflicting_score_episode(trace: dict, side: int) -> None:
    reports = [official_score(), official_score()]
    reports[side]["episode_id"] = "seed-1"
    with pytest.raises(ValueError, match="official score"):
        compare(trace, deepcopy(trace), *reports)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("success_rate_pct", float("inf")),
        ("success_rate_pct", 101),
        ("success_rate_pct", -1),
        ("object_position_error_cm", -1),
        ("object_orientation_error_deg", -1),
    ],
)
def test_compare_rejects_invalid_official_metric(
    trace: dict, name: str, value: float
) -> None:
    report = official_score()
    report["metrics"][name]["value"] = value
    with pytest.raises(ValueError, match="official score"):
        compare(trace, deepcopy(trace), report, report)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", 1),
        ("finger_column", 1),
        ("joint_layout", [("other_joint", "position")]),
        ("initial_targets", {"left_index_PIP": 0.123}),
        ("step_targets", {"left_index_PIP": 0.123}),
    ],
)
def test_compare_rejects_mismatched_metadata(trace: dict, field: str, value) -> None:
    score = {"metrics": {"success": 0}}
    worker = {**trace, field: value}
    with pytest.raises(ValueError, match=field):
        compare(trace, worker, score, score)


def test_compare_requires_terminal_frame(trace: dict) -> None:
    trace["frames"].pop()
    score = {"metrics": {"success": 0}}
    with pytest.raises(ValueError, match="terminal"):
        compare(trace, deepcopy(trace), score, score)


def test_compare_rejects_matching_infinities(trace: dict) -> None:
    trace["frames"][0]["robot_dq"][0] = float("inf")
    score = {"metrics": {"success": 0}}
    with pytest.raises(ValueError, match="finite"):
        compare(trace, deepcopy(trace), score, score)


def test_compare_rejects_boolean_finger_states(trace: dict) -> None:
    trace["frames"][0]["robot_q"][0] = False
    trace["frames"][1]["robot_q"][0] = True
    with pytest.raises(ValueError, match="numeric state"):
        compare(trace, deepcopy(trace), official_score(), official_score())


@pytest.mark.parametrize("location", ["trace", "frame", "terminal", "score"])
def test_compare_rejects_boolean_seeds(trace: dict, location: str) -> None:
    report = official_score()
    target = {
        "trace": trace,
        "frame": trace["frames"][0],
        "terminal": trace["frames"][-1],
        "score": report,
    }[location]
    target["seed"] = False
    with pytest.raises(ValueError, match="seed|official score"):
        compare(trace, deepcopy(trace), report, report)


@pytest.mark.parametrize(
    ("coordinate", "error"),
    [
        (2**53 + 1, "float64"),
        (2**53 - 1, "tolerance"),
    ],
)
def test_compare_preserves_numeric_tolerance(
    trace: dict, coordinate: int, error: str
) -> None:
    trace["frames"][0]["robot_dq"][0] = 2**53
    worker = deepcopy(trace)
    worker["frames"][0]["robot_dq"][0] = coordinate
    with pytest.raises(ValueError, match=error):
        compare(trace, worker, official_score(), official_score())


def test_compare_rejects_extra_worker_body(trace: dict) -> None:
    worker = deepcopy(trace)
    worker["frames"][0]["bodies"]["extra"] = [0.0]
    score = {"metrics": {"success": 0}}
    with pytest.raises(ValueError, match="body"):
        compare(trace, worker, score, score)


def test_compare_rejects_broadcastable_shapes(trace: dict) -> None:
    worker = deepcopy(trace)
    worker["frames"][0]["object_dq"] = [0.0, 0.0]
    score = {"metrics": {"success": 0}}
    with pytest.raises(ValueError, match="shape"):
        compare(trace, worker, score, score)


@pytest.mark.parametrize("field", ["robot_q", "robot_dq", "bodies"])
def test_compare_rejects_state_missing_in_both_traces(trace: dict, field: str) -> None:
    trace["frames"][1][field] = {} if field == "bodies" else []
    score = {"metrics": {"success": 0}}
    with pytest.raises(ValueError, match="body|shape"):
        compare(trace, deepcopy(trace), score, score)


def test_compare_rejects_consistent_body_truncation(trace: dict) -> None:
    for frame in trace["frames"][:-1]:
        frame["bodies"]["cube"] = [0.0]
    score = {"metrics": {"success": 0}}
    with pytest.raises(ValueError, match="shape"):
        compare(trace, deepcopy(trace), score, score)


@pytest.mark.parametrize("tick", [0, 2])
def test_compare_rejects_duplicate_or_skipped_tick(trace: dict, tick: int) -> None:
    trace["frames"][1]["tick"] = tick
    score = {"metrics": {"success": 0}}
    with pytest.raises(ValueError, match="state tick"):
        compare(trace, deepcopy(trace), score, score)
