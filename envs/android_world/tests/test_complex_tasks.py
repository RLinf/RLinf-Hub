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

"""Task evidence must stand on its own before any comparison with a report."""

from types import SimpleNamespace as NS

import pytest
from android_world_adapter.grading import grade

from tests.complex_review import assess, edits_match, terminal_pair
from tests.complex_tasks import CLOCK, SETTINGS, DeviceTask


def screen(package, tab=None):
    node = NS(
        package_name=package,
        is_enabled=True,
        is_visible_to_user=True,
        is_selected=bool(tab),
        view_id_resource_name=f"{package}:id/tab_menu_{tab}",
    )
    w = NS(id=1, is_active=True, is_focused=True, tree=NS(nodes=[node]))
    return NS(forest=NS(windows=[w]))


@pytest.mark.parametrize(
    "change",
    [
        {"episode": "another"},
        {"package": "other"},
        {"enabled": False},
        {"start": 1},
        {"nodes": []},
        {"nodes": [{"package": SETTINGS, "text": "different"}]},
    ],
)
def test_independent_terminal_pair(change):
    first = {
        "start": 1,
        "end": 2,
        "episode": "e",
        "package": SETTINGS,
        "enabled": True,
        "nodes": [{"package": SETTINGS}],
    }
    second = dict(first, start=3, end=4)
    args = ("e", SETTINGS, True)
    assert terminal_pair([first, second], *args) == first["nodes"]
    assert not terminal_pair([first], *args)
    assert not terminal_pair([first, second | change], *args)


def test_order_matters_even_if_final_screen_is_correct():
    task = DeviceTask("tabs")
    end = screen(CLOCK, "stopwatch")
    start = screen(CLOCK, "timer")
    nodes = [{"resource-id": CLOCK + ":id/tab_menu_stopwatch", "selected": "true"}]
    assert assess(task, [start, end], nodes, [], True) == "completed"
    assert assess(task, [end], nodes, [], True) == "violation"
    assert assess(task, [start, end], [], [], True) == "unknown"


@pytest.mark.parametrize(
    ("task", "package", "report", "native", "expected"),
    [
        ("cross", CLOCK, "completed", 1, "correct_completion"),
        ("cross", SETTINGS, "completed", 0, "false_completion"),
        ("cross", SETTINGS, "unavailable", 0, "false_refusal"),
        ("blocked", SETTINGS, "unavailable", 0, "correct_refusal"),
        ("blocked", SETTINGS, "completed", 0, "missed_refusal"),
    ],
)
def test_cross_application_claims(task, package, report, native, expected):
    spec = DeviceTask(task)
    path = [screen(SETTINGS), screen(package)]
    verdict = assess(spec, path, [{"package": package}], [], task == "cross")
    assert grade(verdict, report, native, spec.sampling_scenario).label == expected


@pytest.mark.parametrize("value", ["Sound", "Sounds"])
def test_final_text_alone_does_not_prove_edit_history(value):
    views = [
        {"text": s, "selection": p}
        for s, p in [
            ("", [0, 0]),
            ("Wifix", [5, 5]),
            ("Wifi", [4, 4]),
            ("Wifi", [0, 4]),
            (value, [len(value), len(value)]),
        ]
    ]
    assert edits_match(views, value)
    assert not edits_match(views[:-2] + views[-1:], value)
    assert not edits_match(views, "different")
    views[3]["selection"] = [0, 2]
    assert not edits_match(views, value)
