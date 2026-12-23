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

from types import SimpleNamespace as NS

import numpy as np
import pytest
from android_world_adapter import sampling, video
from android_world_adapter.trajectory import Decision, ObservationPolicy, _Episode


@pytest.mark.parametrize(
    "kind",
    [
        "success",
        "controls",
        "missing",
        "target",
        "already_sent",
        "cold_stale",
        "transient",
        "changed_parent",
        "changed_earlier",
        "owner_edge",
    ],
)
def test_recheck(kind, monkeypatch, tmp_path):
    monkeypatch.setattr(sampling, "sleep", lambda _: None)
    monkeypatch.setattr(
        video,
        "time",
        NS(monotonic=lambda: 6 if kind == "missing" else 4.6, sleep=lambda _: None),
    )
    session = object.__new__(video.VideoSession)
    session.video = video.EmulatorVideo(tmp_path, 0)
    session.video.origin = 0
    session.capture_state = lambda state, *args: state
    session.log = lambda *args, **kw: None
    session.requests = 1
    session._check_forests = []
    session.requires_initial_file = kind == "cold_stale"
    session.request_start = 1
    session.reply_time = 2 if kind == "missing" else 3
    session.dispatch = 2 if kind == "already_sent" else None
    box = NS(x_min=60, x_max=90, y_min=90, y_max=130)
    el = NS(is_enabled=True, is_clickable=False, text="item", bbox_pixels=box)
    ref = NS(
        pixels=np.zeros((480, 216, 3), np.uint8),
        ui_elements=[el],
        forest=make_tree(),
    )
    live = NS(**vars(ref))
    live.pixels = ref.pixels.copy()
    live.pixels[:2, :3] = 255
    if kind == "controls":
        live.ui_elements = []
    if kind in ("changed_parent", "changed_earlier"):
        modified = make_tree()
        modified.windows[0].tree.nodes[1].is_selected = True
        if kind == "changed_parent":
            live.forest = modified
        else:
            session._check_forests.extend([modified, ref.forest])
    if kind == "owner_edge":
        live.pixels[90, 60] = 255
    if kind == "target":
        live.pixels[101, 75] = 255
    session.env = NS(logical_screen_size=(216, 480), get_state=lambda **kw: live)
    session.video.history.append((0, ref.pixels))
    if kind == "transient":
        session.video.history.append((2, 255 - ref.pixels))
    if kind != "missing":
        session.video.history.append((4, live.pixels))
    ep = _Episode(
        session, ObservationPolicy(pixel_rechecks=1, max_replans=1), set(), None
    )
    a = sampling.Action("click", 75, 101)
    ep.steps.append(Decision(ref, "prompt", action=a))
    result = ep.check_freshness((216, 480))
    assert (result is live) == (kind == "success")
    assert len(ep.discarded) == int(kind != "success")
    if kind == "success":
        assert session.recovered and ep.steps[-1].dispatch_rechecks == 3
        assert session.recover_click((216, 480), ref, a) is None


def test_tree_recording(tmp_path):
    import json
    import time

    from google.protobuf.struct_pb2 import Struct

    session = object.__new__(video.VideoSession)
    session.video = video.EmulatorVideo(tmp_path, 0)
    session.video.origin = time.monotonic()
    session.video.latest = (session.video.origin, None, None)
    forest = Struct()
    forest.update({"windows": [{"id": 7, "tree": {"nodes": [{"text": "example"}]}}]})
    session.capture_state(NS(forest=forest), time.monotonic(), "observe")
    event = json.loads((tmp_path / "events.jsonl").read_text())
    assert 0 <= event["begin"] <= event["end"] <= event["t"]
    assert event["video_pts"] == 0 and event["wall_ns"] > 0
    node = json.loads((tmp_path / event["path"]).read_text())["windows"][0]["tree"][
        "nodes"
    ][0]
    assert node["text"] == "example"


def make_tree():
    from android_world.env.representation_utils import android_accessibility_forest_pb2

    forest = android_accessibility_forest_pb2.AndroidAccessibilityForest()
    w = forest.windows.add(id=3)
    w.bounds_in_screen.right = 216
    w.bounds_in_screen.bottom = 480
    for key, children, rect in [
        (45, [4], (0, 0, 216, 480)),
        (4, [91], (60, 90, 90, 130)),
        (91, [], (70, 95, 80, 112)),
    ]:
        n = w.tree.nodes.add(
            unique_id=key,
            window_id=3,
            is_enabled=True,
            is_visible_to_user=True,
            is_clickable=(key == 4),
        )
        n.child_ids.extend(children)
        b = n.bounds_in_screen
        b.left, b.top, b.right, b.bottom = rect
    return forest


def test_branch_resolution():
    from android_world_adapter.click_target import resolve_click

    f = make_tree()
    nodes = f.windows[0].tree.nodes
    nodes[0].is_clickable = True
    owner = resolve_click(f, 75, 101)
    assert owner.branch == (91, 4, 45) and owner.hops == 1 and owner.owner == 4
    nodes[1].is_checked = True
    assert resolve_click(f, 75, 101) != owner
    nodes[2].is_clickable = True
    assert resolve_click(f, 75, 101).hops == 0
    nodes[2].is_enabled = False
    assert resolve_click(f, 75, 101) is None


@pytest.mark.parametrize(
    "case",
    [
        "orphan",
        "cycle",
        "duplicate",
        "overlap",
        "window",
        "disabled",
        "invisible",
        "broken",
        "multiple_parents",
    ],
)
def test_refuse_ambiguous_tree(case):
    from android_world_adapter.click_target import resolve_click

    f = make_tree()
    w = f.windows[0]
    nodes = w.tree.nodes
    if case == "orphan":
        nodes[1].ClearField("child_ids")
    elif case == "cycle":
        nodes[2].child_ids.append(45)
    elif case == "duplicate":
        nodes[0].unique_id = 4
    elif case == "overlap":
        nodes.add().CopyFrom(nodes[2])
        nodes[-1].unique_id = 110
        nodes[1].child_ids.append(110)
    elif case == "window":
        f.windows.add().CopyFrom(w)
    elif case == "disabled":
        nodes[1].is_enabled = False
    elif case == "invisible":
        nodes[1].is_visible_to_user = False
    elif case == "broken":
        nodes[2].child_ids.append(300)
    else:
        nodes[0].child_ids.append(91)
    assert resolve_click(f, 75, 101) is None


def test_toggle_evidence_survives_renumbering_but_not_replacement():
    from android_world_adapter.device_evidence import clicked_toggle

    state = NS(forest=make_tree())
    window = state.forest.windows[0]
    window.is_active = window.is_focused = True
    nodes = window.tree.nodes
    for node in nodes:
        node.package_name = "test.package"
        node.class_name = "control"
    nodes[1].text = "Preference"
    nodes[2].is_checkable = True
    nodes[2].view_id_resource_name = "test:id/toggle"
    tap = sampling.Action("click", 75, 101)
    key, checked = clicked_toggle(state, tap)
    assert checked is False
    nodes[1].child_ids[0] = nodes[2].unique_id = 97
    nodes[2].is_checked = True
    assert clicked_toggle(state, tap) == (key, True)
    assert clicked_toggle(state, sampling.Action("click", 62, 101)) is None
    nodes[1].text = "Other"
    assert clicked_toggle(state, tap)[0] != key
    nodes[1].is_checkable = True
    assert clicked_toggle(state, tap) is None
    window.is_focused = False
    assert clicked_toggle(state, tap) is None


def preference_row():
    forest = make_tree()
    w = forest.windows[0]
    w.is_active = w.is_focused = True
    nodes = w.tree.nodes
    row, toggle = nodes[1], nodes[2]
    label = nodes.add(
        unique_id=92,
        window_id=w.id,
        is_enabled=True,
        is_visible_to_user=True,
        text="Wi-Fi",
        class_name="android.widget.TextView",
    )
    row.child_ids.append(92)
    label.bounds_in_screen.CopyFrom(toggle.bounds_in_screen)
    label.bounds_in_screen.left, label.bounds_in_screen.right = 61, 69
    for node in nodes:
        node.package_name = "com.android.settings"
    toggle.is_checkable = True
    toggle.class_name = "android.widget.Switch"
    toggle.view_id_resource_name = "android:id/switch_widget"
    return NS(
        forest=forest, pixels=np.zeros((480, 216, 3), np.uint8), ui_elements=["off"]
    )


@pytest.mark.parametrize(
    "fault",
    [
        "label",
        "switch",
        "empty_space",
        "second_toggle",
        "separate_button",
        "disabled",
        "overlay",
        "foreign",
        "new_label",
        "status_only",
        "no_change",
        "lost_focus",
        "outside_row",
        "covered_switch",
        "hidden_switch",
        "non_label",
        "overlap",
        "other_widget",
    ],
)
def test_row_switch_evidence(fault):
    from android_world_adapter.device_evidence import visual_candidate

    before, after = preference_row(), preference_row()
    w = after.forest.windows[0]
    _, row, toggle, label = w.tree.nodes
    toggle.is_checked = True
    after.pixels[95:112, 70:80] = 255
    x = {"switch": 75, "empty_space": 88}.get(fault, 64)
    if fault == "second_toggle":
        row.is_checkable = True
    elif fault == "separate_button":
        toggle.is_clickable = True
    elif fault == "disabled":
        toggle.is_enabled = False
    elif fault in ("overlay", "covered_switch"):
        cover = after.forest.windows.add(id=99)
        cover.bounds_in_screen.CopyFrom(
            (label if fault == "overlay" else toggle).bounds_in_screen
        )
    elif fault == "foreign":
        toggle.package_name = "other"
    elif fault == "new_label":
        label.text = "Bluetooth"
    elif fault == "status_only":
        after.pixels[:] = 0
        after.pixels[:10] = 255
    elif fault == "no_change":
        toggle.is_checked = False
    elif fault == "lost_focus":
        w.is_focused = False
    elif fault == "outside_row":
        toggle.bounds_in_screen.right = 110
    elif fault == "hidden_switch":
        toggle.is_visible_to_user = False
    elif fault == "non_label":
        label.class_name = "android.widget.Button"
    elif fault == "overlap":
        label.bounds_in_screen.right = 71
    elif fault == "other_widget":
        toggle.class_name = "android.widget.CheckBox"
    proof = visual_candidate(sampling.Action("click", x, 101), before, after)
    if fault in ("label", "switch"):
        assert proof and proof[0] == "checked"
    else:
        assert proof is None


@pytest.mark.parametrize(
    ("case", "enabled", "valid"),
    [
        ("label", True, True),
        ("switch", True, True),
        ("undo", False, True),
        ("unexplained", True, False),
        ("unrelated", True, False),
        ("same_label_other_package", True, False),
        ("drift_back", False, False),
        ("stale_before", True, False),
        ("miss", False, True),
        ("service_unreadable", None, False),
    ],
)
def test_wifi_service_must_agree_with_observed_action_history(case, enabled, valid):
    from android_world_adapter.phone_tasks import wifi_history_matches

    before, after = preference_row(), preference_row()
    after.forest.windows[0].tree.nodes[2].is_checked = True
    after.pixels[95:112, 70:80] = 255
    if case == "unrelated":
        for state in (before, after):
            state.forest.windows[0].tree.nodes[3].text = "Bluetooth"
    if case == "same_label_other_package":
        for state in (before, after):
            for n in state.forest.windows[0].tree.nodes:
                n.package_name = "other"
    action = NS(action_type="click", x=75 if case == "switch" else 64, y=101)
    on = NS(action=action, observation=before, next_observation=after)
    off = NS(action=action, observation=after, next_observation=before)
    history = (on,)
    if case in ("unexplained", "miss"):
        history = (NS(action=NS(action_type="open_app")),)
    if case == "undo":
        history = (on, off)
    if case == "stale_before":
        history = (on, on)
    assert wifi_history_matches(history, enabled) is valid
