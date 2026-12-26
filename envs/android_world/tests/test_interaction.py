# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise the experimental action contract through the video sampler."""

import json

import numpy as np
import pytest
from android_env.proto.a11y.android_accessibility_forest_pb2 import (
    AndroidAccessibilityForest,
)
from android_world_adapter import collect, interaction
from android_world_adapter.admission import export_group
from android_world_adapter.sampling import Action, StaleObservation, normalize_action
from android_world_adapter.trajectory import JsonActionCodec

from tests.test_admission import DONE, State, session, traced_backend


def screen(kind, changed=False):
    forest = AndroidAccessibilityForest()
    w = forest.windows.add(id=1, is_active=True, is_focused=True)
    w.bounds_in_screen.right, w.bounds_in_screen.bottom = 216, 480
    typing = kind == "input_text"
    node = w.tree.nodes.add(
        unique_id=1,
        package_name="example",
        is_visible_to_user=True,
        is_enabled=True,
        is_editable=typing,
        is_focused=typing,
        is_clickable=typing,
        is_scrollable=not typing,
        view_id_resource_name="example:id/body",
        text=("aHi 1b" if changed else "ab") if typing else "",
        text_selection_start=5 if changed else 1,
        text_selection_end=5 if changed else 1,
    )
    node.bounds_in_screen.CopyFrom(w.bounds_in_screen)
    if not typing:
        for i in (2, 3):
            node.child_ids.append(i)
            child = w.tree.nodes.add(
                unique_id=i,
                package_name="example",
                is_visible_to_user=True,
                text=str(i),
            )
            box = child.bounds_in_screen
            box.top = i * 100 - 50 * changed
            box.bottom, box.right = box.top + 30, 200
    return State(np.full((480, 216, 3), 200 * changed, np.uint8), forest, [])


def test_opt_in_only(tmp_path):
    default = JsonActionCodec(verified_only=True)
    extended = JsonActionCodec(verified_only=True, experimental_actions=True)

    def kinds(codec):
        return {
            k
            for choice in codec.schema((216, 480), ())["anyOf"]
            for k in choice["properties"]["type"]["enum"]
        }

    assert kinds(extended) - kinds(default) == {
        "input_text",
        "scroll",
        "gesture",
        "answer",
    }
    assert not kinds(default).intersection(interaction.EXTRA)
    with pytest.raises(ValueError):
        default.parse('{"type":"scroll","direction":"down"}')
    with pytest.raises(ValueError):
        JsonActionCodec(experimental_actions=True)
    with pytest.raises(ValueError, match="experiment mode"):
        collect.collect_group(
            "draft",
            None,
            source=tmp_path,
            folder=tmp_path,
            console_port=0,
            grpc_port=0,
            experimental_actions=True,
        )
    for text in ("", "x" * 81, "a\nb", "%s", "x;ls", None, "中"):
        with pytest.raises(ValueError):
            extended.parse(json.dumps({"type": "input_text", "text": text}))


def test_text_is_bound_to_the_focused_selection():
    action = Action("input_text", text="Hi 1")
    before = screen(action.type)
    after = screen(action.type, True)
    assert interaction.observe(action, before, after)
    field = after.forest.windows[0].tree.nodes[0]
    field.text = "Hi 1"
    assert interaction.observe(action, before, after) is None
    for attribute, value in (
        ("is_password", True),
        ("is_focused", False),
        ("text_selection_end", 2),
    ):
        live = screen(action.type)
        setattr(live.forest.windows[0].tree.nodes[0], attribute, value)
        with pytest.raises(StaleObservation):
            interaction.validate(before, live, action, session=None)


def test_scroll_requires_a_unique_pane_and_consistent_direction():
    before, after = screen("scroll"), screen("scroll", True)
    down = Action("scroll", direction="down")
    assert interaction.observe(down, before, after)
    assert interaction.observe(down, after, before) is None
    nodes = after.forest.windows[0].tree.nodes
    nodes[2].text = nodes[1].text
    assert interaction.observe(down, before, after) is None
    nodes[1].is_enabled = nodes[1].is_scrollable = True
    interaction.validate(after, after, down, session=None)
    assert interaction._target(after, "scroll") == nodes[1]
    nodes[2].is_enabled = nodes[2].is_scrollable = True
    with pytest.raises(StaleObservation):
        interaction.validate(after, after, down, session=None)
    across = Action(
        "gesture", start=(80, 160), end=(80, 260), hold=False, duration_ms=450
    )
    nodes[0].is_scrollable = False
    with pytest.raises(StaleObservation):
        interaction.validate(after, after, across, session=None)


@pytest.mark.parametrize(
    "reply",
    [
        '{"type":"input_text","text":"Hi 1"}',
        '{"type":"scroll","direction":"down"}',
        '{"type":"gesture","start":[500,750],"end":[500,250],"duration_ms":400,"hold":false}',
        '{"type":"answer","text":"星期五"}',
        DONE,
    ],
)
def test_diagnostic_group_never_exports(tmp_path, monkeypatch, reply):
    kind = json.loads(reply)["type"]
    calls = []
    devices = []

    def native(env, *args):
        field = env.get_state().forest.windows[0].tree.nodes[0]
        return field.text_selection_start, field.text_selection_end

    monkeypatch.setattr(interaction, "read_view", native)

    def make(**options):
        s = session(options["directory"])
        device = s.env
        devices.append(device)
        original = device.execute_adb_call
        changed = False

        def send(request):
            nonlocal changed
            if request.HasField("input_text") or list(request.generic.args)[:2] == [
                "shell",
                "input",
            ]:
                calls.append(request)
                changed = True
                device.publish()
            return original(request)

        device.get_state = lambda wait_to_stabilize=False: screen(kind, changed)
        device.execute_adb_call = send
        return s

    terminal = kind in ("answer", "completed")
    replies = traced_backend(*([reply] if terminal else [reply, DONE]) * 2)

    class Backend:
        def with_schema(self, schema):
            return replies

        def __call__(self, *args):
            raise AssertionError("missing schema")

    monkeypatch.setattr(collect, "ColdVideoSession", make)
    root = tmp_path / "group"
    group = collect.collect_group(
        "draft",
        Backend(),
        source=tmp_path,
        folder=root,
        console_port=0,
        grpc_port=0,
        experiment=True,
        experimental_actions=True,
    )
    assert not group.trainable
    assert json.loads((root / "experiment.json").read_text())["experimental_actions"]
    with pytest.raises(ValueError, match="Excluded"):
        export_group(group, tmp_path / "export")
    assert len(group.episodes) == 2
    for episode in group.episodes:
        assert episode.admission, (episode.status, episode.detail)
        assert ("experimental_actions" in episode.admission.reasons) == (
            kind != "completed"
        )
        assert episode.reward is None and episode.outcome == "unsupported"
    if kind == "answer":
        assert all(s.interaction_cache == "星期五" for s in devices)
        assert all(r.termination == "answer" for r in group.episodes)
        for r in group.episodes:
            assert set(r.admission.reasons) == {"experimental_actions", "unscored"}
    assert len(calls) == (0 if terminal else 2)
    for call in calls:
        if kind in ("scroll", "gesture"):
            assert list(call.generic.args) == [
                "shell",
                "input",
                "swipe",
                "108",
                "360",
                "108",
                "120",
                "400",
            ]
        else:
            assert call.input_text.text == "Hi%s1"


def test_scroll_stops_before_an_obscured_path():
    state = screen("scroll")
    window = state.forest.windows.add(id=2)
    window.bounds_in_screen.CopyFrom(state.forest.windows[0].bounds_in_screen)
    with pytest.raises(StaleObservation, match="Obscured"):
        interaction.execute(None, state, Action("scroll", direction="down"))


def test_click_must_focus_the_same_field(monkeypatch, tmp_path):
    before = screen("input_text")
    before.forest.windows[0].tree.nodes[0].is_focused = False
    after = screen("input_text")
    click = Action("click", x=30, y=50)
    assert interaction.observe(click, before, after)
    s = session(tmp_path / "diagnostic")
    monkeypatch.setattr(interaction, "confirm_input", lambda *_: True)
    assert collect._experimental_probe(s, click, before, after)
    assert "experimental_actions" in s.exclusions
    assert interaction.observe(click, after, after) is None
    after.forest.windows[0].tree.nodes[0].bounds_in_screen.bottom = 200
    before.forest.windows[0].tree.nodes[0].bounds_in_screen.bottom = 200
    keyboard = after.forest.windows.add(id=2, layer=1)
    keyboard.window_type = keyboard.TYPE_INPUT_METHOD
    keyboard.bounds_in_screen.CopyFrom(after.forest.windows[0].bounds_in_screen)
    keyboard.bounds_in_screen.top = 240
    assert interaction.observe(click, before, after)
    keyboard.bounds_in_screen.top = 180
    assert interaction.observe(click, before, after) is None
    del after.forest.windows[1]
    after.forest.windows[0].tree.nodes[0].view_id_resource_name = "other"
    assert interaction.observe(click, before, after) is None


def test_input_permit_does_not_allow_a_second_mutation(tmp_path):
    from android_env.proto.adb_pb2 import AdbRequest

    s = session(tmp_path / "episode")
    s.interaction = interaction
    s.records.append({"calls": [{"actuation": True}]})
    s._sending = Action("input_text", text="A")
    call = AdbRequest(input_text=AdbRequest.InputText(text="A"))
    with pytest.raises(RuntimeError, match="additional ADB actuation"):
        s._step_call(None, call, None)


@pytest.mark.parametrize(
    "selection,expected",
    [((0, 0), "Xab"), ((2, 2), "abX"), ((0, 2), "X"), ((0, 1), "Xb")],
)
def test_one_edit_contract(selection, expected):
    before, after = screen("input_text"), screen("input_text", True)
    initial, final = (s.forest.windows[0].tree.nodes[0] for s in (before, after))
    initial.text_selection_start, initial.text_selection_end = selection
    final.text = expected
    final.text_selection_start = final.text_selection_end = selection[0] + 1
    edit = Action("input_text", text="X")
    assert interaction.input_effect(edit, before, after)
    final.text_selection_start -= 1
    assert interaction.input_effect(edit, before, after) is None
    final.text_selection_start += 1
    final.text += "X"
    assert interaction.input_effect(edit, before, after) is None
    final.text = expected
    final.view_id_resource_name = "example:id/other"
    assert interaction.input_effect(edit, before, after) is None


def test_moving_the_entire_pane_is_not_a_scroll():
    before, after = screen("scroll"), screen("scroll", True)
    down = Action("scroll", direction="down")
    before.forest.windows[0].tree.nodes[0].bounds_in_screen.top = 50
    assert interaction.observe(down, before, after) is None
    # A collapsed header moved both anchors by exactly the pane offset.
    # Only new content in the exposed strip proves a reveal.
    nodes = after.forest.windows[0].tree.nodes
    nodes[0].child_ids.append(4)
    row = nodes.add(unique_id=4, is_visible_to_user=True, text="Battery")
    box = row.bounds_in_screen
    box.top, box.bottom, box.right = 360, 390, 200
    assert interaction.observe(down, before, after) is None
    box.top, box.bottom = 440, 470
    assert interaction.observe(down, before, after)
    assert interaction.observe(Action("scroll", direction="up"), before, after) is None
    before.forest.windows[0].tree.nodes[0].bounds_in_screen.top = 25
    assert interaction.observe(down, before, after)


def test_placeholder_requires_independent_focus_and_cursor(monkeypatch, tmp_path):
    s = session(tmp_path / "field")
    s.video.directory.mkdir()
    s.video.origin = 0
    s.last_tree = "field.json"
    before, after = screen("input_text"), screen("input_text", True)
    initial, final = (st.forest.windows[0].tree.nodes[0] for st in (before, after))
    initial.is_focused = False
    initial.actions.add(id=2)
    initial.text = initial.hint_text = "Label"
    initial.text_selection_start = initial.text_selection_end = -1
    action = Action("input_text", text="Hello")
    final.text = "Hello"
    final.bounds_in_screen.right -= 20
    native = iter([None, (1, 1), (0, 0), (2, 2), (5, 5)])
    monkeypatch.setattr(interaction, "read_view", lambda *args: next(native))
    for _ in range(2):
        with pytest.raises(StaleObservation, match="Native"):
            interaction.validate(before, before, action, session=s)
    interaction.validate(before, before, action, session=s)
    final.text = "He"
    assert collect._experimental_probe(s, action, before, after) is None
    final.text = "Hello"
    assert collect._experimental_probe(s, action, before, after) is None
    assert collect._experimental_probe(s, action, before, after)


def test_native_edit_needs_one_enabled_focused_view():
    import struct

    from android_world_adapter.view_state import edit_selection

    def key(i):
        return struct.pack(">cH", b"S", i)

    def string(value):
        return struct.pack(">cH", b"R", len(value)) + value

    fields = (
        b"id",
        b"misc:visibility",
        b"misc:enabled",
        b"focus:isFocused",
        b"text:selectionStart",
        b"text:selectionEnd",
    )
    index = (
        b"M"
        + key(7)
        + string(b"propertyIndex")
        + b"".join(key(i) + string(v) for i, v in enumerate(fields, 1))
        + key(0)
    )

    def node(focused=True, enabled=True, end=4):
        return (
            b"M"
            + key(1)
            + string(b"id/body")
            + key(2)
            + b"I"
            + bytes(4)
            + key(3)
            + struct.pack(">c?", b"Z", enabled)
            + key(4)
            + struct.pack(">c?", b"Z", focused)
            + key(5)
            + struct.pack(">ci", b"I", 2)
            + key(6)
            + struct.pack(">ci", b"I", end)
            + key(0)
        )

    assert edit_selection(node() + index, "id/body") == (2, 4)
    for data in (node(False), node(enabled=False), node(end=1), node() * 2):
        assert edit_selection(data + index, "id/body") is None


@pytest.mark.parametrize(
    "value,selection,operation,expected",
    [
        ("Name", (4, 4), "backspace", ("Nam", 3, 3)),
        ("Name", (1, 3), "backspace", ("Ne", 1, 1)),
        ("Name", (4, 4), "select_all", ("Name", 0, 4)),
        ("Alex", (0, 4), "backspace", ("", 0, 0)),
    ],
)
def test_explicit_edits_require_exact_readback(value, selection, operation, expected):
    before, after = screen("input_text"), screen("input_text", True)
    a, b = (x.forest.windows[0].tree.nodes[0] for x in (before, after))
    a.text = value
    a.text_selection_start, a.text_selection_end = selection
    b.text, b.text_selection_start, b.text_selection_end = expected
    action = Action("input_text", edit=operation)
    assert interaction.input_effect(action, before, after)
    b.text_selection_start += 1
    assert interaction.input_effect(action, before, after) is None


def test_gesture_and_answer_are_experiment_only():
    path = {
        "type": "gesture",
        "start": [250, 750],
        "end": [250, 250],
        "duration_ms": 500,
        "hold": True,
    }
    answer = {"type": "answer", "text": "中文"}
    edit = {"type": "input_text", "edit": "select_all"}

    def parse(data, enable=True):
        return normalize_action(
            data,
            (216, 480),
            normalized=True,
            allowed_apps=(),
            experimental_actions=enable,
        )

    for data in (path, answer, edit):
        with pytest.raises(ValueError):
            parse(data, False)
    assert parse(path).start == (54, 360) and parse(path).end == (54, 120)
    codec = JsonActionCodec(verified_only=True, experimental_actions=True)
    gesture = next(
        item["properties"]
        for item in codec.schema((216, 480), ())["anyOf"]
        if "gesture" in item["properties"]["type"]["enum"]
    )
    assert gesture["hold"]["enum"] == [False]
    with pytest.raises(ValueError, match="task-specific"):
        codec.parse(json.dumps(path))
    assert codec.parse(json.dumps(dict(path, hold=False)))["hold"] is False
    verified = JsonActionCodec(
        verified_only=True, experimental_actions=True, allow_drag=True
    )
    assert verified.parse(json.dumps(path)) == path
    assert parse(answer).terminal
    for bad in (
        dict(path, hold=1),
        dict(path, start=[-1, 5]),
        dict(path, end=[0, 1000]),
        dict(path, duration_ms=99999),
        dict(path, end=path["start"]),
        dict(answer, text="  "),
        dict(answer, text="line\nbreak"),
        dict(edit, text="x"),
        dict(edit, edit="paste"),
    ):
        with pytest.raises(ValueError):
            parse(bad)


def test_gesture_and_edit_issue_one_command(monkeypatch):
    from android_world.env import adb_utils

    calls = []
    monkeypatch.setattr(
        adb_utils,
        "issue_generic_request",
        lambda command, controller: calls.append(command),
    )
    for op in ("select_all", "backspace"):
        interaction.execute(None, screen("input_text"), Action("input_text", edit=op))
    interaction.execute(
        None,
        screen("scroll"),
        Action("gesture", start=(100, 300), end=(100, 100), duration_ms=600, hold=True),
    )
    assert calls == [
        ["shell", "input", "keycombination", "KEYCODE_CTRL_LEFT", "KEYCODE_A"],
        ["shell", "input", "keyevent", "KEYCODE_DEL"],
        ["shell", "input", "draganddrop", "100", "300", "100", "100", "600"],
    ]


def test_row_swap_is_indistinguishable_from_scrolling_past_a_repeated_title():
    before, after = screen("scroll"), screen("scroll")
    # A viewport over A, B, A shows A, B then B, A after scrolling one row.
    nodes = after.forest.windows[0].tree.nodes
    nodes[1].text, nodes[2].text = nodes[2].text, nodes[1].text
    drag = Action("gesture", start=(80, 310), end=(80, 210), duration_ms=500, hold=True)
    assert collect._experimental_probe(None, drag, before, after) is None


def test_repeated_title_at_opposite_edges_is_not_a_reorder():
    before, after = screen("scroll"), screen("scroll", True)
    # Two rows move up 50 px. One untitled row leaves, another enters.
    for state, top in ((before, 10), (after, 440)):
        nodes = state.forest.windows[0].tree.nodes
        nodes[0].child_ids.append(4)
        row = nodes.add(unique_id=4, is_visible_to_user=True, text="Untitled")
        box = row.bounds_in_screen
        box.top, box.bottom, box.right = top, top + 30, 200
    drag = Action("gesture", start=(80, 210), end=(80, 160), duration_ms=500, hold=True)
    down = Action("scroll", direction="down")
    assert collect._experimental_probe(None, drag, before, after) is None
    # The same frames could also show the first row being moved to the end.
    assert collect._experimental_probe(None, down, before, after) is None


def test_file_selection_and_verified_folder_drop(monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace

    from tests import goal_cases
    from tests.goal_driver import _file_effect

    before = screen("scroll")
    root, file, folder = before.forest.windows[0].tree.nodes
    root.is_enabled = file.is_enabled = folder.is_enabled = True
    file.is_clickable = folder.is_clickable = True
    file.text, folder.text = "Taxi.txt", "Receipts"
    selected = deepcopy(before)
    selected.forest.windows[0].tree.nodes[1].is_selected = True
    task = SimpleNamespace(
        name="files",
        goal=goal_cases.GOALS["files"],
        before={"files": {"./Taxi.txt": "a" * 64}},
    )
    s = SimpleNamespace(task=task, env=object(), exclusions=set())
    press = Action("long_press", x=80, y=210)
    assert _file_effect(s, press, before, selected)
    assert "experimental_actions" in s.exclusions

    after = deepcopy(selected)
    after.forest.windows[0].tree.nodes[1].is_visible_to_user = False
    for name in ("_foreground", "_resumed_package"):
        monkeypatch.setattr(goal_cases, name, lambda _: "example")
    checksum = "b" * 64
    monkeypatch.setattr(
        goal_cases, "_shell", lambda *_: f"{checksum}  ./Receipts/Taxi.txt"
    )
    drag = Action("gesture", start=(80, 210), end=(80, 310), duration_ms=700, hold=True)
    assert _file_effect(s, drag, selected, after) is None
    checksum = "a" * 64
    assert _file_effect(s, drag, selected, selected) is None
    assert _file_effect(s, drag, selected, after)


def test_scroll_rejects_new_and_resized_overlays():
    before, after = screen("scroll"), screen("scroll", True)
    action = Action("scroll", direction="down")
    popup = after.forest.windows.add(id=2, layer=1)
    popup.tree.nodes.add(package_name="com.android.systemui")
    popup.bounds_in_screen.right, popup.bounds_in_screen.bottom = 216, 30
    assert interaction.observe(action, before, after) is None
    before.forest.windows.add().CopyFrom(popup)
    assert interaction.observe(action, before, after)
    popup.bounds_in_screen.bottom = 180
    assert interaction.observe(action, before, after) is None


def _encode_trace(source):
    """Feed deterministic fixture frames into the actual recorder at their original times."""
    import time
    from types import SimpleNamespace
    from unittest.mock import patch

    from android_world_adapter import video

    from tests.test_video import frame

    recorder = video.EmulatorVideo(source.directory, 0)
    recorder.lossless = source.lossless

    def frames():
        for seq, (_, image) in enumerate(source.history):
            yield frame(image, seq)
        recorder.stop.set()

    recorder.stream = frames()
    stamps = iter([t for t, _ in source.history] + [time.perf_counter()])
    clock = SimpleNamespace(perf_counter=stamps.__next__, time_ns=time.time_ns)
    with patch.object(video, "time", clock):
        recorder._run()
    recorder.check()


@pytest.mark.parametrize("structured", [False, True])
def test_edit_sequence_with_stable_frames(tmp_path, monkeypatch, structured):
    from android_world_adapter.trajectory import ObservationPolicy, sample_trajectory

    s = session(tmp_path / "edit")
    if structured:
        from android_world_adapter.observations import Evidence

        s.video.close = lambda: _encode_trace(s.video)
        observed = []
        confirms = Evidence.confirms

        def trace(self, selection, files, root):
            observed.append(selection["tree"])
            return confirms(self, selection, files, root)

        monkeypatch.setattr(Evidence, "confirms", trace)
    device = s.env
    fields = [("", 0, 0), ("ab", 2, 2), ("a", 1, 1), ("a", 0, 1), ("z", 1, 1)]
    calls = []
    original = device.execute_adb_call

    def state(wait_to_stabilize=False):
        current = screen("input_text", len(calls) % 2)
        window = current.forest.windows[0]
        window.window_type = window.TYPE_APPLICATION
        field = window.tree.nodes[0]
        field.bounds_in_screen.bottom = 150
        field.text, field.text_selection_start, field.text_selection_end = fields[
            len(calls)
        ]
        return current

    def send(request):
        if request.HasField("input_text") or list(request.generic.args)[:2] == [
            "shell",
            "input",
        ]:
            calls.append(request)
            device.publish()
        return original(request)

    device.get_state, device.execute_adb_call = state, send
    monkeypatch.setattr(interaction, "read_view", lambda *_: fields[len(calls)][1:])

    replies = traced_backend(
        '{"type":"input_text","text":"ab"}',
        '{"type":"input_text","edit":"backspace"}',
        '{"type":"input_text","edit":"select_all"}',
        '{"type":"input_text","text":"z"}',
        '{"type":"answer","text":"z"}',
    )
    replies.with_schema = lambda schema: replies
    result = sample_trajectory(
        s,
        replies,
        max_steps=5,
        constrained=True,
        codec=JsonActionCodec(
            verified_only=True, experimental_actions=True, structured_editor=structured
        ),
        policy=ObservationPolicy(effect=collect._experimental_probe),
        verify=collect._verify,
    )
    assert result.termination == "answer", (result.status, result.detail)
    assert len(calls) == 4 and device.interaction_cache == "z"
    assert result.reward is None and not result.trainable
    if structured:
        from android_world_adapter.editor_audit import audit_editor, replay_editor
        from android_world_adapter.observations import read_events
        from PIL import Image

        assert "structured_editor" in result.admission.reasons
        assert not any("unverified_editor" in k for k in result.admission.reasons)
        folder = s.video.directory
        files = json.loads((folder / "episode.json").read_bytes())["files"]
        events = read_events(folder)
        # A seal shares turn checks. Standalone replay must read them afresh.
        once = [
            record[key]["tree"]
            for record in s.records
            for key in ("selected", "post")
            if key in record
        ]
        assert observed == once
        assert replay_editor(folder) == ()
        assert observed == once * 2
        missing = next(
            e
            for e in events
            if e["event"] == "input_read"
            and e["tree"] == s.records[1]["selected"]["tree"]
        )
        missing["selection"] = [0, 0]
        assert audit_editor(folder, s.records, events, files) == (
            "unverified_editor_observation",
        )
        events = read_events(folder)
        view = next(e for e in events if e["event"] == "editor_view")
        view["view"]["description"] = "changed"
        assert audit_editor(folder, s.records, events, files) == (
            "unverified_editor_observation",
        )
        # A valid observation still cannot lift a training exclusion.
        assert "experimental_actions" in result.admission.reasons
        raw = np.asarray(Image.open(folder / "01-raw.png"))
        shown = np.asarray(Image.open(folder / "01.png"))
        assert not shown[:150].any() and raw[:150].all()
        assert np.array_equal(shown[150:], raw[150:])
        assert (
            json.loads(
                (folder / "01.txt").read_text().splitlines()[-1].split(": ", 1)[1]
            )["text"]
            == "ab"
        )
    else:
        assert set(result.admission.reasons) == {"experimental_actions", "unscored"}


def test_editor_state_binds_window_and_native_read_without_claiming_screen_stability():
    before, after = screen("input_text"), screen("input_text", True)
    action = Action("input_text", text="Hi 1")
    source = interaction.EditorState.read(before)
    target = interaction.EditorState.read(after)
    assert source.effect(action, target) == interaction.input_effect(
        action, before, after
    )
    assert source.effect(Action("answer", text="Hi 1"), target) is None
    assert target.witness("post.json", (5, 5)) == {
        "tree": "post.json",
        "resource": "example:id/body",
        "selection": (5, 5),
        "value_sha256": interaction.digest(b"aHi 1b"),
    }
    after.pixels[:] = 0
    assert interaction.EditorState.read(after) == target
    after.forest.windows[0].id += 1
    assert source.effect(action, interaction.EditorState.read(after)) is None
    after.forest.windows[0].tree.nodes[0].is_password = True
    assert interaction.EditorState.read(after) is None


def test_editor_view_requires_opt_in_and_one_unobscured_field(tmp_path):
    with pytest.raises(ValueError):
        JsonActionCodec(verified_only=True, structured_editor=True)
    with pytest.raises(ValueError):
        collect.collect_group(
            "draft",
            None,
            folder=tmp_path,
            source=tmp_path,
            console_port=0,
            grpc_port=0,
            experiment=True,
            structured_editor=True,
        )
    st = screen("input_text")
    window = st.forest.windows[0]
    window.window_type = window.TYPE_APPLICATION
    field = window.tree.nodes[0]
    field.is_password = True
    assert interaction.EditorView.read(st) is None
    field.is_password = False
    overlay = st.forest.windows.add(id=7)
    overlay.bounds_in_screen.CopyFrom(window.bounds_in_screen)
    with pytest.raises(StaleObservation):
        interaction.EditorView.read(st)


def test_editor_view_keeps_original_video_and_detects_transient_outside_changes(
    tmp_path,
):
    from android_world_adapter.video import EmulatorVideo

    state = screen("input_text", True)
    win = state.forest.windows[0]
    win.window_type = win.TYPE_APPLICATION
    node = win.tree.nodes[0]
    node.bounds_in_screen.bottom = 180
    view = interaction.EditorView.read(state)
    raw = state.pixels
    image = view.render(raw)
    assert np.all(raw == 200)
    assert not image[:180].any() and np.array_equal(image[180:], raw[180:])
    video = EmulatorVideo(tmp_path, 0)
    video.origin = 0
    video._publish(1.0, raw)
    video.editor = view
    video.editor_change = 1.0
    cursor = raw.copy()
    cursor[50, 80] = 0
    video._publish(2.0, cursor)
    assert video.visible_change == 1.0 and video.last_pixel_change == 2.0
    outside = cursor.copy()
    outside[320, 80] = 0
    video._publish(3.0, outside)
    video._publish(4.0, cursor)
    assert video.visible_change == 4.0 and video.pixel_changes == [1.0, 2.0, 3.0, 4.0]
    node.text = "other"
    assert interaction.EditorView.read(state) != view


@pytest.mark.parametrize("editor", [False, True])
def test_unused_experiments_record_losslessly_and_keep_raw_admission(tmp_path, editor):
    from android_world_adapter.trajectory import sample_trajectory

    from tests.test_admission import verify_switch

    s = session(tmp_path / "full")
    s.experimental_recheck = not editor
    s.video.close = lambda: _encode_trace(s.video)
    backend = traced_backend(DONE)
    backend.with_schema = lambda schema: backend
    result = sample_trajectory(
        s,
        backend,
        max_steps=1,
        constrained=True,
        codec=collect.collection_codec(
            experimental_actions=editor, structured_editor=editor
        ),
        verify=verify_switch,
    )
    assert s.structured_editor is editor and s.video.lossless
    assert (s.video.directory / "screen.rgb.sha256").is_file()
    assert not list(s.video.directory.glob("*-raw.png"))
    assert result.trainable and result.reward == 0, (result.detail, result.exclusions)
