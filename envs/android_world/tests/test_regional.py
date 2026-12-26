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

"""Device-independent checks for bounded experimental tap recovery."""

from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np
import pytest
from android_world_adapter import sampling, video
from android_world_adapter.regional import tap_region, tap_veto
from android_world_adapter.sampling import Action
from android_world_adapter.touch import owner_at
from android_world_adapter.trajectory import Decision, ObservationPolicy, _Episode

from tests.test_video_recovery import make_tree

SIZE = (216, 480)
TAP = Action("click", 75, 101)


def forest(text="Mon"):
    f = make_tree()
    w = f.windows[0]
    w.window_type = w.TYPE_APPLICATION
    w.is_active = w.is_focused = True
    w.tree.nodes[0].is_scrollable = True
    bar = f.windows.add(id=7)
    bar.window_type = bar.TYPE_SYSTEM
    b = bar.bounds_in_screen
    b.left, b.top, b.right, b.bottom = 0, 440, 216, 480
    n = bar.tree.nodes.add(unique_id=0, window_id=7, is_visible_to_user=True, text=text)
    n.bounds_in_screen.CopyFrom(b)
    n.bounds_in_screen.right = 48
    return f


@pytest.mark.parametrize(
    "change",
    [
        "label",
        "disabled",
        "checked",
        "moved",
        "focus",
        "overlay",
        "interactive",
        "window",
        "application",
        "removed",
    ],
)
def test_no_exemption_for_semantic_or_geometry_change(change):
    orig = forest()
    modified = forest("Tue")
    app, bar = modified.windows
    child = app.tree.nodes[2]
    if change == "label":
        child.text = "Other"
    if change == "disabled":
        child.is_enabled = False
    if change == "checked":
        child.is_checked = True
    if change == "moved":
        child.bounds_in_screen.left += 1
    if change == "focus":
        bar.is_focused = True
    if change == "overlay":
        modified.windows.add().CopyFrom(app)
    if change == "interactive":
        bar.tree.nodes[0].is_clickable = True
    if change == "window":
        bar.layer += 1
    if change == "application":
        bar.window_type = bar.TYPE_APPLICATION
    if change == "removed":
        del modified.windows[-1]
    assert tap_region(orig, [modified, orig], TAP, SIZE) is None


def test_masks_are_anchored_in_the_tree():
    orig = forest()
    region = tap_region(orig, [forest("Tue")], TAP, SIZE)
    image = np.zeros((480, 216, 3), np.uint8)
    for x, y, kind in [
        (2, 460, "passive"),
        (2, 50, "transient"),
        (75, 101, "visual_conflict"),
        (52, 465, "visual_conflict"),
        (87, 110, "visual_conflict"),
    ]:
        changed = image.copy()
        changed[y, x] = 1
        assert region.compare(image, changed) == kind
    assert tap_region(orig, [], TAP, SIZE) is None
    assert tap_region(orig, [orig], Action("long_press", 75, 101), SIZE) is None
    history = {0: owner_at(orig, TAP)}
    assert tap_veto(orig, TAP, history) == "missing_request"
    assert (
        tap_veto(orig, TAP, history, ("a", "a"), frozenset({0})) == "duplicate_request"
    )
    assert tap_veto(orig, TAP, history, ("a", "b")) == "unconfirmed_touch"
    assert tap_veto(orig, TAP, history, ("a", "b"), frozenset({0})) is None
    orig.windows[0].tree.nodes[0].is_scrollable = False
    assert not tap_region(orig, [orig], TAP, SIZE).transient


@pytest.mark.parametrize(
    "case",
    [
        "passive",
        "returned",
        "persistent",
        "unstable",
        "repeat",
        "new_decision",
        "missing",
        "changed",
        "intermediate",
        "stream",
        "strict",
        "consumed",
    ],
)
def test_cold_experimental_recheck(case, monkeypatch, tmp_path):
    monkeypatch.setattr(sampling, "sleep", lambda _: None)
    monkeypatch.setattr(
        video,
        "time",
        NS(
            perf_counter=lambda: 4.4,
            sleep=lambda _: None,
            time_ns=lambda: 1,
            monotonic_ns=lambda: 1,
        ),
    )
    s = video.VideoSession(None, None, directory=tmp_path, grpc_port=0)
    s.video.origin = 0
    s.requires_initial_file = True
    s.experimental_recheck = case != "strict"
    s.records = [{}]
    s.requests = 1
    s.selected = {"pts": 1}
    s.request_start, s.reply_time = 2, 3
    s.dispatch = 2.5 if case == "consumed" else None
    ref = NS(
        pixels=np.zeros((480, 216, 3), np.uint8),
        forest=forest(),
        ui_elements=[NS(text="Mon")],
    )
    live = deepcopy(ref)
    if case in ("returned", "persistent"):
        live.pixels[90:300, -2:] = 200
    else:
        live.forest = forest("Tue")
        live.ui_elements = [NS(text="Tue")]
        live.pixels[456, 20] = 200
    if case == "new_decision":
        s.records = [
            {
                "request_id": "a",
                "action_id": "q",
                "observation_id": "q",
                "receipt": 1,
                "post": {"tree": "t"},
                "effect": {"verdict": "changed"},
            },
            {"request_id": "b"},
        ]
        s.requests = 2
    if case in ("repeat", "new_decision"):
        s._touches[0] = owner_at(ref.forest, TAP)
    if case == "changed":
        live.pixels[99, 74] = 1
    last = deepcopy(ref if case == "returned" else live)
    other = deepcopy(last)
    if case == "unstable":
        other.forest.windows[0].tree.nodes[2].text = "changed"
    if case != "missing":
        s.video.history.append((1, ref.pixels))
    if case == "intermediate":
        s.video.history.append((2, 255 - ref.pixels))
    s.video.history.extend([(3, live.pixels), (4, last.pixels)])
    s.video.latest = (4, ref.pixels if case == "stream" else last.pixels, None)
    states = iter(
        [live] * (2 if case in ("returned", "persistent") else 1) + [last, other]
    )
    s.env = NS(logical_screen_size=SIZE, get_state=lambda **kwargs: next(states))
    ep = _Episode(s, ObservationPolicy(pixel_rechecks=1, max_replans=0), set(), None)
    ep.steps.append(Decision(ref, "test", action=TAP))
    if case in ("passive", "returned", "new_decision"):
        assert ep.check_freshness(SIZE) is other
        assert s.recovered and "experimental_recheck" in s.exclusions
        assert s.recheck_experimental_tap(SIZE, ref, TAP) is None
        assert len(list(tmp_path.glob("*regional*.png"))) == 2
    else:
        with pytest.raises(sampling.StaleObservation) as caught:
            ep.check_freshness(SIZE)
        failure = ep.failure(caught.value, "available", None, None)
        if case == "strict":
            assert failure.environment_fault == "undispatched_passive_drift"
            assert failure.regional_rejection is None
        if case == "changed":
            assert failure.environment_fault is None  # App pixels also changed.
        if case in ("unstable", "stream"):
            assert failure.environment_fault == "undispatched_recheck_rejected"
            assert failure.regional_rejection == (
                "changed_on_probe" if case == "unstable" else "stream_device_mismatch"
            )
        assert not s.exclusions
        if case == "unstable":
            assert len(list(tmp_path.glob("*regional*.png"))) == 2
    assert not list(tmp_path.glob("*.sending"))


def test_archive_replay_limits_and_missing_history(tmp_path):
    import json
    from fractions import Fraction

    from android_world_adapter.replay_regional import replay
    from google.protobuf.json_format import MessageToJson
    from PIL import Image

    av = pytest.importorskip("av")
    (tmp_path / "a.json").write_text(MessageToJson(forest()))
    (tmp_path / "b.json").write_text(MessageToJson(forest("Tue")))
    rgb = np.zeros((480, 216, 3), np.uint8)
    Image.fromarray(rgb).save(tmp_path / "00.png")
    with av.open(str(tmp_path / "screen.mp4"), "w") as mux:
        stream = mux.add_stream("libx264", rate=15)
        stream.width, stream.height = SIZE
        stream.codec_context.time_base = Fraction(1, 1000000)
        for pts in [0, 1000000]:
            if pts:
                rgb[450:470, 10:30] = 255
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = pts
            frame.time_base = stream.codec_context.time_base
            mux.mux(stream.encode(frame))
        mux.mux(stream.encode())
    events = [
        {
            "event": "request",
            "t": 0.1,
            "frame": 0,
            "observation_id": "q",
            "selected": {"tree": "a.json", "pts": 0},
        },
        {
            "event": "reply",
            "t": 1.1,
            "frame": 0,
            "finish_reason": "stop",
            "text": '{"type":"click","x":350,"y":211}',
        },
        {
            "event": "tree",
            "phase": "pre_dispatch",
            "path": "b.json",
            "begin": 1.2,
            "end": 1.3,
            "video_pts": 1,
        },
        {"event": "stale", "t": 1.4, "frame": 0, "reason": "controls"},
    ]

    def verdict(rows):
        (tmp_path / "events.jsonl").write_text(
            "".join(json.dumps({"episode_id": "same", **e}) + "\n" for e in rows)
        )
        return replay(tmp_path)[0]["verdict"]

    assert verdict(events) == "needs_live_pair"
    assert (
        verdict(events + [{"event": "dispatch", "action_id": "q"}])
        == "already_dispatched"
    )
    assert (
        verdict([{"event": "dispatch", "action_id": "p", "action": "click"}, *events])
        == "insufficient"
    )
    events[2]["video_pts"] = 0.5
    assert verdict(events) == "insufficient"
    events[2]["video_pts"] = 2.0
    assert verdict(events) == "insufficient"


def test_edge_excludes_neighboring_input():
    f = forest()
    neighbor = f.windows[0].tree.nodes.add(
        unique_id=92,
        window_id=f.windows[0].id,
        is_visible_to_user=True,
        is_editable=True,
    )
    f.windows[0].tree.nodes[0].child_ids.append(92)
    box = neighbor.bounds_in_screen
    box.left, box.top, box.right, box.bottom = 0, 55, 10, 73
    region = tap_region(f, [f], TAP, SIZE)
    assert region is not None
    image = np.zeros((480, 216, 3), np.uint8)
    changed = image.copy()
    changed[60, 1] = 255
    assert region.compare(image, changed) == "visual_conflict"


@pytest.mark.parametrize(
    "mapped,available",
    [
        ("org.other/.Home", True),
        (None, True),
        ("org.target/.Home", False),
        ("org.target/.Home", True),
    ],
)
def test_explicit_launch(monkeypatch, tmp_path, mapped, available):
    from android_world.env import adb_utils
    from android_world_adapter.device_evidence import launch_activity

    monkeypatch.setattr(adb_utils, "get_adb_activity", lambda name: mapped)
    calls = []
    monkeypatch.setattr(
        adb_utils, "start_activity", lambda component, *a, **kw: calls.append(component)
    )
    task = NS(params={"app": "Example", "package": "org.target"}, available=available)
    s = video.VideoSession(
        NS(controller=object()), task, directory=tmp_path, grpc_port=0
    )
    s.records = [{"observation_id": "q"}]
    s.requests = 1
    s.log = lambda *a, **kw: None
    s.snapshot = lambda *a: {}
    action = Action("open_app", app_name="example")
    if not available or mapped != "org.target/.Home":
        with pytest.raises(RuntimeError, match="component"):
            s.prepare(action, NS(forest=None))
        assert "action_id" not in s.records[0] and not calls
    else:
        s.prepare(action, NS(forest=None))
        s._execute_action(action.to_android_world())
        assert calls == [launch_activity("example", "org.target")]


def test_passive_handoff_requires_the_bound_pair_and_unbroken_window(tmp_path):
    from android_world_adapter.admission import artifact_digests
    from android_world_adapter.observations import Evidence
    from android_world_adapter.regional import passive_handoff
    from google.protobuf.json_format import MessageToJson
    from PIL import Image

    (tmp_path / "screen.rgb.sha256").write_bytes(b"digest")
    (tmp_path / "start").write_text(MessageToJson(forest()))
    image = np.zeros((480, 216, 3), np.uint8)
    Image.fromarray(image).save(tmp_path / "00.png")
    image[455, 12] = 255
    events = [
        {"event": "request", "frame": 0, "t": 1},
        {"event": "reply", "frame": 0, "t": 2},
    ]
    for i, tree in enumerate(("probe1", "probe2", "executor")):
        (tmp_path / tree).write_text(MessageToJson(forest("Tue")))
        Image.fromarray(image).save(tmp_path / (tree + ".png"))
        events.append(
            {
                "event": "tree",
                "phase": "pre_dispatch",
                "path": tree,
                "begin": 2.1 + i,
                "end": 2.2 + i,
                "video_pts": 1.5,
            }
        )
        if i < 2:
            events.append(
                {
                    "event": "regional_read",
                    "frame": 0,
                    "t": 2.3 + i,
                    "tree": tree,
                    "image": tree + ".png",
                }
            )
    events.extend(
        [
            {"event": "regional_recheck", "frame": 0, "t": 3.5},
            {"event": "validated", "frame": 0, "t": 4},
        ]
    )
    record = {
        "action": TAP.as_dict(),
        "selected": {"tree": "start", "pts": 0},
        "pre": {"tree": "probe2", "image": "executor.png"},
        "calls": [{"actuation": True, "sent": 4.3, "last_pixel_change": 1.5}],
    }
    checks = NS(
        root=tmp_path,
        records=[record],
        evidence=Evidence(events),
        files=artifact_digests(tmp_path),
        changes=[1.5],
    )
    assert passive_handoff(checks, 0)
    checks.changes.append(4.1)
    assert not passive_handoff(checks, 0)
    checks.changes.pop()
    checks.evidence.by_kind["regional_read"].pop()
    assert not passive_handoff(checks, 0)
