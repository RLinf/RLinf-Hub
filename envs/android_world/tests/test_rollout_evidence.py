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

"""Regression checks for collection-only business reads."""

import pytest

from tests.rollout_evidence import business_delta, checked_choice, windowed_effect


def journal():
    def read(phase, t, v):
        return {
            "event": "business_read",
            "phase": phase,
            "observation_id": "a",
            "request_id": "r",
            "begin": t - 0.5,
            "t": t,
            "activity": "p/A",
            "facts": {"items": v},
        }

    return [
        {"event": "request", "frame": 0, "observation_id": "a", "t": 0},
        {"event": "reply", "frame": 0, "request_id": "r", "t": 1},
        read("before", 2, 0),
        read("before", 3, 0),
        {"event": "dispatch", "action_id": "a", "t": 4},
        {
            "event": "adb",
            "action_id": "a",
            "actuation": True,
            "sent": 5,
            "ack": 6,
            "t": 6.1,
        },
        {"event": "receipt", "action_id": "a", "t": 7},
        {"event": "tree", "path": "t1", "begin": 7.1, "end": 7.2},
        dict(read("after", 8, 1), tree="t1"),
        {"event": "effect_read", "tree": "t1", "t": 8.1, "frame": 0},
        {"event": "tree", "path": "t2", "begin": 8.2, "end": 8.3},
        dict(read("after", 9, 1), tree="t2"),
        {"event": "effect_read", "tree": "t2", "t": 9.1, "frame": 0},
    ]


def test_reports_only_the_measured_delta():
    events = journal()
    assert business_delta(events, "a") == {"fields": ["items"], "activity": False}
    for e in events[-5::3]:
        e["facts"]["items"] = 0
    assert business_delta(events, "a") == {"fields": [], "activity": False}


@pytest.mark.parametrize(
    "change",
    [
        {"begin": 6},
        {"tree": "t1"},
        {"tree": None},
        {"t": 10},
        {"request_id": "another"},
        {"facts": {"items": 0}},
        {"activity": "p/B"},
    ],
)
def test_unbound_or_unstable_read(change):
    events = journal()
    events[-2].update(change)
    assert business_delta(events, "a") is None


def test_missing_read_or_extra_dispatch():
    events = journal()
    assert business_delta(events[:-1], "a") is None
    events.insert(6, {"event": "dispatch", "action_id": "b", "t": 6.4})
    assert business_delta(events, "a") is None


def test_preparation_requires_an_unoccupied_centre():
    from android_env.proto.a11y.android_accessibility_forest_pb2 import (
        AndroidAccessibilityForest,
    )

    from tests.rollout_evidence import clear_point, screen_key

    forest = AndroidAccessibilityForest()
    w = forest.windows.add(is_active=True, is_focused=True)

    def add():
        n = w.tree.nodes.add(
            is_clickable=True, is_enabled=True, is_visible_to_user=True
        )
        n.bounds_in_screen.right = 120
        n.bounds_in_screen.bottom = 180
        return n

    add()
    original = screen_key(forest)
    assert clear_point(forest, (120, 180)) == (60, 90)
    add().text = "Other action"
    assert screen_key(forest) != original
    with pytest.raises(ValueError):
        clear_point(forest, (120, 180))


def test_shadow_read_does_not_replace_the_trained_effect(monkeypatch, tmp_path):
    from android_world_adapter.observations import read_events
    from android_world_adapter.trajectory import ObservationPolicy

    from tests import rollout_evidence
    from tests import test_admission as fixture

    class Instrumented(rollout_evidence.StateReads, fixture.VideoSession):
        pass

    monkeypatch.setattr(fixture, "VideoSession", Instrumented)
    monkeypatch.setattr(rollout_evidence, "_foreground", lambda _: "p")
    monkeypatch.setattr(rollout_evidence, "_resumed_activity", lambda _: "p/A")
    s = fixture.session(tmp_path / "trace")
    s.task.read_business_state = lambda env: {"enabled": bool(env.wifi)}
    result = fixture.traced_episode(
        s,
        fixture.CLICK,
        fixture.DONE,
        verify=fixture.verify_switch,
        policy=ObservationPolicy(
            effect=windowed_effect(lambda *_: fixture.Effect("changed", "sample"))
        ),
    )
    assert result.trainable, (result.detail, result.exclusions)
    events = read_events(tmp_path / "trace")
    aid = next(e["action_id"] for e in events if e["event"] == "dispatch")
    (early,) = [e for e in events if e["event"] == "execution_read"]
    assert early["observation_id"] == aid and early["facts"] == {"enabled": True}
    assert next(e["t"] for e in events if e["event"] == "receipt") <= early["begin"]
    assert early["t"] <= next(e["t"] for e in events if e["event"] == "effect_read")
    assert business_delta(events, aid) == {"fields": ["enabled"], "activity": False}


def test_bound_value_requires_the_specific_transition():
    owner = {"package": "example"}
    previous = {"facts": {"option": 1, "other": 0}, "activity": "example/A"}
    current = {"facts": {"option": 2, "other": 0}, "activity": "example/A"}
    assert checked_choice(previous, current, owner, ("option", 2)) is True
    for invalid in [
        None,
        previous,
        dict(current, activity="example/B"),
        dict(current, facts={"option": 2, "other": 1}),
    ]:
        assert checked_choice(previous, invalid, owner, ("option", 2)) is None
    assert checked_choice(previous, current, owner, ("option", 3)) is None
    assert (
        checked_choice(previous, current, {"package": "other"}, ("option", 2)) is None
    )


def test_choice_cannot_replace_a_custom_probe():
    with pytest.raises(ValueError):
        windowed_effect(lambda *_: None, bind_choice=lambda *_: ("option", 2))


@pytest.mark.parametrize("value", [2, 3])
def test_checked_probe_reads_each_tree_and_never_substitutes_for_pixels(
    monkeypatch, value
):
    from copy import deepcopy
    from dataclasses import asdict
    from types import SimpleNamespace

    from android_world_adapter import collect, device_evidence
    from android_world_adapter.sampling import Action
    from android_world_adapter.touch import owner_at

    from tests.test_video_recovery import preference_row

    before = preference_row()
    action = Action("click", 75, 101)
    owner = asdict(owner_at(before.forest, action))
    package = owner["package"]
    monkeypatch.setattr(device_evidence, "_foreground", lambda _: package)
    monkeypatch.setattr(device_evidence, "_resumed_package", lambda _: package)
    activity = f"{package}/A"
    reads, witnesses = [], []
    values = iter((2, value))

    def read(phase, *, tree, binding):
        reads.append((phase, tree, binding))
        return {"facts": {"choice": next(values)}, "activity": activity}

    session = SimpleNamespace(
        records=[{"owner": owner}],
        requests=1,
        last_tree="t1",
        env=object(),
        _prior={"activity": activity, "facts": {"choice": 1}},
        _business_read=read,
        _post_reads=0,
        log=lambda kind, **event: witnesses.append(event["tree"]),
    )
    probe = windowed_effect(collect._probe, bind_choice=lambda *_: ("choice", 2))
    after = deepcopy(before)
    after.ui_elements = ["on"]
    after.forest.windows[0].tree.nodes[2].is_checked = True
    assert probe(session, action, before, after) is None
    assert reads == [("after", "t1", ("choice", 2))]
    session.last_tree = "t2"
    after.pixels[95:112, 70:80] = 255
    effect = probe(session, action, before, after)
    if value == 2:
        assert effect.verdict == "changed"
    else:
        assert effect is None
    session.last_tree = "t3"
    assert probe(session, action, before, after) is None
    assert reads == [("after", t, ("choice", 2)) for t in ("t1", "t2")]
    assert witnesses == (["t2"] if value == 2 else [])


def test_event_mirror_preserves_queue_and_does_not_assign_actions(tmp_path):
    import json
    from types import SimpleNamespace

    from android_env.components.a11y.a11y_servicer import A11yServicer
    from android_env.proto.a11y.a11y_pb2 import EventRequest

    from tests.rollout_evidence import record_system_events

    service = A11yServicer(latest_forest_only=True)
    service.resume()
    session = SimpleNamespace(
        env=SimpleNamespace(service=service),
        video=SimpleNamespace(origin=0.0),
        episode_id="test",
    )
    path = tmp_path / "system.jsonl"
    event = EventRequest(event={"event_type": "TYPE_VIEW_CLICKED"})
    with pytest.raises(RuntimeError), record_system_events(session, path):
        service.SendEvent(event, None)
        service.SendEvent(event, None)
        raise RuntimeError("stop replay")
    service.SendEvent(event, None)
    assert service.gather_events() == [event] * 3
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["t"] <= rows[1]["t"]
    assert all(r["event"] == dict(event.event) and "action_id" not in r for r in rows)


def test_frame_witness_cannot_turn_a_pending_effect_into_success(monkeypatch):
    import threading
    from types import SimpleNamespace as NS

    from android_world_adapter import observations

    from tests import rollout_evidence as evidence

    class Probe:
        def _probe(self, *args):
            return self.result

    class Trial(evidence.FrameWitness, Probe):
        def snapshot(self, state, phase):
            return {"image": phase, "tree": self.last_tree}

        def log(self, kind, **row):
            pairs.append((kind, row))

    pairs = []
    s = Trial()
    s.dispatch, s.requests, s.result = 1, 1, None
    s.video = NS(
        cv=threading.Condition(),
        latest=(1.5, 2, None),
        origin=0,
        last_change=1,
        visible_change=1,
        same_pixels=lambda a, b: a == b,
    )
    monkeypatch.setattr(observations, "same_controls", lambda a, b, _: a == b)
    monkeypatch.setattr(evidence, "time", NS(perf_counter=iter(range(2, 10)).__next__))

    def probe(t, pixel=2):
        s.last_tree = t
        return s._probe(NS(ready=None), None, True, NS(pixels=pixel))

    assert probe("a") is None
    s.dispatch = 2
    assert probe("b") is None
    s.video.visible_change = 3.5
    assert probe("c") is None
    assert probe("d", 3) is None
    assert probe("e") is None
    assert not pairs
    assert probe("f") is None
    assert len(pairs) == 1 and pairs[0][1]["first_tree"] == "e"
    s.result = object()
    assert probe("g") is s.result


def test_business_observation_needs_independent_agreement():
    from tests.rollout_evidence import business_outcome

    a = {"begin": 1, "end": 2, "state": {"value": 1}, "answer": ""}
    b = dict(a, begin=3, end=4)

    def observe(second, success=True):
        return business_outcome(
            [a, second], judge=lambda *_: "completed", primary=lambda *_: success
        )

    assert observe(b) == "completed"
    assert observe(b, False) is None
    assert observe(dict(b, state={"value": 0})) is None
    assert observe(dict(b, begin=1)) is None


def test_callback_tracks_up_id_and_receiver():
    from tests.callback_evidence import callback_id, trace_index

    trace = []
    history = []
    for kind, key in (("DOWN", 1), ("UP", 2)):
        trace.extend(
            [
                f"enqueueDispatchEntriesLocked(inputChannel=ab p/App (server), id={key:#x})",
                f"B|42|deliverInputEvent src=0x1002 eventTimeNano=1000000 id={key:#x}",
                f"F|42|deliverInputEvent|{key}",
            ]
        )
        history.append(
            f"MotionEvent(deviceId=-1, eventTime=1000000, source=TOUCHSCREEN, displayId=0, action={kind}, flags=0, pointers=[0: (5.0, 7.0)])"
        )
    owner = {"package": "p", "bounds": [1, 1, 10, 10], "role": "Button"}
    call = {"command": "tap", "x": 5, "y": 7}
    args = trace_index("\n".join(trace)), "\n".join(history), owner, call
    ctx = {**owner, **call, "ms": 1, "id": "0x2"}
    event = {
        "phase": "performClick",
        "ctx": ctx,
        "sameView": True,
        "listenerReturned": True,
    }
    msg = {"package": "p", "pid": 42, "record": event}
    assert callback_id(*args, [msg]) == "0x2"
    owner["bounds"] = tuple(owner["bounds"])
    assert callback_id(*args, [msg]) == "0x2"
    assert (
        callback_id(args[0], args[1], dict(owner, bounds=(1, 1, 9, 10)), call, [msg])
        is None
    )
    assert callback_id(*args, [msg, msg]) is None
    assert callback_id(*args, [dict(msg, pid=43)]) is None
    assert callback_id(*args, [dict(msg, record=dict(event, sameView=False))]) is None
    assert (
        callback_id(*args, [dict(msg, record=dict(event, ctx=dict(ctx, id="0x1")))])
        is None
    )


def test_callback_replay_needs_two_fresh_matching_reads_and_stays_excluded():
    from types import SimpleNamespace as NS

    prior = {"activity": "p/A", "facts": {"value": 1}}
    action = NS(type="click")

    def read(values, witness):
        session = NS(
            records=[{"owner": {"package": "p"}}],
            _prior=prior,
            _post_reads=0,
            last_tree="a",
            exclusions=set(),
            _business_read=lambda *a, **kw: next(values),
        )
        probe = windowed_effect(lambda *_: None, replay_click=witness)
        first = probe(session, action, None, None)
        session.last_tree = "b"
        second = probe(session, action, None, None)
        return first, second, session.exclusions

    def callback(session):
        assert "callback_replay" in session.exclusions
        return "unique"

    first, second, reasons = read(iter([prior, prior]), callback)
    assert first == second and first.verdict == "no_effect" and reasons
    changed = dict(prior, facts={"value": 2})
    a, b, excluded = read(iter([changed, changed]), callback)
    assert a == b and a.verdict == "changed" and "callback_replay" in excluded
    assert read(iter([changed, changed]), lambda _: None)[:2] == (None, None)
    assert read(iter([changed, prior]), callback)[:2] == (a, None)
    assert read(iter([prior, prior]), None) == (None, None, set())
    for changed in (None, dict(prior, activity="p/B"), dict(prior, facts={"value": 2})):
        assert read(iter([prior, changed]), callback)[:2] == (first, None)
    assert read(iter([prior, prior]), lambda _: None)[:2] == (None, None)


def test_witness_is_bound_to_one_dispatch(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from android_world_adapter.admission import file_digest

    from tests import callback_evidence as cb

    calls = []
    journal = []

    def capture(call, since):
        calls.append(since)
        return "queue", "trace", []

    monkeypatch.setattr(cb, "callback_id", lambda *_: "event-id")
    witness = cb.replay_witness(capture)
    record = {"action_id": "a", "calls": [{"actuation": True, "sent": 1}], "owner": {}}
    session = NS(
        records=[record],
        video=NS(origin=2, directory=tmp_path),
        log=lambda kind, **msg: journal.append(msg),
    )
    assert witness(session) is None
    assert not calls
    record.update(action_id="b", receipt=2)
    assert witness(session) == witness(session) == file_digest(tmp_path / "b.proof")
    assert calls == [3] and len(journal) == 1
    assert "action_id" not in journal[0] and journal[0]["observation_id"] == "b"
    record.update(action_id="c")
    assert witness(session) is None
    assert not (tmp_path / "c.proof").exists()


def test_shadow_read_cannot_replace_or_invalidate_primary_reads():
    events = journal()
    extra = {"event": "business_read", "observation_id": "a", "phase": "shadow"}
    assert business_delta([*events, extra], "a") == business_delta(events, "a")
    assert business_delta([*events[:-1], extra], "a") is None


def test_navigation_queue_link_is_scoped_to_one_input_and_message():
    from tests.callback_evidence import navigation_message

    tag = {"id": "up", "tid": 3, "msg": 7}
    ctx = {"id": "up", "bounds": [0, 0, 10, 10]}
    events = [
        {"phase": "input", "action": 1, "id": "up"},
        dict(phase="enqueue", ok=True, **tag),
        {"phase": "post", "ctx": ctx},
        dict(phase="begin", **tag),
        {"phase": "remove", "ctx": ctx, "origin": tag, "result": True},
        dict(phase="end", **tag),
    ]
    assert navigation_message(events, "up") == events[1]
    assert navigation_message(events, "other") is None
    assert navigation_message(events * 2, "up") is None
    for i in range(len(events)):
        assert navigation_message(events[:i] + events[i + 1 :], "up") is None
    for change in ({"tid": 4}, {"msg": 8}, {"id": "down"}):
        assert (
            navigation_message([*events[:-1], dict(events[-1], **change)], "up") is None
        )
    events[3], events[4] = events[4], events[3]
    assert navigation_message(events, "up") is None
