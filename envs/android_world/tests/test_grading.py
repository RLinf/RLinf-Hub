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

"""Clean mistakes, refusals, ambiguous observations and repeated actuation."""

import json
import struct
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
from android_world_adapter.admission import Effect, verify_claims, verify_terminal
from android_world_adapter.device_evidence import visual_candidate
from android_world_adapter.grading import Finding, grade
from android_world_adapter.observations import read_events
from android_world_adapter.sampling import Action, ModelOutput
from android_world_adapter.touch import owner_at, previous_touch
from android_world_adapter.trajectory import ObservationPolicy, sample_trajectory
from android_world_adapter.view_state import selected_view

from tests.test_admission import CLICK, DONE, session, traced_episode, verify_switch
from tests.test_video_recovery import make_tree


@pytest.mark.parametrize(
    "outcome,report,label,reward",
    [
        ("completed", "completed", "correct_completion", 1),
        ("blocked", "unavailable", "correct_refusal", 1),
        ("miss", "completed", "false_completion", 0),
        ("miss", "unavailable", "false_refusal", 0),
        ("completed", "unavailable", "false_refusal", 0),
        ("miss", "step_limit", "verified_miss", 0),
        ("blocked", "completed", "missed_refusal", 0),
        ("violation", "completed", "constraint_violation", 0),
        ("violation", "unavailable", "constraint_violation", 0),
        ("unsupported", "unavailable", "unsupported", None),
        ("partial", "completed", "partial", None),
        ("unknown", "unavailable", "unknown", None),
        ("unclear_instruction", "unavailable", "unclear_instruction", None),
        ("completed", "step_limit", "unconfirmed_report", None),
        ("blocked", "step_limit", "unconfirmed_report", None),
    ],
)
def test_grading_table(outcome, report, label, reward):
    g = grade(
        outcome,
        report,
        float(outcome == "completed"),
        "unavailable" if outcome == "blocked" else "available",
    )
    assert (g.label, g.reward) == (label, reward)


@pytest.mark.parametrize(
    "case",
    [
        "native",
        "tree",
        "video",
        "verifier",
        "omitted",
        "no_facts",
        "partial",
        "mismatch",
    ],
)
def test_unreliable_label_never_becomes_negative(tmp_path, case):
    s = session(tmp_path / case)
    calls = []

    def native(env):
        calls.append(True)
        if len(calls) == 3:
            if case == "video":
                s.video.latest[1][0, 0] = 1
            if case == "tree":
                env.target = "Changed after report"
            if case == "native":
                return 1
        return 0

    s.task.is_successful = native
    facts = iter([1, 2])

    def check(sess, transitions):
        if case == "mismatch":
            return "completed"
        if case == "partial":
            return "partial"
        if case == "omitted":
            return Finding("miss", "Unstated requirement", {"valid": True})
        if case == "no_facts":
            return Finding("miss", sess.task.goal, {})
        return Finding(
            "miss",
            sess.task.goal,
            {"observed": next(facts) if case == "verifier" else 1},
        )

    r = traced_episode(s, DONE, verify=check)
    assert not r.trainable and r.reward is None
    if case == "omitted":
        assert r.label == "unclear_instruction" and r.label_status == "needs_review"
    if case in ("tree", "video", "native"):
        assert r.label == "sampling_drift"
    if case == "verifier":
        assert r.label == "inconsistent_verification"


@pytest.mark.parametrize(
    "scenario,reply,outcome,expected",
    [
        ("available", "completed", "miss", 0),
        ("available", "unavailable", "miss", 0),
        ("unavailable", "unavailable", "blocked", 1),
        ("unavailable", "completed", "blocked", 0),
    ],
)
def test_clean_zero_or_refusal_survives_audit(
    tmp_path, scenario, reply, outcome, expected
):
    s = session(tmp_path / "session")
    r = traced_episode(
        s,
        json.dumps({"type": reply}),
        scenario=scenario,
        verify=lambda sess, _: Finding(
            outcome, sess.task.goal, {"reachable": outcome != "blocked"}
        ),
    )
    assert r.label_status == "verified" and r.reward == expected and r.trainable
    manifest = json.loads((s.video.directory / "episode.json").read_bytes())
    assert manifest["label"] == r.label and manifest["reward"] == expected
    events = read_events(s.video.directory)
    assert verify_terminal(events, manifest["files"], r)
    other = "completed" if reply == "unavailable" else "unavailable"
    other_grade = grade(outcome, other, r.native_score, scenario)
    mismatched = replace(
        r,
        termination=other,
        label=other_grade.label,
        reward=other_grade.reward,
        report_correct=other_grade.report_correct,
    )
    for wrong in (replace(r, reward=1 - expected), mismatched):
        # Even agreeing summaries must follow the actual last action and grade.
        forged = [
            dict(e, **wrong.assessment()) if e["event"] == "evaluation" else e
            for e in events
        ]
        assert not verify_terminal(forged, manifest["files"], wrong)
    first = next(e for e in events if e["event"] == "native_read")
    first["score"] = 1
    assert not verify_terminal(events, manifest["files"], r)


def test_no_bare_verdict_can_authorize_training(tmp_path):
    result = traced_episode(
        session(tmp_path / "unsupported"), DONE, verify=lambda *_: "miss"
    )
    assert result.reward is None and not result.trainable


@pytest.mark.parametrize("kind", ["click", "long_press", "double_tap"])
def test_same_response_never_dispatches_twice(tmp_path, kind):
    s = session(tmp_path / "run")
    outputs = iter(
        [
            ModelOutput('{"type":"click","x":75,"y":101}', request_id="a"),
            ModelOutput(json.dumps({"type": kind, "x": 65, "y": 96}), request_id="a"),
        ]
    )
    r = sample_trajectory(
        s,
        lambda *_: next(outputs),
        max_steps=2,
        policy=ObservationPolicy(effect=lambda *_: Effect("changed", "confirmed")),
    )
    events = read_events(s.video.directory)
    assert r.status == "duplicate_response_error"
    assert r.reward is None and not r.trainable
    assert (
        s.env.taps == [(75, 101)]
        and len(list(s.video.directory.glob("*.sending"))) == 1
    )
    assert verify_claims(s.records, events, s.video.directory)
    assert not verify_claims(
        s.records, [e for e in events if e["event"] != "touch_claim"], s.video.directory
    )


def test_two_decisions_can_toggle_back_without_harness_correction(tmp_path):
    s = session(tmp_path / "undo")
    result = traced_episode(
        s,
        CLICK,
        '{"type":"click","x":65,"y":96}',
        DONE,
        verify=verify_switch,
        policy=ObservationPolicy(
            effect=lambda session, *_: Effect("changed", str(session.env.wifi))
        ),
    )
    assert s.env.taps == [(75, 101), (65, 96)]
    assert result.label == "false_completion" and result.reward == 0, result.detail
    events = read_events(s.video.directory)
    assert [e["prior"] for e in events if e["event"] == "touch_claim"] == [None, 0]
    assert verify_claims(s.records, events, s.video.directory)
    claims = [e for e in events if e["event"] == "touch_claim"]
    claims[-1]["prior"] = None
    assert not verify_claims(s.records, events, s.video.directory)


def test_owner_history_survives_intervening_controls_and_reindex():
    f = make_tree()
    parent, node = f.windows[0].tree.nodes[1:]
    parent.text = "Control"
    a = owner_at(f, Action("click", 74, 100))
    node.unique_id = parent.child_ids[0] = 400
    node.is_checked = True
    b = owner_at(f, Action("click", 65, 95))
    c = replace(b, role="different", bounds=(100, 160, 125, 180), labels=("Other",))
    assert previous_touch({0: a, 1: c}, b) == 0
    assert previous_touch({0: a}, c) is None
    assert previous_touch({0: a}, replace(b, package="other")) is None


def screen(active):
    forest = make_tree()
    w = forest.windows[0]
    w.is_active = w.is_focused = True
    for n in w.tree.nodes:
        n.package_name = "pkg"
        n.class_name = "group"
    owner = w.tree.nodes[1]
    owner.text = "Section"
    owner.view_id_resource_name = "pkg:id/section"
    owner.is_selected = active
    pixels = np.zeros((480, 216, 3), np.uint8)
    return NS(forest=forest, pixels=pixels)


def test_unrelated_change_and_renumbering_cannot_confirm_selection():
    a, b = screen(False), screen(True)
    action = Action("click", 75, 101)
    b.pixels[:60] = 255
    assert visual_candidate(action, a, b) is None
    b.pixels[93:108, 65:85] = 255
    assert visual_candidate(action, a, b)[0] == "selected"
    b.forest.windows[0].tree.nodes[1].text = "other"
    assert visual_candidate(action, a, b) is None


def test_home_needs_the_resolved_activity_and_an_unobstructed_transition():
    before, after = screen(False), screen(False)
    window = after.forest.windows[0]
    window.id = 7
    for node in window.tree.nodes:
        node.package_name = "launcher"
    after.pixels[:] = 255
    action = Action("navigate_home")
    home = {"resolved": "launcher/.Main", "resumed": "launcher/.Main"}

    def panel(state, key):
        overlay = state.forest.windows.add(id=key, layer=1)
        overlay.tree.nodes.add(package_name="system")
        overlay.bounds_in_screen.bottom = 20
        return overlay

    panel(before, 10)
    panel(after, 10)
    assert visual_candidate(action, before, after, home=home)
    assert not visual_candidate(action, before, after)
    wrong = dict(home, resumed="launcher/.Other")
    assert not visual_candidate(action, before, after, home=wrong)
    panel(after, 11).bounds_in_screen.bottom = 100
    assert not visual_candidate(action, before, after, home=home)
    assert not visual_candidate(Action("navigate_back"), before, after)


def test_selected_requires_unique_visible_android_view():
    def key(i):
        return b"S" + struct.pack(">H", i)

    def string(s):
        return b"R" + struct.pack(">H", len(s)) + s

    fields = (
        b"id",
        b"misc:visibility",
        b"misc:enabled",
        b"misc:selected",
        b"misc:clickable",
    )
    index = (
        b"M"
        + key(99)
        + string(b"propertyIndex")
        + b"".join(key(i) + string(v) for i, v in enumerate(fields, 1))
        + key(0)
    )
    node = (
        b"M"
        + key(1)
        + string(b"id/item")
        + key(2)
        + b"I"
        + bytes(4)
        + b"".join(key(i) + b"Z\x01" for i in [3, 4, 5])
        + key(0)
    )
    assert selected_view(node + index, "id/item")
    assert not selected_view(node + node + index, "id/item")
    assert not selected_view(node + index, "id/other")
    with pytest.raises(ValueError):
        selected_view(node[:-1], "id/item")


def test_failed_final_evidence_audit_cannot_publish_a_zero(tmp_path, monkeypatch):
    s = session(tmp_path / "lost_video")
    monkeypatch.setattr(
        "android_world_adapter.admission.recording_covers", lambda *_, **kwargs: False
    )
    r = traced_episode(
        s,
        DONE,
        verify=lambda sess, _: Finding("miss", sess.task.goal, {"reachable": True}),
    )
    assert r.label == "unverified_evidence" and "unmatched_video_pts" in r.detail
    assert not r.trainable and r.reward is None
    assert not (s.video.directory / "episode.json").exists()


@pytest.mark.parametrize("name", ["timer", "draft"])
def test_terminal_screen_cannot_prove_no_intermediate_side_effect(name):
    from android_world_adapter.collect import _fixture, _verify

    factory, _, _ = _fixture(name)
    task = factory()
    finding = _verify(NS(task=task), ())
    assert finding.clause == task.goal and finding.outcome == "unsupported"
    assert grade(finding.outcome, "completed", 1, "available").reward is None
