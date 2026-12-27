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

"""Exercise the complete sampling and export path with an offline controller."""

import json
import time
from dataclasses import dataclass, replace
from itertools import count

import numpy as np
import pytest
from android_world_adapter import collect, snapshot
from android_world_adapter.admission import (
    Effect,
    check_evidence,
    claim,
    digest,
    encode,
    export_group,
    input_record,
    protocol,
)
from android_world_adapter.grading import Finding
from android_world_adapter.groups import GroupResult, replaceable, sample_group
from android_world_adapter.observations import read_events
from android_world_adapter.sampling import (
    Action,
    ModelOutput,
    StaleObservation,
    validate_dispatch_state,
)
from android_world_adapter.trajectory import (
    JsonActionCodec,
    ObservationPolicy,
    TrajectoryResult,
    sample_trajectory,
)
from android_world_adapter.video import Selection, VideoSession, region_image, thumbnail

from tests.test_session import WifiDevice, WifiTask
from tests.test_video_recovery import make_tree


@dataclass
class State:
    pixels: np.ndarray
    forest: object
    ui_elements: list


class Device(WifiDevice):
    def get_state(self, wait_to_stabilize=False):
        state = super().get_state()
        return State(
            np.full((480, 216, 3), int(self.wifi) * 200, np.uint8),
            make_tree(),
            state.ui_elements,
        )

    def execute_action(self, action):
        super().execute_action(action)
        self.publish()


def session(path):
    device = Device()
    device.logical_screen_size = (216, 480)
    task = WifiTask()
    task.goal = "Enable switch"

    def fingerprint(_):
        data = encode({"fixture": "wifi", "seed": 9})
        (path / "initial.json").write_bytes(data)
        return digest(data)

    s = VideoSession(
        device,
        task,
        directory=path,
        grpc_port=0,
        fingerprint=fingerprint,
        selection=Selection(0.001, 0.002, 0.003, pixel_quiet=0.003, window_guard=0.01),
    )
    v = s.video

    def publish():
        stamp = time.perf_counter() if v.history else v.origin
        rgb = device.get_state().pixels
        v.history.append((stamp, region_image(rgb)))
        v.latest = stamp, rgb, thumbnail(rgb)
        v.last_change = v.last_pixel_change = stamp

    def start():
        path.mkdir()
        v.origin = time.perf_counter() - 1
        device.wifi = False
        publish()

    def close():
        from fractions import Fraction

        av = pytest.importorskip("av")
        if not v.history:
            return
        with av.open(str(path / "screen.mp4"), "w") as mux:
            stream = mux.add_stream("libx264", rate=15)
            stream.options = {"tune": "zerolatency", "preset": "ultrafast"}
            stream.width, stream.height = 216, 480
            unit = Fraction(1, 1000000)
            stream.codec_context.time_base = unit
            for t, image in v.history:
                frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                frame.time_base = unit
                frame.pts = int((t - v.origin) * 1_000_000)
                mux.mux(stream.encode(frame))
            mux.mux(stream.encode())

    v.close = close
    device.publish = publish
    v.start = start
    return s


def output(png, prompt, text, i):
    return ModelOutput(
        text,
        "stop",
        str(i),
        {
            "request_id": str(i),
            "policy": "checkpoint1",
            "tokenizer": "v1",
            "processor": "v1",
            "template": "chat1",
            "decoding": "top_p=0.9,schema1",
            "seed": i,
            "input_ids": [99],
            "output_ids": [7, 8],
            "loss_mask": [1, 0],
            "logprobs": [-0.9, -0.3],
            "input_sha256": digest(encode(input_record(png, prompt, ()))),
            "text_sha256": digest(text.encode()),
        },
    )


CLICK = '{"type":"click","x":75,"y":101}'
DONE = '{"type":"completed"}'
UNAVAILABLE = '{"type":"unavailable"}'


def traced_backend(*replies):
    """Return one trace bound to the actual request for each scripted response."""
    turns = enumerate(replies, 1)

    def infer(image, prompt):
        request_id, text = next(turns)
        return output(image, prompt, text, request_id)

    return infer


def traced_episode(s, *replies, **options):
    return sample_trajectory(
        s, traced_backend(*replies), max_steps=len(replies), **options
    )


def verify_switch(s, _):
    enabled = bool(s.env.wifi)
    return Finding(
        "completed" if enabled else "miss", s.task.goal, {"enabled": enabled}
    )


def test_raw_reply_must_support_the_recorded_action(tmp_path):
    class Mismatched(JsonActionCodec):
        def parse(self, text):
            return {"type": "completed"}

    result = traced_episode(
        session(tmp_path / "changed"),
        UNAVAILABLE,
        codec=Mismatched(),
        verify=verify_switch,
    )
    assert result.reward is None and "unverified_action" in result.detail


@pytest.mark.parametrize("foreign", [True, False])
def test_history_must_be_the_actual_suffix(tmp_path, foreign):
    s = session(tmp_path / "history")
    request = s.request_frame

    def attach(png, prompt, frames):
        if frames and foreign:
            frames[0] = (frames[0][0], Action("navigate_home"))
        request(png, prompt, frames)

    class Backend:
        def __call__(self, image, prompt):
            return output(image, prompt, CLICK, 1)

        def infer_with_history(self, image, prompt, frames):
            reply = output(image, prompt, DONE, 2)
            reply.training_trace["input_sha256"] = digest(
                encode(input_record(image, prompt, frames))
            )
            return reply

    s.request_frame = attach
    result = sample_trajectory(
        s,
        Backend(),
        max_steps=2,
        codec=JsonActionCodec(history_frames=1),
        policy=ObservationPolicy(effect=lambda *_: Effect("changed", "stable")),
        verify=verify_switch,
    )
    assert result.trainable is not foreign, result.detail
    if foreign:
        assert "unverified_action" in result.detail and result.reward is None


def _training_batch(monkeypatch, root, branch, replies, *, size, budget, retry):
    monkeypatch.setattr(snapshot, "Snapshot", lambda home, *args, **kw: home)
    monkeypatch.setattr(snapshot, "Branch", branch)
    monkeypatch.setattr(collect, "_probe", lambda *_: Effect("changed", "switch"))
    monkeypatch.setattr(collect, "_verify", verify_switch)
    backend = traced_backend(*replies)
    backend.with_schema = lambda schema: backend
    exports = collect.collect_training_batch(
        "clock-available",
        backend,
        source=root.parent,
        folder=root,
        console_port=6000,
        grpc_port=8000,
        size=size,
        episode_budget=budget,
        retry_environment=retry,
    )
    return exports, json.loads((root / "batch.json").read_bytes())


def test_training_batch_skips_uniform_groups_without_replacing_members(
    monkeypatch, tmp_path
):
    root = tmp_path / "batch"
    success = ('{"type":"click","x":348,"y":211}', DONE)
    exports, report = _training_batch(
        monkeypatch,
        root,
        lambda _, directory: session(directory),
        (UNAVAILABLE, UNAVAILABLE, *success, *success, *success, UNAVAILABLE),
        size=2,
        budget=7,
        retry=True,
    )
    assert report["elapsed_s"] > 0 and report["remaining"] == 1
    assert exports == [root / "0003/group.json"]
    assert [g["attempts"] for g in report["groups"]] == [2, 2, 2]
    for index, rewards in enumerate(([0, 0], [1, 1], [1, 0]), 1):
        directory = root / f"{index:04}"
        ledger = json.loads((directory / "experiment.json").read_bytes())
        assert [slot["reward"] for slot in ledger["slots"]] == rewards
        assert not ledger["replaced"]
        assert (directory / "group.json").exists() == (index == 3)


@pytest.mark.parametrize("budget,retry", [(5, False), (4, True), (3, True)])
def test_training_budget_preserves_whole_groups(monkeypatch, tmp_path, budget, retry):
    # The second restore drifts before inference. Only the next three fresh
    # positions, or an authorized retry plus the last position, can finish.
    def branch(parent, directory):
        s = session(directory)
        if directory == tmp_path / "batch/0001/2":
            s.env.target = "Other network"
        return s

    click = '{"type":"click","x":348,"y":211}'
    root = tmp_path / "batch"
    exports, report = _training_batch(
        monkeypatch,
        root,
        branch,
        (UNAVAILABLE, click, DONE, UNAVAILABLE, UNAVAILABLE),
        size=3,
        budget=budget,
        retry=retry,
    )
    first = json.loads((root / "0001/experiment.json").read_bytes())
    assert first["slots"][0]["reward"] == 0
    assert report["remaining"] == budget - sum(g["attempts"] for g in report["groups"])
    if budget == 3:
        assert not exports and not first["replaced"] and report["remaining"] == 1
        assert not (root / "0001/3").exists()
        return
    directory = root / ("0001" if retry else "0002")
    assert exports == [directory / "group.json"], report
    assert report["exported_episodes"] == 3 and report["remaining"] == 0
    assert len(first["replaced"]) == int(retry)
    members = json.loads(exports[0].read_bytes())["members"]
    assert [member["manifest"] for member in members] == [
        str(directory / slot / "episode.json")
        for slot in ("1", "2-retry" if retry else "2", "3")
    ]
    if not retry:
        assert not (root / "0001/3").exists()
        assert not (root / "0001/group.json").exists()


@pytest.mark.parametrize("extended", [False, True])
def test_export_complete_group_only(tmp_path, extended):
    seq = count()
    reads = iter(
        [
            None,
            Effect("changed", "A"),
            Effect("changed", "B"),
            Effect("changed", "C"),
            Effect("changed", "C"),
        ]
    )
    backend = traced_backend(CLICK, DONE, UNAVAILABLE)
    backend.with_schema = lambda schema: backend
    group = sample_group(
        lambda: session(tmp_path / str(next(seq))),
        backend,
        group_size=2,
        max_steps=2,
        constrained=extended,
        codec=JsonActionCodec(verified_only=True, experimental_actions=extended),
        policy=ObservationPolicy(effect=lambda *_: next(reads)),
        verify=verify_switch,
    )
    assert group.trainable, (group.exclusions, [e.detail for e in group.episodes])
    assert [e.reward for e in group.episodes] == [1, 0]
    assert group.refusal_counts()["false_refusal"] == 1
    export_group(group, tmp_path / "group.json")
    assert len(json.loads((tmp_path / "group.json").read_text())["members"]) == 2
    a, b = group.episodes
    root = a.admission.directory
    manifest = json.loads((root / "episode.json").read_bytes())
    events = read_events(root)
    record = manifest["records"][0]
    files = manifest["files"]
    post = record["post"]
    assert check_evidence(events, record, 0, files)
    # The journal and record can agree on a command that does not match the action.
    forged = dict(
        record, calls=[dict(c, call_sha256="0" * 64) for c in record["calls"]]
    )
    altered = [
        dict(e, call_sha256="0" * 64) if e["event"] == "adb" else e for e in events
    ]
    assert not check_evidence(altered, forged, 0, files)
    # A different PTS in the same recording is still the wrong observation.
    assert record["selected"]["pts"] != post["pts"]
    for source, other in ((record["selected"], post), (post, record["selected"])):
        moved = [
            dict(e, pts=other["pts"])
            if e["event"] == "selected" and e["tree"] == source["tree"]
            else e
            for e in events
        ]
        assert not check_evidence(moved, record, 0, files)
    assert all(
        e["quiet_seconds"] >= e["quiet_required"]
        for e in events
        if e["event"] == "selected"
    )
    # A duplicate tree, a backdated probe or a rewritten coordinate must not pass.
    tree = next(e for e in events if e["event"] == "tree")
    assert not check_evidence(events + [tree], record, 0, files)
    early = [dict(e, t=0) if e["event"] == "effect_read" else e for e in events]
    assert not check_evidence(early, record, 0, files)
    # Earlier attempts cannot substitute for either of the final two reads.
    reads = [e for e in events if e["event"] == "effect_read"]
    first, last = reads[-2:]
    for invalid in (
        dict(first, tree=last["tree"]),
        dict(first, evidence="wrong"),
        dict(first, t=post["verified"] + 1),
    ):
        altered = [invalid if e is first else e for e in events]
        assert not check_evidence(altered, record, 0, files)
    late = [
        dict(e, t=post["verified"] + 1) if e["event"] == "receipt" else e
        for e in events
    ]
    assert not check_evidence(late, record, 0, files)
    for field in ("text", "request_id", "proposed", "observation_id"):
        assert not check_evidence(events, dict(record, **{field: "wrong"}), 0, files)
    assert not check_evidence(events, dict(record, training_trace={}), 0, files)
    changed = dict(record, action=dict(record["action"], x=76))
    assert not check_evidence(events, changed, 0, files)
    corrupt = dict(files, **{post["first_image"]: "changed"})
    assert not check_evidence(events, record, 0, corrupt)
    for first in (None, post["image"], "missing.png", record["pre"]["image"]):
        bad = dict(record, post=dict(post, first_image=first))
        assert not check_evidence(events, bad, 0, files)
    assert (root / post["first_image"]).read_bytes() == (
        root / post["image"]
    ).read_bytes()
    assert not replace(group, requested_size=3).trainable
    assert not replace(group, episodes=(a, a)).trainable
    assert not replace(
        group, episodes=(a, replace(b, admission=replace(b.admission, cohort="other")))
    ).trainable
    for reason in (
        "recovered",
        "replanned",
        "missing_receipt",
        "missing_initial_fingerprint",
    ):
        excluded = replace(a, admission=replace(a.admission, reasons=(reason,)))
        with pytest.raises(ValueError, match="Excluded"):
            export_group(
                replace(group, episodes=(excluded, b)), tmp_path / "excluded.json"
            )
    swapped = replace(a, admission=replace(a.admission, episode_id="other"))
    with pytest.raises(ValueError, match="admission mismatch"):
        export_group(replace(group, episodes=(swapped, b)), tmp_path / "swapped.json")
    (a.admission.directory / "00.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Artifact"):
        export_group(group, tmp_path / "excluded.json")
    assert not (tmp_path / "excluded.json").exists()


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("input_sha256", "wrong"),
        ("text_sha256", "wrong"),
        ("output_ids", []),
        ("input_ids", [True]),
        ("processor_ids", [98]),
        ("processor_ids", [99.0]),
        ("loss_mask", [0, 0]),
        ("logprobs", [-1]),
        ("logprobs", [float("nan"), -1]),
        ("logprobs", [0.01, -1]),
        ("seed", True),
        ("policy", ""),
        ("request_id", "other"),
    ],
)
def test_bad_trace(key, bad):
    trace = output(b"png", "p", "t", 1).training_trace
    trace[key] = bad
    assert protocol(trace, "1", "t", input_record(b"png", "p", ())) is None


def test_claim_survives_reopen(tmp_path):
    p = tmp_path / "action.sending"
    claim(p, {"id": 7})
    with pytest.raises(FileExistsError):
        claim(p, {"id": 7})


@pytest.mark.parametrize(
    "failure", ["duplicate", "lost_ack", "wrong_coord", "changed_screen", "cleanup"]
)
def test_only_a_clean_pre_transport_veto_can_replace_a_slot(tmp_path, failure):
    s = session(tmp_path / "run")
    env = s.env
    original = env.execute_action

    def execute(action):
        if failure == "wrong_coord":
            action.x += 1
        if failure in ("changed_screen", "cleanup"):
            s.video.latest[1].fill(55)
        original(action)
        if failure == "duplicate":
            original(action)
        if failure == "lost_ack":
            raise TimeoutError("receipt lost")

    env.execute_action = execute
    if failure == "cleanup":

        def fail_close():
            raise OSError("Failed to close device")

        env.close = fail_close
    result = traced_episode(s, CLICK)
    assert result.reward is None and not result.trainable
    assert len(env.taps) == int(failure in ("duplicate", "lost_ack"))
    assert replaceable(result) is (failure == "changed_screen")
    if failure == "cleanup":
        assert result.status == "cleanup_error" and result.label == "cleanup_failure"
    events = [e["event"] for e in read_events(s.video.directory)]
    aborted = failure in ("changed_screen", "cleanup")
    assert ("dispatch_aborted" in events) is aborted
    assert ("dispatch_unknown" in events) is not aborted


@pytest.mark.parametrize("kind", ["click", "long_press"])
def test_device_changes_before_touch_while_video_lags(tmp_path, kind):
    s = session(tmp_path / "run")
    s.requires_initial_file = True
    read = s.env.get_state

    def moved(**kwargs):
        state = read(**kwargs)
        # The device changes after dispatch intent, before the stream catches up.
        if any(s.video.directory.glob("*.sending")):
            state.forest.windows[0].id += 1
            state.pixels.fill(100)
        return state

    s.env.get_state = moved
    reply = json.dumps({"type": kind, "x": 75, "y": 101})
    result = traced_episode(s, reply)
    assert result.status == "dispatch_error" and "windows" in result.detail
    assert result.reward is None and result.environment_fault is None
    assert not s.records[0]["calls"] and not s.env.taps


def test_private_session_rejects_double_tap_even_with_general_codec(tmp_path):
    s = session(tmp_path / "run")
    s.requires_initial_file = True
    reply = '{"type":"double_tap","x":75,"y":101}'
    result = sample_trajectory(s, lambda *_: ModelOutput(reply), max_steps=1)
    assert result.status == "dispatch_error" and result.reward is None
    assert not s.env.taps and "action_id" not in s.records[0]


def test_changed_label_or_focus_invalidates_direct_tap(tmp_path):
    s = session(tmp_path / "run")
    s.video.start()
    before = s.env.get_state()
    read = s.env.get_state
    now = read()
    s.env.get_state = lambda **kwargs: now
    click = Action("click", 75, 101)

    def validate():
        validate_dispatch_state(
            s, s.env.logical_screen_size, expected=before, action=click
        )

    validate()
    now.forest.windows[0].is_focused = True
    with pytest.raises(StaleObservation):
        validate()
    now = read()
    for state in (before, now):
        nodes = state.forest.windows[0].tree.nodes
        nodes[1].child_ids.append(20)
        nodes.add(unique_id=20, text="A")
    nodes[-1].text = "B"
    with pytest.raises(StaleObservation):
        validate()


def test_exclusive_device_lease(tmp_path):
    with (
        session(tmp_path / "one"),
        pytest.raises(BlockingIOError),
        session(tmp_path / "two"),
    ):
        pytest.fail("Two writers on the same emulator")
    with session(tmp_path / "three"):
        pass


def test_verified_wait_needs_no_actuation(tmp_path):
    from android_world_adapter.collect import _probe
    from android_world_adapter.grading import Finding

    s = session(tmp_path / "wait")
    s.requires_initial_file = True
    result = traced_episode(
        s,
        '{"type":"wait"}',
        DONE,
        verify=lambda s, _: Finding("miss", s.task.goal, {"enabled": s.env.wifi}),
        policy=ObservationPolicy(effect=_probe),
    )
    assert result.trainable and result.reward == 0
    assert not s.env.taps and s.records[0]["effect"]["verdict"] == "no_effect"


@pytest.mark.parametrize("unexpected", [False, True])
def test_dispatch_preserves_only_the_known_screen_size_read(tmp_path, unexpected):
    from android_world.env import adb_utils

    s = session(tmp_path / "screen")
    execute = s.env.execute_action
    query = "shell dumpsys input | grep logicalFrame"

    def act(action):
        adb_utils.issue_generic_request("shell wm size" if unexpected else query, s.env)
        execute(action)

    s.env.execute_action = act
    result = traced_episode(
        s,
        CLICK,
        DONE,
        verify=verify_switch,
        policy=ObservationPolicy(effect=lambda *_: Effect("changed", "switch")),
    )
    assert s.env.taps == [(75, 101)]
    assert [c["actuation"] for c in s.records[0]["calls"]] == [False, True]
    if unexpected:
        assert result.reward is None and "unconfirmed_dispatch" in result.detail
    else:
        assert result.reward == 1 and result.trainable


def test_held_frame_needs_two_live_no_effect_witnesses(tmp_path):
    s = session(tmp_path / "held")
    s.env.execute_action = lambda _: None
    replies = iter(['{"type":"wait"}', '{"type":"unavailable"}'])
    observations = []

    def no_change(session, action, before, state):
        observations.append(state)
        return Effect("no_effect", "service=disabled")

    result = sample_trajectory(
        s,
        lambda *_: ModelOutput(next(replies)),
        max_steps=2,
        verify=verify_switch,
        policy=ObservationPolicy(effect=no_change),
    )
    assert result.status == "scored" and result.reward == 0
    assert len(observations) == 2 and observations[0] is not observations[1]
    assert s.records[0]["post"]["held"]
    assert result.exclusions == ("missing_or_invalid_generation",)
    assert not result.trainable


def test_click_with_unchanged_state_requires_evidence(tmp_path):
    s = session(tmp_path / "noop")
    send = s.env.execute_adb_call

    def ignored(call):
        response = send(call)
        s.env.wifi = False
        return response

    s.env.execute_adb_call = ignored
    result = traced_episode(
        s,
        CLICK,
        verify=verify_switch,
        policy=ObservationPolicy(
            effect=lambda *_: Effect("no_effect", "verified disabled")
        ),
    )
    assert result.trainable and result.reward == 0
    assert s.records[0]["effect"]["verdict"] == "no_effect"
    assert len(s.env.taps) == 1


def test_unknown_effect_cannot_trigger_followup(tmp_path):
    s = session(tmp_path / "unknown")

    def fail(*args):
        raise RuntimeError("No readable service")

    result = sample_trajectory(
        s,
        lambda *_: ModelOutput(CLICK),
        max_steps=3,
        verify=verify_switch,
        policy=ObservationPolicy(effect=fail),
    )
    assert result.status == "settle_error" and result.reward is None
    assert len(s.env.taps) == 1
    assert not (s.video.directory / "episode.json").exists()


def test_missing_pts_and_corrupt_recording(tmp_path):
    from android_world_adapter.admission import recording_covers

    p = tmp_path / "recording"
    with session(p):
        pass
    events = [{"event": "selected", "pts": 0.0}]
    assert recording_covers(p / "screen.mp4", events)
    assert not recording_covers(
        p / "screen.mp4", events + [{"event": "selected", "pts": 1.5}]
    )
    (p / "screen.mp4").write_bytes(b"invalid")
    assert not recording_covers(p / "screen.mp4", events)


@pytest.mark.parametrize(
    "flag", ["rewritten_reply", "missing_provenance", "declared_recovery"]
)
def test_only_evidence_backed_clean_samples_can_train(tmp_path, flag):
    s = session(tmp_path / flag)
    if flag == "missing_provenance":
        s.fingerprint = lambda session: "unbacked-fingerprint"
    elif flag == "declared_recovery":
        s.recovered = True
    else:
        original = s.log

        def tamper(kind, **fields):
            if kind == "reply":
                fields["text"] = '{"type":"unavailable"}'
            original(kind, **fields)

        s.log = tamper
    result = traced_episode(s, DONE, verify=verify_switch)
    assert not result.trainable
    if flag == "rewritten_reply":
        assert result.status == "audit_error" and result.reward is None
    else:
        assert result.reward == 0
        assert (
            "missing_initial_file" if flag == "missing_provenance" else "recovered"
        ) in result.exclusions


@pytest.mark.parametrize("toggle", [False, True])
def test_window_and_toggle_guard_before_publishing_to_model(tmp_path, toggle):
    s = session(tmp_path / "new-window")
    original = s.env.get_state

    def read(*args, **kwargs):
        state = original(*args, **kwargs)
        if toggle:
            node = state.forest.windows[0].tree.nodes[1]
            node.is_checkable = True
            node.is_checked = s.env.wifi
        elif s.env.wifi:
            window = state.forest.windows[0]
            window.id = 9
            for node in window.tree.nodes:
                node.window_id = 9
        return state

    s.env.get_state = read
    result = traced_episode(
        s,
        CLICK,
        verify=verify_switch,
        policy=ObservationPolicy(effect=lambda *_: Effect("changed", "device")),
    )
    events = read_events(s.video.directory)
    selected = [e for e in events if e["event"] == "selected"]
    assert selected[-1]["window_seconds"] >= s.selection.window_guard, result.detail
    assert selected[-1]["quiet_required"] == s.selection.pixel_quiet
    assert selected[-1]["quiet_seconds"] >= s.selection.pixel_quiet
    assert s.env.taps == [(75, 101)]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pixel_quiet": 0},
        {"pixel_quiet": 3, "window_guard": 1},
        {"search_timeout": float("nan")},
        {"window_guard": 30, "search_timeout": 30},
    ],
)
def test_invalid_sampling_budgets(kwargs):
    with pytest.raises(ValueError):
        Selection(**kwargs)


@pytest.mark.parametrize("change", ["input", "native", "drop_hash", "drop_selection"])
def test_capture_must_survive_until_sealing(tmp_path, change):
    s = session(tmp_path / change)
    log = s.log

    def corrupt(kind, **fields):
        if kind == "tree":
            path = s.video.directory / fields["path"]
            assert digest(path.read_bytes()) == fields["sha256"]
            if change == "drop_hash":
                del fields["sha256"]
        if kind == "selected" and change == "drop_selection":
            return
        if kind == "selected" and change == "input":
            # Even a semantically equivalent rewrite breaks capture identity.
            path = s.video.directory / fields["first_tree"]
            path.write_bytes(path.read_bytes() + b" ")
        if kind == "native_read" and change == "native":
            (s.video.directory / fields["tree"]).write_bytes(b"{}")
        log(kind, **fields)

    s.log = corrupt
    result = traced_episode(s, DONE, verify=verify_switch)
    assert result.status == "audit_error" and result.label == "unverified_evidence"
    assert result.reward is None and not result.trainable
    assert "incomplete_evidence" in result.detail


@pytest.mark.parametrize(
    "rewards,expected",
    [((None, None), False), ((None, 0), False), ((0,), False), ((0, 0), True)],
)
def test_only_complete_scored_groups_can_be_uniform(rewards, expected):
    episodes = tuple(
        TrajectoryResult(
            "scored" if r is not None else "unscored", "available", (), reward=r
        )
        for r in rewards
    )
    group = GroupResult("contrast", episodes, requested_size=2)
    assert ("no_advantage" in group.exclusions) is expected
    assert not group.trainable


def test_historical_selection_reuses_live_control_comparison(tmp_path):
    from android_world_adapter.observations import Evidence
    from google.protobuf.json_format import MessageToJson

    selected = {"tree": "b", "first_tree": "a", "pts": 0, "held": True, "verified": 4}
    events = [
        {"event": "tree", "path": "a", "begin": 0, "end": 1},
        {"event": "tree", "path": "b", "begin": 2, "end": 3},
        {"event": "selected", "t": 4, **selected},
    ]
    evidence = Evidence(events)
    forest = make_tree()
    first = MessageToJson(forest).encode()
    (tmp_path / "a").write_bytes(first)
    # Legacy files can differ on a node that the live control list omits.
    forest.windows[0].tree.nodes.add(unique_id=123, is_visible_to_user=False)
    for changed in (False, True):
        if changed:
            forest.windows[0].tree.nodes[2].text = "another target"
        last = MessageToJson(forest).encode()
        (tmp_path / "b").write_bytes(last)
        files = {"a": digest(first), "b": digest(last)}
        assert first != last and evidence.captures_match(files, False)
        assert not evidence.captures_match(files, True)
        assert evidence.confirms(selected, files, tmp_path) is not changed


@pytest.mark.parametrize(
    "changed_policy,at_handoff", [(False, False), (True, False), (False, True)]
)
@pytest.mark.parametrize("drift", ["pixel", "passive"])
def test_retry_preserves_original_generation_policy(
    tmp_path, changed_policy, at_handoff, drift
):
    from android_world.env.representation_utils import forest_to_ui_elements

    from tests.test_regional import forest

    sessions = []
    replies = iter((CLICK, DONE, UNAVAILABLE))
    drifted = None

    def make(slot=None):
        s = session(tmp_path / str(len(sessions)))
        s.requires_initial_file = at_handoff and not sessions
        read = s.env.get_state

        def observe(**kwargs):
            state = read(**kwargs)
            changed = s is drifted and (
                not at_handoff or any(s.video.directory.glob("*.sending"))
            )
            if drift == "passive":
                state.forest = forest("Three bars" if changed else "Full")
                state.ui_elements = forest_to_ui_elements(state.forest)
            if changed:
                state.pixels[456, 20] = 255
            return state

        s.env.get_state = observe
        sessions.append(s)
        return s

    def infer(image, prompt):
        nonlocal drifted
        reply = output(image, prompt, next(replies), len(sessions))
        if len(sessions) == 1:
            drifted = sessions[0]
            drifted.env.publish()
            if changed_policy:
                reply.training_trace["policy"] = "previous-checkpoint"
        return reply

    group = sample_group(
        make,
        infer,
        group_size=2,
        max_steps=1,
        scenario="unavailable",
        verify=lambda s, _: Finding("blocked", s.task.goal, {"reachable": False}),
        replacement=make,
        policy=ObservationPolicy(pixel_rechecks=0, max_replans=0),
    )
    assert len(group.replaced) == 1 and not sessions[0].env.taps
    original = group.replaced[0][1]
    assert original.reward is None and not original.trainable
    assert original.environment_fault == f"undispatched_{drift}_drift"
    if at_handoff:
        events = [e["event"] for e in read_events(sessions[0].video.directory)]
        assert "dispatch_aborted" in events and "adb" not in events
    assert all(ep.trainable for ep in group.episodes)
    assert ("replacement_recipe_mismatch" in group.exclusions) is changed_policy
    assert group.trainable is not changed_policy


def test_export_eight_only_with_full_replacement_evidence(tmp_path):
    """Synthetic backend. The original slot must never enter the export."""
    positions = count(1)

    def original():
        i = next(positions)
        s = session(tmp_path / str(i))
        if i == 2:
            s.env.target = "Other network"
        return s

    group = sample_group(
        original,
        traced_backend(CLICK, DONE, *([UNAVAILABLE] * 7)),
        replacement=lambda i: session(tmp_path / f"{i}-retry"),
        group_size=8,
        max_steps=2,
        policy=ObservationPolicy(effect=lambda *_: Effect("changed", "stable")),
        verify=verify_switch,
    )
    assert [(i, ep.environment_fault) for i, ep in group.replaced] == [
        (2, "start_drift")
    ]
    assert [ep.reward for ep in group.episodes] == [1] + [0] * 7
    assert group.trainable
    export_group(group, tmp_path / "export.json")
    members = json.loads((tmp_path / "export.json").read_text())["members"]
    assert len(members) == 8
    assert members[1]["manifest"] == str(tmp_path / "2-retry/episode.json")
    first, second, *rest = group.episodes
    assert (
        second.admission.slot.replaces
        == group.replaced[0][1].steps[0].start_source["episode_id"]
    )
    foreign = replace(first.admission.slot, group_id="another")
    mixed = replace(first, admission=replace(first.admission, slot=foreign))
    for edited in (
        replace(group, requested_size=2, episodes=(first, second)),
        replace(group, episodes=(second, first, *rest)),
        replace(group, episodes=(mixed, second, *rest)),
        replace(group, replaced=()),
    ):
        assert not edited.trainable
        with pytest.raises(ValueError, match="unverified_group_plan"):
            export_group(edited, tmp_path / "edited.json")
        assert not (tmp_path / "edited.json").exists()
    (tmp_path / "2-retry/initial.json").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        export_group(group, tmp_path / "tampered.json")
