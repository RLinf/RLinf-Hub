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
from android_world_adapter.admission import (
    Effect,
    claim,
    digest,
    encode,
    export_group,
    input_record,
    protocol,
)
from android_world_adapter.groups import sample_group
from android_world_adapter.sampling import Action, ModelOutput, StaleObservation
from android_world_adapter.trajectory import ObservationPolicy, sample_trajectory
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
    s = VideoSession(
        device,
        task,
        directory=path,
        grpc_port=0,
        fingerprint=lambda _: "fixture-seed-9",
        selection=Selection(0.001, 0.002, 0.003),
    )
    v = s.video

    def publish():
        stamp = time.monotonic() if v.history else v.origin
        rgb = device.get_state().pixels
        v.history.append((stamp, region_image(rgb)))
        v.latest = stamp, rgb, thumbnail(rgb)
        v.last_change = stamp

    def start():
        path.mkdir()
        v.origin = time.monotonic() - 1
        device.wifi = False
        publish()

    def close():
        from fractions import Fraction

        av = pytest.importorskip("av")
        if not v.history:
            return
        with av.open(str(path / "screen.mp4"), "w") as mux:
            stream = mux.add_stream("libx264", rate=15)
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


def test_export_complete_group_only(tmp_path):
    prompts = iter(
        [
            '{"type":"click","x":75,"y":101}',
            '{"type":"completed"}',
            '{"type":"unavailable"}',
        ]
    )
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
    group = sample_group(
        lambda: session(tmp_path / str(next(seq))),
        lambda image, prompt: output(image, prompt, next(prompts), next(seq)),
        group_size=2,
        max_steps=2,
        policy=ObservationPolicy(effect=lambda *_: next(reads)),
        verify=lambda s, _: "completed" if s.env.wifi else "miss",
    )
    assert group.trainable, (group.exclusions, [e.detail for e in group.episodes])
    assert [e.reward for e in group.episodes] == [1, 0]
    assert group.refusal_counts()["false_refusal"] == 1
    export_group(group, tmp_path / "group.json")
    assert len(json.loads((tmp_path / "group.json").read_text())["members"]) == 2
    a, b = group.episodes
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
    "failure", ["duplicate", "lost_ack", "wrong_coord", "changed_screen"]
)
def test_uncertain_dispatch_never_retries(tmp_path, failure):
    s = session(tmp_path / "run")
    env = s.env
    original = env.execute_action

    def execute(action):
        if failure == "wrong_coord":
            action.x += 1
        if failure == "changed_screen":
            s.video.latest[1].fill(55)
        original(action)
        if failure == "duplicate":
            original(action)
        if failure == "lost_ack":
            raise TimeoutError("receipt lost")

    env.execute_action = execute
    result = sample_trajectory(
        s, lambda *_: ModelOutput('{"type":"click","x":75,"y":101}'), max_steps=2
    )
    assert result.reward is None and not result.trainable
    assert len(env.taps) == int(failure in ("duplicate", "lost_ack"))
    assert "dispatch_unknown" in (s.video.directory / "events.jsonl").read_text()


def test_changed_label_or_focus_invalidates_direct_tap(tmp_path):
    s = session(tmp_path / "run")
    before = s.env.get_state()
    now = s.env.get_state()
    click = Action("click", 75, 101)
    s.validate_target(before, now, click)
    now.forest.windows[0].is_focused = True
    with pytest.raises(StaleObservation):
        s.validate_target(before, now, click)
    now = s.env.get_state()
    for state in (before, now):
        nodes = state.forest.windows[0].tree.nodes
        nodes[1].child_ids.append(20)
        nodes.add(unique_id=20, text="A")
    nodes[-1].text = "B"
    with pytest.raises(StaleObservation):
        s.validate_target(before, now, click)


def test_exclusive_device_lease(tmp_path):
    with (
        session(tmp_path / "one"),
        pytest.raises(BlockingIOError),
        session(tmp_path / "two"),
    ):
        pytest.fail("Two writers on the same emulator")
    with session(tmp_path / "three"):
        pass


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
        verify=lambda *_: "miss",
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
    result = sample_trajectory(
        s,
        lambda image, prompt: output(
            image, prompt, '{"type":"click","x":75,"y":101}', 1
        ),
        max_steps=1,
        verify=lambda *_: "miss",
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
        lambda *_: ModelOutput('{"type":"click","x":75,"y":101}'),
        max_steps=3,
        verify=lambda *_: "miss",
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
