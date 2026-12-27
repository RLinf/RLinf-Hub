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

"""End-to-end negative controls with valid traces, no replay exclusions."""

import json
import time
from itertools import count

import pytest
from android_world_adapter.admission import WAIT_EFFECT, Effect, export_group
from android_world_adapter.groups import sample_group
from android_world_adapter.observations import read_events
from android_world_adapter.trajectory import ObservationPolicy, sample_trajectory

from tests.test_admission import DONE, output, session, verify_switch
from tests.test_interaction import _encode_trace


@pytest.mark.parametrize(
    "window,accepted",
    [
        ("before_wait", False),
        ("during_wait", True),
        ("grading_report", False),
        ("grading_limit", False),
        ("after_grading", True),
    ],
)
def test_display_window_uses_acquisition_time(tmp_path, window, accepted):
    s = session(tmp_path / "window")
    video = s.video
    video.lossless = True
    execute = s.env.execute_action
    acquired = None

    def pulse():
        pixels = video.latest[1]
        video._publish(time.perf_counter(), pixels ^ 128)
        time.sleep(0.002)
        video._publish(time.perf_counter(), pixels)

    def step(action):
        if window == "during_wait":
            pulse()
        execute(action)

    def infer(png, prompt):
        if window == "before_wait":
            pulse()
        text = (
            DONE if window in ("grading_report", "after_grading") else '{"type":"wait"}'
        )
        return output(png, prompt, text, 0)

    def verify(session, transitions):
        nonlocal acquired
        if window.startswith("grading_"):
            acquired = time.perf_counter()
        return verify_switch(session, transitions)

    def close():
        # A reader preempted after acquisition can publish only after grading.
        if acquired or window == "after_grading":
            video._publish(acquired or time.perf_counter(), video.latest[1] ^ 128)
        _encode_trace(video)

    s.env.execute_action = step
    video.close = close
    result = sample_trajectory(
        s,
        infer,
        max_steps=1,
        verify=verify,
        policy=ObservationPolicy(effect=lambda *_: WAIT_EFFECT),
    )
    assert result.trainable is accepted
    if accepted:
        assert result.reward == 0
    else:
        assert result.reward is None and "unverified_display_window" in result.detail
        assert not (video.directory / "episode.json").exists()


def corrupt_before_seal(root, fault):
    if fault == "video":
        av = pytest.importorskip("av")
        path = root / "screen.mp4"
        with av.open(str(path)) as stream:
            first = next(packet for packet in stream.demux(video=0) if packet.size)
        # Leave the container index and every PTS intact.
        with path.open("r+b") as f:
            f.seek(first.pos)
            f.write(bytes(first.size))
    elif fault == "intent":
        (claim,) = root.glob("*.sending")
        claim.write_bytes(b'{"id":"wrong","action":{"type":"wait"}}')
    else:
        events = read_events(root)
        if fault == "start":
            events = [e for e in events if e["event"] != "start_comparison"]
        elif fault == "facts":
            for e in events:
                if e["event"] == "verifier_read":
                    e["facts"] = {}
        else:
            event = next(e for e in events if e["event"] == fault)
            events.insert(events.index(event), dict(event, action_id="orphan"))
        (root / "events.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in events)
        )


CORRUPTIONS = {
    "video": "unmatched_video_pts",
    "intent": "incomplete_evidence",
    "start": "unverified_start",
    "facts": "unverified_terminal",
    "adb": "incomplete_log",
    "receipt": "incomplete_log",
}


@pytest.mark.parametrize(
    "fault",
    [
        "clean",
        "pulse_inference",
        "pulse_handoff",
        "handoff_changed",
        "ack_lost",
        "native_drift",
        "terminal_changed",
        "contradictory_receipt",
        "late_frame",
        "missing_witness",
        "recovered",
        "quarantined",
        "missing_start",
        *CORRUPTIONS,
    ],
)
def test_ambiguous_group_never_exported(tmp_path, fault):
    devices = []
    ids = count()
    prompts = iter(
        [
            '{"type":"click","x":75,"y":101}',
            '{"type":"completed"}',
            '{"type":"unavailable"}',
        ]
    )

    def create():
        s = session(tmp_path / str(len(devices)))
        devices.append(s)
        if len(devices) > 1:
            return s
        if fault in CORRUPTIONS:
            close = s.video.close

            def flush():
                close()
                corrupt_before_seal(s.video.directory, fault)

            s.video.close = flush
        env = s.env
        log = s.log

        def emit(kind, **data):
            if kind == "record_start" and fault == "missing_start":
                return
            log(kind, **data)
            if kind == "receipt" and fault in ("quarantined", "recovered"):
                log(fault, frame=0, reward=None)
            if kind == "receipt" and fault == "late_frame":
                # Only published after send, but acquired inside the observation window.
                s.video.pixel_changes.append(s.records[-1]["calls"][0]["sent"] - 0.0001)
            if kind == "receipt" and fault == "contradictory_receipt":
                log("dispatch_unknown", action_id=data["action_id"])
            if kind == "receipt" and fault == "missing_witness":
                s.records[-1]["calls"][0].pop("last_pixel_change", None)
            if kind == "validated" and fault == "native_drift" and data["frame"] == 1:
                # A transient refresh after the final reply can leave Wi-Fi on.
                env.wifi = False
                env.publish()
                env.wifi = True
                env.publish()
            if (
                kind == "verifier_read"
                and fault == "terminal_changed"
                and data.get("index") == 1
            ):
                env.wifi = False
                env.publish()

        s.log = emit
        execute = env.execute_action

        def inject(action):
            if fault == "pulse_handoff":
                env.wifi = True
                env.publish()
                env.wifi = False
                env.publish()
            if fault == "handoff_changed":
                env.wifi = True
                env.publish()
            execute(action)
            if fault == "ack_lost":
                raise TimeoutError("lost receipt")

        env.execute_action = inject
        return s

    def infer(image, prompt):
        if fault == "pulse_inference" and len(devices) == 1 and not devices[0].env.wifi:
            env = devices[0].env
            env.wifi = True
            env.publish()
            env.wifi = False
            env.publish()
        return output(image, prompt, next(prompts), next(ids))

    group = sample_group(
        create,
        infer,
        group_size=2,
        max_steps=2,
        policy=ObservationPolicy(effect=lambda *_: Effect("changed", "proof")),
        verify=verify_switch,
    )
    path = tmp_path / "train.json"
    if fault == "clean":
        assert [ep.reward for ep in group.episodes] == [1, 0]
        extra = devices[0].video.directory / "unknown.sending"
        extra.write_bytes(b"{}")
        with pytest.raises(ValueError, match="inventory"):
            export_group(group, path)
        assert not path.exists()
        extra.unlink()
        export_group(group, path)
        assert path.exists()
        return
    assert not group.trainable
    assert group.episodes[0].reward is None
    episode = group.episodes[0]
    if fault in ("recovered", "quarantined", "missing_start"):
        assert "incomplete_log" in episode.detail
    elif fault in CORRUPTIONS:
        assert episode.label == "unverified_evidence"
        assert CORRUPTIONS[fault] in episode.detail
    elif fault in ("late_frame", "pulse_handoff", "pulse_inference", "missing_witness"):
        assert "unverified_display_window" in episode.detail
        assert "unmatched_video_pts" not in episode.detail
    elif fault == "contradictory_receipt":
        assert "unconfirmed_dispatch" in episode.detail
    elif fault in ("native_drift", "terminal_changed"):
        assert episode.status == "terminal_consistency_error"
        if fault == "native_drift":
            events = read_events(devices[0].video.directory)
            (read,) = [e for e in events if e["event"] == "native_read"]
            assert read["score"] == 1 and read["read_at"] <= read["t"]
            (drift,) = [e for e in events if e["event"] == "terminal_drift"]
            assert drift["matches"] and drift["last_change"] > drift["verified"]
            assert not any(e["event"] == "evaluation" for e in events)
    elif fault == "handoff_changed":
        assert episode.label == "sampling_drift"
        assert episode.environment_fault == "undispatched_pixel_drift"
    else:
        assert episode.label == "unconfirmed_dispatch"
        assert episode.environment_fault is None
    assert len(devices[0].env.taps) == int(fault != "handoff_changed")
    with pytest.raises(ValueError):
        export_group(group, path)
    assert not path.exists()
