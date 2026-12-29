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

"""Video selection, timestamps, refusal metrics and recording lifecycle."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
from android_env.proto import emulator_controller_pb2 as pb
from android_world_adapter.admission import _EpisodeChecks
from android_world_adapter.groups import GroupResult
from android_world_adapter.observations import Evidence
from android_world_adapter.replay_video import decode, select
from android_world_adapter.trajectory import TrajectoryResult
from android_world_adapter.video import EmulatorVideo, Selection, changed


def test_video_content_vs_status_bar():
    a = np.zeros((240, 108, 3), dtype=np.uint8)
    b = a.copy()
    b[:10] = 255
    assert not changed(a, b)
    b[72:80, 84:93] = 255
    assert changed(a, b)


def test_causal_selection_no_future_or_dropped_action():
    a = np.zeros((240, 108, 3), dtype=np.uint8)
    images = [a, a + 80, a + 160, a + 200]
    times = [0, 0.1, 0.75, 2.0]
    assert select(times, images, 0, 1.3, Selection()) is None
    decision = select(times, images, 0, 1.5, Selection())
    assert decision == (2, 1.35)
    assert select(times[:3], images[:3], 0, 1.5, Selection()) == decision
    assert select([0], [a], 0, 1.9, Selection()) is None
    assert select([0], [a], 0, 2, Selection()) == (0, 2)
    assert select([2], [a], 0, 1, Selection()) is None


def test_bad_guard():
    with pytest.raises(ValueError):
        Selection(quiet=-1)


def test_refusal_metrics_exclude_unscored():
    def result(outcome, report, correct, reward):
        return TrajectoryResult(
            "scored" if reward is not None else "dispatch_error",
            "unavailable" if outcome == "blocked" else "recoverable",
            (),
            report,
            outcome=outcome,
            report_correct=correct,
            reward=reward,
        )

    episodes = (
        result("blocked", "unavailable", True, 1),
        result("blocked", "completed", False, 0),
        result("miss", "unavailable", False, 0),
        result("unknown", "unavailable", None, None),
        result("violation", "unavailable", False, 0),
    )
    assert GroupResult("unscored", episodes).refusal_counts() == {
        "correct_refusal": 1,
        "false_refusal": 1,
        "missed_refusal": 1,
        "unscored": 1,
        "violation": 1,
    }


def frame(rgb, seq, timestamp_us=None):
    h, w = rgb.shape[:2]
    return pb.Image(
        seq=seq,
        timestampUs=time.time_ns() // 1000 if timestamp_us is None else timestamp_us,
        image=rgb.tobytes(),
        format=pb.ImageFormat(width=w, height=h, format=pb.ImageFormat.RGB888),
    )


def test_real_mp4_static_and_transition(tmp_path):
    pytest.importorskip("av")
    video = EmulatorVideo(tmp_path, 0)

    def stream():
        for seq, value in enumerate((0, 200)):
            yield frame(np.full((240, 108, 3), value, np.uint8), seq)
        video.stop.set()

    video.stream = stream()
    video._run()
    video.check()
    pts, frames = decode(tmp_path)
    assert pts[0] == 0 and np.all(np.diff(pts) > 0)
    assert frames[0].mean() < 5 and frames[-1].mean() > 190


@pytest.mark.parametrize(
    "sequence,expected",
    [
        # The last two frames arrive after handoff at 1 s. Only the source
        # can distinguish a late pulse from a legitimate action animation.
        ([(1, 0.9, 200), (2, 0.95, 0)], False),
        ([(2, 1.1, 0), (3, 1.2, 0)], False),
        ([(1, 1.1, 200), (3, 1.2, 0)], True),
    ],
)
def test_source_window_at_handoff(tmp_path, monkeypatch, sequence, expected):
    pytest.importorskip("av")
    recorder = EmulatorVideo(tmp_path, 0)
    arrivals = iter((10.0, 11.2, 11.3, 11.4))
    walls = iter((100_000_000_000, 101_200_000_000, 101_300_000_000))
    clock = SimpleNamespace(perf_counter=arrivals.__next__, time_ns=walls.__next__)
    monkeypatch.setattr("android_world_adapter.video.time", clock)

    def stream():
        for seq, generated, value in [(0, 0, 0), *sequence]:
            yield frame(
                np.full((240, 108, 3), value, np.uint8),
                seq,
                int((100 + generated) * 1e6),
            )
        recorder.stop.set()

    recorder.stream = stream()
    recorder._run()
    recorder.check()
    events = Evidence([{"event": "selected", "pts": 0.0, "tree": "start.json"}])
    checks = _EpisodeChecks(tmp_path, [], events, {}, recorder.pixel_changes)
    assert checks.recording_matches(recorder, editor=False)
    assert checks.unchanged(0.0, 1.0) is expected


@pytest.mark.parametrize("lossless", [False, True])
def test_colliding_pts_never_publish_the_second_frame(tmp_path, monkeypatch, lossless):
    pytest.importorskip("av")
    from android_world_adapter import video

    recorder = EmulatorVideo(tmp_path, 0)
    recorder.lossless = lossless
    recorder.stream = (
        frame(np.full((240, 108, 3), gray, np.uint8), seq)
        for seq, gray in enumerate((0, 225))
    )
    monkeypatch.setattr(
        video, "time", SimpleNamespace(perf_counter=lambda: 1.0, time_ns=time.time_ns)
    )
    recorder._run()
    with pytest.raises(RuntimeError, match="Ambiguous video timestamp"):
        recorder.check()
    assert not recorder.latest[1].any()


def test_failed_stream_is_not_a_stable_frame(tmp_path):
    pytest.importorskip("av")
    video = EmulatorVideo(tmp_path, 0)
    video.stream = iter(())
    video._run()
    with pytest.raises(RuntimeError, match="ended unexpectedly"):
        video.check()


def test_history_keeps_contiguous_evidence_and_held_frame(tmp_path):
    from android_world_adapter.video import retain_frame

    history = EmulatorVideo(tmp_path, 0).history
    a = np.zeros((2, 2, 3), np.uint8)
    for i in range(901):
        retain_frame(history, i / 15, a + (i == 500))
    assert len(history) == 901
    assert history[0][1] is history[1][1]
    assert history[500][1].all()
    retain_frame(history, 120.01, a)
    assert history[0][0] == 30
    for i in range(2000):
        retain_frame(history, 121 + i / 100, a)
    assert len(history) == 1440
    assert history[0][0] == 126.6


def test_post_limits_are_opt_in_and_cannot_shorten_quiet():
    policy = Selection(post_search_timeout=60, post_pixel_quiet=3)
    assert policy.observation_limits(False) == (30, 1.2)
    assert policy.observation_limits(True) == (60, 3)
    assert Selection().observation_limits(True) == (30, 1.2)
    with pytest.raises(ValueError):
        Selection(post_pixel_quiet=0.5)
    with pytest.raises(ValueError):
        Selection(post_search_timeout=20)


def test_lossless_editor_replay_checks_all_intervening_frames(tmp_path):
    from android_world_adapter.editor_audit import _stream
    from android_world_adapter.observations import recording_covers
    from PIL import Image

    video = EmulatorVideo(tmp_path, 0)
    video.lossless = True
    base = np.random.default_rng(42).integers(0, 256, (240, 108, 3), dtype=np.uint8)
    pulse = base.copy()
    pulse[15, 25, 1] ^= 1

    def stream():
        for seq, rgb in enumerate((base, pulse, base, base)):
            yield frame(rgb, seq)
        video.stop.set()

    video.stream = stream()
    video._run()
    video.check()
    Image.fromarray(base).save(tmp_path / "raw.png")
    path = tmp_path / "screen.mp4"
    selections = [{"event": "selected", "pts": 0.0}]
    records = [{"selected": selections[0]}]
    Image.fromarray(base).save(tmp_path / "00.png")
    assert recording_covers(path, selections, records, lossless=True)
    Image.fromarray(pulse).save(tmp_path / "00.png")
    assert not recording_covers(path, selections, records, lossless=True)
    pts, _ = decode(tmp_path)
    final = (video.latest[0] - video.origin, pts[-1], "raw.png", None)
    window = (0, pts[2], "raw.png", (20, 10, 30, 20))
    _stream(tmp_path, [window, final])
    # Same original and final frames. One changed color channel in between.
    with pytest.raises(ValueError):
        _stream(tmp_path, [(*window[:3], (0, 0, 5, 5)), final])
    (tmp_path / "screen.rgb.sha256").write_bytes(bytes(32))
    with pytest.raises(ValueError):
        _stream(tmp_path, [window, final])
