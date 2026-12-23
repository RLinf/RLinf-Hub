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

"""Exact first-input audit through the video sampler, including rejected starts."""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from android_world_adapter.trajectory import sample_trajectory
from PIL import Image

from tests.test_admission import output, session


def _reference(path):
    result = sample_trajectory(
        session(path),
        lambda image, prompt: output(image, prompt, '{"type":"unavailable"}', 1),
        max_steps=2,
    )
    assert result.steps[0].output is not None, result.detail
    return result.steps[0]


def _log(path):
    return [
        json.loads(line) for line in (path / "events.jsonl").read_bytes().splitlines()
    ]


@pytest.mark.parametrize("change", ["pixel", "control", "prompt", "all"])
def test_mismatch_survives_before_request(tmp_path, change):
    reference = _reference(tmp_path / "base")
    obs = reference.observation
    if change in ("pixel", "all"):
        pixels = obs.pixels.copy()
        pixels[13, 23, 2] += 1
        obs = replace(obs, pixels=pixels)
    if change in ("control", "all"):
        obs.ui_elements[0].bbox_pixels.center = (1, 2)
    expected = replace(
        reference,
        observation=obs,
        prompt=reference.prompt + ("新" if change in ("prompt", "all") else ""),
    )
    path = tmp_path / "later"
    result = sample_trajectory(
        session(path),
        lambda *_: pytest.fail("unexpected inference"),
        max_steps=2,
        expected_start=expected,
    )
    assert result.status == "different_start_error"
    assert result.reward is None and not result.trainable
    assert result.steps[0].output is None and not (path / "00.png").exists()
    events = _log(path)
    names = [e["event"] for e in events]
    assert (
        names.index("start_snapshot")
        < names.index("start_comparison")
        < names.index("quarantined")
    )
    assert not set(names).intersection(("request", "dispatch", "receipt"))
    evidence = events[names.index("start_comparison")]["evidence"]
    raw = (path / evidence["path"]).read_bytes()
    assert sha256(raw).hexdigest() == evidence["sha256"]
    report = json.loads(raw)
    assert report["matched"] is False and report["compared"]
    assert report["reference"] == reference.start_source
    current = report["current"]
    assert current == events[names.index("start_snapshot")]["source"]
    for key in ("image", "controls", "prompt"):
        assert (
            sha256((path / current[key]["path"]).read_bytes()).hexdigest()
            == current[key]["sha256"]
        )
    for key, checksum in current["trees"].items():
        assert (
            sha256((path / current["selected"][key]).read_bytes()).hexdigest()
            == checksum
        )
    assert np.array_equal(
        np.asarray(Image.open(path / "start-00.png")),
        result.steps[0].observation.pixels,
    )
    assert (path / "start-00.txt").read_text() == result.steps[0].prompt
    assert report["prompt_equal"] == (change not in ("prompt", "all"))
    assert report["controls_equal"] == (change not in ("control", "all"))
    assert report["pixels"]["equal"] == (change not in ("pixel", "all"))
    if not report["controls_equal"]:
        assert report["control_changes"][0]["path"] == [0, "bbox_pixels", "center", 0]
    if not report["pixels"]["equal"]:
        assert report["pixels"]["count"] == report["pixels"]["max_delta"] == 1
        assert report["pixels"]["box"] == [23, 13, 24, 14]


def test_raw_tree_metadata_never_changes_the_gate(tmp_path):
    ref = _reference(tmp_path / "base")
    ref.observation.forest.windows[0].id += 100
    path = tmp_path / "same"
    turn = _reference_with_start(path, ref)
    report = json.loads((path / "start-00-diff.json").read_bytes())
    assert (
        report["matched"] and report["tree_changes"] and not report["control_changes"]
    )
    assert turn.output is not None
    names = [e["event"] for e in _log(path)]
    assert names.index("start_comparison") < names.index("request")
    assert (path / "start-00.png").read_bytes() == (path / "00.png").read_bytes()


def _reference_with_start(path, ref):
    result = sample_trajectory(
        session(path),
        lambda image, prompt: output(image, prompt, '{"type":"unavailable"}', 2),
        max_steps=2,
        expected_start=ref,
    )
    return result.steps[0]


def test_failure_to_persist_prevents_inference(tmp_path):
    path = tmp_path / "full"
    device = session(path)
    start = device.video.start

    def occupied():
        start()
        (path / "start-00.png").write_bytes(b"existing")

    device.video.start = occupied
    result = sample_trajectory(
        device, lambda *_: pytest.fail("unexpected inference"), max_steps=1
    )
    assert (
        result.status == "audit_error"
        and result.reward is None
        and not result.trainable
    )
    assert (path / "start-00.png").read_bytes() == b"existing"
    assert not any(e["event"] == "request" for e in _log(path))


def test_first_replan_keeps_both_inputs_and_sends_only_the_first(tmp_path):
    reference = _reference(tmp_path / "base")
    path = tmp_path / "changed"
    live = session(path)

    def infer(image, prompt):
        live.env.target = "Changed label"
        return output(image, prompt, '{"type":"click","x":75,"y":101}', 2)

    result = sample_trajectory(live, infer, max_steps=2, expected_start=reference)
    assert result.status == "different_start_error", result.detail
    assert len(result.discarded) == 1 and result.steps[0].output is None
    assert result.reward is None and not live.env.taps
    events = _log(path)
    assert [e["matched"] for e in events if e["event"] == "start_comparison"] == [
        True,
        False,
    ]
    assert [e["frame"] for e in events if e["event"] == "request"] == [0]
    assert not (path / "01.png").exists()
    first, second = [
        json.loads((path / f"start-{j:02}-diff.json").read_bytes()) for j in range(2)
    ]
    assert first["reference"] == second["reference"] == reference.start_source
    assert (
        first["current"]["controls"]["sha256"]
        != second["current"]["controls"]["sha256"]
    )
    assert (path / "start-00.png").exists() and (path / "start-01.png").exists()
