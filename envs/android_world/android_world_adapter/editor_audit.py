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

"""Reconstruct frozen editor observations from disk. Never issue training credit."""

import json
from collections import defaultdict
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .admission import (
    _EpisodeChecks,
    artifact_digests,
    command_matches,
    digest,
    encode,
    recording_covers,
)
from .interaction import EDITOR_PREFIX, EditorView, execute
from .observations import decoded_frames, indexed, parse_forest, read_events
from .sampling import Action, parse_json


def _require(ok):
    if not ok:
        raise ValueError("Inconsistent editor evidence")


def _image(root, name):
    with Image.open(root / name) as image:
        _require(image.format == "PNG" and image.mode == "RGB")
        return np.array(image)


def _project(rgb, box):
    # Do not call the online renderer or trust a mask supplied by the recorder.
    if box:
        left, top, right, bottom = box
        rgb[top:bottom, left:right] = 0
    return rgb


def _check_edit(record, source, target):
    action = Action(**record["action"])
    _require(
        source
        and target
        and encode(parse_json(record["text"])) == encode(record["action"])
    )
    effect = source.editor.effect(action, target.editor)
    _require(
        effect
        and asdict(effect) == record["effect"]
        and command_matches(record, lambda device: execute(device, None, action))
    )


def _observations(checks):
    """Return the independently reconstructed intervals in decision order."""
    root, records, files = checks.root, checks.records, checks.files
    evidence = checks.evidence
    kinds = evidence.by_kind
    _require(records and checks.captures_match(True))
    views = {e["frame"]: e for e in kinds["editor_view"]}
    _require(len(views) == len(kinds["editor_view"]))
    native = defaultdict(list)
    for e in kinds["input_read"]:
        native[e["tree"]].append(e)
    previous = source = None
    intervals = []
    for i, record in enumerate(records):
        kind = record["action"]["type"]
        _require(checks.sequence(i, kind == "answer"))
        selected = record["selected"]
        pre = record["pre"]
        request, reply, validated = evidence.turns[i]
        stem = f"{i:02}"
        prompt = (root / f"{stem}.txt").read_bytes()
        shown = _image(root, f"{stem}.png")
        inputs = record["inputs"]
        _require(
            files[f"{stem}.png"] == inputs["image"]
            and digest(prompt) == inputs["prompt"]
        )
        if kinds["backend_input"]:
            actual = kinds["backend_input"][i]
            _require(
                len(kinds["backend_input"]) == len(records)
                and actual["frame"] == i
                and actual["request_id"] == reply["request_id"]
                and request["t"] <= actual["t"] <= reply["t"]
                and actual["png"] == inputs["image"]
                and actual["prompt_sha"] == inputs["prompt"]
            )
        _require(pre["image"] == f"{stem}-pre.png")
        tree = selected["tree"]
        data = (root / tree).read_bytes()
        _require(digest(data) == files[tree])
        view = EditorView.read(SimpleNamespace(forest=parse_forest(data), pixels=shown))
        box = None
        raw = f"{stem}.png"
        if view:
            raw = f"{stem}-raw.png"
            event = views.pop(i)
            box = view.editor.identity[3:]
            payload = encode(view.payload())
            _require(
                event["tree"] == tree
                and event["raw"] == raw
                and evidence.selections[tree]["t"] <= event["t"] <= request["t"]
                and encode(event["view"]) == payload
                and prompt.endswith(EDITOR_PREFIX.encode() + payload)
            )
            _require(np.array_equal(_project(_image(root, raw), box), shown))
        else:
            _require(
                EDITOR_PREFIX.encode() not in prompt and f"{stem}-raw.png" not in files
            )
        if previous:
            post = previous["post"]
            _require(evidence.matches(post, selected))
            for key in ("first_image", "image"):
                _require(np.array_equal(_project(_image(root, post[key]), box), shown))
            if previous["action"]["type"] == "input_text":
                _check_edit(previous, source, view)
        _require(np.array_equal(_project(_image(root, pre["image"]), box), shown))

        calls = [call for call in record.get("calls", ()) if call["actuation"]]
        end = calls[0]["sent"] if calls else validated["t"]
        if i == len(records) - 1:
            _require(kind in ("answer", "completed", "unavailable"))
            end = kinds["evaluation"][0]["t"]
        _require(0 <= selected["pts"] <= selected["verified"] <= validated["t"] <= end)
        if view:
            _check_reads(evidence, files, native, record, view, validated["t"], end)
        intervals.append((selected["pts"], end, raw, box))
        previous, source = record, view
    _require(not views)
    return intervals


def _check_reads(evidence, files, native, record, view, validated, end):
    selected, pre = record["selected"], record["pre"]
    tree = selected["tree"]
    kind = record["action"]["type"]
    # The selected pair, pre-dispatch, executor and terminal reads
    # must all describe the same tree and native selection.
    first = evidence.trees[selected["first_tree"]]["begin"]
    _require(selected["pts"] <= first)
    captures = [c for c in evidence.trees.values() if first <= c["begin"] <= end]
    _require([c["path"] for c in captures[:2]] == [selected["first_tree"], tree])
    _require(pre["tree"] in {c["path"] for c in captures})
    if kind == "input_text":
        _require(
            captures[-1]["phase"] == "pre_dispatch"
            and captures[-1]["begin"] >= validated
        )
    if kind in ("answer", "completed", "unavailable"):
        _require(
            len(evidence.by_kind["native_read"]) == 2
            and [e["tree"] for e in evidence.by_kind["native_read"]]
            == [c["path"] for c in captures[-2:]]
        )
    for j, capture in enumerate(captures):
        path = capture["path"]
        limit = captures[j + 1]["begin"] if j + 1 < len(captures) else end
        if path == tree:
            limit = min(limit, selected["verified"])
        if path == pre["tree"]:
            limit = min(limit, validated)
        witness = view.editor.witness(path, list(view.editor.field[1:]))
        _require(
            files[path] == files[tree]
            and selected["pts"] <= capture["video_pts"] <= capture["t"]
            and native[path]
            and all(
                capture["begin"] <= capture["end"] <= read["t"] <= limit
                and encode({k: read[k] for k in witness}) == encode(witness)
                for read in native[path]
            )
        )


def _stream(root, intervals):
    """Check every decoded RGB sample through handoff, including returned transients."""
    pending = iter(intervals)
    window = next(pending)
    last = end = -1
    for pts, rgb in decoded_frames(root / "screen.mp4", lossless=True):
        last = pts
        if window and pts >= int(window[0] * 1e6):
            start, stop, raw, box = window
            _require(
                end < pts == int(start * 1e6) and np.array_equal(rgb, _image(root, raw))
            )
            end = int(stop * 1e6)
            target = _project(rgb, box)
            window = next(pending, None)
        elif pts <= end:
            _require(np.array_equal(_project(rgb, box), target))
    _require(window is None and last >= end)


_INVALID = (AttributeError, LookupError, OSError, TypeError, ValueError, OverflowError)


def audit_editor(root, records, events, files):
    """Run the same editor audit independently on a fresh set of events."""
    try:
        checks = _EpisodeChecks(root, records, indexed(events), files)
    except _INVALID:
        return ("unverified_editor_observation",)
    return _audit_editor(checks)


def _audit_editor(checks):
    import av

    try:
        intervals = _observations(checks)
    except _INVALID:
        return ("unverified_editor_observation",)
    try:
        _stream(checks.root, intervals)
    except (OSError, ValueError, TypeError, OverflowError, av.error.FFmpegError):
        return ("unverified_editor_stream",)
    return ()


def replay_editor(root):
    """Read-only supplemental audit of a sealed directory. Never re-seal it."""
    try:
        episode = json.loads((root / "episode.json").read_bytes())
        files = artifact_digests(root)
        events = read_events(root)
        _require(
            "structured_editor" in episode["exclusions"] and files == episode["files"]
        )
        _require(all(e["episode_id"] == episode["episode_id"] for e in events))
        _require(recording_covers(root / "screen.mp4", events, editor=True))
        return audit_editor(root, episode["records"], events, files)
    except _INVALID:
        return ("unverified_editor_archive",)
