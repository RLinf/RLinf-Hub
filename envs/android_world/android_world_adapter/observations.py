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


"""Index an episode once and bind observations to their original captures."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace


def read_events(root: Path) -> list[dict]:
    """Read the recorder's JSON lines as bytes, independent of the host locale."""
    return [
        json.loads(line) for line in (root / "events.jsonl").read_bytes().splitlines()
    ]


def read_forest(path):
    return parse_forest(path.read_bytes())


def parse_forest(data: bytes):
    """Decode the same bytes whose hash was checked by the caller."""
    from android_env.proto.a11y.android_accessibility_forest_pb2 import (
        AndroidAccessibilityForest,
    )
    from google.protobuf.json_format import Parse, ParseError

    try:
        return Parse(data, AndroidAccessibilityForest())
    except ParseError as exc:
        raise ValueError("Invalid accessibility tree") from exc


def same_context(left, right):
    def metadata(state):
        for w in state.forest.windows:
            copy = type(w)()
            copy.CopyFrom(w)
            copy.ClearField("tree")
            yield copy
            for node in w.tree.nodes:
                if node.is_focused:
                    yield node

    return list(metadata(left)) == list(metadata(right))


def same_controls(left, right, ready=None):
    from .sampling import same_windows

    return (
        same_windows(left, right)
        and same_context(left, right)
        and (ready is None or ready(right))
        and left.ui_elements == right.ui_elements
    )


def _legacy_pair(root, first, last):
    """Old recordings have no capture hash. Replay the original control check."""
    from android_world.env.representation_utils import forest_to_ui_elements

    def state(path):
        forest = read_forest(root / path)
        return SimpleNamespace(
            forest=forest,
            ui_elements=forest_to_ui_elements(forest, exclude_invisible_elements=True),
        )

    return same_controls(state(first), state(last))


class Evidence:
    """Keep capture identity separate from PTS, which can repeat on held frames."""

    def __init__(self, events):
        self.trees = {}
        self.selections = {}
        self.turns = defaultdict(list)
        self.actions = defaultdict(list)
        self.by_kind = defaultdict(list)
        self.probes = defaultdict(list)
        self.latest = None
        self.valid = True
        for event in events:
            kind = event["event"]
            self.by_kind[kind].append(event)
            if "action_id" in event:
                self.actions[event["action_id"]].append(event)
            if kind == "tree":
                self.trees[event["path"]] = event
            elif kind == "selected":
                self.latest = event
                self.selections[event["tree"]] = event
            elif kind in ("request", "reply", "validated"):
                self.turns[event["frame"]].append(event)
                if kind == "request" and not (
                    self.latest
                    and self.latest["t"] <= event["t"]
                    and self.matches(event.get("selected", {}), self.latest)
                ):
                    self.valid = False
            elif kind in ("device_witness", "effect_read"):
                self.probes[event["frame"], kind].append(event)
        self.valid = (
            self.valid
            and len(self.trees) == len(self.by_kind["tree"])
            and len(self.selections) == len(self.by_kind["selected"])
        )

    @staticmethod
    def matches(selection, event):
        return all(
            key in event and event[key] == selection.get(key)
            for key in ("first_tree", "tree", "pts", "verified", "held")
        )

    def captures_match(self, files, require_hash):
        hashed = require_hash or any("sha256" in e for e in self.trees.values())
        return self.valid and all(
            path in files and (not hashed or e.get("sha256") == files[path])
            for path, e in self.trees.items()
        )

    def captured_between(self, tree, start, stop):
        """The complete read belongs inside this interval, including its endpoints."""
        capture = self.trees[tree]
        return start <= capture["begin"] <= capture["end"] <= stop

    def confirms_effect(self, index, post, effect, start):
        """The two final probes must follow their respective post-action reads."""
        reads = self.probes[index, "effect_read"][-2:]
        if [e["tree"] for e in reads] != [post["first_tree"], post["tree"]]:
            return False
        for read in reads:
            if not self.captured_between(read["tree"], start, read["t"]) or effect != {
                "verdict": read["verdict"],
                "evidence": read["evidence"],
            }:
                return False
            start = read["t"]
        return start <= post["verified"]

    def probe(self, index, kind, tree):
        """Device proofs require one unambiguous event per capture, even on retries."""
        (event,) = [e for e in self.probes[index, kind] if e["tree"] == tree]
        return event

    def confirms(self, selection, files, root):
        first, last = selection["first_tree"], selection["tree"]
        event = self.selections.get(last)
        if (
            first == last
            or not event
            or not self.matches(selection, event)
            or not all(path in files and path in self.trees for path in (first, last))
        ):
            return False
        a = self.trees[first]
        if not (
            self.captured_between(last, a["end"], event["verified"])
            and event["verified"] <= event["t"]
        ):
            return False
        if "sha256" in a or files[first] == files[last]:
            return True
        try:
            return root is not None and _legacy_pair(root, first, last)
        except (OSError, ValueError, LookupError, TypeError):
            return False


def indexed(events):
    return events if isinstance(events, Evidence) else Evidence(events)


def _packets(path):
    """The recorder emits one packet per frame in display order without B frames."""
    import av

    last = -1
    count = 0
    with av.open(str(path)) as video:
        (stream,) = video.streams.video
        stream.thread_count = 1
        for packet in video.demux(stream):
            if not packet.size:
                continue
            stamp = round(packet.pts * packet.time_base * 1_000_000)
            if stamp <= last or packet.is_corrupt:
                raise ValueError("Invalid video packet")
            last = stamp
            count += 1
            yield stamp, packet
        if not count or (stream.frames and count != stream.frames):
            raise ValueError("Incomplete recording")


def decoded_frames(path, *, lossless):
    """Verify decoded samples and the recording-side digest before returning."""
    source = hashlib.sha256()
    for stamp, packet in _packets(path):
        (frame,) = packet.decode()
        if frame.is_corrupt or frame.pts != packet.pts:
            raise ValueError("Invalid video frame")
        rgb = None
        if lossless:
            rgb = frame.to_ndarray(format="rgb24")
            source.update(stamp.to_bytes(8, "big"))
            source.update(rgb)
        yield stamp, rgb
    if lossless and source.digest() != (path.parent / "screen.rgb.sha256").read_bytes():
        raise ValueError("Recording disagrees with source pixels")


def recording_covers(
    path, events, records=(), lossless=False, *, editor=False, changes=None, probes=()
):
    """Match selected frames and optionally append lossless change times for replay."""
    import av
    import numpy as np
    from PIL import Image

    required = {int(e["pts"] * 1_000_000) for e in events if e["event"] == "selected"}
    if not required:
        return False
    images = {}
    try:
        if editor:
            # The editor audit decodes this stream once with its own pixel projection.
            return not required.difference(stamp for stamp, _ in _packets(path))
        if lossless:
            for pts, name in probes:
                images.setdefault(int(pts * 1e6), []).append(name)
            for i, record in enumerate(records):
                images.setdefault(int(record["selected"]["pts"] * 1e6), []).append(
                    f"{i:02}.png"
                )
                if post := record.get("post"):
                    images.setdefault(int(post["pts"] * 1e6), []).append(post["image"])
        previous = None
        for stamp, rgb in decoded_frames(path, lossless=lossless):
            if lossless and changes is not None:
                if previous is not None and not np.array_equal(previous, rgb):
                    changes.append(stamp / 1e6)
                previous = rgb
            required.discard(stamp)
            for name in images.pop(stamp, ()):
                with Image.open(path.parent / name) as im:
                    if (
                        im.mode != "RGB"
                        or im.size != rgb.shape[1::-1]
                        or im.tobytes() != rgb.tobytes()
                    ):
                        return False
    except (
        OSError,
        ValueError,
        TypeError,
        LookupError,
        OverflowError,
        av.error.FFmpegError,
    ):
        return False
    return not required and not images
