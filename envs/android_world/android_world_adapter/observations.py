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
        a, b = self.trees[first], self.trees[last]
        if not a["end"] <= b["begin"] <= b["end"] <= event["verified"] <= event["t"]:
            return False
        if "sha256" in a or files[first] == files[last]:
            return True
        try:
            return root is not None and _legacy_pair(root, first, last)
        except (OSError, ValueError, LookupError, TypeError):
            return False


def indexed(events):
    return events if isinstance(events, Evidence) else Evidence(events)
