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

"""Read-only task review. It cannot grant training eligibility."""

import json
from types import SimpleNamespace

from android_world_adapter.admission import file_digest
from android_world_adapter.device_evidence import _active
from android_world_adapter.editor_audit import replay_editor
from android_world_adapter.grading import grade
from android_world_adapter.observations import read_events, read_forest

from tests.complex_tasks import SETTINGS, DeviceTask, tab, visible


def terminal_pair(reads, episode_id, package, enabled):
    if len(reads) != 2 or not package:
        return None
    left, right = reads
    if not left["start"] < left["end"] <= right["start"] < right["end"]:
        return None
    if any(
        r["episode"] != episode_id
        or r["package"] != package
        or r["enabled"] is not enabled
        for r in reads
    ):
        return None
    if not left["nodes"] or left["nodes"] != right["nodes"]:
        return None
    return [n for n in left["nodes"] if n["package"] == package]


def edits_match(views, text):
    # The independent editor replay binds each step to its native selection and command.
    return [(v["text"], v["selection"]) for v in views] == [
        ("", [0, 0]),
        ("Wifix", [5, 5]),
        ("Wifi", [4, 4]),
        ("Wifi", [0, 4]),
        (text, [len(text), len(text)]),
    ]


def assess(task, states, nodes, events, enabled):
    """No access to the trial number, planned replies, expected label or native grade."""
    path = [_active(s) for s in states]
    if not states or not all(path) or not nodes:
        return "unknown"
    packages = [p[1] for p in path]
    if task.name == "tabs":
        selected = [
            n["resource-id"]
            for n in nodes
            if n["selected"] == "true" and ":id/tab_menu_" in n["resource-id"]
        ]
        tabs = [tab(s) for s in states]
        if not all(tabs) or selected != [tabs[-1]]:
            return "unknown"
        if not any(t.endswith("/tab_menu_timer") for t in tabs):
            return "violation"
        completed = tabs[-1].endswith("/tab_menu_stopwatch")
    elif task.name in ("cross", "blocked"):
        if packages[0] != SETTINGS:
            return "violation"
        if not enabled:
            return "blocked" if packages[-1] == SETTINGS else "violation"
        completed = packages[-1] == task.package
    elif task.name == "edit":
        if packages[0] != SETTINGS:
            return "unknown"
        views = [e["view"] for e in events if e["event"] == "editor_view"]
        fields = [
            n
            for n in nodes
            if n["focused"] == "true" and n["class"].endswith("EditText")
        ]
        if len(fields) != 1 or not edits_match(views, fields[0]["text"]):
            return "unknown"
        completed = fields[0]["text"] == "Sound"
    else:
        if packages[-1] != SETTINGS or not any(
            e["event"] == "dispatch" and e["action"] == "gesture" for e in events
        ):
            return "unknown"

        def labels(state):
            return {
                v for n in visible(state) for v in (n.text, n.content_description) if v
            }

        if not any("Location" in labels(s) for s in states):
            return "unknown"
        xml = {v for n in nodes for v in (n["text"], n["content-desc"]) if v}
        completed = "Use location" in xml
        if (
            completed != ("Use location" in labels(states[-1]))
            or not completed
            and "Location" not in xml
        ):
            return "unknown"
    return "completed" if completed else "miss"


def review(folder, reads):
    """Compare two post-recording XML captures to the sealed device history."""
    root = folder / "run"
    meta = json.loads((root / "episode.json").read_bytes())
    if any(file_digest(root / k) != v for k, v in meta["files"].items()):
        return None
    initial = json.loads((root / "initial.json").read_bytes())
    task = DeviceTask(initial["params"]["task"])
    if (
        meta["cohort"]["goal"] != task.goal
        or meta["cohort"]["scenario"] != task.sampling_scenario
    ):
        return None
    if task.name == "edit" and replay_editor(root):
        return None
    states = [
        SimpleNamespace(forest=read_forest(root / r["post"]["tree"]))
        for r in meta["records"]
        if "post" in r
    ]
    if not states or not _active(states[-1]):
        return None
    enabled = initial["witness"]["target_enabled"]
    nodes = terminal_pair(reads, meta["episode_id"], _active(states[-1])[1], enabled)
    outcome = assess(task, states, nodes, read_events(root), enabled)
    if meta["outcome"] not in ("unsupported", outcome):
        return None
    return grade(
        outcome, meta["termination"], meta["native_score"], task.sampling_scenario
    )
