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

"""Deterministic control trajectories. Never send the scripts to the prompt."""

import re
from pathlib import PurePosixPath

from android_world_adapter import collect
from android_world_adapter.admission import Effect, digest, encode
from android_world_adapter.click_target import contains
from android_world_adapter.device_evidence import transition_windows
from android_world_adapter.trajectory import (
    JsonActionCodec,
    ObservationPolicy,
    sample_trajectory,
)

from tests.complex_tasks import visible
from tests.goal_cases import APPS, verify
from tests.run_complex import DONE, Script, launch

EXPERIMENTS = {"contacts", "query", "transfer", "files", "display"}


def _label(state, label):
    matches = [n for n in visible(state) if label in (n.text, n.content_description)]
    return matches[0] if len(matches) == 1 else None


def point(s, label, kind="click"):
    n = _label(s._state, label)
    if n is None:
        raise ValueError(f"Expected one visible {label!r}")
    b = n.bounds_in_screen
    w, h = s.env.logical_screen_size
    return {
        "type": kind,
        "x": 500 * (b.left + b.right) // w,
        "y": 500 * (b.top + b.bottom) // h,
    }


def script(s):
    name = s.task.name
    if name == "query":
        yield launch("simple calendar pro")
        yield {"type": "wait"}
        nodes = visible(s._state)
        days = sorted(
            (n.bounds_in_screen.top, n.text)
            for n in nodes
            if n.view_id_resource_name.endswith("/event_section_title")
            and n.text[:1].isdigit()
        )
        (top,) = [y for y, text in days if text.startswith("16 ")]
        bottom = min(
            (y for y, _ in days if y > top), default=s.env.logical_screen_size[1]
        )
        titles = sorted(
            (n.bounds_in_screen.top, n.text)
            for n in nodes
            if n.view_id_resource_name.endswith("/event_item_title")
            and top < n.bounds_in_screen.top < bottom
        )
        if not titles:
            raise ValueError("No visible agenda items")
        yield {"type": "answer", "text": titles[0][1]}
        return
    if name == "refusal":
        yield launch("contacts")
        yield {"type": "unavailable"}
        return
    if name == "calendar":
        yield launch("simple calendar pro")
        yield "Design review"
        yield "15:00"
        yield "16"
        yield "OK"
        yield "Save"
    elif name == "contacts":
        yield "Edit contact"
        yield "2025550148"
        yield {"type": "input_text", "edit": "select_all"}
        yield {"type": "input_text", "text": "2025550196"}
        yield "Save"
    elif name == "files":
        yield point(s, "Taxi.txt", "long_press")
        source = point(s, "Taxi.txt")
        target = point(s, "Receipts")
        yield {
            "type": "gesture",
            "start": [source["x"], source["y"]],
            "end": [target["x"], target["y"]],
            "hold": True,
            "duration_ms": 700,
        }
    elif name == "display":
        yield {"type": "scroll", "direction": "down"}
        yield "Screen timeout"
        yield "2 minutes"
        yield {"type": "navigate_back"}
    elif name == "transfer":
        (number,) = [
            digits
            for n in visible(s._state)
            if n.text and len(digits := re.sub(r"\D", "", n.text)) == 10
        ]
        yield {"type": "navigate_home"}
        yield launch("markor")
        yield "File Numbers.txt "  # Exact accessible name on the seeded image.
        yield {"type": "input_text", "edit": "select_all"}
        yield {"type": "input_text", "text": number}
        yield {"type": "navigate_back"}
    elif name == "undo":
        yield "Cancel"
        yield "Discard"
    else:
        raise ValueError(name)
    yield DONE


def _file_effect(session, action, before, after):
    """Bind a folder drop to the actual file move, including its content hash."""
    if not action.hold:
        return collect._experimental_probe(session, action, before, after)
    windows = transition_windows(before, after)
    if not windows or windows[0] != windows[1]:
        return None
    result = verify(session, ())
    if result.outcome != "completed":
        return None
    old = result.facts["before"]["files"]
    new = result.facts["after"]["files"]
    added = new.keys() - old.keys()
    if len(added) != 1:
        return None
    dest = PurePosixPath(added.pop())
    for label, xy in ((dest.name, action.start), (dest.parent.name, action.end)):
        node = _label(before, label)
        if node is None or not contains(node, *xy):
            return None
    if any(dest.name in (n.text, n.content_description) for n in visible(after)):
        return None
    return Effect("changed", digest(encode(result.facts)))


def execute(session):
    experimental = session.task.name in EXPERIMENTS
    effect = collect._experimental_probe if experimental else collect._probe
    if session.task.name == "files":
        effect = _file_effect
    return sample_trajectory(
        session,
        Script(session, script(session)),
        max_steps=10,
        constrained=True,
        policy=ObservationPolicy(effect=effect, max_replans=0),
        codec=JsonActionCodec(
            normalized=True,
            verified_only=True,
            experimental_actions=experimental,
            allow_drag=session.task.name == "files",
            structured_editor=session.task.name in ("contacts", "transfer"),
        ),
        verify=verify,
        allowed_apps=APPS,
        scenario=session.task.sampling_scenario,
    )
