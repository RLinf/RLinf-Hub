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

from android_world_adapter import collect
from android_world_adapter.trajectory import (
    JsonActionCodec,
    ObservationPolicy,
    sample_trajectory,
)

from tests.complex_tasks import visible
from tests.goal_cases import APPS, verify
from tests.run_complex import DONE, Script, launch

EXPERIMENTS = {"contacts", "query", "transfer", "files", "display"}


def point(s, label, kind="click"):
    (n,) = [n for n in visible(s._state) if label in (n.text, n.content_description)]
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


def execute(session):
    experimental = session.task.name in EXPERIMENTS
    return sample_trajectory(
        session,
        Script(session, script(session)),
        max_steps=10,
        constrained=True,
        policy=ObservationPolicy(
            effect=collect._experimental_probe if experimental else collect._probe,
            max_replans=0,
        ),
        codec=JsonActionCodec(
            normalized=True,
            verified_only=True,
            experimental_actions=experimental,
            structured_editor=session.task.name in ("contacts", "transfer"),
        ),
        verify=verify,
        allowed_apps=APPS,
        scenario=session.task.sampling_scenario,
    )
