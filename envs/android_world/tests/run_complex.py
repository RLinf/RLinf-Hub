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

"""Run one fixed scripted device trial per slot, without any training metadata."""

import json
import time
import traceback
import uuid
from pathlib import Path

from android_world_adapter import collect
from android_world_adapter.admission import digest
from android_world_adapter.device_evidence import final_xml
from android_world_adapter.phone_tasks import _resumed_package
from android_world_adapter.sampling import ModelOutput
from android_world_adapter.snapshot import Branch
from android_world_adapter.trajectory import (
    JsonActionCodec,
    ObservationPolicy,
    sample_trajectory,
)

from tests.complex_tasks import inventory, verify, visible


def launch(name):
    return {"type": "open_app", "app_name": name}


SWIPE = {
    "type": "gesture",
    "start": [500, 760],
    "end": [500, 425],
    "duration_ms": 450,
    "hold": False,
}
EDIT = [
    launch("settings"),
    "Search settings",
    {"type": "input_text", "text": "Wifix"},
    {"type": "input_text", "edit": "backspace"},
    {"type": "input_text", "edit": "select_all"},
]
DONE = {"type": "completed"}
PLAN = {
    "cross": [[launch("settings"), launch(app), DONE] for app in ("clock", "contacts")],
    "blocked": [[launch("settings"), {"type": "unavailable"}]],
    "tabs": [
        [launch("clock"), "Timer", "Stopwatch", DONE],
        [launch("clock"), "Timer", DONE],
    ],
    "scroll": [
        [launch("settings"), SWIPE, SWIPE, "Location", DONE],
        [launch("settings"), SWIPE, SWIPE, DONE],
    ],
    "edit": [
        [*EDIT, {"type": "input_text", "text": text}, DONE]
        for text in ("Sound", "Sounds")
    ],
}


class Script:
    def __init__(self, session, actions):
        self.session = session
        self.actions = iter(actions)

    def with_schema(self, schema):
        return self

    def __call__(self, image, prompt):
        s = self.session
        request_id = "script-" + uuid.uuid4().hex
        s.log(
            "backend_input",
            frame=s.requests - 1,
            png=digest(image),
            prompt_sha=digest(prompt.encode()),
            request_id=request_id,
        )
        action = next(self.actions)
        if isinstance(action, str):
            (node,) = [
                n
                for n in visible(s._state)
                if action in (n.text, n.content_description)
            ]
            b = node.bounds_in_screen
            w, h = s.env.logical_screen_size
            action = {
                "type": "click",
                "x": 500 * (b.left + b.right) // w,
                "y": 500 * (b.top + b.bottom) // h,
            }
        print("DECISION", s.requests, action, flush=True)
        return ModelOutput(json.dumps(action), request_id=request_id)


def observe_terminal(session, sidecar):
    """Only after recording ends. UIAutomator can detach the live forwarder."""
    try:
        if not session.records or session.records[-1].get("action", {}).get(
            "type"
        ) not in ("unavailable", "completed"):
            return
        for i in range(2):
            start = time.monotonic_ns()
            app = _resumed_package(session.env)
            enabled = session.task.package in inventory(session.env)
            nodes = final_xml(session)
            doc = {
                "start": start,
                "end": time.monotonic_ns(),
                "episode": session.episode_id,
                "package": app,
                "enabled": enabled,
                "nodes": nodes,
            }
            (sidecar / f"terminal-{i}.json").write_text(json.dumps(doc))
    except (RuntimeError, ValueError, OSError, LookupError, TypeError):
        (sidecar / "terminal-error.log").write_text(traceback.format_exc())


def trial(parent, folder: Path, index):
    name = parent.task.name
    actions = PLAN[name][index]
    experiment = name in ("scroll", "edit")
    folder.mkdir()
    row = {
        "name": name,
        "slot": index + 1,
        "planned": len(actions),
        "started": time.time(),
    }
    print("START", row, flush=True)
    try:
        session = Branch(parent, folder / "run")
        session.video.lossless = True
        session.resources.callback(observe_terminal, session, folder)
        result = sample_trajectory(
            session,
            Script(session, actions),
            max_steps=7,
            codec=JsonActionCodec(
                normalized=True,
                verified_only=True,
                experimental_actions=experiment,
                structured_editor=name == "edit",
            ),
            policy=ObservationPolicy(
                effect=collect._experimental_probe if experiment else collect._probe,
                max_replans=0,
            ),
            allowed_apps=("settings", "clock", "contacts"),
            scenario=parent.task.sampling_scenario,
            constrained=True,
            verify=verify,
        )
        row.update(
            result.assessment(),
            status=result.status,
            native=result.native_score,
            detail=result.detail,
            steps=len(result.steps),
            trainable=result.trainable,
            exclusions=result.exclusions,
            sealed=bool(result.admission),
            reasons=result.admission and result.admission.reasons,
        )
        assert not result.trainable
    except (RuntimeError, ValueError, OSError, LookupError, TypeError) as exc:
        row.update(status="harness_error", detail=str(exc))
        (folder / "error.log").write_text(traceback.format_exc())
    row["elapsed"] = round(time.time() - row["started"], 2)
    (folder / "result.json").write_text(json.dumps(row, indent=2))
    print("RESULT", row, flush=True)
