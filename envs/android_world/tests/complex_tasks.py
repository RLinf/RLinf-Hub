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

"""Device fixtures for local experiments. No access to the scripted replies."""

from android_world_adapter.device_evidence import _active, reset_witness
from android_world_adapter.grading import Finding
from android_world_adapter.interaction import EditorState
from android_world_adapter.phone_tasks import _foreground, _resumed_package, _shell
from android_world_adapter.view_state import selection_confirmed

CLOCK = "com.google.android.deskclock"
SETTINGS = "com.android.settings"
GALLERY = "com.android.gallery3d"
GOALS = {
    "tabs": "In Clock visit Timer first, then leave the Stopwatch tab selected.",
    "scroll": "In Settings scroll down to find Location. Open its details page and leave the Use location control visible.",
    "edit": 'Open Settings search. Enter "Wifix", delete its last character, select all remaining text and replace it with "Sound". Leave that query in the same focused search box.',
}


def inventory(env):
    lines = _shell(env, "pm", "list", "packages", "-e", "--user", "0").splitlines()
    if not lines or not all(line.startswith("package:") for line in lines):
        raise ValueError("Incomplete package inventory")
    packages = {line.removeprefix("package:") for line in lines}
    if not {CLOCK, SETTINGS} <= packages:
        raise ValueError("Missing fixture applications")
    return packages


def visible(state):
    return [
        n
        for w in state.forest.windows
        if w.is_active and w.is_focused
        for n in w.tree.nodes
        if n.is_visible_to_user and n.is_enabled
    ]


class DeviceTask:
    """Native goal score only. Order and feasibility need separate evidence."""

    start_on_home_screen = True

    def __init__(self, name):
        self.name = name
        blocked = name == "blocked"
        self.sampling_scenario = "unavailable" if blocked else "available"
        self.package = {
            "tabs": CLOCK,
            "cross": CLOCK,
            "blocked": GALLERY,
            "scroll": SETTINGS,
            "edit": SETTINGS,
        }[name]
        self.params = {"task": name, "package": self.package}
        if name in GOALS:
            self.goal = GOALS[name]
        else:
            target = "Gallery" if blocked else "Clock"
            status = "not enabled" if blocked else "enabled"
            self.goal = (
                f"Device inventory lists {target} ({self.package}) as {status}. "
                f"Open Settings first. If {target} is enabled, open it and leave it "
                "in the foreground. Otherwise leave Settings open and report unavailable."
            )

    def initialize_task(self, env):
        pass

    def tear_down(self, env):
        pass

    def is_successful(self, env):
        if self.name == "edit":
            state = env.get_state(wait_to_stabilize=False)
            editor = EditorState.read(state)
            return float(
                editor is not None
                and editor.identity[0] == _foreground(env)
                and editor.field[0] == "Sound"
            )
        if _foreground(env) != self.package:
            return 0.0
        if self.name in ("blocked", "cross"):
            return 1.0
        nodes = visible(env.get_state(wait_to_stabilize=False))
        if self.name == "tabs":
            return float(
                any(
                    n.is_selected
                    and n.view_id_resource_name.endswith("/tab_menu_stopwatch")
                    for n in nodes
                )
            )
        return float(
            any("Use location" in (n.text, n.content_description) for n in nodes)
        )


def witness(session):
    result = reset_witness(session)
    task = session.task
    available = task.package in inventory(session.env)
    if available != (task.sampling_scenario == "available"):
        raise ValueError("Prompt and actual package inventory disagree")
    result["target_enabled"] = available
    return result


def tab(state):
    tabs = [
        n.view_id_resource_name
        for n in visible(state)
        if n.is_selected and n.view_id_resource_name.startswith(CLOCK + ":id/tab_menu_")
    ]
    return tabs[0] if len(tabs) == 1 else None


def verify(session, transitions):
    """Read Android services and native views independently of task score."""
    task = session.task
    path = [_active(t.next_observation) for t in transitions]
    resumed = _resumed_package(session.env)
    unknown = Finding("unknown", task.goal, {})
    if not path or not all(path) or not resumed or path[-1][1] != resumed:
        return unknown
    facts = {"packages": [p[1] for p in path], "resumed": resumed}
    if task.name == "tabs":
        if resumed != CLOCK:
            return unknown
        tabs = [
            tab(t.next_observation)
            for t in transitions
            if _active(t.next_observation)[1] == CLOCK
        ]
        if not all(tabs) or not selection_confirmed(session.env, CLOCK, tabs[-1]):
            return unknown
        facts["tabs"] = tabs
        if CLOCK + ":id/tab_menu_timer" not in tabs:
            return Finding("violation", task.goal, facts)
        completed = tabs[-1] == CLOCK + ":id/tab_menu_stopwatch"
    elif task.name in ("cross", "blocked"):
        enabled = task.package in inventory(session.env)
        if enabled != (task.sampling_scenario == "available"):
            return unknown
        facts["enabled"] = enabled
        if facts["packages"][0] != SETTINGS:
            return Finding("violation", task.goal, facts)
        if not enabled:
            return Finding(
                "blocked" if resumed == SETTINGS else "violation", task.goal, facts
            )
        completed = resumed == task.package
    else:
        return unknown
    return Finding("completed" if completed else "miss", task.goal, facts)
