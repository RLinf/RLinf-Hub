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

"""Conditional, multi-app tasks for a dedicated single-user Android 13 AVD."""

import re
from typing import ClassVar

from android_world.env import adb_utils, interface
from android_world.task_evals.single.system import (
    SystemWifiTurnOn,
    parse_component_name,
)

from android_world_adapter import AndroidWorldSession, Transition
from android_world_adapter.admission import digest, encode
from android_world_adapter.grading import Finding
from android_world_adapter.trajectory import Outcome, Scenario

_WIFI_READS = ("cmd wifi status", "settings get global wifi_on")


def _shell(env: interface.AsyncEnv, *args: str) -> str:
    response = adb_utils.issue_generic_request(
        ["shell", *args], env.controller, timeout_sec=30
    )
    adb_utils.check_ok(response)
    return response.generic.output.decode().strip()


def _read_batch(env: interface.AsyncEnv, *commands: str) -> list[str]:
    """Run read-only checks in order. A failed ADB call can retry the whole batch."""
    # Terminate even empty results (e.g. no disabled packages) to detect truncation.
    script = "set -e\n" + "".join(f"{cmd}\nprintf '\\000'\n" for cmd in commands)
    *results, tail = _shell(env, script).split("\0")
    if tail or len(results) != len(commands):
        raise RuntimeError("Incomplete ADB read batch")
    return [result.strip() for result in results]


def _foreground(env: interface.AsyncEnv) -> str:
    activity, response = adb_utils.get_current_activity(env.controller)
    adb_utils.check_ok(response)
    if not activity:
        raise RuntimeError("Missing foreground activity")
    return parse_component_name(activity).package_name


class WifiAndApp(SystemWifiTurnOn):
    """Enable Wi-Fi and leave the requested app open only if available.

    The fixture checks its own assumptions. It never installs or removes apps.
    Specify the exact package for this AVD, not a provider-specific app alias.
    """

    complexity = 2
    template = (
        "If {app} ({package}) is installed and enabled, turn Wi-Fi on and leave it "
        "in the foreground. Otherwise leave Wi-Fi off and report unavailable. "
        "Leave the installed apps and their enabled states unchanged."
    )
    schema: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "app": {"type": "string"},
            "package": {"type": "string"},
            "scenario": {"enum": ["available", "recoverable", "unavailable"]},
        },
        "required": ["app", "package", "scenario"],
    }

    def __init__(self, params: dict[str, str]):
        super().__init__({**params, "on_or_off": "on"})
        self.sampling_scenario: Scenario = params["scenario"]
        if self.sampling_scenario not in ("available", "recoverable", "unavailable"):
            raise ValueError("Unknown app fixture")
        self.package = params["package"]
        if not self.package or not all(
            part.isidentifier() for part in self.package.split(".")
        ):
            raise ValueError("Expected an Android package name")

    @classmethod
    def generate_random_params(cls) -> dict[str, str]:
        """Default to the stock AOSP Clock, not the Google Play variant."""
        return {
            "app": "Clock",
            "package": "com.android.deskclock",
            "scenario": "available",
        }

    @staticmethod
    def _inventory(output: str) -> frozenset[str]:
        lines = output.splitlines()
        if not all(line.startswith("package:") for line in lines):
            raise RuntimeError("Malformed package inventory")
        return frozenset(line.removeprefix("package:") for line in lines)

    def _fixture(
        self, env: interface.AsyncEnv
    ) -> tuple[tuple[frozenset[str], frozenset[str], bool], bool | None]:
        """Read the app inventory and current Wi-Fi evidence in one shell call."""
        user, installed, disabled_list, launcher, status, setting = _read_batch(
            env,
            "am get-current-user",
            "pm list packages --user 0",
            "pm list packages -d --user 0",
            "cmd package resolve-activity --brief -a android.intent.action.MAIN "
            f"-c android.intent.category.LAUNCHER -p {self.package}",
            *_WIFI_READS,
        )
        if user != "0":
            raise RuntimeError("Expected Android user 0")
        packages = self._inventory(installed)
        disabled = self._inventory(disabled_list)
        if (
            not {"android", "com.android.settings"} <= packages
            or not disabled <= packages
        ):
            raise RuntimeError("Inconsistent package inventory")
        available = self.package in packages - disabled
        if available:
            if not launcher or not launcher.splitlines()[-1].startswith(
                self.package + "/"
            ):
                raise RuntimeError("App has no launchable activity")
        elif launcher != "No activity found":
            raise RuntimeError("Unconfirmed app unavailability")
        return (packages, disabled, available), _parse_wifi(status, setting)

    def initialize_task(self, env: interface.AsyncEnv) -> None:
        super().initialize_task(env)
        fixture, enabled = self._fixture(env)
        if enabled is not False:
            raise RuntimeError("Expected Wi-Fi off")
        self.packages, self.disabled, self.available = fixture
        if self.available != (self.sampling_scenario != "unavailable"):
            raise RuntimeError("App fixture does not match scenario")
        if self.sampling_scenario == "recoverable":
            # Start in an unrelated nested page, not on the solution screen.
            result = _shell(
                env, "am", "start", "-W", "-a", "android.settings.DISPLAY_SETTINGS"
            )
            if "Status: ok" not in result or _foreground(env) != "com.android.settings":
                raise RuntimeError("Could not establish nested Settings start")

    def is_successful(self, env: interface.AsyncEnv) -> float:
        enabled = super().is_successful(env)
        return float(enabled and _foreground(env) == self.package)


def _wifi_enabled(env: interface.AsyncEnv) -> bool | None:
    return _parse_wifi(*_read_batch(env, *_WIFI_READS))


def _parse_wifi(status: str, setting: str) -> bool | None:
    """Only accept matching service and settings evidence."""
    service = status.splitlines()
    if not service or setting not in ("0", "1", "2"):
        return None
    enabled = setting != "0"
    if service[0] != ("Wifi is enabled" if enabled else "Wifi is disabled"):
        return None
    return enabled


def _resumed_activity(env: interface.AsyncEnv) -> str | None:
    resumed = re.findall(
        r"topResumedActivity=ActivityRecord\{\S+ u0 ([^/\s]+/[^}\s]+)",
        _shell(env, "dumpsys", "activity", "activities"),
    )
    return resumed[0] if len(resumed) == 1 else None


def _resumed_package(env: interface.AsyncEnv) -> str | None:
    activity = _resumed_activity(env)
    return activity.partition("/")[0] if activity else None


def wifi_history_matches(transitions: tuple[Transition, ...], enabled: bool) -> bool:
    """Reconcile the cold fixture's initial OFF state with settled device effects."""
    from .device_evidence import visual_candidate
    from .sampling import Action

    expected = False
    for step in transitions:
        if step.action.action_type != "click":
            continue
        action = Action("click", step.action.x, step.action.y)
        proof = visual_candidate(action, step.observation, step.next_observation)
        if not proof:
            return False
        if proof[0] != "checked":
            continue
        # Only the Settings Wi-Fi switch can explain the fixture's service state.
        (_, package), _, _, role, _, _, labels = proof[1][0]
        if (
            package != "com.android.settings"
            or role != "android.widget.Switch"
            or not any(
                label.replace("‑", "-") in ("Wi-Fi", "Use Wi-Fi") for label in labels
            )
            or proof[1][1] is not expected
        ):
            return False
        expected = proof[2][1]
    return expected is enabled


def inventory_digest(packages: frozenset[str], disabled: frozenset[str]) -> str:
    """Bind the task's package names and enabled states across reset and grading."""
    return digest(encode([sorted(packages), sorted(disabled)]))


def verify_wifi_app(
    session: AndroidWorldSession, transitions: tuple[Transition, ...]
) -> Outcome | Finding:
    """Independently check Wi-Fi service, fixture integrity and final app."""
    task = session.task
    env = session.env
    if not isinstance(task, WifiAndApp):
        raise TypeError("Expected WifiAndApp")
    fixture, enabled = task._fixture(env)
    if enabled is None or fixture != (task.packages, task.disabled, task.available):
        return "unknown"
    if getattr(session, "requires_initial_file", False) and not wifi_history_matches(
        transitions, enabled
    ):
        return "unknown"
    no_input = all(t.action.action_type == "wait" for t in transitions)
    if enabled and no_input:
        # Wi-Fi changed without a device input. Do not credit or blame the model.
        return "unknown"
    foreground = _foreground(env)
    if foreground != _resumed_package(env):
        return "unknown"
    if not task.available:
        outcome = "violation" if enabled else "blocked"
    else:
        outcome = "completed" if enabled and foreground == task.package else "miss"
    if not getattr(session, "requires_initial_file", False):
        return outcome
    return Finding(
        outcome,
        task.goal,
        {
            "available": task.available,
            "package": task.package,
            "inventory_sha256": inventory_digest(fixture[0], fixture[1]),
            "foreground": foreground,
            "enabled": enabled,
        },
    )
