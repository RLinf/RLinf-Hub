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

"""Prepare and verify a quiet AndroidWorld emulator before the first request."""

import datetime
import os
import re
import subprocess
import time

# Android 13, single SIM. A failed service must not look like an empty list.
_READ = """set -e
settings get global auto_time
settings get global auto_time_zone
settings get system time_12_24
getprop persist.sys.timezone
dumpsys telephony.registry | grep '^ *mSignalStrength='
echo notifications
cmd notification list
date +%s
echo complete"""


def _parse(output):
    auto, zone, fmt, tz, signal, marker, *keys, epoch, end = output.splitlines()
    if marker != "notifications" or end != "complete" or not epoch.isdecimal():
        raise ValueError("Incomplete device conditions")
    primary = re.search(r",primary=(CellSignalStrength\w+)\}", signal)
    if not primary:
        raise ValueError("Missing primary radio")
    radio = primary[1]
    levels = re.findall(
        r"=" + radio + r":[^,]*?\bm?level\s*=\s*([0-4])\b", signal, re.IGNORECASE
    )
    if len(levels) != 1:
        raise ValueError("Ambiguous signal strength")
    if any(not re.match(r"^-?\d+\|[^|]+\|-?\d+\|", k) for k in keys):
        raise ValueError("Invalid notification list")
    # A dedicated image can pin one untagged, all-user Android system notice.
    # Never persist arbitrary notification keys or infer a baseline from a run.
    system = (
        re.fullmatch(r"-1\|android\|(\d+)\|null\|1000", keys[0])
        if len(keys) == 1
        else None
    )
    return {
        "auto": auto,
        "auto_zone": zone,
        "format": fmt,
        "timezone": tz,
        "radio": radio,
        "level": int(levels[0]),
        "notifications": len(keys),
        **({"system_notification_id": system[1]} if system else {}),
    }, int(epoch)


class StartConditions:
    """For disposable cold clones only. Never writes after task initialization."""

    def __init__(self, adb, port, log):
        self.command = [adb, "-s", f"emulator-{port}"]
        self.log = log
        self.baseline = None
        self.notice = os.environ.get("ANDROID_WORLD_SYSTEM_NOTIFICATION_ID")
        if self.notice is not None and not self.notice.isdecimal():
            raise ValueError("Expected a numeric Android system notification ID")

    def _run(self, *args):
        return subprocess.run(
            [*self.command, *args],
            check=True,
            text=True,
            capture_output=True,
            timeout=6,
        ).stdout

    def _read(self, phase):
        state, epoch = _parse(self._run("shell", _READ))
        self.log("start_conditions", phase=phase, state=state, epoch=epoch)
        if (state["auto"], state["auto_zone"], state["format"], state["timezone"]) != (
            "0",
            "0",
            "24",
            "UTC",
        ):
            raise ValueError("Unexpected clock settings")
        if not 0 <= epoch - self.target < 60 or epoch // 60 != self.target // 60:
            raise ValueError("Device outside the requested start minute")
        return state, epoch

    def prepare(self, env, task):
        from android_world.env import device_constants
        from android_world.utils import datetime_utils

        target = getattr(task, "device_time", device_constants.DT)
        if target.utcoffset() != datetime.timedelta(0) or target.microsecond:
            raise ValueError("Expected a whole-second UTC task time")
        self.target = int(target.timestamp())
        if self._run("emu", "gsm", "signal-profile", "4").strip() != "OK":
            raise RuntimeError("Emulator did not accept the signal profile")
        datetime_utils.set_datetime(env.controller, target)
        deadline = time.monotonic() + 20
        previous = None
        while time.monotonic() < deadline:
            state, _ = self._read("prepare")
            if (
                state == previous
                and state["level"] == 4
                and state["notifications"] == int(self.notice is not None)
                and state.get("system_notification_id") == self.notice
            ):
                # Start the task clock after any waiting. Tasks can also set this
                # same time themselves during their normal initialization.
                self.began = time.monotonic()
                datetime_utils.set_datetime(env.controller, target)
                self.baseline = state
                return
            previous = state
            time.sleep(1)
        raise TimeoutError(
            f"Start conditions not met (signal={state['level']}, "
            f"notifications={state['notifications']}, expected system ID={self.notice})"
        )

    def verify(self, phase):
        if self.baseline is None:
            raise RuntimeError("Missing start conditions")
        before = time.monotonic()
        state, epoch = self._read(phase)
        if state != self.baseline:
            raise ValueError("Device conditions changed during initialization")
        if phase == "initialized":
            self.anchor = (before, time.monotonic(), epoch)
            if epoch - self.target > self.anchor[1] - self.began + 1:
                raise ValueError("Device clock advanced during task setup")
        else:
            first, last, stamp = self.anchor
            if not before - last - 1 <= epoch - stamp <= time.monotonic() - first + 1:
                raise ValueError("Device clock drifted during start verification")
        return {**state, "target_epoch": self.target}
