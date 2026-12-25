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

"""Read-only Android 13 diagnostics. Never used by training admission."""

import re
from collections import Counter, defaultdict


def trace_index(text):
    """Index Android input dispatch and ViewRootImpl delivery by event ID."""
    queued = defaultdict(list)
    received = defaultdict(list)
    closed = Counter()
    for line in text.splitlines():
        if m := re.search(
            r"enqueueDispatchEntriesLocked\(inputChannel=(\w+) ([\w.]+)/.*? \(server\), id=(0x\w+)\)",
            line,
        ):
            queued[m[3]].append((m[1], m[2]))
        if m := re.search(
            r"B\|(\d+)\|deliverInputEvent src=0x1002 eventTimeNano=(\d+) id=(0x\w+)",
            line,
        ):
            received[m[3]].append((m[1], m[2]))
        if m := re.search(r"F\|(\d+)\|deliverInputEvent\|(-?\d+)", line):
            closed[m[1], hex(int(m[2]) & 0xFFFFFFFF)] += 1
    return queued, received, closed


def callback_id(index, history, owner, a, records):
    """Join one tap to its UP callback. Ambiguous or incomplete joins stay empty."""
    if not owner or a["command"] != "tap":
        return None
    queued, received, closed = index
    times = defaultdict(list)
    for ns, kind, x, y in re.findall(
        r"MotionEvent\(deviceId=-1, eventTime=(\d+), source=TOUCHSCREEN, displayId=0, action=(\w+), .*?pointers=\[0: \(([\d.]+), ([\d.]+)\)",
        history,
    ):
        if a["command"] == "tap" and (float(x), float(y)) == (a["x"], a["y"]):
            times[ns].append(kind)
    pkg = owner["package"]
    pairs = []
    for ns, kinds in times.items():
        if kinds != ["DOWN", "UP"]:
            continue
        ids = [
            i
            for i, v in received.items()
            if len(v) == 1
            and v[0][1] == ns
            and len(queued[i]) == 1
            and queued[i][0][1] == pkg
            and closed[v[0][0], i] == 1
        ]
        if len(ids) == 2 and len({(queued[i][0], received[i][0][0]) for i in ids}) == 1:
            pairs.append((ns, received[ids[0]][0][0], *ids))
    if len(pairs) != 1:
        return None
    ns, pid, *ids = pairs[0]
    matches = []
    for msg in records:
        event = msg["record"]
        ctx = event.get("ctx")
        if event.get("phase") != "performClick" or not ctx or ctx["id"] != ids[-1]:
            continue
        if (
            str(msg["pid"]) == pid
            and msg["package"] == owner["package"]
            and event["sameView"]
            and event["listenerReturned"]
            and ctx["bounds"] == owner["bounds"]
            and ctx["role"] == owner["role"]
            and (ctx["x"], ctx["y"]) == (a["x"], a["y"])
            and ctx["ms"] * 1000000 == int(ns)
        ):
            matches.append(ctx["id"])
    return matches[0] if len(matches) == 1 else None
