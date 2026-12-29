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
            and tuple(ctx["bounds"]) == tuple(owner["bounds"])
            and ctx["role"] == owner["role"]
            and (ctx["x"], ctx["y"]) == (a["x"], a["y"])
            and ctx["ms"] * 1000000 == int(ns)
        ):
            matches.append(ctx["id"])
    return matches[0] if len(matches) == 1 else None


def replay_witness(capture):
    """Bind a per-episode input trace to a scripted tap, once across both reads.

    capture(call, since) returns the recent input queue, atrace text and callbacks
    collected since the monotonic dispatch time, all from the same device.
    """
    from android_world_adapter.admission import digest, encode

    witnesses = {}
    used = set()

    def witness(session):
        record = session.records[-1]
        key = record["action_id"]
        if key in witnesses:
            return witnesses[key]
        witnesses[key] = None
        calls = [c for c in record["calls"] if c["actuation"]]
        if not record.get("receipt") or len(calls) != 1:
            return None
        call = calls[0]
        history, trace, callbacks = capture(call, session.video.origin + call["sent"])
        ident = callback_id(
            trace_index(trace), history, record["owner"], call, callbacks
        )
        if not ident or ident in used:
            return None
        used.add(ident)
        data = encode([key, ident, history, trace, callbacks])
        with (session.video.directory / f"{key}.proof").open("xb") as stream:
            stream.write(data)
        witnesses[key] = digest(data)
        # Only dispatch, adb and receipt events participate in the action journal.
        session.log(
            "callback_witness", observation_id=key, input_id=ident, proof=witnesses[key]
        )
        return witnesses[key]

    return witness


def navigation_message(events: list[dict], up_id: str) -> dict | None:
    """Locate a queued message that cancelled a pending click in one tap trace.

    The caller checks input delivery separately. A queue tag cannot identify
    writers of shared state, so this diagnostic never issues a replay witness.
    """

    def one(phase, matches):
        (item,) = (
            (i, event)
            for i, event in enumerate(events)
            if event.get("phase") == phase and matches(event)
        )
        return item

    try:
        up, _ = one("input", lambda e: e["action"] == 1 and e["id"] == up_id)
        post, task = one("post", lambda e: e["ctx"]["id"] == up_id)
        remove, event = one(
            "remove",
            lambda e: e.get("origin") and e["ctx"] == task["ctx"] and e["result"],
        )
        tag = event["origin"]

        def same_message(e):
            return (
                e["id"] == tag["id"] == up_id
                and e["tid"] == tag["tid"]
                and e["msg"] == tag["msg"]
            )

        queued, message = one("enqueue", same_message)
        begin, _ = one("begin", same_message)
        end, _ = one("end", same_message)
        if up < queued < post < begin < remove < end and message["ok"]:
            return message
    except (KeyError, TypeError, ValueError):
        return None
    return None
