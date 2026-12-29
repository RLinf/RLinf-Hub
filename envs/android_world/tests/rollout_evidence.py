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

"""Opt-in fixture preparation and read-only observations outside training gates."""

import itertools
import time
from contextlib import contextmanager

from android_world_adapter.admission import Effect, digest, encode
from android_world_adapter.click_target import resolve_click
from android_world_adapter.device_evidence import launch_activity, visible_effect
from android_world_adapter.observations import Evidence
from android_world_adapter.phone_tasks import _foreground, _resumed_activity, _shell


def _active(forest):
    (window,) = [w for w in forest.windows if w.is_active and w.is_focused]
    return [n for n in window.tree.nodes if n.is_visible_to_user]


def screen_key(forest):
    """Bind a reviewer-approved initial screen to its full visible controls."""
    return digest(
        encode(
            [
                (
                    n.package_name,
                    n.class_name,
                    n.view_id_resource_name,
                    n.text,
                    n.content_description,
                    n.is_enabled,
                    n.is_clickable,
                )
                for n in _active(forest)
            ]
        )
    )


def button(forest, label):
    (node,) = [
        n
        for n in _active(forest)
        if n.is_enabled
        and n.is_clickable
        and n.text == label
        and n.class_name.endswith("Button")
    ]
    b = node.bounds_in_screen
    x, y = (b.left + b.right) // 2, (b.top + b.bottom) // 2
    hit = resolve_click(forest, x, y)
    if not hit or hit.owner != node.unique_id:
        raise ValueError("Ambiguous setup action")
    return x, y


def clear_point(forest, size):
    """Only a reviewed full-screen layer with no underlying control at the centre."""
    width, height = size
    x, y = width // 2, height // 2
    candidates = []
    for n in _active(forest):
        b = n.bounds_in_screen
        if n.is_clickable and b.left <= x < b.right and b.top <= y < b.bottom:
            candidates.append(n)
    (layer,) = candidates
    b = layer.bounds_in_screen
    if (
        not layer.is_enabled
        or layer.text
        or layer.content_description
        or (b.left, b.top, b.right, b.bottom) != (0, 0, width, height)
    ):
        raise ValueError("No unoccupied dismissal point")
    return x, y


def _ready(env, package, previous=None):
    deadline = time.monotonic() + 20
    prior = None
    while time.monotonic() < deadline:
        state = env.get_state(wait_to_stabilize=False)
        try:
            nodes = _active(state.forest)
        except ValueError:
            nodes = []
        key = (
            screen_key(state.forest)
            if nodes and nodes[0].package_name == package
            else None
        )
        if key and key != previous and key == prior and _foreground(env) == package:
            return state
        prior = key
        time.sleep(0.25)
    raise TimeoutError("No stable active application during preparation")


def warm_up(env, profile, capture, inventory):
    """Disposable seed only. No runtime dismissals, app resets or permission grants."""
    initial = inventory(env)
    pending = dict(profile["reviewed"])

    def visit(app, component, phase):
        package = component.split("/")[0]
        response = _shell(env, "am", "start", "-W", "-n", component)
        if "Status: ok" not in response:
            raise RuntimeError("Cannot warm up application")
        state = _ready(env, package)
        capture(app, phase, state)
        return state.forest

    for app in profile["launches"]:
        component = launch_activity(app)
        if not component:
            raise ValueError("Missing launch component")
        package = component.split("/")[0]

        forest = visit(app, component, "initial")
        key = screen_key(forest)
        while key in pending:
            label = pending.pop(key)
            x, y = (
                button(forest, label)
                if label
                else clear_point(forest, env.logical_screen_size)
            )
            _shell(env, "input", "tap", str(x), str(y))
            state = _ready(env, package, key)
            capture(app, f"after-{len(pending)}", state)
            forest = state.forest
            key = screen_key(forest)
        _shell(env, "input", "keyevent", "KEYCODE_HOME")
        _shell(env, "am", "force-stop", package)
        if screen_key(visit(app, component, "reopened")) in profile["reviewed"]:
            raise ValueError("First-use screen reappeared")
        _shell(env, "input", "keyevent", "KEYCODE_HOME")
        _shell(env, "am", "force-stop", package)
    if pending or not initial or initial != inventory(env):
        raise ValueError("Unconsumed setup step or changed business state")
    return initial


def checked_choice(previous, current, owner, binding):
    """An independent value must identify the tapped choice, with no side changes."""
    if not previous or not current or not binding:
        return None
    field, expected = binding
    activity = previous["activity"]
    old, new = previous["facts"], current["facts"]
    if (
        current["activity"] != activity
        or activity.split("/")[0] != owner["package"]
        or field not in old
        or type(old[field]) is not type(expected)
        or old[field] == expected
        or encode(new) != encode({**old, field: expected})
    ):
        return None
    return True


class StateReads:
    """Sample business evidence on the existing observation clock."""

    def _business_read(self, phase, *, tree=None, binding=None):
        record = self.records[-1]
        start = time.perf_counter() - self.video.origin
        try:
            activity = _resumed_activity(self.env)
            if not activity or activity.split("/")[0] != _foreground(self.env):
                raise ValueError("Foreground mismatch")
            facts = self.task.read_business_state(self.env)
            if not facts or _resumed_activity(self.env) != activity:
                raise ValueError("Unstable business read")
            result = {"activity": activity, "facts": facts}
        except (OSError, RuntimeError, ValueError) as error:
            result = {"error": type(error).__name__}
        self.log(
            "execution_read" if phase == "receipt" else "business_read",
            observation_id=record["observation_id"],
            request_id=record["request_id"],
            phase=phase,
            begin=start,
            tree=tree,
            binding=binding,
            **result,
        )
        return result if "facts" in result else None

    def step(self, action):
        """Sample once after dispatch, even if frame selection never succeeds."""
        transition = super().step(action)
        if self.records and "receipt" in self.records[-1]:
            # The transition tree can precede the receipt. Never reuse this
            # diagnostic read as a stable post-action witness.
            self._business_read("receipt", tree=self.last_tree)
        return transition

    def reply(self, output):
        super().reply(output)
        first = self._business_read("before")
        self._prior = first if first == self._business_read("before") else None
        self._post_reads = 0
        self._callback_read = None


def windowed_effect(probe, *, bind_choice=None, replay_click=None):
    """Collect device reads. Only an excluded replay may use a callback witness."""
    from android_world_adapter.collect import _probe

    if bind_choice is not None and probe is not _probe:
        raise ValueError("Choice evidence requires the standard device probe")

    def observe(session, action, before, state):
        owner = session.records[-1].get("owner")
        previous = session._prior
        binding = None
        if (
            bind_choice
            and previous
            and action.type == "click"
            and owner
            and owner["checkable"]
        ):
            binding = bind_choice(owner, previous["facts"])

        # Record the first two post-action reads even if the visual probe fails.
        # A later tree must never inherit a previous tree's business evidence.
        current = None
        if session._post_reads < 2:
            current = session._business_read(
                "after", tree=session.last_tree, binding=binding
            )
            session._post_reads += 1
        if binding:
            checked = checked_choice(previous, current, owner, binding)
            effect = visible_effect(
                session, action, before, state, read_checked=lambda _: checked
            )
        else:
            effect = probe(session, action, before, state)
        if (
            effect is None
            and replay_click is not None
            and action.type == "click"
            and owner
            and current
            and previous
            and current.get("facts")
            and current["activity"] == previous["activity"]
            and current["activity"].split("/")[0] == owner["package"]
        ):
            # Pair the same post-state twice. A delta does not prove who caused it.
            if session._post_reads == 1:
                session._callback_read = encode(current)
            elif getattr(session, "_callback_read", None) != encode(current):
                return None
            session.exclusions.add("callback_replay")
            evidence = replay_click(session)
            if evidence:
                verdict = (
                    "changed" if encode(previous) != encode(current) else "no_effect"
                )
                return Effect(verdict, evidence)
        return effect

    return observe


def business_delta(events, action_id):
    """Report observed deltas only, never causal attribution, scores or permits."""
    related = [e for e in events if e.get("action_id") == action_id]
    reads = [
        e
        for e in events
        if e["event"] == "business_read"
        and e.get("phase") != "shadow"
        and e["observation_id"] == action_id
    ]
    if [e["phase"] for e in reads] != ["before", "before", "after", "after"]:
        return None
    if any("error" in e or not e.get("facts") or not e.get("activity") for e in reads):
        return None
    a, b, c, d = reads
    requests = [
        e
        for e in events
        if e.get("observation_id") == action_id and e["event"] == "request"
    ]
    if len(requests) != 1:
        return None
    replies = [
        e
        for e in events
        if e["event"] == "reply" and e["frame"] == requests[0]["frame"]
    ]
    if len(replies) != 1 or any(
        x["request_id"] != replies[0]["request_id"] for x in reads
    ):
        return None
    calls = [e for e in related if e["event"] == "adb" and e["actuation"]]
    receipts = [e for e in related if e["event"] == "receipt"]
    sends = [
        e for e in events if e["event"] == "dispatch" and a["begin"] <= e["t"] <= d["t"]
    ]
    if (
        len(calls) != 1
        or len(receipts) != 1
        or len(sends) != 1
        or sends[0]["action_id"] != action_id
    ):
        return None
    evidence = Evidence(events)
    start = receipts[0]["t"]
    for read in (c, d):
        tree = read.get("tree")
        try:
            probe = evidence.probe(requests[0]["frame"], "effect_read", tree)
            if (
                not evidence.captured_between(tree, start, read["begin"])
                or read["t"] > probe["t"]
            ):
                return None
        except (KeyError, ValueError):
            return None
        start = probe["t"]
    times = [
        requests[0]["t"],
        replies[0]["t"],
        a["begin"],
        a["t"],
        b["begin"],
        b["t"],
        sends[0]["t"],
        calls[0]["sent"],
        calls[0]["ack"],
        receipts[0]["t"],
        c["begin"],
        c["t"],
        d["begin"],
        d["t"],
    ]
    if not all(left < right for left, right in itertools.pairwise(times)):
        return None
    if any(
        (x["facts"], x["activity"]) != (y["facts"], y["activity"])
        for x, y in [(a, b), (c, d)]
    ):
        return None
    if a["facts"].keys() != d["facts"].keys():
        return None
    return {
        "fields": sorted(k for k, v in a["facts"].items() if d["facts"][k] != v),
        "activity": a["activity"] != d["activity"],
    }


@contextmanager
def record_system_events(session, destination):
    """Mirror AndroidEnv events without draining the queue or judging actions."""
    import json
    from unittest.mock import patch

    service = session.env.service
    forward = service._process_event
    events = []

    def capture(request):
        received = time.perf_counter()
        forward(request)
        events.append((received, dict(request.event)))

    try:
        with patch.object(service, "_process_event", capture):
            yield
    finally:
        origin = session.video.origin
        with destination.open("x", encoding="utf-8") as stream:
            for stamp, payload in sorted(events, key=lambda item: item[0]):
                row = {
                    "received": stamp,
                    "t": None if origin is None else stamp - origin,
                    "episode": session.episode_id,
                    "event": payload,
                }
                print(json.dumps(row, ensure_ascii=False), file=stream)


class FrameWitness:
    """Observe existing post-action reads. Never select a frame or approve a step."""

    _previous = None
    _seen_dispatch = None

    def _probe(self, policy, action, before, state):
        from android_world_adapter.observations import same_controls

        effect = super()._probe(policy, action, before, state)
        if before is None or effect is not None or self.dispatch == self._seen_dispatch:
            return effect
        video = self.video
        now = time.perf_counter()
        previous = self._previous
        self._previous = self.dispatch, now, self.last_tree, state
        if not previous or previous[0] != self.dispatch:
            return effect
        _, start, tree, first = previous
        if now - start < 0.16 or not same_controls(first, state, policy.ready):
            return effect
        with video.cv:
            stamp, rgb, _ = video.latest
            if (
                video.last_change > start
                or (video.visible_change is not None and video.visible_change > start)
                or not video.same_pixels(rgb, first.pixels)
                or not video.same_pixels(rgb, state.pixels)
            ):
                return effect
        self._seen_dispatch = self.dispatch
        self.log(
            "shadow_pair",
            frame=self.requests - 1,
            first_tree=tree,
            first_image=self.snapshot(first, "shadow-first")["image"],
            **self.snapshot(state, "shadow-second"),
            pts=stamp - video.origin,
            begin=start - video.origin,
            end=now - video.origin,
        )
        return effect


def recorded_pair(directory, events, pair, receipt):
    """Verify a shadow pair against the same episode, never as an admission token."""
    from android_world_adapter.observations import recording_covers

    evidence = Evidence(events)
    changes = []
    return (
        receipt["episode_id"] == pair["episode_id"]
        and receipt["t"] < pair["begin"] < pair["end"] <= pair["t"]
        and evidence.captured_between(pair["first_tree"], receipt["t"], pair["begin"])
        and evidence.captured_between(pair["tree"], pair["begin"], pair["end"])
        and recording_covers(
            directory / "screen.mp4",
            events,
            lossless=True,
            changes=changes,
            probes=[(pair["pts"], pair[key]) for key in ("first_image", "image")],
        )
        and not any(pair["pts"] < t <= pair["end"] for t in changes)
    )


def business_outcome(reads, *, judge, primary):
    """Report a goal-state observation independently of terminal admission."""
    if len(reads) != 2:
        return None
    a, b = reads
    if a["end"] > b["begin"] or any(a[k] != b[k] for k in ("state", "answer")):
        return None
    result = judge(a["state"], a["answer"])
    if (result == "completed") != bool(primary(a["state"], a["answer"])):
        return None
    return result
