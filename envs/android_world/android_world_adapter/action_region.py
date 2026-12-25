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

"""Offline causal selector. Spatial inputs are normalized to [0,1), not device pixels."""

from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np


class Delta(NamedTuple):
    core: float
    context: float
    row: float
    scene: float


@dataclass(frozen=True)
class Rule:
    radius: float = 0.07
    context: float = 0.16
    core_limit: float = 0.01
    context_limit: float = 0.05
    row_limit: float = 0.04
    scene_limit: float = 0.04
    quiet: float = 0.60
    guard: float = 0.90
    verify: float = 0.45
    protect: bool = True
    lookback: float = 0.30

    def __post_init__(self):
        if not (
            0 < self.radius < self.context < 0.5
            and 0 < self.quiet <= self.guard
            and self.verify > 0
            and self.lookback >= 0
        ):
            raise ValueError("Invalid spatial or timing thresholds")

    def significant(self, d):
        return any(
            x > limit
            for x, limit in zip(
                d,
                (self.core_limit, self.context_limit, self.row_limit, self.scene_limit),
            )
        )


def point(action):
    """Only single taps qualify. Text entry and compound gestures always need review."""
    if action.get("type") != "click":
        return None
    x, y = action.get("x"), action.get("y")
    if not all(type(v) is int and 0 <= v <= 999 for v in (x, y)):
        return None
    return ((x + 0.5) / 1000, (y + 0.5) / 1000)


def bounds(shape, xy, radius):
    h, w = shape[:2]
    x, y = xy
    if not (0 <= x < 1 and 0 <= y < 1):
        raise ValueError("Point outside frame")
    cx, cy = int(x * w), int(y * h)
    s = max(1, round(min(w, h) * radius))
    return (max(0, cx - s), max(0, cy - s), min(w, cx + s + 1), min(h, cy + s + 1))


def delta(a, b, xy, rule):
    if a.shape != b.shape:
        raise ValueError("Resolution or rotation changed")
    mask = cv2.absdiff(a, b)
    mask = cv2.max(cv2.max(mask[:, :, 0], mask[:, :, 1]), mask[:, :, 2]) > 32
    x, y, X, Y = bounds(a.shape, xy, rule.radius)
    u, v, U, V = bounds(a.shape, xy, rule.context)
    return Delta(
        *(float(c.mean()) for c in (mask[y:Y, x:X], mask[v:V, u:U], mask[y:Y], mask))
    )


def select(times, frames, start, deadline, prior_action, rule=Rule(), *, live=False):
    """Timer-driven, sample-and-hold. Caller supplies only the last dispatched action.

    The timer fires before consuming the next video frame. No response by the
    deadline => abstain. No target => delegate to existing full-frame policy.
    """
    xy = point(prior_action)
    if xy is None:
        return None
    idx = int(np.searchsorted(times, start, "right")) - 1
    if idx < 0 or start >= deadline:
        return None
    # Leave room for MP4/log clock skew. The earlier frame is already available.
    origin = int(np.searchsorted(times, start - rule.lookback, "right")) - 1
    if origin < 0:
        return None
    base = frames[origin]
    anchor = base
    motion = start
    responded = False
    broad = False
    for j in range(idx if origin < idx else idx + 1, len(times) + 1):
        due = max(start + rule.guard, motion + rule.quiet)
        if broad:
            due = max(due, motion + 1.1)
        limit = times[j] if j < len(times) else float("inf")
        if live and j == len(times):
            return (j - 1, due) if responded and due <= deadline else None
        if not live and responded and due < limit and due <= min(deadline, times[-1]):
            return j - 1, due
        if limit > deadline or j == len(times):
            break
        now = frames[j]
        if rule.significant(delta(anchor, now, xy, rule)):
            motion = max(start, times[j])
            anchor = now
        d = delta(base, now, xy, rule)
        # A background update alone cannot acknowledge a tap.
        # A nearly solid row highlight can be a transient press, not navigation.
        pressed = rule.protect and d.row > 0.5 and d.core > 0.5 and d.scene < 0.2
        # Give a layout change more time than a local state change.
        broad = rule.protect and d.scene > rule.scene_limit and d.row > rule.row_limit
        was_response = responded
        responded = not pressed and (
            d.core > rule.core_limit or d.scene > rule.scene_limit
        )
        # A press may fade to a tiny residual diff before vanishing completely.
        # A newly eligible image cannot inherit the quiet time of a rejected press.
        if rule.protect and responded and not was_response:
            motion = max(start, times[j])
    return None


def inspect_window(times, frames, reference, action, start, end, rule=Rule()):
    """Inspect all decoded changes including the held frame. No synthetic frames."""
    xy = point(action)
    if xy is None or end < start or start < times[0] or end > times[-1]:
        return None
    lo = int(np.searchsorted(times, start, "right")) - 1
    hi = int(np.searchsorted(times, end, "right"))
    values = [delta(reference, frames[i], xy, rule) for i in range(lo, hi)]
    peak = Delta(*map(max, zip(*values)))
    return peak, len(values), end - times[hi - 1]


def decide(reason, windows, rule=Rule()):
    """Never authorize dispatch from a recording alone."""
    if any(w and rule.significant(w[0]) for w in windows):
        return "scene_or_target"
    if not windows or any(w is None for w in windows):
        return "insufficient"
    if reason != "pixels":
        return "control_conflict"
    return "verify_live"
