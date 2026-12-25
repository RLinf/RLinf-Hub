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


"""Localize drift for experimental single-tap rechecks. No dispatch or grading."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .click_target import resolve_click, subtree
from .sampling import Action
from .touch import Owner, owner_at

RECHECK_SECONDS = 3.5


def _box(node):
    b = node.bounds_in_screen
    return b.left, b.top, b.right, b.bottom


def _passive(node):
    return not (
        node.is_clickable
        or node.is_long_clickable
        or node.is_focusable
        or node.is_focused
        or node.is_editable
        or node.is_checkable
        or node.is_scrollable
        or node.clickable_spans
    )


def _labels_only(left, right):
    copy = type(left)()
    copy.CopyFrom(left)
    copy.text = right.text
    copy.content_description = right.content_description
    return copy == right


@dataclass(frozen=True)
class TapRegion:
    """Only the named rectangles may differ. Scroll motion must disappear."""

    size: tuple[int, int]
    passive: tuple[tuple[int, int, int, int], ...]
    transient: tuple[tuple[int, int, int, int], ...]

    def compare(
        self, reference: np.ndarray, current: np.ndarray, *, threshold: int = 1
    ) -> str:
        """Use exact raw RGB on device. A larger threshold is for lossy replay only."""
        if (
            reference.shape != current.shape
            or reference.dtype != np.uint8
            or current.dtype != np.uint8
            or reference.ndim != 3
            or reference.shape[-1] != 3
            or not current.size
            or not 1 <= threshold <= 255
        ):
            return "invalid_frame"
        diff = cv2.absdiff(reference, current)
        mask = cv2.inRange(diff, (0, 0, 0), (threshold - 1,) * 3)
        if cv2.countNonZero(mask) == mask.size:
            return "same"
        h, w = mask.shape
        width, height = self.size
        for tag, boxes in (("passive", self.passive), ("transient", self.transient)):
            for l, t, r, b in boxes:
                # Include boundary cells only in the stream thumbnail.
                mask[
                    t * h // height : (b * h + height - 1) // height,
                    l * w // width : (r * w + width - 1) // width,
                ] = 255
            if cv2.countNonZero(mask) == mask.size:
                return tag
        return "visual_conflict"


def _scroll_edges(window, target, point, size):
    """Bound a thin vertical strip on a scrolling ancestor, outside target content."""
    width, height = size
    nodes = {n.unique_id: n for n in window.tree.nodes}
    gap = max(1, min(size) // 14)
    x, y = point
    protected = [(x - gap, y - gap, x + gap + 1, y + gap + 1)]
    # A leaf can itself be the interactive content at the scroll edge.
    root = nodes[target.owner]
    if not root.child_ids or root.is_checkable or root.is_editable:
        protected.append(_box(root))
    for child in root.child_ids:
        protected.extend(_box(n) for n in subtree(nodes, child) if n.is_visible_to_user)
    # Do not mask an adjacent actionable control in the same scrolling window.
    protected.extend(
        _box(n)
        for n in nodes.values()
        if n.unique_id not in target.branch
        and n.is_visible_to_user
        and (n.is_checkable or n.is_editable)
    )
    for key in target.branch[target.hops + 1 :]:
        parent = nodes[key]
        if not parent.is_scrollable:
            continue
        l, t, r, b = _box(parent)
        if not (0 <= l < r <= width and 0 <= t < b <= height):
            return
        strip = max(1, min(r - l, height) // 64)
        for left, right in ((l, l + strip), (r - strip, r)):
            if all(
                u >= right or v <= left or a >= b or z <= t for u, a, v, z in protected
            ):
                yield left, t, right, b
        return


def tap_region(
    original: Any, checks: list, action: Action, size: tuple[int, int]
) -> TapRegion | None:
    """Require the same active app tree and window metadata across every read."""
    if action.type != "click" or not checks or min(size) <= 0:
        return None
    target = resolve_click(original, action.x, action.y)
    if not target or owner_at(original, action) is None:
        return None
    windows = original.windows
    if len({w.id for w in windows}) != len(windows):
        return None
    app = next(w for w in windows if w.id == target.window)
    if not (
        app.is_active and app.is_focused and app.window_type == app.TYPE_APPLICATION
    ):
        return None
    passive = set()
    width, height = size
    for other in checks:
        if (
            len(other.windows) != len(windows)
            or resolve_click(other, action.x, action.y) != target
        ):
            return None
        for w, v in zip(windows, other.windows, strict=True):
            if w == v:
                continue
            if (
                w.window_type != w.TYPE_SYSTEM
                or w.is_active
                or w.is_focused
                or len(w.tree.nodes) != len(v.tree.nodes)
                or any(not _passive(n) for n in w.tree.nodes)
            ):
                return None
            copy = type(w)()
            copy.CopyFrom(w)
            for n, m in zip(copy.tree.nodes, v.tree.nodes, strict=True):
                if n == m:
                    continue
                if not n.is_visible_to_user or not _labels_only(n, m):
                    return None
                l, t, r, b = _box(n)
                wl, wt, wr, wb = _box(w)
                a, c, d, e = target.bounds
                if not (
                    0 <= wl <= l < r <= wr <= width
                    and 0 <= wt <= t < b <= wb <= height
                    and (wr <= a or wl >= d or wb <= c or wt >= e)
                ):
                    return None
                passive.add((l, t, r, b))
                n.CopyFrom(m)
            if copy != v:
                return None
    edges = tuple(_scroll_edges(app, target, (action.x, action.y), size))
    return TapRegion(size, tuple(sorted(passive)), edges)


def tap_veto(
    original: Any,
    action: Action,
    history: dict[int, Owner],
    request_ids: tuple[str | None, ...] = (),
    confirmed: frozenset[int] = frozenset(),
) -> str | None:
    """Recheck a fresh decision only after all earlier touches are accounted for."""
    owner = owner_at(original, action)
    if action.type != "click" or owner is None:
        return "unresolved"
    if not history:
        return None
    if not request_ids or not all(
        isinstance(r, str) and r.strip() for r in request_ids
    ):
        return "missing_request"
    if len(set(request_ids)) != len(request_ids):
        return "duplicate_request"
    if any(not 0 <= i < len(request_ids) - 1 or i not in confirmed for i in history):
        return "unconfirmed_touch"
    return None


def passive_handoff(checks, index: int) -> bool:
    """Explain a recovered click using already video-bound probes. Never grant credit."""
    from PIL import Image

    from .observations import read_forest

    events = checks.evidence
    kinds = events.by_kind
    record = checks.records[index]
    root, files = checks.root, checks.files
    if (record.get("action") or {}).get(
        "type"
    ) != "click" or "screen.rgb.sha256" not in files:
        return False
    try:
        _, reply, validated = events.turns[index]
        (mark,) = [e for e in kinds["regional_recheck"] if e["frame"] == index]
        a, b = [e for e in kinds["regional_read"] if e["frame"] == index]
        (call,) = [c for c in record["calls"] if c["actuation"]]
        selected, pre = record["selected"], record["pre"]
        start, sent = selected["pts"], call["sent"]
        # Require both on-device probes and the executor to witness one state.
        reads = [
            c
            for c in events.trees.values()
            if c["phase"] == "pre_dispatch" and reply["t"] <= c["begin"] <= sent
        ]
        stamp = call["last_pixel_change"]
        if not (
            reply["t"] <= a["t"] < b["t"] <= mark["t"] <= validated["t"] <= sent
            and mark["t"] - reply["t"] <= RECHECK_SECONDS
            and a["tree"] != b["tree"] == pre["tree"]
            and reads[-1]["begin"] >= validated["t"]
            and all(
                c["end"] <= sent and files[c["path"]] == files[pre["tree"]]
                for c in reads
            )
            and all(
                events.captured_between(e["tree"], begin, e["t"])
                and events.trees[e["tree"]]["video_pts"] == stamp
                and files[e["image"]] == files[pre["image"]]
                for begin, e in ((reply["t"], a), (a["t"], b))
            )
            and {int(t * 1e6) for t in checks.changes if start < t <= sent}
            == {int(stamp * 1e6)}
            and start < stamp <= a["t"]
        ):
            return False
        with (
            Image.open(root / f"{index:02}.png") as original,
            Image.open(root / pre["image"]) as live,
        ):
            region = tap_region(
                read_forest(root / selected["tree"]),
                [read_forest(root / pre["tree"])],
                Action(**record["action"]),
                original.size,
            )
            return (
                region is not None
                and region.compare(np.asarray(original), np.asarray(live)) == "passive"
            )
    except (KeyError, IndexError, TypeError, ValueError, OSError):
        return False
