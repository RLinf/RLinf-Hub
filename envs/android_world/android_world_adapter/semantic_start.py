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

"""Shadow comparison of verified cold starts. Never authorizes an action."""

from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .trajectory import Decision


def _stable(source):
    if not source:
        return False
    trees = source.get("trees", {})
    return (
        bool(source.get("fingerprint"))
        and bool(trees.get("tree"))
        and trees["tree"] == trees.get("first_tree")
    )


def _canonical(forest):
    """Validate parentage before removing episode-local window numbers only."""
    if not forest or not forest.windows:
        return None
    clone = type(forest)()
    clone.CopyFrom(forest)
    seen = set()
    active = 0
    for w in clone.windows:
        if w.id in seen or w.is_active != w.is_focused:
            return None
        active += w.is_active
        seen.add(w.id)
        nodes = {n.unique_id: n for n in w.tree.nodes}
        if not nodes or len(nodes) != len(w.tree.nodes):
            return None
        children = set()
        for node in w.tree.nodes:
            if node.window_id != w.id:
                return None
            node.ClearField("window_id")
            for key in node.child_ids:
                if key not in nodes or key in children:
                    return None
                children.add(key)
        roots = nodes.keys() - children
        if len(roots) != 1:
            return None
        pending = list(roots)
        reached = 0
        while pending:
            reached += 1
            key = pending.pop()
            pending.extend(nodes[key].child_ids)
        if reached != len(nodes):
            return None
        w.ClearField("id")
    return clone if active == 1 else None


def _ambiguous(forest):
    # Two visible sibling paths inside a clickable row can make its tap target
    # ambiguous even if the same malformed bounds appear in both observations.
    for w in forest.windows:
        nodes = {n.unique_id: n for n in w.tree.nodes}
        for n in nodes.values():
            if not (n.is_visible_to_user and n.is_clickable):
                continue
            parent = n.bounds_in_screen
            children = [
                nodes[k].bounds_in_screen
                for k in n.child_ids
                if nodes[k].is_visible_to_user
            ]
            for a, b in combinations(children, 2):
                if max(parent.left, a.left, b.left) < min(
                    parent.right, a.right, b.right
                ) and max(parent.top, a.top, b.top) < min(
                    parent.bottom, a.bottom, b.bottom
                ):
                    return True
    return False


def _contains(obj, x, y):
    b = obj.bounds_in_screen
    return b.left <= x < b.right and b.top <= y < b.bottom


def _background(forest, x, y):
    """Require a single chain of inert containers, with no hit on a leaf."""
    windows = [w for w in forest.windows if _contains(w, x, y)]
    if len(windows) != 1 or not windows[0].is_active:
        return False
    nodes = windows[0].tree.nodes
    parents = {child: n.unique_id for n in nodes for child in n.child_ids}
    hits = set()
    for n in nodes:
        if not n.is_visible_to_user or not _contains(n, x, y):
            continue
        if (
            not n.child_ids
            or not n.is_enabled
            or n.text
            or n.content_description
            or n.is_clickable
            or n.is_long_clickable
            or n.is_checkable
            or n.is_editable
            or n.is_focused
            or n.is_focusable
            or n.is_selected
        ):
            return False
        hits.add(n.unique_id)
    ancestors = {parents[k] for k in hits if k in parents}
    return ancestors <= hits and len(hits - ancestors) == 1


def _edge(a, b, x, y):
    # Both values must lie inside the local range of *unchanged* neighbors.
    # Flat areas and new extrema cannot be explained as edge rounding.
    left = a[y - 1 : y + 2, x - 1 : x + 2]
    right = b[y - 1 : y + 2, x - 1 : x + 2]
    stable = left[(left == right).all(axis=2)]
    if len(stable) < 2:
        return False
    lo, hi = stable.min(axis=0), stable.max(axis=0)
    changed = a[y, x] != b[y, x]
    return bool(
        np.all((hi - lo)[changed] >= 64)
        and np.all(lo[changed] < np.minimum(a[y, x], b[y, x])[changed])
        and np.all(hi[changed] > np.maximum(a[y, x], b[y, x])[changed])
    )


def assess_start(expected: "Decision", current: "Decision") -> str:
    """Diagnose whether two captured starts differ only in sparse edge rounding.

    The ordinary prompt, controls and exact pixel gate remains authoritative.
    No application identities, text labels or screen regions are exempt.
    """
    if expected.prompt != current.prompt:
        return "prompt_changed"
    if not _stable(expected.start_source) or not _stable(current.start_source):
        return "missing_or_unstable_evidence"
    if expected.start_source["fingerprint"] != current.start_source["fingerprint"]:
        return "different_reset"
    old, new = expected.observation, current.observation
    tree, other = _canonical(old.forest), _canonical(new.forest)
    if tree is None or other is None:
        return "invalid_tree"
    if _ambiguous(tree) or _ambiguous(other):
        return "ambiguous_target"
    if not old.ui_elements or old.ui_elements != new.ui_elements:
        return "controls_changed"
    if tree != other:
        return "tree_changed"
    a, b = old.pixels, new.pixels
    if (
        any(
            not isinstance(v, np.ndarray)
            or v.dtype != np.uint8
            or v.ndim != 3
            or v.shape[2] != 3
            or not v.size
            for v in (a, b)
        )
        or a.shape != b.shape
    ):
        return "invalid_image"
    if np.array_equal(a, b):
        return "identical"
    h, w = a.shape[:2]
    mask = np.any(a != b, axis=2)
    # At most one changed pixel per 65,536 pixels across the full screen,
    # and less than one percent of the channel range at every changed site.
    if np.count_nonzero(mask) > h * w // 65536:
        return "widespread_change"
    if np.abs(a[mask].astype(np.int16) - b[mask]).max() > 2:
        return "large_change"
    for y, x in zip(*np.nonzero(mask)):
        if not 0 < x < w - 1 or not 0 < y < h - 1 or not _edge(a, b, x, y):
            return "unexplained_change"
        # Identical normalized trees imply the same hit geometry in both.
        if not all(
            _background(tree, xx, yy)
            for yy in range(y - 1, y + 2)
            for xx in range(x - 1, x + 2)
        ):
            return "protected_region"
    return "edge_rounding"
