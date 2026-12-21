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

"""Resolve taps through Android accessibility edges, scoped to one window."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ClickTarget:
    window: int
    branch: tuple[int, ...]
    hops: int
    bounds: tuple[int, int, int, int]
    signature: tuple[bytes, ...]

    @property
    def owner(self) -> int:
        return self.branch[self.hops]


def resolve_click(forest: Any, x: int, y: int) -> ClickTarget | None:
    """Return the nearest enabled clickable ancestor or self on one visible path.

    IDs are only meaningful within one window. A disabled owner, multiple
    overlapping paths, a broken edge or an obscured window vetoes recovery.
    """

    def contains(obj):
        b = obj.bounds_in_screen
        return b.left <= x < b.right and b.top <= y < b.bottom

    windows = [w for w in forest.windows if contains(w)]
    if len(windows) != 1:
        return None
    window = windows[0]
    nodes = {n.unique_id: n for n in window.tree.nodes}
    if not nodes or len(nodes) != len(window.tree.nodes):
        return None
    parents = {}
    for key, node in nodes.items():
        for child in node.child_ids:
            if child not in nodes or child in parents:
                return None
            parents[child] = key
    roots = nodes.keys() - parents.keys()
    if len(roots) != 1:
        return None
    hits = {k for k, n in nodes.items() if n.is_visible_to_user and contains(n)}
    # All visible hits must belong to the same branch. Do not select the
    # largest enclosing rectangle or arbitrate between siblings by area.
    tips = hits - {parents[k] for k in hits if k in parents}
    if len(tips) != 1:
        return None
    path = []
    key = tips.pop()
    while True:
        if key not in hits or not nodes[key].is_enabled:
            return None
        hits.remove(key)
        path.append(key)
        if key not in parents:
            break
        key = parents[key]
    if hits:
        return None
    for hops, key in enumerate(path):
        owner = nodes[key]
        if owner.is_clickable:
            b = owner.bounds_in_screen
            # A sibling label or state value can change the meaning of a row.
            subtree = set()
            pending = [key]
            while pending:
                child = pending.pop()
                if child in subtree:
                    return None
                subtree.add(child)
                pending.extend(nodes[child].child_ids)
            return ClickTarget(
                window.id,
                tuple(path),
                hops,
                (b.left, b.top, b.right, b.bottom),
                tuple(
                    nodes[i].SerializeToString(deterministic=True)
                    for i in sorted(subtree.union(path))
                ),
            )
    return None
