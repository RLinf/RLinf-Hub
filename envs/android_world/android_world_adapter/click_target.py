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

from collections.abc import Iterator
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

    def visible_nodes(self, forest: Any) -> dict[int, Any]:
        """Visible descendants of the resolved owner, including the owner."""
        windows = [w for w in forest.windows if w.id == self.window]
        if len(windows) != 1:
            return {}
        nodes = {n.unique_id: n for n in windows[0].tree.nodes}
        return {
            n.unique_id: n for n in subtree(nodes, self.owner) if n.is_visible_to_user
        }


def contains(obj: Any, x: int, y: int) -> bool:
    b = obj.bounds_in_screen
    return b.left <= x < b.right and b.top <= y < b.bottom


def index_tree(window: Any) -> tuple[dict, dict] | None:
    """Require unique IDs, one parent per child and a single root."""
    nodes = {n.unique_id: n for n in window.tree.nodes}
    if len(nodes) != len(window.tree.nodes):
        return None
    parents = {}
    for key, node in nodes.items():
        for child in node.child_ids:
            if child not in nodes or child in parents:
                return None
            parents[child] = key
    if len(nodes) - len(parents) != 1:
        return None
    return nodes, parents


def subtree(nodes: dict, root: int) -> Iterator[Any]:
    """Walk descendants of a rooted node after index_tree checked parentage."""
    pending = [root]
    while pending:
        node = nodes[pending.pop()]
        yield node
        pending.extend(node.child_ids)


def resolve_click(forest: Any, x: int, y: int) -> ClickTarget | None:
    """Return the nearest enabled clickable ancestor or self on one visible path.

    IDs are only meaningful within one window. A disabled owner, multiple
    overlapping paths, a broken edge or an obscured window vetoes recovery.
    """

    windows = [w for w in forest.windows if contains(w, x, y)]
    if len(windows) != 1:
        return None
    window = windows[0]
    index = index_tree(window)
    if index is None:
        return None
    nodes, parents = index
    hits = {k for k, n in nodes.items() if n.is_visible_to_user and contains(n, x, y)}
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
        if not nodes[key].is_clickable:
            continue
        b = nodes[key].bounds_in_screen
        # Sibling labels can change the meaning of a row. Bind the entire row
        # and its ancestors to the decision, in a deterministic order.
        ids = set(path).union(n.unique_id for n in subtree(nodes, key))
        signature = tuple(
            nodes[i].SerializeToString(deterministic=True) for i in sorted(ids)
        )
        bounds = (b.left, b.top, b.right, b.bottom)
        return ClickTarget(window.id, tuple(path), hops, bounds, signature)
    return None
