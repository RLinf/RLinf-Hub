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

"""Conservative identification of already actuated controls within one episode."""

from dataclasses import dataclass
from typing import Any

from .click_target import resolve_click
from .sampling import Action

TOUCH = ("click", "double_tap", "long_press")


@dataclass(frozen=True)
class Owner:
    window: int
    package: str
    role: str
    resource: str
    bounds: tuple[int, int, int, int]
    labels: tuple[str, ...]
    checkable: bool

    def conflicts(self, other: "Owner") -> bool:
        """Never rely on a frame-local node ID, tap coordinates or checked value."""
        if self.package != other.package:
            return False
        same_resource = bool(self.resource and self.resource == other.resource)
        same_label = bool(set(self.labels).intersection(other.labels))
        if self.window == other.window:
            l, t, r, b = self.bounds
            x, y, u, v = other.bounds
            overlap = max(0, min(r, u) - max(l, x)) * max(0, min(b, v) - max(t, y))
            if overlap * 2 >= min((r - l) * (b - t), (u - x) * (v - y)):
                return True
            if same_resource and (
                self.checkable or other.checkable or not self.labels or not other.labels
            ):
                return True
        return (same_label and (same_resource or self.role == other.role)) or (
            same_resource and self.bounds == other.bounds
        )


def owner_at(forest: Any, action: Action) -> Owner | None:
    if action.type not in TOUCH:
        return None
    target = resolve_click(forest, action.x, action.y)
    if target is None:
        return None
    windows = [w for w in forest.windows if w.id == target.window]
    if len(windows) != 1:
        return None
    nodes = {n.unique_id: n for n in windows[0].tree.nodes}
    owner = nodes[target.owner]
    labels = set()
    checkable = False
    pending = [target.owner]
    while pending:
        node = nodes[pending.pop()]
        pending.extend(node.child_ids)
        if not node.is_visible_to_user:
            continue
        if node.package_name != owner.package_name:
            return None
        checkable |= node.is_checkable
        labels.update(
            v.strip() for v in (node.text, node.content_description) if v.strip()
        )
    return Owner(
        target.window,
        owner.package_name,
        owner.class_name,
        owner.view_id_resource_name,
        target.bounds,
        tuple(sorted(labels)),
        checkable,
    )


def previous_touch(history: dict[int, Owner], owner: Owner) -> int | None:
    return next((i for i, old in history.items() if old.conflicts(owner)), None)
