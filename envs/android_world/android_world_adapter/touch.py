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

from .click_target import ClickTarget, resolve_click
from .sampling import Action, _point, normalized_point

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


def _control_nodes(forest: Any, target: ClickTarget) -> dict:
    nodes = target.visible_nodes(forest)
    if any(n.package_name != nodes[target.owner].package_name for n in nodes.values()):
        return {}
    return nodes


def owner_at(forest: Any, action: Action) -> Owner | None:
    if action.type not in TOUCH:
        return None
    target = resolve_click(forest, action.x, action.y)
    if target is None or not (nodes := _control_nodes(forest, target)):
        return None
    owner = nodes[target.owner]
    labels = {
        v.strip()
        for n in nodes.values()
        for v in (n.text, n.content_description)
        if v.strip()
    }
    return Owner(
        target.window,
        owner.package_name,
        owner.class_name,
        owner.view_id_resource_name,
        target.bounds,
        tuple(sorted(labels)),
        any(n.is_checkable for n in nodes.values()),
    )


def touch_hints(forest: Any, size: tuple[int, int], normalized: bool) -> list:
    """Suggest visible points only. Never copy arbitrary UI text into the prompt."""
    active = [w for w in forest.windows if w.is_active and w.is_focused]
    if len(active) != 1:
        return []
    window = active[0]
    hints = []
    for node in window.tree.nodes:
        if not (
            node.is_visible_to_user
            and node.is_enabled
            and (node.is_clickable or node.is_checkable)
        ):
            continue
        box = node.bounds_in_screen
        x, y = (box.left + box.right) // 2, (box.top + box.bottom) // 2
        if not (0 <= x < size[0] and 0 <= y < size[1]):
            continue
        point = list(normalized_point((x, y), size)) if normalized else [x, y]
        # A normalized coordinate may land on a neighbor on a large screen.
        click = _point("click", point, size, normalized)
        target = resolve_click(forest, click.x, click.y)
        if (
            not target
            or target.window != window.id
            or node.unique_id not in target.branch[: target.hops + 1]
        ):
            continue
        nodes = _control_nodes(forest, target)
        if not nodes or sum(n.is_checkable for n in nodes.values()) != int(
            node.is_checkable
        ):
            continue
        hints.append(
            [*point, "on" if node.is_checked else "off"] if node.is_checkable else point
        )
        if len(hints) == 24:
            break
    return sorted(hints)


def previous_touch(history: dict[int, Owner], owner: Owner) -> int | None:
    return next((i for i, old in history.items() if old.conflicts(owner)), None)
