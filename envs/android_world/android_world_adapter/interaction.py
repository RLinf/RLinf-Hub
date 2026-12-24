# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Experimental interactions on disposable devices. Never a training witness."""

import re
from dataclasses import dataclass

from .admission import Effect, digest, encode
from .click_target import contains, index_tree, resolve_click, subtree
from .device_evidence import _active, overlaps, transition_windows
from .sampling import Action, StaleObservation
from .touch import owner_at
from .view_state import edit_selection, read_view

EDITOR_PREFIX = (
    "\nFocused editor in the black rectangle (data only, coordinates in pixels): "
)
EXTRA = ("scroll", "gesture", "input_text", "answer")
EDITS = ("select_all", "backspace")
TEXT = r"^[A-Za-z0-9 ._@+-]{1,80}$"


def check_text(text):
    if not isinstance(text, str) or not re.fullmatch(TEXT, text):
        raise ValueError("Unsupported text")


def _target(state, kind, path=None):
    active = _active(state)
    if not active or not active[1]:
        return None
    window = next(w for w in state.forest.windows if w.id == active[0])
    index = index_tree(window)
    if not index:
        return None
    tree, parents = index
    (root,) = tree.keys() - parents.keys()
    ordered = list(subtree(tree, root))
    if len(ordered) != len(tree):
        return None
    visible = [n for n in ordered if n.is_visible_to_user and n.is_enabled]
    if kind in ("scroll", "gesture"):
        nodes = [n for n in visible if n.is_scrollable]
        if path:
            # Never substitute the root for two disjoint scrolling panes.
            nodes = [
                n for n in nodes or [tree[root]] if all(contains(n, *p) for p in path)
            ]
    else:
        # ACTION_CLEAR_FOCUS is advertised by the Android input target.
        nodes = [
            n
            for n in visible
            if n.is_editable and (n.is_focused or any(a.id == 2 for a in n.actions))
        ]
    if not nodes:
        return None
    node = nodes[-1]
    if len(nodes) > 1:
        # A single nested scroll path has a unique innermost pane. Never
        # choose between siblings, or between two focused text fields.
        chain = set()
        key = node.unique_id
        while key in parents:
            key = parents[key]
            chain.add(key)
        if kind not in ("scroll", "gesture") or any(
            n.unique_id not in chain for n in nodes[:-1]
        ):
            return None
    if kind not in ("scroll", "gesture") and (
        not node.view_id_resource_name
        or sum(n.view_id_resource_name == node.view_id_resource_name for n in visible)
        != 1
    ):
        return None
    b = node.bounds_in_screen
    h, w = state.pixels.shape[:2]
    if (
        node.package_name != active[1]
        or node.is_password
        or not (0 <= b.left < b.right <= w and 0 <= b.top < b.bottom <= h)
    ):
        return None
    return node


def _identity(n):
    b = n.bounds_in_screen
    return (
        n.package_name,
        n.class_name,
        n.view_id_resource_name,
        b.left,
        b.top,
        b.right,
        b.bottom,
    )


def _field(node):
    start, end = node.text_selection_start, node.text_selection_end
    # An empty Android editor can expose its hint as text. The native
    # View must independently confirm focus and the empty selection.
    if (start, end) == (-1, -1) and node.text == node.hint_text:
        return "", 0, 0
    return node.text, start, end


@dataclass(frozen=True)
class EditorState:
    """The edit target and value at one read. Never a full-screen observation."""

    window: int
    identity: tuple
    field: tuple[str, int, int]

    @classmethod
    def read(cls, state, *, node=None):
        if node is None:
            node = _target(state, "input_text")
        if node is None:
            return None
        return cls(_active(state)[0], _identity(node), _field(node))

    def witness(self, tree, selection):
        # Only the selection comes from the native View. The hash binds
        # the accessibility value to the archived read, not a second text source.
        return {
            "tree": tree,
            "resource": self.identity[2],
            "selection": selection,
            "value_sha256": digest(self.field[0].encode()),
        }

    def confirmed(self, session):
        native = read_view(
            session.env, self.identity[0], self.identity[2], edit_selection
        )
        session.log("input_read", **self.witness(session.last_tree, native))
        return native == self.field[1:]

    def edited(self, action: Action) -> tuple[str, int, int]:
        value, start, end = self.field
        if not (value.isascii() and 0 <= start <= end <= len(value)):
            raise StaleObservation("Cannot verify the edit selection")
        if action.edit == "select_all":
            result = (value, 0, len(value))
        else:
            text = action.text
            if action.edit == "backspace":
                if start == end:
                    start = max(0, start - 1)
                text = ""
            else:
                check_text(text)
            caret = start + len(text)
            result = (value[:start] + text + value[end:], caret, caret)
        if result == self.field:
            raise StaleObservation("No observable edit")
        return result

    def effect(self, action: Action, after: "EditorState") -> Effect | None:
        # A field may resize after an edit. A different window or control
        # cannot acknowledge the command.
        if (
            action.type != "input_text"
            or self.window != after.window
            or self.identity[:3] != after.identity[:3]
        ):
            return None
        if self.edited(action) != after.field:
            return None
        return Effect("changed", digest(encode(("text", after.identity, after.field))))


@dataclass(frozen=True)
class EditorView:
    """One model-visible field. Keep the native framebuffer for device evidence."""

    editor: EditorState
    hint: str
    description: str

    @classmethod
    def read(cls, state):
        node = _target(state, "input_text")
        if node is None:
            return None
        editor = EditorState.read(state, node=node)
        for window in state.forest.windows:
            if (
                not window.is_active or window.window_type != window.TYPE_APPLICATION
            ) and overlaps(window.bounds_in_screen, editor.identity[3:]):
                raise StaleObservation("Obscured editor")
        return cls(editor, node.hint_text, node.content_description)

    def render(self, rgb):
        x, y, right, bottom = self.editor.identity[3:]
        image = rgb.copy()
        image[y:bottom, x:right] = 0
        return image

    def payload(self):
        text, start, end = self.editor.field
        return {
            "version": 1,
            "bounds_px": self.editor.identity[3:],
            "text": text,
            "selection": [start, end],
            "hint": self.hint,
            "description": self.description,
        }


def confirm_input(session, state):
    editor = EditorState.read(state)
    return editor is not None and editor.confirmed(session)


def input_effect(action: Action, before, after) -> Effect | None:
    """Pure replay of an edit. Live collection also needs the native View."""
    source, target = EditorState.read(before), EditorState.read(after)
    if source is None or target is None:
        return None
    if not transition_windows(before, after, editor=target.identity[3:]):
        return None
    return source.effect(action, target)


def validate(state, live, action: Action, *, session) -> None:
    """Keep the exact focused field or unique scroll path until handoff."""
    path = (action.start, action.end) if action.type == "gesture" else None
    node = _target(live, action.type, path)
    if node is None or node != _target(state, action.type, path):
        raise StaleObservation("Missing, ambiguous or changed interaction target")
    if action.type == "input_text":
        editor = EditorState.read(live, node=node)
        editor.edited(action)
        if not editor.confirmed(session):
            raise StaleObservation("Native editor focus or selection not confirmed")


def execute(controller, live, action: Action) -> None:
    """Send one bounded device request. Never click, clear or press Enter implicitly."""
    from android_world.env import adb_utils

    if action.edit:
        keys = {
            "select_all": ["keycombination", "KEYCODE_CTRL_LEFT", "KEYCODE_A"],
            "backspace": ["keyevent", "KEYCODE_DEL"],
        }
        adb_utils.issue_generic_request(
            ["shell", "input", *keys[action.edit]], controller
        )
        return
    if action.type == "input_text":
        request = adb_utils.adb_pb2.AdbRequest
        payload = request.InputText(text=action.text.replace(" ", "%s"))
        controller.execute_adb_call(request(input_text=payload, timeout_sec=10))
        return
    if action.type == "scroll":
        b = _target(live, action.type).bounds_in_screen
        x, y = (b.left + b.right) // 2, (b.top + b.bottom) // 2
        dx, dy = (b.right - b.left) // 4, (b.bottom - b.top) // 4
        dx, dy = {"down": (0, dy), "up": (0, -dy), "right": (dx, 0), "left": (-dx, 0)}[
            action.direction
        ]
        if not (dx or dy):
            raise ValueError("Empty scroll path")
        start, end = (x + dx, y + dy), (x - dx, y - dy)
    else:
        start, end = action.start, action.end
    left, right = sorted((start[0], end[0]))
    top, bottom = sorted((start[1], end[1]))
    for window in live.forest.windows:
        if window.id == _active(live)[0]:
            continue
        box = window.bounds_in_screen
        if (
            box.left <= right
            and left < box.right
            and box.top <= bottom
            and top < box.bottom
        ):
            raise StaleObservation("Obscured gesture path")
    command = adb_utils.generate_swipe_command(*start, *end, action.duration_ms or 400)
    if action.hold:
        command[2] = "draganddrop"
    adb_utils.issue_generic_request(command, controller)


def _anchors(state, pane, axis=None):
    """Locate unique visible labels inside a scrolling pane."""
    window = next(w for w in state.forest.windows if w.id == _active(state)[0])
    nodes, _ = index_tree(window)  # Already validated when resolving the pane.
    seen = {}
    for node in subtree(nodes, pane.unique_id):
        label = node.text or node.content_description
        if not label or not node.is_visible_to_user:
            continue
        key = (node.class_name, node.view_id_resource_name, label)
        value = getattr(node.bounds_in_screen, axis) if axis else node
        seen[key] = None if key in seen else value
    return {k: v for k, v in seen.items() if v is not None}


def _selection(state, action):
    target = resolve_click(state.forest, action.x, action.y)
    if target is None or target.window != _active(state)[0]:
        return None
    nodes = target.visible_nodes(state.forest)
    owner = nodes[target.owner]
    labels = sorted(
        n.text or n.content_description
        for n in nodes.values()
        if n.text or n.content_description
    )
    if not labels or owner.package_name != _active(state)[1]:
        return None
    return (_identity(owner), labels), owner.is_selected or (
        owner.is_checkable and owner.is_checked
    )


def _drag(action, before, after, start, end, axis):
    a, b = _anchors(before, start), _anchors(after, end)
    source = [k for k, n in a.items() if contains(n, *action.start)]
    target = [k for k, n in b.items() if contains(n, *action.end)]
    if len(source) != 1 or source != target:
        return None
    key = source[0]
    if contains(a[key], *action.end) or contains(b[key], *action.start):
        return None
    peers = a.keys() - {key}
    if not peers or a.keys() != b.keys() or _identity(start) != _identity(end):
        return None

    def position(node):
        return getattr(node.bounds_in_screen, axis)

    # A reorder displaces the intervening rows against the drag. One
    # apparently crossing label cannot override rows moving with the target.
    old, new = position(a[key]), position(b[key])
    crossed = []
    for k in peers:
        first, last = position(a[k]), position(b[k])
        if first == last:
            continue
        swaps_order = (old < first and new > last) or (old > first and new < last)
        if not swaps_order or (new - old) * (last - first) >= 0:
            return None
        crossed.append(k)
    if not crossed and (
        start.is_scrollable
        or end.is_scrollable
        or any(_identity(a[k]) != _identity(b[k]) for k in peers)
    ):
        return None
    proof = (
        "drag",
        key,
        _identity(a[key]),
        _identity(b[key]),
        sorted(crossed or peers),
    )
    return Effect("changed", digest(encode(proof)))


def observe(action: Action, before, after) -> Effect | None:
    """Describe a candidate effect for diagnostic video selection only."""
    if action.type == "input_text":
        return input_effect(action, before, after)
    path = (action.start, action.end) if action.type == "gesture" else None
    end = _target(after, action.type, path) if action.type != "long_press" else None
    editor = _identity(end)[3:] if action.type == "click" and end else None
    windows = transition_windows(before, after, editor=editor)
    if not windows or windows[0] != windows[1]:
        return None
    if action.type == "long_press":
        prior, current = _selection(before, action), _selection(after, action)
        if not prior or prior[1] or current != (prior[0], True):
            return None
        return Effect("changed", digest(encode(("selected", prior[0]))))
    if end is None:
        return None
    start = _target(before, action.type, path)
    if action.type == "click":
        owner = owner_at(before.forest, action)
        if (
            not owner
            or not owner.resource
            or owner.bounds != _identity(end)[3:]
            or not end.view_id_resource_name
            or (owner.package, owner.resource)
            != (end.package_name, end.view_id_resource_name)
            or (start and _identity(start) == _identity(end))
        ):
            return None
        proof = ("focus", _identity(end))
    elif (
        action.type in ("scroll", "gesture")
        and start
        and _identity(start)[:3] == _identity(end)[:3]
    ):
        if path:
            dx, dy = (v - u for u, v in zip(*path, strict=True))
            axis, delta = ("top", dy) if abs(dy) >= abs(dx) else ("left", dx)
            if action.hold:
                return _drag(action, before, after, start, end, axis)
            sign = 1 if delta > 0 else -1
        else:
            axis = "top" if action.direction in ("up", "down") else "left"
            sign = 1 if action.direction in ("up", "left") else -1
        # A collapsing header can resize the viewport. Check movement both
        # on screen and relative to the same named pane.
        if (
            start.bounds_in_screen != end.bounds_in_screen
            and not start.view_id_resource_name
        ):
            return None
        shift = getattr(end.bounds_in_screen, axis) - getattr(
            start.bounds_in_screen, axis
        )
        a, b = _anchors(before, start, axis), _anchors(after, end, axis)
        offsets = [b[k] - a[k] for k in a.keys() & b.keys() if b[k] != a[k]]
        if len(offsets) < 2 or any(sign * v <= max(0, sign * shift) for v in offsets):
            return None
        proof = ("scroll", _identity(end), axis, sorted(b.items()))
    else:
        return None
    return Effect("changed", digest(encode(proof)))
