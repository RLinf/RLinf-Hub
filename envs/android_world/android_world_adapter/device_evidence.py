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

"""Read-only Android evidence for cold starts, navigation and visible changes."""

import uuid
from xml.etree import ElementTree

from .admission import Effect, digest, encode
from .phone_tasks import _foreground, _resumed_activity, _resumed_package, _shell
from .sampling import Action
from .session import AndroidWorldSession
from .touch import TOUCH, owner_at
from .view_state import selection_confirmed


def _active(state) -> tuple[int, str] | None:
    active = [
        w for w in state.forest.windows if w.is_active and w.is_focused and w.tree.nodes
    ]
    if len(active) != 1:
        return None
    win = active[0]
    return win.id, win.tree.nodes[0].package_name


def reset_witness(session: AndroidWorldSession) -> dict:
    """Combine with a cold disk manifest and a fixture-specific hidden-state probe."""
    env = session.env
    active = _active(session._state)
    foreground = _foreground(env)
    if not active or active[1] != foreground or foreground != _resumed_package(env):
        raise ValueError("Window and resumed activity disagree at reset")
    packages = sorted(
        _shell(
            env, "pm", "list", "packages", "--show-versioncode", "--user", "0"
        ).splitlines()
    )
    disabled = sorted(
        _shell(env, "pm", "list", "packages", "-d", "--user", "0").splitlines()
    )
    if (
        not packages
        or not all(x.startswith("package:") and "versionCode:" in x for x in packages)
        or _shell(env, "am", "get-current-user") != "0"
    ):
        raise ValueError("Invalid user or package inventory")
    result = {
        "foreground": foreground,
        "user": 0,
        "installed": digest(encode(packages)),
        "disabled": digest(encode(disabled)),
        "build": _shell(env, "getprop", "ro.build.fingerprint"),
        "locale": _shell(env, "getprop", "persist.sys.locale")
        or _shell(env, "getprop", "ro.product.locale"),
        "timezone": _shell(env, "getprop", "persist.sys.timezone"),
        "date": _shell(env, "date", "+%Y-%m-%dT%H:%M"),
        "density": _shell(env, "wm", "density"),
    }
    if any(value in ("", "null") for value in result.values()):
        raise ValueError("Incomplete device reset evidence")
    return result


def final_xml(session: AndroidWorldSession) -> list[dict]:
    """Only after final evaluation on a disposable clone.

    Android's UiAutomation may detach the live accessibility forwarder.
    Never run this from an observation, action-effect or freshness probe.
    """
    if not getattr(session, "requires_initial_file", False):
        raise ValueError("Final XML requires a disposable emulator")
    path = f"/data/local/tmp/aw-{uuid.uuid4().hex}.xml"
    try:
        status = _shell(session.env, "uiautomator", "dump", path)
        if not status.endswith(path):
            return []
        text = _shell(session.env, "cat", path)
    finally:
        _shell(session.env, "rm", "-f", path)
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError:
        return []
    if root.tag != "hierarchy":
        return []
    return [node.attrib for node in root.iter("node")]


def _labels(state, package: str) -> set[str]:
    return {
        node.text
        for w in state.forest.windows
        for node in w.tree.nodes
        if node.is_visible_to_user and node.package_name == package and node.text
    }


def _changed_pixels(before, after, bounds) -> bool:
    """Corroborate a structural change inside the affected view."""
    import numpy as np

    left, top, right, bottom = bounds
    if before.shape != after.shape or not (
        0 <= left < right <= before.shape[1] and 0 <= top < bottom <= before.shape[0]
    ):
        return False
    region = np.s_[top:bottom, left:right]
    diff = np.max(np.abs(before[region].astype(np.int16) - after[region]), axis=2)
    return np.count_nonzero(diff >= 32) >= max(16, 0.01 * diff.size)


def _selected(state, owner) -> bool | None:
    nodes = [
        n
        for w in state.forest.windows
        if w.id == owner.window
        for n in w.tree.nodes
        if n.view_id_resource_name == owner.resource
        and n.package_name == owner.package
        and n.is_visible_to_user
    ]
    if (
        len(nodes) != 1
        or not nodes[0].is_enabled
        or nodes[0].class_name != owner.role
        or not any(
            v and v in owner.labels
            for v in (nodes[0].text, nodes[0].content_description)
        )
    ):
        return None
    b = nodes[0].bounds_in_screen
    if owner.bounds != (b.left, b.top, b.right, b.bottom):
        return None
    return nodes[0].is_selected


def launch_activity(name: str, package: str | None = None) -> str | None:
    """Bind execution and proof to one explicit component, never a default URI."""
    from android_world.env import adb_utils

    component = adb_utils.get_adb_activity(name)
    if not component or "/" not in component:
        return None
    target, activity = component.split("/", 1)
    if not target or not activity or (package is not None and package != target):
        return None
    return component


def overlaps(box, bounds) -> bool:
    left, top, right, bottom = bounds
    return (
        box.left < right and left < box.right and box.top < bottom and top < box.bottom
    )


def _overlays(state, active, editor=None):
    """Identify foreign windows above the active one, ignoring stable system bars."""
    windows = state.forest.windows
    layer = next(w.layer for w in windows if w.id == active[0])
    overlays = set()
    for window in windows:
        nodes = window.tree.nodes
        package = nodes[0].package_name if nodes else None
        if window.layer > layer and package != active[1]:
            bounds = window.bounds_in_screen
            if (
                editor is not None
                and window.window_type == window.TYPE_INPUT_METHOD
                and not overlaps(bounds, editor)
            ):
                continue
            overlays.add(
                (
                    window.id,
                    package,
                    window.window_type,
                    bounds.left,
                    bounds.top,
                    bounds.right,
                    bounds.bottom,
                )
            )
    return overlays


def transition_windows(before, after, *, editor=None) -> tuple | None:
    """Reject ambiguous foregrounds and new or resized foreign overlays."""
    old, new = _active(before), _active(after)
    if not old or not new or not old[1] or not new[1]:
        return None
    if _overlays(after, new, editor) - _overlays(before, old):
        return None
    return old, new


def visual_candidate(action: Action, before, after, *, home=None) -> tuple | None:
    """Reconstruct the same transition from live or archived observations."""
    windows = transition_windows(before, after)
    if not windows:
        return None
    old, new = windows
    owner = owner_at(before.forest, action)
    if action.type in TOUCH and (not owner or (owner.window, owner.package) != old):
        return None
    if old != new:
        if action.type not in (*TOUCH, "navigate_back", "navigate_home", "open_app"):
            return None
        if owner and owner.checkable:
            return None
        if action.type == "open_app" and not launch_activity(action.app_name, new[1]):
            return None
        labels = _labels(after, new[1])
        if not labels or (old[1] == new[1] and labels == _labels(before, old[1])):
            return None
        h, w = before.pixels.shape[:2]
        if not _changed_pixels(before.pixels, after.pixels, (0, 0, w, h)):
            return None
        proof = ("window", old, new, sorted(labels))
        if action.type != "navigate_home":
            return proof
        if not home or not home["resumed"] or home["resumed"] != home["resolved"]:
            return None
        return (*proof, home) if home["resolved"].startswith(new[1] + "/") else None
    if action.type != "click" or not owner:
        return None
    if owner.checkable:
        if owner_at(after.forest, action) != owner:
            return None
        first = clicked_toggle(before, action)
        last = clicked_toggle(after, action)
        if not first or not last or first[0] != last[0] or first[1] == last[1]:
            return None
        if _changed_pixels(before.pixels, after.pixels, first[0][5]):
            return ("checked", first, last)
    # Selected tabs may drop the accessibility click action once selected.
    # Identify only the post-state by unique resource, label, class and bounds.
    elif (
        owner.resource
        and owner.labels
        and _selected(before, owner) is False
        and _selected(after, owner) is True
        and _changed_pixels(before.pixels, after.pixels, owner.bounds)
    ):
        return ("selected", owner.package, owner.resource, owner.bounds, owner.labels)
    return None


def visible_effect(
    session: AndroidWorldSession, action: Action, before, after, *, read_checked=None
) -> Effect | None:
    """Require device evidence independent of tree numbering and video pixels."""
    if before.ui_elements == after.ui_elements:
        return None
    home = None
    if action.type == "navigate_home":
        target = _shell(
            session.env,
            "cmd",
            "package",
            "resolve-activity",
            "--brief",
            "--user",
            "0",
            "-a",
            "android.intent.action.MAIN",
            "-c",
            "android.intent.category.HOME",
        )
        home = {
            "resolved": target.rpartition("\n")[2],
            "resumed": _resumed_activity(session.env),
        }
    candidate = visual_candidate(action, before, after, home=home)
    if candidate is None:
        return None
    package = _active(after)[1]
    if _foreground(session.env) != package or (
        not home and _resumed_package(session.env) != package
    ):
        return None
    if candidate[0] == "checked" and (
        read_checked is None or read_checked(session.env) is not candidate[2][1]
    ):
        return None
    if candidate[0] == "selected" and not selection_confirmed(
        session.env, package, candidate[2]
    ):
        return None
    evidence = digest(encode(candidate))
    session.log(
        "device_witness",
        frame=session.requests - 1,
        tree=session.last_tree,
        kind_of_change=candidate[0],
        package=package,
        proof=candidate,
        evidence=evidence,
        **({"home": home} if home else {}),
    )
    return Effect("changed", evidence)


def clicked_toggle(state, action: Action) -> tuple | None:
    """Describe the one checkable control at the tap, without cross-tree node IDs.

    Only for post-action evidence. The pre-dispatch identity check remains exact.
    """
    from .click_target import resolve_click

    if action.type != "click":
        return None
    target = resolve_click(state.forest, action.x, action.y)
    active = _active(state)
    if not target or not active or target.window != active[0]:
        return None
    nodes = target.visible_nodes(state.forest)
    if any(n.package_name != active[1] for n in nodes.values()):
        return None
    toggles = [n for n in nodes.values() if n.is_checkable]
    labels = [n.text for n in nodes.values() if n.text]
    if len(toggles) != 1:
        return None
    node = toggles[0]
    if not node.is_enabled or not node.view_id_resource_name or not labels:
        return None
    b = node.bounds_in_screen
    if node.unique_id not in target.branch[: target.hops + 1]:
        # AOSP preference rows route both a label and its passive switch to
        # one owner. Never infer a tap from blank space or a separate button.
        label = nodes[target.branch[0]]
        row = nodes[target.owner]
        left, top, right, bottom = target.bounds
        if (
            target.hops != 1
            or label.class_name != "android.widget.TextView"
            or node.class_name != "android.widget.Switch"
            or not label.text.strip()
            or label.child_ids
            or node.child_ids
            or node.is_clickable
            or not (
                label.bounds_in_screen.right <= b.left
                or b.right <= label.bounds_in_screen.left
            )
            or set(row.child_ids) != {label.unique_id, node.unique_id}
            or not (
                left <= b.left < b.right <= right and top <= b.top < b.bottom <= bottom
            )
        ):
            return None
        center = resolve_click(
            state.forest, (b.left + b.right) // 2, (b.top + b.bottom) // 2
        )
        if (
            not center
            or center.window != target.window
            or center.owner != target.owner
            or center.branch[0] != node.unique_id
        ):
            return None
    key = (
        active,
        target.bounds,
        nodes[target.owner].class_name,
        node.class_name,
        node.view_id_resource_name,
        (b.left, b.top, b.right, b.bottom),
        tuple(sorted(labels)),
    )
    return key, node.is_checked
