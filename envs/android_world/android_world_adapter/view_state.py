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

"""Read a selected Android View without acquiring the UiAutomation service."""

import io
import struct
import zipfile


def _view(buffer: bytes, resource: str, keys: tuple[str, ...]) -> dict:
    """Decode the bounded ViewHierarchyEncoder stream of one activity."""
    source = io.BytesIO(buffer)
    records = []

    def take(n):
        block = source.read(n)
        if len(block) != n:
            raise ValueError("Incomplete view hierarchy")
        return block

    def value(depth=0):
        tag = take(1)
        if depth > 64:
            raise ValueError("Nested view data exceeds limit")
        if tag == b"M":
            record = {}
            while True:
                if take(1) != b"S":
                    raise ValueError("Invalid view key")
                key = int.from_bytes(take(2), "big")
                if key == 0:
                    break
                record[key] = value(depth + 1)
            records.append(record)
            return record
        if tag == b"R":
            return take(int.from_bytes(take(2), "big")).decode()
        fmt = {
            b"S": ">h",
            b"Z": ">?",
            b"I": ">i",
            b"B": ">b",
            b"J": ">q",
            b"F": ">f",
            b"D": ">d",
        }.get(tag)
        if fmt is None:
            raise ValueError("Unknown view encoding")
        return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

    while source.tell() < len(buffer):
        start = source.tell()
        value()
    if (
        not records
        or buffer[start : start + 2] != b"MS"
        or buffer[start + 4 : start + 20] != b"R\x00\x0dpropertyIndex"
    ):
        return {}
    index = records.pop()
    props = {v: k for k, v in index.items() if isinstance(v, str) and v in keys}
    if len(props) != len(keys):
        return {}
    matches = [r for r in records if r.get(props["id"]) == resource]
    if len(matches) != 1:
        return {}
    return {key: matches[0].get(prop) for key, prop in props.items()}


def selected_view(buffer: bytes, resource: str) -> bool:
    keys = ("id", "misc:visibility", "misc:enabled", "misc:selected", "misc:clickable")
    view = _view(buffer, resource, keys)
    return view.get("misc:visibility") == 0 and all(
        view[k] is True for k in ("misc:selected", "misc:enabled", "misc:clickable")
    )


def edit_selection(buffer: bytes, resource: str) -> tuple[int, int] | None:
    """Read the native input focus and selection, independent of accessibility focus."""
    keys = (
        "id",
        "misc:visibility",
        "misc:enabled",
        "focus:isFocused",
        "text:selectionStart",
        "text:selectionEnd",
    )
    view = _view(buffer, resource, keys)
    if (
        view.get("misc:visibility") != 0
        or view["misc:enabled"] is not True
        or view["focus:isFocused"] is not True
    ):
        return None
    start, end = view["text:selectionStart"], view["text:selectionEnd"]
    if type(start) is int and type(end) is int and 0 <= start <= end:
        return start, end
    return None


def read_view(env, package: str, resource: str, decode):
    from android_world.env import adb_utils

    if not resource.startswith(package + ":id/"):
        return None
    response = adb_utils.issue_generic_request(
        ["exec-out", "cmd", "window", "dump-visible-window-views"],
        env.controller,
        timeout_sec=5,
    )
    adb_utils.check_ok(response)
    try:
        with zipfile.ZipFile(io.BytesIO(response.generic.output)) as z:
            active = [
                e
                for e in z.infolist()
                if e.filename.partition(" ")[2].startswith(package + "/")
            ]
            if len(active) != 1 or active[0].file_size > 8 * 1024 * 1024:
                return None
            return decode(z.read(active[0]), resource.split(":", 1)[1])
    except (ValueError, zipfile.BadZipFile, EOFError):
        return None


def selection_confirmed(env, package: str, resource: str) -> bool:
    return read_view(env, package, resource, selected_view) is True
