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


"""Record exact group inputs and explain differences without deciding admission."""

import json
from dataclasses import asdict, is_dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from .admission import digest, encode, file_digest
from .semantic_start import assess_start

if TYPE_CHECKING:
    from .trajectory import Decision
    from .video import VideoSession


def _plain(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, SimpleNamespace):
        return vars(value)
    raise TypeError(f"Unsupported control value {type(value).__name__}")


def _controls(turn):
    return json.loads(
        json.dumps(turn.observation.ui_elements, default=_plain, allow_nan=False)
    )


def _fields(left, right, path=()):
    if isinstance(left, dict) and isinstance(right, dict):
        keys = sorted(left.keys() | right.keys())
    elif isinstance(left, list) and isinstance(right, list):
        left, right = dict(enumerate(left)), dict(enumerate(right))
        keys = range(max(len(left), len(right)))
    elif left != right:
        yield {"path": path, "expected": left, "actual": right}
        return
    else:
        return
    for key in keys:
        child = (*path, key)
        if key not in left:
            yield {"path": child, "actual": right[key]}
        elif key not in right:
            yield {"path": child, "expected": left[key]}
        else:
            yield from _fields(left[key], right[key], child)


def pixel_difference(left: np.ndarray, right: np.ndarray) -> dict:
    """Describe all changed RGB pixels with an exclusive bounding box."""
    result = {"expected_shape": left.shape, "actual_shape": right.shape}
    if left.shape != right.shape:
        return dict(result, equal=False)
    if np.array_equal(left, right):
        return dict(result, equal=True, count=0, max_delta=0, box=None)
    delta = np.abs(left.astype(np.int16) - right.astype(np.int16)).max(axis=2)
    rows = np.flatnonzero(delta.any(axis=1))
    cols = np.flatnonzero(delta.any(axis=0))
    return dict(
        result,
        equal=False,
        count=int(np.count_nonzero(delta)),
        max_delta=int(delta.max()),
        box=[int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1],
    )


def _save(session, name, data):
    with (session.video.directory / name).open("xb") as f:
        f.write(data)
    return {"path": name, "sha256": digest(data)}


def capture_start(session: "VideoSession", turn: "Decision", png: bytes) -> dict:
    """Persist the selected observation before any first-step gate or request."""
    prefix = f"start-{session.requests:02}"
    selected = session.selected
    source = {
        "episode_id": session.episode_id,
        "index": session.requests,
        "selected": selected,
        "fingerprint": session.initial_fingerprint,
        "trees": {
            key: file_digest(session.video.directory / selected[key])
            for key in ("first_tree", "tree")
        },
        "image": _save(session, prefix + ".png", png),
        "prompt": _save(session, prefix + ".txt", turn.prompt.encode()),
        "controls": _save(session, prefix + "-controls.json", encode(_controls(turn))),
    }
    session.log("start_snapshot", source=source)
    return source


def _system_reads(checks, initial, comparison, request):
    """Replay the device checks against the independently saved reset witness."""
    if "initial.json" not in checks.files:
        return True  # Missing reset files already exclude the episode.
    reset = json.loads((checks.root / "initial.json").read_bytes())
    state = reset.get("witness", {}).get("start_conditions")
    reads = [
        e
        for e in checks.evidence.by_kind["start_conditions"]
        if e["phase"] in ("witness", "request")
    ]
    if state is None:
        return not reads and "schema" not in reset
    target = state.pop("target_epoch")
    return (
        [r["phase"] for r in reads] == ["witness", "witness", "request"]
        and reads[1]["t"] <= initial["t"]
        and comparison["t"] <= reads[-1]["t"] <= request["t"]
        and all(
            r["state"] == state and target <= r["epoch"] < target + 60 for r in reads
        )
    )


def verify_start(checks, fingerprint):
    """A first request must follow one intact, successful start comparison."""
    kinds = checks.evidence.by_kind
    files = checks.files

    def artifact(suffix):
        name = "start-00" + suffix
        return {"path": name, "sha256": files[name]}

    try:
        (initial,) = kinds["initialization"]
        (snapshot,) = kinds["start_snapshot"]
        (comparison,) = kinds["start_comparison"]
        request = kinds["request"][0]
        source = snapshot["source"]
        report = json.loads((checks.root / "start-00-diff.json").read_bytes())
        matched = True if report["compared"] else None
        return (
            initial["t"] <= snapshot["t"] <= comparison["t"] <= request["t"]
            and _system_reads(checks, initial, comparison, request)
            and initial["fingerprint"] == source["fingerprint"] == fingerprint
            and source["episode_id"] == request["episode_id"]
            and source["index"] == comparison["index"] == request["frame"] == 0
            and source["selected"] == request["selected"]
            and all(
                source["trees"][key] == files[source["selected"][key]]
                for key in ("tree", "first_tree")
            )
            and source["image"]["sha256"] == request["inputs"]["image"]
            and source["prompt"]["sha256"] == request["inputs"]["prompt"]
            and source["image"] == artifact(".png")
            and source["prompt"] == artifact(".txt")
            and source["controls"] == artifact("-controls.json")
            and comparison["evidence"] == artifact("-diff.json")
            and report["current"] == source
            and report["matched"] is comparison["matched"] is matched
            and (
                not report["compared"]
                or all(
                    source[key]["sha256"] == report["reference"][key]["sha256"]
                    for key in ("image", "prompt", "controls")
                )
            )
        )
    except (OSError, LookupError, ValueError, TypeError, AttributeError):
        return False


def compare_start(expected: "Decision", turn: "Decision") -> dict:
    """Compute the exact match and its diagnostics from the same inputs."""
    left, right = expected.observation, turn.observation
    prompt = expected.prompt == turn.prompt
    controls = left.ui_elements == right.ui_elements
    pixels = pixel_difference(left.pixels, right.pixels)
    return {
        "matched": prompt and controls and pixels["equal"],
        "prompt_equal": prompt,
        "controls_equal": controls,
        "pixels": pixels,
    }


def record_comparison(
    session: "VideoSession",
    turn: "Decision",
    expected: "Decision | None",
    comparison: dict,
) -> None:
    """Link both snapshots. Raw forest metadata is diagnostic only."""
    report = {
        "current": turn.start_source,
        "compared": expected is not None,
        **comparison,
    }
    if expected is not None:
        from google.protobuf.json_format import MessageToDict

        def tree(step):
            return MessageToDict(
                step.observation.forest, preserving_proto_field_name=True
            )

        report.update(
            semantic=assess_start(expected, turn),
            reference=expected.start_source,
            control_changes=list(_fields(_controls(expected), _controls(turn))),
            tree_changes=list(_fields(tree(expected), tree(turn))),
        )
        if not report["prompt_equal"]:
            report["prompt_change"] = {
                "expected": expected.prompt,
                "actual": turn.prompt,
            }
    evidence = _save(session, f"start-{session.requests:02}-diff.json", encode(report))
    session.log(
        "start_comparison",
        index=session.requests,
        matched=report["matched"],
        evidence=evidence,
    )
