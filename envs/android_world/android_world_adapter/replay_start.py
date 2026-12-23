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

"""Compare archived lossless inputs without a device, inference or training."""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from .admission import digest, encode
from .semantic_start import assess_start
from .start_evidence import _controls, compare_start
from .trajectory import Decision


def _source(path, index):
    if path.is_file():
        source = json.loads(path.read_bytes())
        if source["index"] != index:
            raise ValueError("Unexpected snapshot index")
        return source
    events = (path / "events.jsonl").read_bytes().splitlines()
    snapshots = [
        e
        for e in map(json.loads, events)
        if e["event"] == "start_snapshot" and e["source"]["index"] == index
    ]
    if (
        len(snapshots) != 1
        or snapshots[0]["episode_id"] != snapshots[0]["source"]["episode_id"]
    ):
        raise ValueError("Expected a unique start snapshot for this episode")
    return snapshots[0]["source"]


def load_start(path: Path, index: int = 0) -> Decision:
    """Load a trusted episode directory or an exported snapshot descriptor."""
    from android_env.proto.a11y.android_accessibility_forest_pb2 import (
        AndroidAccessibilityForest,
    )
    from android_world.env.interface import State
    from android_world.env.representation_utils import forest_to_ui_elements
    from google.protobuf.json_format import Parse
    from PIL import Image

    source = _source(path, index)
    folder = path.parent if path.is_file() else path

    def checked(name, sha256):
        if Path(name).name != name or (folder / name).is_symlink():
            raise ValueError("Expected a local evidence filename")
        data = (folder / name).read_bytes()
        if digest(data) != sha256:
            raise ValueError(f"Start evidence hash mismatch for {name}")
        return data

    def artifact(kind):
        entry = source[kind]
        return checked(entry["path"], entry["sha256"])

    reset = json.loads(checked("initial.json", source["fingerprint"]))
    with Image.open(io.BytesIO(artifact("image"))) as img:
        if (
            img.format != "PNG"
            or img.mode != "RGB"
            or tuple(reset["screen"]) != img.size
        ):
            raise ValueError("Expected the original full-size RGB PNG")
        pixels = np.asarray(img)
    selected = source["selected"]
    checked(selected["first_tree"], source["trees"]["first_tree"])
    forest = Parse(
        checked(selected["tree"], source["trees"]["tree"]), AndroidAccessibilityForest()
    )
    state = State(
        pixels=pixels,
        forest=forest,
        ui_elements=forest_to_ui_elements(forest, exclude_invisible_elements=True),
    )
    turn = Decision(state, artifact("prompt").decode(), start_source=source)
    if encode(_controls(turn)) != artifact("controls"):
        raise ValueError("Saved controls disagree with the selected accessibility tree")
    return turn


def replay(
    reference: Path, candidate: Path, *, reference_index: int = 0, index: int = 0
) -> dict:
    """Recompute both checks, including for blocked first-step replans."""
    a = load_start(reference, reference_index)
    b = load_start(candidate, index)
    facts = compare_start(a, b)
    return {
        "matched": facts["matched"],
        "semantic": assess_start(a, b),
        "pixels": facts["pixels"],
    }


def main() -> None:
    """Print one paired diagnostic without modifying either archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference-index", type=int, default=0)
    parser.add_argument("--index", type=int, default=0)
    print(json.dumps(replay(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
