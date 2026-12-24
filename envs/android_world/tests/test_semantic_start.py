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

"""Semantic diagnostics cannot relax admission or turn uncertainty into reward."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from android_world_adapter.click_target import resolve_click
from android_world_adapter.groups import sample_group
from android_world_adapter.semantic_start import assess_start
from android_world_adapter.trajectory import Decision

from tests.test_admission import output, session, verify_switch
from tests.test_video_recovery import make_tree


def _state(x=32, y=53, delta=0, window=3):
    forest = make_tree()
    w = forest.windows[0]
    w.id = window
    w.is_active = w.is_focused = True
    for n in w.tree.nodes:
        n.window_id = window
    img = np.zeros((480, 216, 3), np.uint8)
    img[:, x + 1 :] = 200
    img[:, x] = 120
    img[y, x] += delta
    return SimpleNamespace(forest=forest, pixels=img, ui_elements=["item"])


def _decision(**kw):
    return Decision(
        _state(**kw),
        "task",
        start_source={
            "fingerprint": "reset",
            "trees": {"first_tree": "a", "tree": "a"},
        },
    )


@pytest.mark.parametrize(("x", "y"), [(23, 17), (141, 337), (162, 77)])
def test_small_edge_residual_is_location_independent(x, y):
    ref = _decision(x=x, y=y)
    other = _decision(x=x, y=y, delta=2, window=42)
    raw = other.observation.forest.SerializeToString()
    assert assess_start(ref, other) == assess_start(other, ref) == "edge_rounding"
    assert other.observation.forest.SerializeToString() == raw
    assert assess_start(ref, _decision(x=x, y=y, window=42)) == "identical"


@pytest.mark.parametrize(("x", "y"), [(75, 100), (61, 92), (59, 100)])
def test_edges_on_or_next_to_targets_are_protected(x, y):
    assert (
        assess_start(_decision(x=x, y=y), _decision(x=x, y=y, delta=1))
        == "protected_region"
    )


def test_edge_shaped_differences_require_stable_background():
    a, b = _decision(), _decision(delta=1)
    for step in (a, b):
        step.observation.forest.windows[0].tree.nodes[0].content_description = "state"
    assert assess_start(a, b) == "protected_region"


def test_single_pixel_is_not_a_global_tolerance():
    a, b = _decision(), _decision()
    b.observation.pixels[300, 4] = 1
    assert assess_start(a, b) == "unexplained_change"
    assert assess_start(a, _decision(delta=3)) == "large_change"
    b.observation.pixels[100:140, 32] += 1
    assert assess_start(a, b) == "widespread_change"
    b.observation.pixels = b.observation.pixels[:10]
    assert assess_start(a, b) == "invalid_image"


def test_no_evidence_or_changed_context_cannot_pass():
    a, b = _decision(), _decision(delta=1)
    assert assess_start(a, replace(b, prompt="other")) == "prompt_changed"
    for src in (
        None,
        {},
        {"fingerprint": "reset", "trees": {"tree": "a", "first_tree": "b"}},
    ):
        assert (
            assess_start(a, replace(b, start_source=src))
            == "missing_or_unstable_evidence"
        )
    b.start_source["fingerprint"] = "another"
    assert assess_start(a, b) == "different_reset"
    b.start_source["fingerprint"] = "reset"
    b.observation.ui_elements.append("second")
    assert assess_start(a, b) == "controls_changed"


@pytest.mark.parametrize(
    "field",
    ["is_checked", "is_enabled", "is_selected", "is_clickable", "is_visible_to_user"],
)
def test_owner_change_vetoes_even_if_extracted_controls_are_identical(field):
    a, b = _decision(), _decision(delta=1)
    n = b.observation.forest.windows[0].tree.nodes[1]
    setattr(n, field, not getattr(n, field))
    assert assess_start(a, b) == "tree_changed"


@pytest.mark.parametrize(
    "case", ["duplicate", "parent", "cycle", "window", "focus", "overlay"]
)
def test_never_ignore_invalid_links_or_new_windows(case):
    a, b = _decision(), _decision()
    w = b.observation.forest.windows[0]
    nodes = w.tree.nodes
    if case == "duplicate":
        nodes[1].unique_id = nodes[0].unique_id
    elif case == "parent":
        nodes[0].child_ids.append(999)
    elif case == "cycle":
        nodes[0].ClearField("child_ids")
        nodes[2].child_ids.append(nodes[1].unique_id)
    elif case == "window":
        nodes[1].window_id += 1
    elif case == "focus":
        w.is_focused = False
    else:
        b.observation.forest.windows.add(id=99)
    assert assess_start(a, b) == "invalid_tree"


def test_overlapping_siblings_are_ambiguous_even_with_identical_pixels():
    left, right = _decision(), _decision()
    for d in (left, right):
        w = d.observation.forest.windows[0]
        n = w.tree.nodes.add()
        n.CopyFrom(w.tree.nodes[2])
        n.unique_id = 103
        n.bounds_in_screen.left = 80
        n.bounds_in_screen.right = 90
        w.tree.nodes[1].child_ids.append(n.unique_id)
    right.observation.forest.windows[0].tree.nodes[-1].bounds_in_screen.left = 74
    assert resolve_click(left.observation.forest, 75, 100) is not None
    assert resolve_click(right.observation.forest, 75, 100) is None
    assert assess_start(left, right) == "ambiguous_target"
    assert assess_start(right, right) == "ambiguous_target"


def test_shadow_match_still_blocks_the_request_and_excludes_group(tmp_path):
    indices = iter((0, 1))

    def make():
        i = next(indices)
        s = session(tmp_path / str(i))
        original = s.env.get_state

        def get_state(wait_to_stabilize=False):
            obs = original(wait_to_stabilize)
            state = _state(delta=i)
            return replace(obs, pixels=state.pixels, forest=state.forest)

        s.env.get_state = get_state
        return s

    calls = []

    def infer(image, prompt):
        calls.append(image)
        return output(image, prompt, '{"type":"unavailable"}', 1)

    group = sample_group(
        make,
        infer,
        group_size=2,
        max_steps=2,
        continue_after_failure=True,
        verify=verify_switch,
    )
    assert len(calls) == 1 and not group.trainable and group.reward_variance is None
    second = group.episodes[1]
    assert (
        second.status == "different_start_error"
        and second.reward is None
        and not second.trainable
    )
    d = tmp_path / "1"
    r = json.loads((d / "start-00-diff.json").read_bytes())
    assert r["matched"] is False and r["semantic"] == "edge_rounding"
    assert not (d / "00.png").exists() and not (d / "episode.json").exists()


def _archive(path, delta=0):
    import io

    from android_world.env.representation_utils import forest_to_ui_elements
    from android_world_adapter.admission import digest, encode
    from android_world_adapter.start_evidence import capture_start
    from google.protobuf.json_format import MessageToDict
    from PIL import Image

    path.mkdir()
    state = _state(delta=delta)
    state.ui_elements = forest_to_ui_elements(
        state.forest, exclude_invisible_elements=True
    )
    reset = encode({"screen": [216, 480]})
    (path / "initial.json").write_bytes(reset)
    tree = encode(MessageToDict(state.forest, preserving_proto_field_name=True))
    (path / "tree-a.json").write_bytes(tree)
    (path / "tree-b.json").write_bytes(tree)

    def log(name, **kwargs):
        (path / "events.jsonl").write_bytes(
            encode({"event": name, "episode_id": path.name, **kwargs}) + b"\n"
        )

    fake = SimpleNamespace(
        video=SimpleNamespace(directory=path),
        requests=0,
        episode_id=path.name,
        selected={"tree": "tree-a.json", "first_tree": "tree-b.json"},
        initial_fingerprint=digest(reset),
        log=log,
    )
    image = io.BytesIO()
    Image.fromarray(state.pixels).save(image, format="PNG")
    src = capture_start(fake, Decision(state, "reference"), image.getvalue())
    (path / "source.json").write_bytes(encode(src))


def test_replay_uses_exact_original_and_does_not_infer_missing_frames(tmp_path):
    from android_world_adapter.replay_start import replay

    a, b = tmp_path / "a", tmp_path / "b"
    _archive(a)
    _archive(b, 1)
    result = replay(a, b)
    assert result == replay(a / "source.json", b)
    assert not result["matched"] and result["semantic"] == "edge_rounding"
    assert result["pixels"]["count"] == 1
    with pytest.raises(ValueError, match="unique"):
        replay(a, b, index=1)
    (b / "start-00.png").unlink()
    with pytest.raises(FileNotFoundError):
        replay(a, b)


@pytest.mark.parametrize(
    "file",
    [
        "start-00.png",
        "initial.json",
        "tree-a.json",
        "tree-b.json",
        "start-00.txt",
        "start-00-controls.json",
    ],
)
def test_offline_replay_rejects_modified_inputs(tmp_path, file):
    from android_world_adapter.replay_start import load_start

    path = tmp_path / "archive"
    _archive(path)
    with (path / file).open("ab") as out:
        out.write(b" ")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_start(path)
