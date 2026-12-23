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

"""End-to-end negative controls with valid traces, no replay exclusions."""

from itertools import count

import pytest
from android_world_adapter.admission import Effect, export_group
from android_world_adapter.groups import sample_group
from android_world_adapter.trajectory import ObservationPolicy

from tests.test_admission import output, session


@pytest.mark.parametrize(
    "fault",
    [
        "clean",
        "pulse_inference",
        "pulse_handoff",
        "handoff_changed",
        "ack_lost",
        "terminal_changed",
        "contradictory_receipt",
        "late_frame",
        "missing_witness",
    ],
)
def test_ambiguous_group_never_exported(tmp_path, fault):
    devices = []
    ids = count()
    prompts = iter(
        [
            '{"type":"click","x":75,"y":101}',
            '{"type":"completed"}',
            '{"type":"unavailable"}',
        ]
    )

    def create():
        s = session(tmp_path / str(len(devices)))
        devices.append(s)
        if len(devices) > 1:
            return s
        env = s.env
        log = s.log

        def emit(kind, **data):
            log(kind, **data)
            if kind == "receipt" and fault == "late_frame":
                # Only published after send, but acquired inside the observation window.
                s.video.pixel_changes.append(s.records[-1]["calls"][0]["sent"] - 0.0001)
            if kind == "receipt" and fault == "contradictory_receipt":
                log("dispatch_unknown", action_id=data["action_id"])
            if kind == "receipt" and fault == "missing_witness":
                s.records[-1]["calls"][0].pop("last_pixel_change", None)
            if (
                kind == "verifier_read"
                and fault == "terminal_changed"
                and data.get("index") == 1
            ):
                env.wifi = False
                env.publish()

        s.log = emit
        execute = env.execute_action

        def inject(action):
            if fault == "pulse_handoff":
                env.wifi = True
                env.publish()
                env.wifi = False
                env.publish()
            if fault == "handoff_changed":
                env.wifi = True
                env.publish()
            execute(action)
            if fault == "ack_lost":
                raise TimeoutError("lost receipt")

        env.execute_action = inject
        return s

    def infer(image, prompt):
        if fault == "pulse_inference" and len(devices) == 1 and not devices[0].env.wifi:
            env = devices[0].env
            env.wifi = True
            env.publish()
            env.wifi = False
            env.publish()
        return output(image, prompt, next(prompts), next(ids))

    def verify(s, _):
        return "completed" if s.env.wifi else "miss"

    group = sample_group(
        create,
        infer,
        group_size=2,
        max_steps=2,
        policy=ObservationPolicy(effect=lambda *_: Effect("changed", "proof")),
        verify=verify,
    )
    path = tmp_path / "train.json"
    if fault == "clean":
        assert [ep.reward for ep in group.episodes] == [1, 0]
        export_group(group, path)
        assert path.exists()
        return
    assert not group.trainable
    assert group.episodes[0].reward is None
    episode = group.episodes[0]
    if fault in ("late_frame", "pulse_handoff", "pulse_inference", "missing_witness"):
        assert "unverified_display_window" in episode.detail
        assert "unmatched_video_pts" not in episode.detail
    elif fault == "contradictory_receipt":
        assert "unconfirmed_dispatch" in episode.detail
    elif fault == "terminal_changed":
        assert episode.status == "terminal_consistency_error"
    else:
        assert episode.label == "unconfirmed_dispatch"
    assert len(devices[0].env.taps) == int(fault != "handoff_changed")
    with pytest.raises(ValueError):
        export_group(group, path)
    assert not path.exists()
