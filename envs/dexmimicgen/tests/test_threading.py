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

import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
from omegaconf import OmegaConf

# isort: split
from dexmimicgen_hub.episode import Episode, closing_replay, read_demo
from dexmimicgen_hub.replay import compare, run


def fixture_file(
    path, task="TwoArmThreading", robots=("Panda", "Panda"), actions=None, states=None
):
    with h5py.File(path, "w") as f:
        d = f.create_group("data")
        d.attrs["env_args"] = json.dumps(
            {"env_name": task, "env_kwargs": {"robots": robots, "env_lang": "thread"}}
        )
        ep = d.create_group("demo_0")
        ep.attrs["model_file"] = "<mujoco/>"
        ep["actions"] = np.zeros((2, 14)) if actions is None else actions
        ep["states"] = np.ones((2, 63)) if states is None else states


def test_read_demo(tmp_path):
    path = tmp_path / "episode.hdf5"
    fixture_file(path)
    kwargs, initial, actions, states = read_demo(path, "demo_0")
    assert kwargs["env_name"] == "TwoArmThreading"
    assert not kwargs["has_renderer"] and not kwargs["use_camera_obs"]
    np.testing.assert_array_equal(initial["states"], states[0])
    assert actions.shape == (2, 14)
    with pytest.raises(KeyError):
        read_demo(path, "demo_missing")


@pytest.mark.parametrize(
    "overrides",
    [
        {"task": "TwoArmLiftTray"},
        {"robots": ["Panda"]},
        {"actions": np.empty((0, 14))},
        {"actions": np.zeros((2, 7))},
        {"states": np.zeros((3, 63))},
        {"states": np.full((2, 63), np.nan)},
    ],
)
def test_bad_recording(tmp_path, overrides):
    path = tmp_path / "bad.hdf5"
    fixture_file(path, **overrides)
    with pytest.raises(ValueError):
        read_demo(path, "demo_0")


def test_lifecycle_and_action():
    ep = Episode()
    sim = Mock()
    ep.env = sim
    with pytest.raises(ValueError, match="14-element"):
        ep.step(np.zeros(7))
    with pytest.raises(ValueError):
        ep.step(np.full(14, np.inf))
    ep.close()
    ep.close()
    sim.close.assert_called_once()
    with pytest.raises(RuntimeError, match="reset"):
        ep.step(np.zeros(14))


def test_cleanup_preserves_primary_error():
    with (
        pytest.raises(ValueError, match="primary") as exc,
        closing_replay(Mock(side_effect=RuntimeError("cleanup"))),
    ):
        raise ValueError("primary")
    assert "cleanup" in exc.value.__notes__[0]


@pytest.mark.parametrize(
    "failure", [None, "state", "reward", "done", "success", "never"]
)
def test_worker_comparison(failure):
    native, worker = Mock(), Mock()
    state = np.zeros(63)
    native.reset.return_value = state
    worker.reset.return_value.wait.return_value = [state]
    success = failure != "never"
    native.step.return_value = (state, 1.0, False, success)
    worker.step.return_value.wait.return_value = [
        (
            state + int(failure == "state"),
            float(failure != "reward"),
            failure == "done",
            success and failure != "success",
        )
    ]
    demo = ({}, {}, np.zeros((1, 14)), np.ones((1, 63)))
    if failure:
        with pytest.raises(AssertionError):
            compare(native, worker, demo)
    else:
        result = compare(native, worker, demo)
        assert result["first_success_action"] == 1
        assert result["native_recorded_max_abs"] == 1


@pytest.mark.parametrize("state", [np.full(63, np.nan), np.zeros(1)])
def test_invalid_reset_state(state):
    native, worker = Mock(), Mock()
    native.reset.return_value = state
    worker.reset.return_value.wait.return_value = [state]
    with pytest.raises(ValueError, match="after reset"):
        compare(native, worker, ({}, {}, np.zeros((1, 14)), np.ones((1, 63))))
    native.step.assert_not_called()


def test_recording_peak_uses_pre_action_state():
    native, worker = Mock(), Mock()
    native.reset.return_value = np.zeros(63)
    worker.reset.return_value.wait.return_value = [np.zeros(63)]
    native.step.return_value = (np.zeros(63), 1.0, False, True)
    worker.step.return_value.wait.return_value = [native.step.return_value]
    recorded = np.zeros((2, 63))
    recorded[1, 61] = 0.14
    result = compare(native, worker, ({}, {}, np.zeros((2, 14)), recorded))
    assert result["native_recorded_peak"] == {"actions_completed": 1, "state_index": 61}
    assert result["native_recorded_max_abs"] == 0.14


def test_strict_recording_detects_first_different_row():
    native, worker = Mock(), Mock()
    state = np.zeros(63)
    native.reset.return_value = state
    worker.reset.return_value.wait.return_value = [state]
    native.step.return_value = (state, 1.0, False, True)
    worker.step.return_value.wait.return_value = [native.step.return_value]
    recorded = np.zeros((2, 63))
    demo = ({}, {}, np.zeros((2, 14)), recorded)
    result = compare(native, worker, demo, check_recording=True)
    assert result["native_recorded_peak"] is None
    recorded[1, 0] = np.finfo(float).eps
    with pytest.raises(AssertionError, match="before action 2"):
        compare(native, worker, demo, check_recording=True)


def test_default_config():
    cfg = OmegaConf.load(Path(__file__).parents[1] / "configs/threading.yaml")
    assert cfg.check_recording is False
    assert cfg.demo == "demo_0" and OmegaConf.is_missing(cfg, "dataset")


@pytest.mark.skipif(
    not os.environ.get("DEXMIMICGEN_DATASET"),
    reason="requires public TwoArmThreading dataset and simulator",
)
def test_public_episode():
    result = run(Path(os.environ["DEXMIMICGEN_DATASET"]), "demo_0")
    assert result["steps"] == 196
    assert result["first_success_action"] == 192
    assert result["final_success"] and result["final_reward"] == 1


@pytest.mark.parametrize("failure", [ValueError, KeyboardInterrupt, SystemExit])
def test_failed_reset_releases_new_simulator(monkeypatch, failure):
    env = Mock()
    env.close.side_effect = RuntimeError("close failed")
    monkeypatch.setitem(sys.modules, "dexmimicgen", Mock())
    monkeypatch.setitem(sys.modules, "robosuite", Mock(make=Mock(return_value=env)))
    monkeypatch.setitem(
        sys.modules,
        "scripts.playback_datasets",
        Mock(reset_to=Mock(side_effect=failure("invalid initial state"))),
    )
    ep = Episode()
    with pytest.raises(failure, match="invalid initial state") as error:
        ep.reset({}, {})
    env.close.assert_called_once()
    assert "close failed" in error.value.__notes__[0]
    with pytest.raises(RuntimeError, match="reset"):
        ep.step(np.zeros(14))


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "states", [np.empty((0, 63)), np.full((1, 63), np.nan), np.full((1, 63), np.inf)]
)
def test_bad_reference_fails_before_reset(states, strict):
    native, worker = Mock(), Mock()
    with pytest.raises(ValueError, match="states"):
        compare(
            native,
            worker,
            ({}, {}, np.zeros((len(states), 14)), states),
            check_recording=strict,
        )
    native.reset.assert_not_called()
    worker.reset.assert_not_called()
