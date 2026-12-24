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

"""Offline HDF5 and replay tests plus an opt-in native worker check."""

import json
import os
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from mimicgen_hub.replay import run, summarize
from mimicgen_hub.stack import Trace, load_demo


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """Write a small source-format file with two pre-action states."""
    path = tmp_path / "stack.hdf5"
    metadata = {
        "env_name": "Stack_D0",
        "env_version": "1.4.1",
        "env_kwargs": {
            "control_freq": 20,
            "reward_shaping": False,
            "robots": ["Panda"],
            "controller_configs": {"type": "OSC_POSE", "control_delta": True},
        },
    }
    with h5py.File(path, "w") as file:
        data = file.create_group("data")
        data.attrs["env_args"] = json.dumps(metadata)
        group = data.create_group("demo_0")
        group.attrs["num_samples"] = 2
        group.attrs["model_file"] = "<mujoco/>"
        group["states"] = np.zeros((2, 45))
        group["states"][1, 0] = 0.05
        group["actions"] = np.zeros((2, 7))
        group["rewards"] = [0.0, 1.0]
    return path


@pytest.fixture
def trace() -> Trace:
    """Include the last simulated state, which the HDF5 file omits."""
    states = np.zeros((3, 45))
    states[:, 0] = (0, 0.05, 0.1)
    return Trace(
        states, np.array([0.0, 1.0]), np.zeros(2, bool), np.array([False, True])
    )


def test_config(dataset: Path) -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(configs)):
        cfg = compose(config_name="stack", overrides=[f"dataset={dataset}"])
    assert cfg.mode == "worker"
    assert load_demo(Path(cfg.dataset)).actions.shape == (2, 7)
    with pytest.raises(ValueError, match="mode"):
        run(dataset, "train")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("actions", np.zeros((2, 14))),
        ("states", np.zeros((1, 45))),
        ("actions", np.full((2, 7), np.nan)),
        ("actions", np.full((2, 7), 1.1)),
        ("rewards", [0.0, 0.1]),
    ],
)
def test_bad_data(dataset: Path, field: str, value: object) -> None:
    with h5py.File(dataset, "r+") as file:
        group = file["data/demo_0"]
        del group[field]
        group[field] = value
    with pytest.raises(ValueError):
        load_demo(dataset)


def test_wrong_robot(dataset: Path) -> None:
    with h5py.File(dataset, "r+") as file:
        data = file["data"]
        metadata = json.loads(data.attrs["env_args"])
        metadata["env_kwargs"]["robots"].append("Panda")
        data.attrs["env_args"] = json.dumps(metadata)
    with pytest.raises(ValueError, match="one Panda"):
        load_demo(dataset)


def test_alignment(dataset: Path, trace: Trace) -> None:
    demo = load_demo(dataset)
    assert summarize(demo, trace, trace) == {
        "steps": 2,
        "native_recorded_max_abs": 0,
        "recorded_success_mismatches": 0,
        "first_success_step_zero_based": 1,
        "success_steps": 1,
        "final_success": True,
        "native_worker_max_abs": 0,
        "reward_done_success": "exact",
    }
    demo.states[1, 1] = 0.25
    result = summarize(demo, trace)
    assert result["native_recorded_max_abs"] == 0.25
    assert "native_worker_max_abs" not in result


@pytest.mark.parametrize("field", ["states", "rewards", "done", "success"])
def test_worker_divergence(dataset: Path, trace: Trace, field: str) -> None:
    array = getattr(trace, field).copy()
    array.flat[0] = 1
    worker = replace(trace, **{field: array})
    with pytest.raises(AssertionError):
        summarize(load_demo(dataset), trace, worker)


def test_invalid_trace(dataset: Path, trace: Trace) -> None:
    demo = load_demo(dataset)
    with pytest.raises(ValueError, match="finite"):
        summarize(demo, replace(trace, rewards=np.array([np.nan, 0.0])))
    with pytest.raises(ValueError, match="boolean"):
        summarize(demo, replace(trace, success=trace.rewards))
    with pytest.raises(AssertionError, match="never succeeded"):
        summarize(demo, replace(trace, success=np.zeros(2, bool)))


@pytest.mark.skipif(
    not os.environ.get("MIMICGEN_STACK_DATASET"),
    reason="requires the public Stack source dataset",
)
def test_public_episode() -> None:
    result = run(Path(os.environ["MIMICGEN_STACK_DATASET"]), "worker")
    assert result["steps"] == 87
    assert result["recorded_success_mismatches"] == 0
    assert result["final_success"]
    assert result["reward_done_success"] == "exact"
