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
import sys
from dataclasses import replace
from importlib.util import find_spec, module_from_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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
    ("field", "value", "message"),
    [
        ("actions", np.zeros((2, 14)), r"actions of shape .*got \(2, 14\)"),
        ("states", np.zeros((1, 45)), r"states of shape .*got \(1, 45\)"),
        ("actions", np.full((2, 7), np.nan), "finite values in actions"),
        ("states", np.full((2, 45), np.inf), "finite values in states"),
        ("actions", np.full((2, 7), 1.1), "actions .*got 1.1"),
        ("rewards", [0.0, 0.1], "binary sparse rewards, got 0.1"),
        ("rewards", [b"0", b"1"], "numeric rewards, got dtype"),
    ],
)
def test_bad_data(dataset: Path, field: str, value: object, message: str) -> None:
    with h5py.File(dataset, "r+") as file:
        group = file["data/demo_0"]
        del group[field]
        group[field] = value
    with pytest.raises(ValueError, match=message):
        load_demo(dataset)


def test_wrong_robot(dataset: Path) -> None:
    with h5py.File(dataset, "r+") as file:
        data = file["data"]
        metadata = json.loads(data.attrs["env_args"])
        metadata["env_kwargs"]["robots"].append("Panda")
        data.attrs["env_args"] = json.dumps(metadata)
    with pytest.raises(ValueError, match="robots=.*one Panda, got .*Panda.*Panda"):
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
    with pytest.raises(ValueError, match=r"worker states .*got \(3, 44\)"):
        summarize(demo, trace, replace(trace, states=trace.states[:, :-1]))
    with pytest.raises(ValueError, match="native success boolean.*dtype float64"):
        summarize(demo, replace(trace, success=trace.rewards))
    with pytest.raises(AssertionError, match="never succeeded"):
        summarize(demo, replace(trace, success=np.zeros(2, bool)))


def _simulator(trace: Trace) -> Mock:
    env = Mock()
    env.edit_model_xml.return_value = "<restored/>"
    env.sim.get_state.side_effect = trace.states
    env.step.side_effect = [(None, 0.0, False, {}), (None, 1.0, False, {})]
    env._check_success.side_effect = [False, True]
    return env


@pytest.fixture
def simulator(monkeypatch, trace):
    factory = Mock(return_value=_simulator(trace))
    monkeypatch.setitem(
        sys.modules, "mimicgen.envs.robosuite.stack", SimpleNamespace(Stack_D0=factory)
    )
    return factory


@pytest.fixture
def runtime(monkeypatch):
    # Load the real adapter with a local Worker base without caching it for live tests.
    class Worker:
        create_group = Mock()

    scheduler = SimpleNamespace(
        Worker=Worker, Cluster=Mock(), NodePlacementStrategy=Mock()
    )
    ray = SimpleNamespace(shutdown=Mock())
    monkeypatch.setitem(sys.modules, "rlinf.scheduler", scheduler)
    monkeypatch.setitem(sys.modules, "ray", ray)
    spec = find_spec("mimicgen_hub.worker")
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    worker = module.StackWorker()
    group = Worker.create_group.return_value.launch.return_value
    for name in ("reset", "step", "close"):
        method = getattr(worker, name)
        getattr(group, name).side_effect = lambda *args, fn=method: SimpleNamespace(
            wait=lambda: [fn(*args)]
        )
    return worker, ray


def test_native_replay(dataset, simulator):
    env = simulator.return_value
    result = run(dataset, "native")
    assert (
        result["native_recorded_max_abs"] == result["recorded_success_mismatches"] == 0
    )
    env.edit_model_xml.assert_called_once_with("<mujoco/>")
    env.reset_from_xml_string.assert_called_once_with("<restored/>")
    env.sim.reset.assert_called_once_with()
    np.testing.assert_array_equal(
        env.sim.set_state_from_flattened.call_args.args[0], load_demo(dataset).states[0]
    )
    env.sim.forward.assert_called_once_with()
    assert env.step.call_count == 2
    env.close.assert_called_once_with()


def test_worker_lifecycle(dataset, simulator, runtime, trace):
    worker, _ = runtime
    action = np.linspace(-1, 1, 7)
    with pytest.raises(RuntimeError, match="reset"):
        worker.step(action)
    np.testing.assert_array_equal(worker.reset(str(dataset)), trace.states[0])
    with pytest.raises(ValueError, match="finite values in action"):
        worker.step(np.full(7, np.nan))
    simulator.return_value.step.assert_not_called()
    state, reward, done, success = worker.step(action)
    np.testing.assert_array_equal(state, trace.states[1])
    np.testing.assert_array_equal(simulator.return_value.step.call_args.args[0], action)
    assert (reward, done, success) == (0.0, False, False)
    worker.close()
    worker.close()
    simulator.return_value.close.assert_called_once_with()


@pytest.mark.parametrize("stage", ["reset", "xml", "state", "verify"])
def test_worker_reset_failure(dataset, simulator, runtime, trace, stage):
    worker, _ = runtime
    failed = simulator.return_value
    recovered = _simulator(trace)
    simulator.side_effect = [failed, recovered]
    if stage == "verify":
        failed.sim.get_state.side_effect = [trace.states[1]]
        error = AssertionError
    else:
        method = {
            "reset": failed.reset,
            "xml": failed.reset_from_xml_string,
            "state": failed.sim.set_state_from_flattened,
        }[stage]
        method.side_effect = ValueError("restore failed")
        error = ValueError
    if stage == "state":
        failed.close.side_effect = RuntimeError("close failed")

    with pytest.raises(error):
        worker.reset(str(dataset))
    failed.close.assert_called_once_with()
    with pytest.raises(RuntimeError, match="call reset before step"):
        worker.step(np.zeros(7))
    failed.step.assert_not_called()
    np.testing.assert_array_equal(worker.reset(str(dataset)), trace.states[0])
    np.testing.assert_array_equal(worker.step(np.zeros(7))[0], trace.states[1])
    worker.close()
    failed.close.assert_called_once_with()
    recovered.close.assert_called_once_with()


def test_native_step_error(dataset, simulator):
    env = simulator.return_value
    env.step.side_effect = ValueError("step failed")
    env.close.side_effect = RuntimeError("close failed")
    with pytest.raises(ValueError, match="step failed"):
        run(dataset, "native")
    env.close.assert_called_once_with()


@pytest.mark.parametrize("fail_step", [False, True])
def test_worker_driver_cleanup(dataset, simulator, runtime, trace, fail_step):
    _, ray = runtime
    native, remote = simulator.return_value, _simulator(trace)
    # Start the worker before the driver's first robosuite import.
    simulator.side_effect = [remote, native]
    if fail_step:
        remote.step.side_effect = ValueError("step failed")
        remote.close.side_effect = RuntimeError("close failed")
        ray.shutdown.side_effect = RuntimeError("shutdown failed")
        with pytest.raises(ValueError, match="step failed"):
            run(dataset, "worker")
    else:
        assert run(dataset, "worker")["reward_done_success"] == "exact"
    assert native.step.call_count == 2
    native.close.assert_called_once_with()
    remote.close.assert_called_once_with()
    ray.shutdown.assert_called_once_with()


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
