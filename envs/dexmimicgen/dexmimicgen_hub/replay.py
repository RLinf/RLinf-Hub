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

"""Replay recorded actions in lockstep and report native-to-recording drift."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

import hydra
import numpy as np
from omegaconf import DictConfig

from .episode import Demo, Episode, closing_replay, read_demo, validate_recording

if TYPE_CHECKING:
    from rlinf.scheduler.worker.worker_group import WorkerGroup

    from .worker import ThreadingWorker


def compare(
    native: Episode,
    worker: "WorkerGroup[ThreadingWorker]",
    demo: Demo,
    *,
    check_recording: bool = False,
) -> dict:
    """Compare native and worker results and measure pre-action recording drift."""
    kwargs, initial, actions, recorded = demo
    validate_recording(recorded, len(actions))
    state = native.reset(kwargs, initial)
    [remote] = worker.reset(kwargs, initial).wait()
    if state.shape != recorded[0].shape or not np.isfinite(state).all():
        raise ValueError(
            f"Expected finite state of shape {recorded[0].shape} after reset, "
            f"got shape {state.shape}, finite={np.isfinite(state).all()}"
        )
    np.testing.assert_array_equal(state, remote, strict=True)
    first_success = None
    drift = 0.0
    peak = None
    for step, (action, reference) in enumerate(zip(actions, recorded, strict=True), 1):
        if check_recording:
            np.testing.assert_array_equal(
                state,
                reference,
                err_msg=f"Recording differs before action {step}",
                strict=True,
            )
        difference = np.abs(state - reference)
        index = int(difference.argmax())
        if difference[index] > drift:
            drift = float(difference[index])
            peak = {"actions_completed": step - 1, "state_index": index}
        state, reward, done, success = native.step(action)
        [(remote, remote_reward, remote_done, remote_success)] = worker.step(
            action
        ).wait()
        if state.shape != reference.shape:
            raise ValueError(
                f"Expected state shape {reference.shape} at action {step}, got {state.shape}"
            )
        if not np.isfinite(state).all() or not np.isfinite(reward):
            raise ValueError(
                f"Non-finite result at action {step}: reward={reward}, finite state={np.isfinite(state).all()}"
            )
        np.testing.assert_array_equal(remote, state, strict=True)
        if (remote_reward, remote_done, remote_success) != (reward, done, success):
            raise AssertionError(
                f"Reward, done and success at action {step}: expected "
                f"{(reward, done, success)}, got {(remote_reward, remote_done, remote_success)}"
            )
        if success and first_success is None:
            first_success = step
    if first_success is None:
        raise AssertionError("TwoArmThreading never succeeded during replay")
    return {
        "steps": len(actions),
        "first_success_action": first_success,
        "final_success": success,
        "final_reward": reward,
        "native_recorded_max_abs": drift,
        "native_recorded_peak": peak,
        "native_worker_max_abs": 0.0,
    }


def run(dataset: Path, demo_name: str, *, check_recording: bool = False) -> dict:
    """Replay a public demonstration in a local worker and native simulator."""
    import ray
    from rlinf.scheduler import Cluster, NodePlacementStrategy

    from .worker import ThreadingWorker

    demo = read_demo(dataset, demo_name)
    with ExitStack() as stack:
        stack.enter_context(closing_replay(ray.shutdown))
        worker = ThreadingWorker.create_group().launch(
            Cluster(num_nodes=1),
            name="dexmimicgen_threading",
            placement_strategy=NodePlacementStrategy([0]),
        )
        stack.enter_context(closing_replay(lambda: worker.close().wait()))
        native = Episode()
        stack.enter_context(closing_replay(native.close))
        return compare(native, worker, demo, check_recording=check_recording)


@hydra.main(version_base="1.3", config_path="../configs", config_name="threading")
def main(cfg: DictConfig) -> None:
    """Print the replay summary as JSON."""
    result = run(Path(cfg.dataset), cfg.demo, check_recording=cfg.check_recording)
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
