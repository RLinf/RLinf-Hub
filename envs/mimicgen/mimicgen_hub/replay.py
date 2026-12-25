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

"""Compare native MimicGen replay with an RLinf worker and recorded data."""

import json
import sys
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from .stack import (
    STATE_WIDTH,
    Demo,
    StepResult,
    Trace,
    check_array,
    cleanup,
    collect_trace,
    load_demo,
    replay,
)


def summarize(demo: Demo, native: Trace, worker: Trace | None = None) -> dict:
    """Report dataset drift separately from native versus worker parity."""
    steps = len(demo.actions)
    for label, trace in (("native", native), ("worker", worker)):
        if trace is None:
            continue
        check_array(f"{label} states", trace.states, (steps + 1, STATE_WIDTH))
        check_array(f"{label} rewards", trace.rewards, (steps,))
        for name, flags in (("done", trace.done), ("success", trace.success)):
            if flags.shape != (steps,) or flags.dtype != np.bool_:
                raise ValueError(
                    f"expected {label} {name} boolean flags of shape {(steps,)}, "
                    f"got shape {flags.shape} and dtype {flags.dtype}"
                )
    successes = np.flatnonzero(native.success)
    if not len(successes):
        raise AssertionError("Stack_D0 never succeeded during native replay")
    result = {
        "steps": steps,
        "native_recorded_max_abs": float(
            np.abs(native.states[:-1] - demo.states).max()
        ),
        "recorded_success_mismatches": int(
            np.count_nonzero(native.success != (demo.rewards == 1))
        ),
        "first_success_step_zero_based": int(successes[0]),
        "success_steps": len(successes),
        "final_success": bool(native.success[-1]),
    }
    if worker is not None:
        np.testing.assert_allclose(worker.states, native.states, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(worker.rewards, native.rewards)
        np.testing.assert_array_equal(worker.done, native.done)
        np.testing.assert_array_equal(worker.success, native.success)
        result["native_worker_max_abs"] = float(
            np.abs(worker.states - native.states).max()
        )
        result["reward_done_success"] = "exact"
    return result


def run(dataset: Path, mode: str) -> dict:
    """Replay locally and optionally compare a fresh one-node CPU worker."""
    if mode not in ("native", "worker"):
        raise ValueError(f"expected mode=native or mode=worker, got {mode}")
    demo = load_demo(dataset)
    if mode == "native":
        return summarize(demo, replay(demo))

    import ray
    from rlinf.scheduler import Cluster, NodePlacementStrategy

    from .worker import StackWorker

    # Start Ray before robosuite changes MUJOCO_GL in this process.
    with cleanup(ray.shutdown):
        workers = StackWorker.create_group().launch(
            Cluster(num_nodes=1),
            name="mimicgen_stack_replay",
            placement_strategy=NodePlacementStrategy([0]),
        )
        with cleanup(lambda: workers.close().wait()):
            [initial] = workers.reset(str(dataset.resolve())).wait()
            native = replay(demo)

            def step(action: np.ndarray) -> StepResult:
                [result] = workers.step(action).wait()
                return result

            worker = collect_trace(initial, demo.actions, step)
            return summarize(demo, native, worker)


@hydra.main(version_base="1.3", config_path="../configs", config_name="stack")
def main(cfg: DictConfig) -> None:
    """Print a JSON summary for the selected replay mode."""
    sys.stdout.write(json.dumps(run(Path(cfg.dataset), cfg.mode)) + "\n")


if __name__ == "__main__":
    main()
