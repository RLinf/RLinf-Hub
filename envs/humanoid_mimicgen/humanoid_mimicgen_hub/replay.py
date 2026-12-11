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

"""Check CPU worker parity for the published LMPushButton recorded-action episode."""

import json
from pathlib import Path

import hydra
import numpy as np
import ray
from omegaconf import DictConfig
from rlinf.scheduler import Cluster, NodePlacementStrategy, Worker

PLAYBACK_FIELDS = [
    "wbc_version",
    "wbc_model_path",
    "wbc_policy_class",
    "control_frequency",
    "enable_waist",
    "robot",
    "task_name",
    "data_collection_frequency",
]


class Episode:
    def __init__(self, dataset: Path):
        from humanoidmimicgen.dataset_playback import (
            ActionEnv,
            PlaybackConfig,
            get_task_success,
            load_playback_dataset,
        )
        from humanoidmimicgen.wbc_runtime import get_env

        self.get_task_success = get_task_success
        seeds, frames, metadata = load_playback_dataset(
            dataset, 1, action_source="recorded"
        )
        config = PlaybackConfig.from_dict(metadata, allowed_keys=PLAYBACK_FIELDS)
        if config.robot != "G1" or config.task_name != "LMPushButton":
            raise ValueError(
                f"Expected G1 LMPushButton, got {config.robot} {config.task_name}"
            )
        prefix = "data/demo_1/"
        self.states = frames[prefix + "states"]
        self.actions = frames[prefix + "wbc_goal"]
        self.env = ActionEnv(
            get_env(config, onscreen=False, offscreen=False),
            None,
            default_base_height=config.controller_initial_base_height,
        )
        reset = {"states": self.states[0]}
        if prefix + "model_file" in frames:
            reset["model_file"] = frames[prefix + "model_file"]
        try:
            self.env.reset(seed=seeds[0])
            self.env.reset_to(reset)
        except Exception:
            self.env.close()
            raise

    def state(self):
        return self.env.base_env.sim.get_state().flatten()

    def step(self, action):
        _, reward, terminated, truncated, _ = self.env.step_recorded(action)
        return (
            self.state(),
            float(reward),
            bool(terminated),
            bool(truncated),
            self.get_task_success(self.env),
        )

    def close(self):
        self.env.close()


class PushButtonWorker(Worker):
    def __init__(self, dataset: str):
        super().__init__()
        self.episode = Episode(Path(dataset))

    def initial_state(self):
        return self.episode.state()

    def step(self, action):
        return self.episode.step(action)

    def close(self):
        self.episode.close()


def compare_episode(dataset: Path) -> None:
    worker = None
    native = None
    try:
        worker = PushButtonWorker.create_group(str(dataset.resolve())).launch(
            Cluster(num_nodes=1),
            name="hmg_pushbutton_replay",
            placement_strategy=NodePlacementStrategy([0]),
        )
        native = Episode(dataset)
        [initial] = worker.initial_state().wait()
        np.testing.assert_array_equal(initial, native.state())
        successes = []
        recorded_max = 0.0
        worker_max = 0.0
        recorded_first_over_1e_5 = None
        steps = min(len(native.actions), len(native.states) - 1)
        for index in range(steps):
            action = native.actions[index]
            expected_state, *expected = native.step(action)
            [(state, *actual)] = worker.step(action).wait()
            np.testing.assert_allclose(
                state,
                expected_state,
                rtol=0,
                atol=1e-10,
                equal_nan=False,
                err_msg=f"Worker state mismatch at step {index}",
            )
            worker_max = max(worker_max, float(np.max(np.abs(state - expected_state))))
            recorded_error = float(
                np.max(np.abs(expected_state - native.states[index + 1]))
            )
            recorded_max = max(recorded_max, recorded_error)
            if recorded_error > 1e-5 and recorded_first_over_1e_5 is None:
                recorded_first_over_1e_5 = index
            if actual != expected:
                raise AssertionError(
                    f"Worker reward or flags differ at step {index}: "
                    f"got {actual}, expected {expected}"
                )
            if actual[-1]:
                successes.append(index)
        if not successes:
            raise AssertionError("Task never succeeded in either replay")
        print(
            json.dumps(
                {
                    "steps": steps,
                    "native_worker_max_abs": worker_max,
                    "native_recorded_max_abs": recorded_max,
                    "native_recorded_first_over_1e_5": recorded_first_over_1e_5,
                    "reward_terminated_truncated_success": "exact",
                    "first_success_step_zero_based": successes[0],
                    "success_steps": len(successes),
                    "final_success": successes[-1] == steps - 1,
                }
            )
        )
    finally:
        try:
            if native is not None:
                native.close()
            if worker is not None:
                worker.close().wait()
        finally:
            ray.shutdown()


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="pushbutton_replay"
)
def main(cfg: DictConfig) -> None:
    """Compare one G1 recorded-action episode using a local RLinf worker."""
    compare_episode(Path(cfg.dataset))


if __name__ == "__main__":
    main()
