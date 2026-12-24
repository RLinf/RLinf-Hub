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

"""Restore and replay demo_0 from the public MimicGen Stack source dataset."""

import json
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True)
class Demo:
    """Recorded actions, pre-action states and sparse rewards for one Panda."""

    controller: dict
    model_xml: str
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray


@dataclass(frozen=True)
class Trace:
    """Simulator state before the first action and after every action."""

    states: np.ndarray
    rewards: np.ndarray
    done: np.ndarray
    success: np.ndarray


def load_demo(dataset: Path) -> Demo:
    """Read the fixed 20 Hz OSC_POSE episode without loading images."""
    with h5py.File(dataset, "r") as source:
        data = source["data"]
        metadata = json.loads(data.attrs["env_args"])
        kwargs = metadata["env_kwargs"]
        controller = kwargs["controller_configs"]
        if (
            metadata["env_name"] != "Stack_D0"
            or metadata["env_version"] != "1.4.1"
            or kwargs["robots"] != ["Panda"]
            or kwargs["control_freq"] != 20
            or kwargs["reward_shaping"] is not False
            or controller["type"] != "OSC_POSE"
            or controller["control_delta"] is not True
        ):
            raise ValueError(
                "expected robosuite 1.4.1 Stack_D0 with one Panda, sparse rewards and delta OSC_POSE at 20 Hz"
            )
        group = data["demo_0"]
        xml = group.attrs["model_file"]
        steps = int(group.attrs["num_samples"])
        if steps <= 0 or not xml:
            raise ValueError("demo_0 requires recorded actions and a model XML")
        arrays = []
        for name, shape in (
            ("states", (steps, 45)),
            ("actions", (steps, 7)),
            ("rewards", (steps,)),
        ):
            array = group[name][:]
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(
                    f"expected finite {name} of shape {shape}, got {array.shape}"
                )
            arrays.append(array)
    states, actions, rewards = arrays
    if np.max(np.abs(actions)) > 1 or not np.isin(rewards, [0, 1]).all():
        raise ValueError("expected actions in [-1, 1] and binary sparse rewards")
    return Demo(controller, xml, states, actions, rewards)


def replay(demo: Demo) -> Trace:
    """Apply every action once, with a single reset to the recorded start."""
    from mimicgen.envs.robosuite.stack import Stack_D0

    with closing(
        Stack_D0(
            robots=["Panda"],
            controller_configs=demo.controller,
            control_freq=20,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            reward_shaping=False,
            ignore_done=True,
        )
    ) as env:
        env.reset()
        env.reset_from_xml_string(env.edit_model_xml(demo.model_xml))
        env.sim.reset()
        env.sim.set_state_from_flattened(demo.states[0])
        env.sim.forward()
        states = [env.sim.get_state().flatten()]
        # MuJoCo renormalizes quaternions in forward().
        np.testing.assert_allclose(states[0], demo.states[0], atol=1e-12, rtol=0)
        rewards, done, success = [], [], []
        for action in demo.actions:
            _, reward, ended, _ = env.step(action.copy())
            states.append(env.sim.get_state().flatten())
            rewards.append(reward)
            done.append(ended)
            success.append(env._check_success())
    return Trace(
        np.stack(states), np.asarray(rewards), np.asarray(done), np.asarray(success)
    )
