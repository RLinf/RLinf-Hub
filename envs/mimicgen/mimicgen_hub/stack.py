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
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np


if TYPE_CHECKING:
    from mimicgen.envs.robosuite.stack import Stack_D0

STATE_WIDTH = 45
ACTION_WIDTH = 7
StepResult = tuple[np.ndarray, float, bool, bool]


def _close_after_error(close: Callable[[], object]) -> None:
    try:
        close()
    except Exception:
        logging.getLogger(__name__).exception("Cleanup also failed during replay")


@contextmanager
def cleanup(close: Callable[[], object]) -> Iterator[None]:
    """Report a cleanup failure without hiding the original replay error."""
    try:
        yield
    except BaseException:
        _close_after_error(close)
        raise
    else:
        close()


def check_array(name: str, array: np.ndarray, shape: tuple[int, ...]) -> None:
    """Check the shape and real, finite values at a replay boundary."""
    if array.shape != shape:
        raise ValueError(f"expected {name} of shape {shape}, got {array.shape}")
    if array.dtype.kind not in "fiu":
        raise ValueError(f"expected numeric {name}, got dtype {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError(f"expected finite values in {name}, found NaN or infinity")


def _check_actions(actions: np.ndarray) -> None:
    invalid = (actions < -1) | (actions > 1)
    if invalid.any():
        raise ValueError(f"expected actions in [-1, 1], got {actions[invalid][0]}")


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
        for section, key, expected in (
            (metadata, "env_name", "Stack_D0"),
            (metadata, "env_version", "1.4.1"),
            (kwargs, "robots", ["Panda"]),
            (kwargs, "control_freq", 20),
            (kwargs, "reward_shaping", False),
            (controller, "type", "OSC_POSE"),
            (controller, "control_delta", True),
        ):
            actual = section.get(key)
            if actual != expected or (
                type(expected) is bool and actual is not expected
            ):
                raise ValueError(
                    f"expected {key}={expected!r} for one Panda, got {actual!r}"
                )
        group = data["demo_0"]
        xml = group.attrs["model_file"]
        steps = int(group.attrs["num_samples"])
        if steps <= 0:
            raise ValueError(f"expected positive demo_0 num_samples, got {steps}")
        if not xml:
            raise ValueError("demo_0 model XML is empty")
        arrays = []
        for name, shape in (
            ("states", (steps, STATE_WIDTH)),
            ("actions", (steps, ACTION_WIDTH)),
            ("rewards", (steps,)),
        ):
            array = group[name][:]
            check_array(name, array, shape)
            arrays.append(array)
    states, actions, rewards = arrays
    _check_actions(actions)
    invalid = ~np.isin(rewards, [0, 1])
    if invalid.any():
        raise ValueError(f"expected binary sparse rewards, got {rewards[invalid][0]}")
    return Demo(controller, xml, states, actions, rewards)


class StackEpisode:
    """Keep one non-rendering simulator open across individual actions."""

    def __init__(self) -> None:
        self._env: Stack_D0 | None = None

    def reset(self, demo: Demo) -> np.ndarray:
        """Restore the episode XML and the first pre-action simulator state."""
        from mimicgen.envs.robosuite.stack import Stack_D0

        self.close()
        env = Stack_D0(
            robots=["Panda"],
            controller_configs=demo.controller,
            control_freq=20,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            reward_shaping=False,
            ignore_done=True,
        )
        try:
            env.reset()
            env.reset_from_xml_string(env.edit_model_xml(demo.model_xml))
            env.sim.reset()
            env.sim.set_state_from_flattened(demo.states[0])
            env.sim.forward()
            initial = env.sim.get_state().flatten()
            # MuJoCo renormalizes quaternions in forward().
            np.testing.assert_allclose(initial, demo.states[0], atol=1e-12, rtol=0)
        except BaseException:
            _close_after_error(env.close)
            raise
        self._env = env
        return initial

    def step(self, action: np.ndarray) -> StepResult:
        """Apply one 20 Hz delta OSC_POSE action and return the resulting state."""
        env = self._env
        if env is None:
            raise RuntimeError("call reset before step")
        check_array("action", action, (ACTION_WIDTH,))
        _check_actions(action)
        _, reward, ended, _ = env.step(action.copy())
        return env.sim.get_state().flatten(), reward, ended, env._check_success()

    def close(self) -> None:
        """Release the simulator once, even after multiple calls."""
        if self._env is not None:
            env, self._env = self._env, None
            env.close()


def collect_trace(
    initial: np.ndarray, actions: np.ndarray, step: Callable[[np.ndarray], StepResult]
) -> Trace:
    """Keep the initial state and one result per action in execution order."""
    states, rewards, done, success = [initial], [], [], []
    for action in actions:
        state, reward, ended, succeeded = step(action)
        states.append(state)
        rewards.append(reward)
        done.append(ended)
        success.append(succeeded)
    return Trace(
        np.stack(states), np.asarray(rewards), np.asarray(done), np.asarray(success)
    )


def replay(demo: Demo) -> Trace:
    """Replay the demonstration in the current process."""
    episode = StackEpisode()
    with cleanup(episode.close):
        return collect_trace(episode.reset(demo), demo.actions, episode.step)
