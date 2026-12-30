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

"""Restore a TwoArmThreading demonstration using the publisher's playback code."""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

Demo = tuple[dict, dict, np.ndarray, np.ndarray]
Step = tuple[np.ndarray, float, bool, bool]


@contextmanager
def closing_replay(close: Callable[[], None]) -> Iterator[None]:
    """Preserve the replay exception when cleanup also fails."""
    try:
        yield
    except BaseException as error:
        try:
            close()
        except Exception as cleanup_error:  # noqa: BLE001 -- preserve the primary failure
            error.add_note(f"Cleanup also failed: {cleanup_error!r}")
        raise
    else:
        close()


def validate_recording(states: np.ndarray, steps: int) -> None:
    """Check that each action has a finite pre-action state."""
    if not steps or states.shape != (steps, 63):
        raise ValueError(
            f"Expected nonempty recorded states of shape {(steps, 63)}, got {states.shape}"
        )
    if not np.isfinite(states).all():
        raise ValueError("Recording contains non-finite states")


def read_demo(path: Path, name: str) -> Demo:
    """Read the simulator settings, initial state, actions and reference states."""
    import h5py

    with h5py.File(path, "r") as source:
        data = source["data"]
        meta = json.loads(data.attrs["env_args"])
        kwargs = meta["env_kwargs"]
        if meta["env_name"] != "TwoArmThreading" or kwargs.get("robots") != [
            "Panda",
            "Panda",
        ]:
            raise ValueError(
                "Expected TwoArmThreading with two Panda robots, "
                f"got {meta['env_name']!r} with {kwargs.get('robots')!r}"
            )
        demo = data[name]
        actions = demo["actions"][:]
        states = demo["states"][:]
        if actions.ndim != 2 or actions.shape[1] != 14 or not len(actions):
            raise ValueError(
                f"Expected nonempty [steps, 14] actions, got {actions.shape}"
            )
        validate_recording(states, len(actions))
        if not np.isfinite(actions).all():
            raise ValueError("Demonstration contains non-finite actions")
        initial = {
            "model": demo.attrs["model_file"],
            "states": states[0],
            "ep_meta": demo.attrs.get("ep_meta"),
        }
    kwargs.pop("env_lang", None)
    kwargs.update(
        env_name=meta["env_name"],
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    return kwargs, initial, actions, states


class Episode:
    """Manage a native TwoArmThreading simulator across resets."""

    def __init__(self) -> None:
        self.env = None

    def reset(self, kwargs: dict, initial: dict) -> np.ndarray:
        """Restore the recorded XML and first state in a new simulator."""
        import dexmimicgen  # noqa: F401 -- registers TwoArmThreading
        import robosuite
        from scripts.playback_datasets import reset_to

        self.close()
        self.env = robosuite.make(**kwargs)
        try:
            reset_to(self.env, initial)
            return self.env.sim.get_state().flatten()
        except BaseException:
            with closing_replay(self.close):
                raise

    def step(self, action: np.ndarray) -> Step:
        """Return the post-action state, reward, done flag and task success."""
        if self.env is None:
            raise RuntimeError("Call reset before step")
        if np.shape(action) != (14,):
            raise ValueError(
                f"Expected a 14-element action, got shape {np.shape(action)}"
            )
        if not np.isfinite(action).all():
            raise ValueError(
                f"Non-finite action at indices {np.flatnonzero(~np.isfinite(action)).tolist()}"
            )
        _, reward, done, _ = self.env.step(action)
        return (
            self.env.sim.get_state().flatten(),
            float(reward),
            bool(done),
            bool(self.env._check_success()),
        )

    def close(self) -> None:
        """Release the active simulator once."""
        env, self.env = self.env, None
        if env is not None:
            env.close()
