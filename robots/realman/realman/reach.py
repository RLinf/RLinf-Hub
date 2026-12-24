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

"""Flange kinematics and goal sampling for the fixed-start reach task."""

import numpy as np


def kinematics():
    """Return the SDK's offline RM65 forward kinematics (the stand-in under mocks)."""
    from .robot import vendor_sdk

    sdk = vendor_sdk()
    return sdk.Algo(
        sdk.rm_robot_arm_model_e.RM_MODEL_RM_65_E, sdk.rm_force_type_e.RM_MODEL_RM_B_E
    )


def flange_pose(fk, q: np.ndarray) -> np.ndarray:
    """Return XYZ in metres and quaternion XYZW for six joint angles in degrees."""
    p = np.array(fk.rm_algo_forward_kinematics(q.tolist(), 0))
    if (
        p.shape != (7,)
        or not np.isfinite(p).all()
        or not np.isclose(np.linalg.norm(p[3:]), 1, atol=1e-5)
    ):
        raise ValueError(f"Invalid forward kinematics: {p}")
    return p[[0, 1, 2, 4, 5, 6, 3]]


def sample_goal(
    fk,
    q: np.ndarray,
    start: np.ndarray,
    rng: np.random.Generator,
    joint_range_deg: float,
    tolerance_m: float,
) -> np.ndarray:
    """Sample the same mixture of reachable distance ranges as in training."""
    low, high = [(15, 60), (60, 105), (105, 135), (135, 155)][
        rng.choice(4, p=[0.45, 0.2, 0.15, 0.2])
    ]
    span = min(joint_range_deg, 21, high * 0.17)
    # A smaller joint box may not intersect the selected distance band.
    fallback = None
    for _ in range(512):
        goal = flange_pose(fk, q + rng.uniform(-span, span, 6))[:3]
        distance = np.linalg.norm(goal - start)
        if low <= 1000 * distance <= high:
            return goal
        if tolerance_m < distance <= 0.155:
            fallback = goal
    if fallback is not None:
        return fallback
    raise RuntimeError(
        f"No sampled goal beyond {tolerance_m} m within ±{joint_range_deg} deg"
    )


def error_frame(delta: np.ndarray) -> np.ndarray:
    """Visualize the three signed errors as bars at 10 mm per pixel."""
    frame = np.zeros((32, 32, 3), np.uint8)
    frame[:, 16] = 96
    for axis, error in enumerate(delta):
        y = 3 + axis * 10
        pixels = np.arange(1, 16)
        if error < 0:
            pixels = -pixels
        brightness = np.clip(abs(error) * 100 - np.arange(15), 0, 1)
        frame[y : y + 6, 16 + pixels, axis] = brightness * 255
    return frame
