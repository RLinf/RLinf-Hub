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

"""In-memory RM_API2 stand-in. No dynamics, collisions or real travel limits."""

import enum
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

rm_thread_mode_e = enum.Enum("rm_thread_mode_e", "RM_SINGLE_MODE_E")
rm_robot_arm_model_e = enum.Enum("rm_robot_arm_model_e", "RM_MODEL_RM_65_E")
rm_force_type_e = enum.Enum("rm_force_type_e", "RM_MODEL_RM_B_E")


class Algo:
    """Forward kinematics from the nominal modified DH parameters of RM_API2 1.1.7."""

    def __init__(self, *_: object) -> None:
        pass

    @staticmethod
    def rm_algo_forward_kinematics(joints, flag):
        """Return XYZ in metres and quaternion WXYZ for joint angles in degrees."""
        if flag != 0:
            raise ValueError("The mock only supports quaternion output")
        theta = np.deg2rad(np.asarray(joints) + [0, 90, 90, 0, 0, 0])
        a = (0, 0, 0.256, 0, 0, 0)
        d = (0.2405, 0, 0, 0.210, 0, 0.144)
        cos_alpha = (1, 0, 1, 0, 0, 0)
        sin_alpha = (0, 1, 0, 1, -1, 1)
        transform = np.eye(4)
        for c, s, x, z, ca, sa in zip(
            np.cos(theta), np.sin(theta), a, d, cos_alpha, sin_alpha, strict=True
        ):
            transform = transform @ [
                [c, -s, 0, x],
                [ca * s, ca * c, -sa, -z * sa],
                [sa * s, sa * c, ca, z * ca],
                [0, 0, 0, 1],
            ]
        rotation = transform[:3, :3]
        quat = Rotation.from_matrix(rotation).as_quat()
        # The SDK chooses positive w for a positive trace.
        if np.trace(rotation) > 0 and quat[3] < 0:
            quat *= -1
        return np.concatenate((transform[:3, 3], quat[[3, 0, 1, 2]])).tolist()


class RoboticArm:
    """Echo joint targets in memory, starting from all-zero joint angles."""

    arm_dof = 6

    def __init__(self, *_: object) -> None:
        self.joints = [0.0] * 6

    def rm_create_robot_arm(self, address: str, port: int) -> SimpleNamespace:
        return SimpleNamespace(id=1)

    def rm_get_robot_info(self) -> tuple[int, dict]:
        return 0, {"arm_model": "RM_65", "arm_dof": 6}

    def rm_get_current_arm_state(self) -> tuple[int, dict]:
        pose = Algo.rm_algo_forward_kinematics(self.joints, 0)
        rpy = Rotation.from_quat(pose[4:] + [pose[3]]).as_euler("xyz")
        return 0, {
            "joint": list(self.joints),
            "pose": pose[:3] + rpy.tolist(),
            "err": {"err_len": 0, "err": []},
        }

    def rm_get_joint_min_pos(self) -> tuple[int, list]:
        return 0, [-360.0] * 6

    def rm_get_joint_max_pos(self) -> tuple[int, list]:
        return 0, [360.0] * 6

    def rm_movej(self, joint: list, **_: int) -> int:
        self.joints = list(joint)
        return 0

    def rm_set_arm_stop(self) -> int:
        return 0

    def rm_clear_system_err(self) -> int:
        return 0

    def rm_delete_robot_arm(self) -> int:
        return 0
