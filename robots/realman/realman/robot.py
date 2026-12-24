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

import ipaddress
import math
import os
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from rlinf.robotics.discovery import RobotConfig, RobotDiscovery
from rlinf.robotics.parts.arms.base import Arm, BaseArm
from rlinf.robotics.parts.base import FaultLevel, HealthStatus
from rlinf.robotics.parts.claims import DeviceClaim
from rlinf.robotics.robot import Robot
from rlinf.utils.logging import get_logger
from scipy.spatial.transform import Rotation


def mock_enabled() -> bool:
    # check_robot_parts sets the flag after importing extensions.
    flag = os.getenv("RLINF_ROBOT_MOCKS")
    if flag not in (None, "1"):
        raise ValueError("Set RLINF_ROBOT_MOCKS=1 for mocks or unset it for hardware")
    return flag == "1"


def vendor_sdk() -> Any:
    """Select the SDK locally without replacing other users' imports."""
    if mock_enabled():
        from . import mock

        return mock
    from Robotic_Arm import rm_robot_interface

    return rm_robot_interface


def _client() -> Any:
    sdk = vendor_sdk()
    return sdk.RoboticArm(sdk.rm_thread_mode_e.RM_SINGLE_MODE_E)


def _ok(status: Any) -> bool:
    # RM_API2 reports integer status codes. False is not a valid acknowledgement.
    return type(status) is int and status == 0


def _six(values, label: str) -> np.ndarray:
    data = np.asarray(values)
    if (
        data.shape != (6,)
        or data.dtype.kind not in "fiu"
        or not np.isfinite(data).all()
    ):
        raise ValueError(f"Expected six finite {label}, got {values!r}")
    return data.astype(np.float64, copy=False)


@dataclass
class RM65State:
    # Canonical names, read directly by BaseArm helpers such as wait_until_still.
    arm_joint_position: np.ndarray
    tcp_pose: np.ndarray

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return joint angles and the active tool pose."""
        return {
            "arm_joint_position": self.arm_joint_position,
            "tcp_pose": self.tcp_pose,
        }


@dataclass
class RM65Config(RobotConfig):
    """Controller settings for a single RealMan arm."""

    enable_fault_recovery: bool = False
    """Keep disabled. A controller fault can be a collision stop."""

    address: str = ""
    """Controller IPv4 address."""

    port: int = 8080
    """Controller TCP port."""

    allow_motion: bool = False
    """Accept joint targets. The arm is read-only otherwise."""

    max_step_deg: float = 1.0
    """Largest joint change per command, relative to measured feedback."""

    speed_percent: int = 5
    """MoveJ speed as a percentage of the controller maximum."""

    settle_window_s: float = 0.2
    """Time every joint must rest at the target before a move counts as done."""


@Arm.register("rm_api2", "realman_rm65")
class RM65Arm(BaseArm):
    """Six-axis RM65 backend with no attached-device dependencies."""

    SDK = "Robotic_Arm.rm_robot_interface"
    STATE_FIELDS = ("arm_joint_position", "tcp_pose")

    # Never clear controller faults automatically. A fault may be a collision stop.
    enable_fault_recovery = False

    # Blocking MoveJ returns while the joints are still 0.05-0.15 deg short and
    # moving (measured on an RM65-BI). A move counts as done only when every
    # joint is within ARRIVAL_TOLERANCE_DEG of its target and has stopped.
    ARRIVAL_TOLERANCE_DEG = 0.01
    STILL_TOLERANCE_DEG = 0.005
    SETTLE_SPAN_DEG = 0.01
    ARRIVAL_TIMEOUT_S = 3.0
    ARRIVAL_POLL_S = 0.02

    def __init__(
        self,
        address: str,
        port: int = RM65Config.port,
        *,
        allow_motion: bool = RM65Config.allow_motion,
        max_step_deg: float = RM65Config.max_step_deg,
        speed_percent: int = RM65Config.speed_percent,
        settle_window_s: float = RM65Config.settle_window_s,
    ) -> None:
        """Validate settings without importing the SDK or opening the controller."""
        if not isinstance(address, str):
            raise TypeError(f"Expected an IPv4 address string, got {address!r}")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(f"Expected port in 1..65535, got {port!r}")
        try:
            ip = ipaddress.IPv4Address(address)
        except ValueError:
            raise ValueError(
                f"Expected an RM65 controller IPv4 address, got {address!r}"
            ) from None
        # A string such as "false" would otherwise enable motion.
        if type(allow_motion) is not bool:
            raise TypeError(f"allow_motion must be a boolean, got {allow_motion!r}")
        self._mock = mock_enabled()
        max_step, min_window = (360, 0) if self._mock else (1, 0.2)
        if type(max_step_deg) not in (float, int) or not 0 < max_step_deg <= max_step:
            raise ValueError(
                f"Expected max_step_deg in (0, {max_step}], got {max_step_deg!r}"
            )
        if type(speed_percent) is not int or not 1 <= speed_percent <= 5:
            raise ValueError(f"Expected speed_percent in 1..5, got {speed_percent!r}")
        if (
            type(settle_window_s) not in (float, int)
            or not min_window <= settle_window_s <= 1
        ):
            raise ValueError(
                f"Expected settle_window_s in [{min_window}, 1], got {settle_window_s!r}"
            )
        self._observed_deg: np.ndarray | None = None
        self._allow_motion = allow_motion
        self._motion_blocked = False
        self._stop_pending = False
        self._claim: DeviceClaim | None = None
        self.address = str(ip)
        self.port = port
        self.max_step_deg = float(max_step_deg)
        self.speed_percent = speed_percent
        # The default 0.2 s window spans 11 readings at the polling interval.
        self.settle_samples = 1 + math.ceil(settle_window_s / self.ARRIVAL_POLL_S)

    def _open(self) -> Any:
        if self._mock:
            # Each in-memory controller owns its state, even at the same address.
            from .mock import RoboticArm

            return self._connect(RoboticArm())
        # One controller may expose several ports, so claim the address only.
        self._claim = DeviceClaim(f"rm_api2:{self.address}", type(self).__name__)
        self._claim.acquire()
        try:
            return self._connect(_client())
        except BaseException:
            self._claim.release()
            raise

    def _connect(self, client: Any) -> Any:
        if client.rm_create_robot_arm(self.address, self.port).id < 0:
            raise ConnectionError("RM65 connection failed")
        try:
            status, info = client.rm_get_robot_info()
            if not _ok(status):
                raise RuntimeError(f"RM65 identity read failed ({status})")
            family, dof = info.get("arm_model"), info.get("arm_dof")
            if family != "RM_65" or dof != 6 or client.arm_dof != 6:
                raise ValueError(
                    f"Expected RM_65 with six axes, got {family!r}, "
                    f"reported axes={dof}, SDK axes={client.arm_dof}"
                )
        except BaseException:
            try:
                self._delete(client)
            except (OSError, RuntimeError, ValueError):
                get_logger().exception("Could not close the rejected RM65 connection")
            raise
        return client

    @staticmethod
    def _delete(device: Any) -> None:
        status = device.rm_delete_robot_arm()
        if not _ok(status):
            raise RuntimeError(f"RM65 disconnect failed ({status})")

    def _stop(self, device: Any) -> bool:
        try:
            self._stop_pending = not _ok(device.rm_set_arm_stop())
        except (OSError, RuntimeError, ValueError):
            self._stop_pending = True
        return not self._stop_pending

    def _release(self, device: Any) -> None:
        self._observed_deg = None
        # Never stop another client's trajectory on a read-only or idle close.
        try:
            if self._stop_pending and not self._stop(device):
                raise RuntimeError("RM65 stop request failed on disconnect")
        finally:
            self._stop_pending = False
            try:
                self._delete(device)
            finally:
                if self._claim is not None:
                    self._claim.release()

    def _sample(self) -> tuple[np.ndarray, np.ndarray]:
        """Keep SDK degrees intact for the final checks before MoveJ."""
        if self._device is None:
            raise ConnectionError("RM65 is disconnected")
        status, sample = self._device.rm_get_current_arm_state()
        if not _ok(status):
            raise RuntimeError(f"RM65 state read failed ({status})")
        try:
            error = sample["err"]
            codes, count = error["err"], error["err_len"]
        except (KeyError, TypeError):
            raise RuntimeError("RM65 controller error status missing") from None
        if (
            not isinstance(codes, (list, tuple))
            or type(count) is not int
            or count != len(codes)
        ):
            raise RuntimeError(f"Invalid RM65 error status: {error!r}")
        # Some RM65 controllers report a single "0" for healthy state.
        if any(str(code) != "0" for code in codes):
            raise RuntimeError(f"RM65 controller error {codes}")
        return _six(sample.get("joint"), "joint angles"), _six(
            sample.get("pose"), "TCP pose components"
        )

    def get_state(self) -> RM65State:
        """Return one checked sample in the RLinf observation format."""
        joints, pose = self._sample()
        self._observed_deg = joints.copy()
        # RM_API2 reports metres and roll/pitch/yaw in radians.
        xyzw = Rotation.from_euler("xyz", pose[3:]).as_quat()
        tcp = np.concatenate((pose[:3], xyzw)).astype(np.float32)
        return RM65State(np.deg2rad(joints).astype(np.float32), tcp)

    def is_robot_up(self) -> bool:
        """Report a connected, fault-free controller that accepts commands."""
        if self._device is None or self._motion_blocked:
            return False
        try:
            self._sample()
        except (OSError, RuntimeError, ValueError):
            return False
        return True

    def configure_fault_recovery(
        self, config=None, *, enable_fault_recovery=None, **kwargs
    ) -> None:
        """Never automatically clear a possible collision stop."""
        if enable_fault_recovery or (
            config is not None and config.enable_fault_recovery
        ):
            raise ValueError("RM65 requires enable_fault_recovery=False")
        super().configure_fault_recovery(config, enable_fault_recovery=False, **kwargs)

    def diagnose(self) -> HealthStatus:
        if self._motion_blocked and not self._stop_pending:
            return HealthStatus(
                healthy=False,
                level=FaultLevel.UNRECOVERABLE_FAULT,
                error_message="RM65 motion failed. Inspect the arm before rebuilding.",
            )
        return super().diagnose()

    def clear_errors(self) -> bool:
        """Clear controller system errors. A failed move stays latched."""
        if self._device is None:
            raise ConnectionError("RM65 is disconnected")
        if not self._allow_motion:
            raise NotImplementedError("Read-only RM65 backend")
        status = self._device.rm_clear_system_err()
        if not _ok(status):
            raise RuntimeError(f"RM65 error clear failed ({status})")
        return True

    @property
    def observation_features(self) -> dict:
        """Describe the joint vector and TCP pose."""
        return {
            "arm_joint_position": {"shape": (6,), "dtype": "float32"},
            "tcp_pose": {"shape": (7,), "dtype": "float32"},
        }

    @property
    def action_features(self) -> dict:
        """Expose absolute joint angles only for motion-enabled arms."""
        if not self._allow_motion:
            return {}
        return {"joint_position": {"shape": (6,), "dtype": "float32"}}

    def _limits(self) -> tuple[np.ndarray, np.ndarray]:
        bounds = []
        for read in (
            self._device.rm_get_joint_min_pos,
            self._device.rm_get_joint_max_pos,
        ):
            status, values = read()
            if not _ok(status):
                raise RuntimeError(f"Cannot read RM65 travel limits ({status})")
            bounds.append(_six(values, "RM65 travel limits"))
        return bounds[0], bounds[1]

    def send_action(self, action: dict) -> dict:
        """Send one bounded, blocking absolute joint target in radians."""
        if not self._allow_motion:
            raise NotImplementedError("Read-only RM65 backend")
        if self._motion_blocked:
            raise RuntimeError(
                "Previous motion unresolved. Inspect the robot before rebuilding."
            )
        if self._device is None:
            raise ConnectionError("RM65 is disconnected")
        if set(action) != {"joint_position"}:
            raise KeyError(f"Expected only joint_position, got {list(action)}")
        degrees = self.validate_target(action["joint_position"])
        # Single-thread SDK mode uses a timeout in seconds. Never retry a move.
        self._motion_blocked = True
        try:
            self._stop_pending = True
            status = self._device.rm_movej(
                degrees.tolist(), v=self.speed_percent, r=0, connect=0, block=10
            )
            if not _ok(status):
                raise RuntimeError(f"RM65 move failed ({status})")
            self._await_arrival(degrees)
            self._observed_deg = None
            self._stop_pending = False
        except BaseException as exc:
            # A lost reply or failed arrival check leaves the physical state unknown.
            try:
                stopped = self._stop(self._device)
            finally:
                # Ray may terminate the owner as soon as an exception escapes.
                try:
                    self.disconnect()
                except (OSError, RuntimeError, ValueError):
                    get_logger().exception("RM65 teardown failed after motion error")
            message = f"stop request {'accepted' if stopped else 'failed'}. Check physical state."
            if not isinstance(exc, RuntimeError):
                get_logger().error(message)
                raise
            raise RuntimeError(f"{exc}; {message}") from exc
        self._motion_blocked = False
        return {"joint_position": np.deg2rad(degrees)}

    def _await_arrival(self, degrees: np.ndarray) -> None:
        """Poll until the joints rest at the target, or raise and stay latched."""
        target = np.asarray(degrees, dtype=np.float64)
        deadline = time.monotonic() + self.ARRIVAL_TIMEOUT_S
        window = deque(maxlen=self.settle_samples)
        while True:
            current, _ = self._sample()
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "RM65 did not settle at the target. Check physical state."
                )
            # Two identical samples can precede the final part of a small move.
            if np.max(np.abs(current - target)) > self.ARRIVAL_TOLERANCE_DEG:
                window.clear()
            else:
                window.append(current)
                if (
                    len(window) == self.settle_samples
                    and np.max(np.ptp(window, axis=0)) <= self.SETTLE_SPAN_DEG
                    and (
                        len(window) == 1
                        or np.max(np.abs(current - window[-2]))
                        <= self.STILL_TOLERANCE_DEG
                    )
                ):
                    return
            time.sleep(self.ARRIVAL_POLL_S)

    def validate_target(self, joint_position: np.ndarray) -> np.ndarray:
        """Read limits and state, then return a checked SDK target without moving."""
        if self._device is None:
            raise ConnectionError("RM65 is disconnected")
        target = _six(joint_position, "joint targets in radians")
        lower, upper = self._limits()
        current, _ = self._sample()
        if (
            self._observed_deg is not None
            and np.max(np.abs(current - self._observed_deg)) > 0.02
        ):
            raise RuntimeError("RM65 joints changed since the last observation")
        # Check the float32 degrees that the SDK actually sends.
        degrees = np.rad2deg(target).astype(np.float32)
        step = np.max(np.abs(degrees - current))
        if step > self.max_step_deg:
            raise ValueError(
                f"Joint step of {step:.4f} deg exceeds "
                f"max_step_deg={self.max_step_deg:g}"
            )
        if np.any(degrees < lower) or np.any(degrees > upper):
            raise ValueError(f"Target exceeds controller travel limits: {degrees} deg")
        return degrees

    def reset_joint(self, positions: Sequence[float]) -> None:
        """Move to absolute joint angles in radians with the checks of an action."""
        self.send_action({"joint_position": positions})

    def reset(self) -> None:
        """Leave the joints and fault latch untouched during Robot.reset()."""


class RM65Robot(Robot):
    """A single arm without a gripper or cameras."""

    ROBOT_TYPE = "RealManRM65"

    @classmethod
    def build(
        cls,
        *,
        address: str,
        port: int = RM65Config.port,
        allow_motion: bool = RM65Config.allow_motion,
        max_step_deg: float = RM65Config.max_step_deg,
        speed_percent: int = RM65Config.speed_percent,
        settle_window_s: float = RM65Config.settle_window_s,
        node_rank: int | None = None,
        worker_rank: int = 0,
        env_idx: int = 0,
    ) -> "RM65Robot":
        """Declare an arm without contacting its controller."""
        return cls(
            arm=Arm.backend("rm_api2").declare(
                address,
                port=port,
                allow_motion=allow_motion,
                max_step_deg=max_step_deg,
                speed_percent=speed_percent,
                settle_window_s=settle_window_s,
                node_rank=node_rank,
                worker_name=f"RM65Arm-{worker_rank}-{env_idx}",
            )
        )


def register_robot() -> None:
    """Register once, without hiding a conflicting robot type."""
    current = RobotDiscovery.registry.get(RM65Robot.ROBOT_TYPE)
    if (
        current is None
        or current.robot_cls is not RM65Robot
        or current.config_cls is not RM65Config
    ):
        RM65Robot.register_type(RM65Config)


# RLinf's node probe only imports the module owning the discovery class.
# It enumerates hardware before workers run the extension hook.
register_robot()
