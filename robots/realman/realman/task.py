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

"""Single-goal RM65 reach example with bounded joint deltas."""

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import gymnasium as gym
import numpy as np
from rlinf.envs.real.registry import register_tasks
from rlinf.envs.real.utils.config import get_hardware_config
from rlinf.robotics.actions import ActionKind, ActionPart
from rlinf.robotics.discovery import RobotInfo
from rlinf.robotics.robot import Robot
from rlinf.scheduler import WorkerInfo

from .reach import error_frame, flange_pose, kinematics, sample_goal
from .robot import RM65Config, RM65Robot, mock_enabled

ROUNDING_MARGIN_DEG = 0.0001
REAL_ID = "RealManRM65Reach-v1"
SegmentCheck = Callable[[np.ndarray, np.ndarray], bool]

# Hardware settings for a task built outside the scheduler, as in unit tests
# and the offline benchmark. Simulated resets move straight to the start.
OFFLINE_HARDWARE = RM65Config(
    node_rank=0,
    address="192.0.2.1",
    allow_motion=True,
    max_step_deg=360.0,
    settle_window_s=0.0,
)


def _is_finite(values, shape: tuple[int, ...]) -> bool:
    data = np.asarray(values)
    return (
        data.dtype.kind in "fiu"
        and data.shape == shape
        and bool(np.isfinite(data).all())
    )


def load_segment_check(spec: str) -> SegmentCheck:
    """Import a ``module:function`` segment check."""
    module, _, name = spec.partition(":")
    if not module or not name:
        raise ValueError(f"Expected segment_check as 'module:function', got {spec!r}")
    check = getattr(importlib.import_module(module), name, None)
    if not callable(check):
        raise TypeError(f"segment_check {spec!r} is not a function")
    return check


@dataclass(frozen=True)
class ReachConfig:
    """Settings passed through ``env.<split>.override_cfg``."""

    center_deg: list[float]
    """Start pose, six joint angles in degrees. Hardware must already be there."""

    horizon: int = 100
    """Steps before an episode is truncated."""

    tolerance_m: float = 0.005
    """Flange distance from the goal that counts as success."""

    goal_m: list[float] | None = None
    """Fixed base-frame goal XYZ in metres. ``None`` samples a goal per episode."""

    goal_seed: int | None = None
    """Seed applied at every reset, so each episode samples the same goal."""

    seed: int = 42
    """Seed for the first reset when the runner passes none."""

    is_dummy: bool = True
    """Use the in-memory SDK. Requires ``RLINF_ROBOT_MOCKS=1``."""

    segment_check: str | None = None
    """Optional ``module:function`` called as ``check(start_rad, end_rad)`` before
    each command. Only ``True`` dispatches."""

    trace_path: str | None = None
    """Absolute CSV path for per-step distances. An existing file is not replaced."""

    step_deg: float = 0.34
    """Joint change for a full-scale action."""

    joint_range_deg: float = 22.0
    """Largest distance of any joint from ``center_deg``."""

    def __post_init__(self) -> None:
        """Check values that do not depend on the process environment."""
        if type(self.is_dummy) is not bool:
            raise TypeError(f"is_dummy must be a boolean, got {self.is_dummy!r}")
        if not _is_finite(self.center_deg, (6,)):
            raise ValueError(f"Expected six finite center_deg, got {self.center_deg}")
        if self.goal_m is not None and not _is_finite(self.goal_m, (3,)):
            raise ValueError(f"Expected three finite goal_m, got {self.goal_m}")
        if type(self.horizon) is not int or not 1 <= self.horizon <= 100:
            raise ValueError(f"Expected horizon in 1..100, got {self.horizon!r}")
        for name, low, limit in (
            ("step_deg", 0, 0.34),
            ("joint_range_deg", ROUNDING_MARGIN_DEG, 22),
            ("tolerance_m", 0, 0.005),
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not low < value <= limit:
                raise ValueError(f"Expected {name} in ({low}, {limit}], got {value!r}")
        if self.trace_path is not None and not Path(self.trace_path).is_absolute():
            raise ValueError(f"Expected an absolute trace_path, got {self.trace_path}")


class RM65ReachTask(gym.Env):
    """Move the flange to an XYZ goal with normalized joint-delta actions.

    The arm opens on the first reset. Simulated resets command the start pose.
    Hardware never homes: each reset checks that the arm already rests at the start.
    """

    task_description = "Reach the target XYZ with the RM65 flange."

    def __init__(
        self,
        override_cfg: dict,
        worker_info: WorkerInfo | None,
        robot_info: RobotInfo | None,
        env_idx: int,
    ):
        cfg = self.config = ReachConfig(**override_cfg)
        if env_idx != 0:
            raise ValueError(f"Expected one RM65 environment, got env_idx={env_idx}")
        if cfg.is_dummy != mock_enabled():
            raise ValueError(
                f"is_dummy={cfg.is_dummy} requires RLINF_ROBOT_MOCKS="
                f"{'1' if cfg.is_dummy else 'unset'}"
            )
        if cfg.is_dummy and robot_info is None and worker_info is None:
            hw = OFFLINE_HARDWARE
        else:
            hw = get_hardware_config(RM65Config, robot_info, is_dummy=False)
        if not cfg.is_dummy and (
            hw.allow_motion is not True or hw.enable_fault_recovery is not False
        ):
            raise ValueError(
                "Hardware evaluation needs allow_motion=true and "
                "enable_fault_recovery=false in the cluster hardware config"
            )
        if not cfg.is_dummy and cfg.goal_m is None:
            raise ValueError("Hardware evaluation needs a fixed goal_m")
        self._check = (
            load_segment_check(cfg.segment_check) if cfg.segment_check else None
        )
        self.center = np.array(cfg.center_deg, dtype=float)
        self.fk = kinematics()
        self.fixed_goal = None if cfg.goal_m is None else np.array(cfg.goal_m, float)
        if self.fixed_goal is not None:
            # Reject an unreachable goal before connecting.
            self._initial_distance(flange_pose(self.fk, self.center), self.fixed_goal)
        self._stop = Event()
        self.done = True
        self._started = False
        self._trace = None
        self.robot = Robot.of_type(
            RM65Robot.ROBOT_TYPE,
            address=hw.address,
            port=hw.port,
            allow_motion=hw.allow_motion,
            max_step_deg=hw.max_step_deg,
            speed_percent=hw.speed_percent,
            settle_window_s=hw.settle_window_s,
            node_rank=hw.node_rank if worker_info is not None else None,
            worker_rank=worker_info.rank if worker_info is not None else 0,
            env_idx=env_idx,
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        # RealWorldEnv concatenates state keys in sorted order into 19 values.
        state = {
            key: gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)
            for key, size in (
                ("arm_joint_position", 6),
                ("flange_pose", 7),
                ("goal_position", 3),
                ("target_delta", 3),
            )
        }
        # RealWorldEnv requires a main image. This one draws the goal error.
        frame = gym.spaces.Box(0, 255, (32, 32, 3), np.uint8)
        self.observation_space = gym.spaces.Dict(
            state=gym.spaces.Dict(state), frames=gym.spaces.Dict(goal_error=frame)
        )

    def action_parts(self) -> tuple[ActionPart, ...]:
        """One normalized arm delta, scaled by ``step_deg`` per joint."""
        return (ActionPart("arm", 6, ActionKind.JOINT_DELTA),)

    def request_stop(self) -> None:
        """Block subsequent dispatches. A blocking command may still be in flight."""
        self._stop.set()

    def _initial_distance(self, pose: np.ndarray, goal: np.ndarray) -> float:
        distance = float(np.linalg.norm(goal - pose[:3]))
        if not self.config.tolerance_m < distance <= 0.155:
            raise ValueError(
                f"Initial goal distance {distance:.4f} m is outside "
                f"({self.config.tolerance_m}, 0.155] m"
            )
        return distance

    def _read(self) -> np.ndarray:
        q = np.asarray(
            self.robot.get_observation()["arm"]["arm_joint_position"], dtype=float
        )
        if not _is_finite(q, (6,)):
            raise ValueError(f"Expected six finite joint readings, got {q}")
        return np.rad2deg(q)

    def _move(self, target_deg: np.ndarray) -> None:
        self.robot.send_action({"arm": {"joint_position": np.deg2rad(target_deg)}})

    def _apply(self, target: np.ndarray) -> np.ndarray:
        cfg = self.config
        # Leave room for float32 degree/radian round trips at the task boundary.
        inner = cfg.joint_range_deg - ROUNDING_MARGIN_DEG
        target = np.clip(target, self.center - inner, self.center + inner)
        start, end = np.deg2rad(self.q), np.deg2rad(target)
        if np.max(np.abs(end - start)) > np.deg2rad(cfg.step_deg + 1e-6):
            raise RuntimeError(
                f"Segment rejected: joint change {target - self.q} deg exceeds {cfg.step_deg}"
            )
        if self._check is not None and self._check(start, end.copy()) is not True:
            raise RuntimeError("Segment rejected by segment_check")
        drift = self._read() - self.q
        joint = int(np.argmax(np.abs(drift)))
        if abs(drift[joint]) > 0.02:
            raise RuntimeError(
                f"Joint state changed before dispatch: J{joint + 1} shifted by "
                f"{drift[joint]:+.6f} deg (limit 0.02 deg)"
            )
        if self._stop.is_set():
            raise RuntimeError("Stop requested before dispatch")
        self._move(target)
        measured = self._read()
        if (
            np.max(np.abs(measured - target)) > 0.1
            or np.max(np.abs(measured - self.center)) > cfg.joint_range_deg
        ):
            raise RuntimeError(
                f"Measured joints outside tracking bounds: {measured} deg, target {target} deg"
            )
        return measured

    def _obs(self) -> dict:
        delta = self.goal - self.pose[:3]
        state = {
            "arm_joint_position": np.deg2rad(self.q).astype(np.float32),
            "flange_pose": self.pose.astype(np.float32),
            "goal_position": self.goal.astype(np.float32),
            "target_delta": (delta / 0.03).astype(np.float32),
        }
        return {"state": state, "frames": {"goal_error": error_frame(delta)}}

    def step(self, action):
        """Apply one bounded delta and score the measured flange position."""
        cfg = self.config
        if self.done:
            raise gym.error.ResetNeeded("Call reset before stepping")
        try:
            action = np.asarray(action)
            if (
                action.dtype.kind not in "fiu"
                or action.shape != (6,)
                or not np.all((action >= -1) & (action <= 1))
            ):
                raise ValueError(f"Expected six actions in [-1, 1], got {action}")
            action = action.astype(np.float32, copy=False)
            self.q = self._apply(self.q + cfg.step_deg * action)
            self.pose = flange_pose(self.fk, self.q)
            previous = self.distance
            self.distance = float(np.linalg.norm(self.goal - self.pose[:3]))
            self.steps += 1
            self._record_distance()
        except BaseException:
            self.close()
            raise
        reached = self.distance <= cfg.tolerance_m
        truncated = self.steps >= cfg.horizon and not reached
        self.done = reached or truncated
        # One reward unit per centimetre of progress, with action and time costs.
        reward = (
            (previous - self.distance) * 100
            - 0.01 * float(action @ action)
            - 0.03
            + 2.0 * reached
        )
        info = {"distance_m": self.distance, "success": reached, "dense_reward": reward}
        # RealWorldEnv counts rewards close to 1 as successes.
        return (
            self._obs(),
            1.0 if reached else min(0.99, reward),
            reached,
            truncated,
            info,
        )

    def _record_distance(self) -> None:
        if self._trace is not None:
            self._trace.write(f"{self.steps},{self.distance * 1000:.6f}\n")
            self._trace.flush()

    def reset(self, *, seed=None, options=None):
        """Start an episode. On hardware, the arm must already rest at center_deg."""
        cfg = self.config
        if self._stop.is_set():
            raise RuntimeError("Reach was stopped")
        if options:
            raise ValueError(f"Unsupported reset options: {options!r}")
        try:
            if not self._started:
                if seed is None:
                    seed = cfg.seed
                if cfg.trace_path is not None:
                    trace = Path(cfg.trace_path)
                    trace.parent.mkdir(parents=True, exist_ok=True)
                    # One exclusive handle spans reset and step until close().
                    self._trace = trace.open("x", encoding="utf-8")
                    self._trace.write("step,distance_mm\n")
                self.robot.connect()
                self._started = True
            if cfg.goal_seed is not None:
                seed = cfg.goal_seed
            super().reset(seed=seed)
            if cfg.is_dummy:
                self._move(self.center)
            self.q = self._read()
            deviation = np.max(np.abs(self.q - self.center))
            if deviation > 0.1:
                raise RuntimeError(
                    f"Measured start differs from center_deg by {deviation:.4f} deg"
                )
            self.pose = flange_pose(self.fk, self.q)
            self.goal = (
                sample_goal(
                    self.fk,
                    self.q,
                    self.pose[:3],
                    self.np_random,
                    cfg.joint_range_deg - ROUNDING_MARGIN_DEG,
                    cfg.tolerance_m,
                )
                if self.fixed_goal is None
                else self.fixed_goal.copy()
            )
            self.distance = self._initial_distance(self.pose, self.goal)
            self.steps = 0
            self.done = False
            self._record_distance()
            return self._obs(), {"distance_m": self.distance}
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Release the worker-owned arm without homing."""
        self.request_stop()
        self.done = True
        try:
            self.robot.disconnect()
        finally:
            if self._trace is not None:
                self._trace.close()
                self._trace = None


TASKS = {REAL_ID: RM65ReachTask}


def register_reach() -> None:
    """Register the task with RLinf's real-world factory once per process."""
    missing = {}
    for env_id, cls in TASKS.items():
        if env_id not in gym.registry:
            missing[env_id] = cls
        elif gym.spec(env_id).entry_point != f"{__name__}:create_{cls.__name__}":
            raise ValueError(f"Conflicting Gymnasium registration for {env_id}")
    register_tasks(__name__, globals(), missing)
