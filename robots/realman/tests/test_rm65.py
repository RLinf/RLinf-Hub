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

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import DEFAULT, Mock

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from rlinf.robotics.parts.arms.base import BaseArm
from rlinf.robotics.parts.base import FaultLevel

STEP = {"arm": {"joint_position": [0.001] * 6}}


@pytest.fixture
def pair(monkeypatch, tmp_path):
    monkeypatch.setattr("rlinf.robotics.parts.claims._CLAIM_DIR", str(tmp_path))
    import realman as module
    from realman.mock import RoboticArm

    monkeypatch.delenv("RLINF_ROBOT_MOCKS", raising=False)
    module.register()
    module.register()
    sdk = Mock(spec_set=RoboticArm)
    sdk.arm_dof = 6
    sdk.rm_get_robot_info.return_value = (0, {"arm_model": "RM_65", "arm_dof": 6})
    sdk.rm_create_robot_arm.return_value.id = 1
    sdk.rm_delete_robot_arm.return_value = 0
    sdk.rm_set_arm_stop.return_value = 0
    sdk.rm_get_current_arm_state.return_value = (
        0,
        {
            "err": {"err_len": 0, "err": []},
            "joint": [0, 90, -90, 180, -180, 45],
            "pose": [0.1, 0.2, 0.3, 0.22, -0.43, 1.16],
        },
    )
    # Exercise the lazy vendor import and single-thread mode, including on CI.
    api = ModuleType("Robotic_Arm.rm_robot_interface")
    api.rm_thread_mode_e = Mock(spec_set=["RM_SINGLE_MODE_E"])
    api.RoboticArm = Mock(return_value=sdk)
    monkeypatch.setitem(sys.modules, "Robotic_Arm", ModuleType("Robotic_Arm"))
    monkeypatch.setitem(sys.modules, api.__name__, api)
    arm = BaseArm.backends()["realman_rm65"].declare("127.0.0.1")
    api.RoboticArm.assert_not_called()
    yield arm, sdk
    arm.disconnect()


@pytest.fixture
def moving(pair):
    from rlinf.robotics.robot import Robot

    _, sdk = pair
    sdk.rm_get_joint_min_pos.return_value = (0, [-190] * 6)
    sdk.rm_get_joint_max_pos.return_value = (0, [190] * 6)
    sdk.rm_movej.return_value = 0
    sdk.rm_clear_system_err.return_value = 0
    sample = sdk.rm_get_current_arm_state.return_value[1]
    sample["joint"] = [0] * 6

    def arrive(joint, **_):
        # A successful mock move lands exactly on the target.
        if sdk.rm_movej.return_value == 0:
            sample["joint"] = list(joint)
        return DEFAULT

    sdk.rm_movej.side_effect = arrive
    robot = Robot.of_type("RealManRM65", address="127.0.0.1", allow_motion=True)
    assert not sdk.mock_calls
    robot.connect()
    yield robot, sdk
    robot.disconnect()


def test_recovery_config(pair):
    from realman.robot import RM65Config

    arm, _ = pair
    arm.configure_fault_recovery(RM65Config(node_rank=0))
    with pytest.raises(ValueError, match="enable_fault_recovery"):
        arm.configure_fault_recovery(
            RM65Config(node_rank=0, enable_fault_recovery=True)
        )
    assert arm.enable_fault_recovery is False


def test_read_only_lifecycle(pair):
    arm, sdk = pair
    assert not arm.is_robot_up()
    arm.connect()
    arm.connect()
    api = sys.modules["Robotic_Arm.rm_robot_interface"]
    api.RoboticArm.assert_called_once_with(api.rm_thread_mode_e.RM_SINGLE_MODE_E)
    sdk.rm_create_robot_arm.assert_called_once_with("127.0.0.1", 8080)
    obs = arm.get_observation()
    for key, value in obs.items():
        feature = arm.observation_features[key]
        assert value.shape == feature["shape"]
        assert value.dtype == np.dtype(feature["dtype"])
    # Reference from RM_API2 rm_algo_euler2quaternion, reordered to xyzw.
    np.testing.assert_allclose(
        obs["tcp_pose"],
        [0.1, 0.2, 0.3, 0.20592412, -0.11860256, 0.55176121, 0.79942989],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        obs["arm_joint_position"], np.pi * np.array([0, 0.5, -0.5, 1, -1, 0.25])
    )
    assert arm.is_robot_up()
    arm.wait_until_still(duration=0.2)
    # A read-only arm never moves, stops or clears controller errors.
    with pytest.raises(ValueError, match="enable_fault_recovery"):
        arm.configure_fault_recovery(enable_fault_recovery=True)
    assert arm.enable_fault_recovery is False
    assert arm.diagnose().healthy
    assert arm.action_features == {}
    for call in (
        lambda: arm.send_action({}),
        lambda: arm.reset_joint([0] * 6),
        arm.clear_errors,
    ):
        with pytest.raises(NotImplementedError):
            call()
    arm.reset()
    arm.disconnect()
    arm.disconnect()
    assert {call[0] for call in sdk.method_calls} == {
        "rm_create_robot_arm",
        "rm_get_robot_info",
        "rm_get_current_arm_state",
        "rm_delete_robot_arm",
    }
    sdk.rm_delete_robot_arm.assert_called_once()
    with pytest.raises(ConnectionError):
        arm.get_state()


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("status", -2, RuntimeError),
        ("joint", [1] * 7, ValueError),
        ("joint", [np.nan] * 6, ValueError),
        ("joint", ["0"] * 6, ValueError),
        ("pose", None, ValueError),
        ("pose", [np.inf] * 6, ValueError),
        ("err", None, RuntimeError),
        ("err", {}, RuntimeError),
        ("err", {"err_len": 0, "err": None}, RuntimeError),
        ("err", {"err_len": 1, "err": 0}, RuntimeError),
        ("err", {"err_len": 1, "err": "0"}, RuntimeError),
        ("err", {"err_len": 1, "err": []}, RuntimeError),
        ("err", {"err_len": 1, "err": ["4097"]}, RuntimeError),
    ],
)
def test_bad_state(pair, field, value, error):
    arm, sdk = pair
    status, sample = sdk.rm_get_current_arm_state.return_value
    if field == "status":
        status = value
    else:
        sample = dict(sample, **{field: value})
    sdk.rm_get_current_arm_state.return_value = (status, sample)
    arm.connect()
    with pytest.raises(error):
        arm.get_observation()
    assert not arm.is_robot_up()


@pytest.mark.parametrize("code", ["0", 0])
def test_healthy_zero_status(pair, code):
    arm, sdk = pair
    sdk.rm_get_current_arm_state.return_value[1]["err"] = {"err_len": 1, "err": [code]}
    arm.connect()
    assert arm.get_observation()["tcp_pose"].shape == (7,)


@pytest.mark.parametrize(
    "info,sdk_dof,error",
    [
        ((0, {"arm_model": "RM_75", "arm_dof": 7}), 7, ValueError),
        ((0, {"arm_model": "ECO_65", "arm_dof": 6}), 6, ValueError),
        ((0, {"arm_model": "RM_65", "arm_dof": 6}), 7, ValueError),
        ((-2, {}), 6, RuntimeError),
    ],
)
def test_wrong_device_closes_connection(pair, info, sdk_dof, error):
    arm, sdk = pair
    sdk.arm_dof = sdk_dof
    sdk.rm_get_robot_info.return_value = info
    # A failed close must not hide the identity error.
    sdk.rm_delete_robot_arm.return_value = -1
    with pytest.raises(error):
        arm.connect()
    assert not arm.is_connected
    sdk.rm_delete_robot_arm.assert_called_once()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"address": "???"},
        {"address": "::1"},
        {"address": None},
        {"address": True},
        {"address": 1234},
        {"port": 0},
        {"port": 65536},
        {"port": True},
        {"port": "8080"},
        {"allow_motion": "false"},
        {"max_step_deg": 0},
        {"max_step_deg": 1.01},
        {"speed_percent": 6},
        {"speed_percent": 5.0},
        {"settle_window_s": 0.19},
    ],
)
def test_invalid_settings(pair, kwargs):
    from realman.robot import RM65Arm

    _, sdk = pair
    with pytest.raises((TypeError, ValueError)):
        RM65Arm(**{"address": "127.0.0.1", **kwargs})
    assert not sdk.mock_calls


def test_hydra_config(pair):
    from rlinf.robotics.discovery import RobotDiscovery
    from rlinf.robotics.robot import Robot

    _, sdk = pair
    config = RobotDiscovery.registry["RealManRM65"].config_cls(
        node_rank=0, address="127.0.0.1"
    )
    assert config.allow_motion is False
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
        version_base=None,
    ):
        cfg = compose(config_name="rm65", overrides=["address=127.0.0.1", "port=8081"])
    assert cfg.allow_motion is False
    robot = Robot.of_type(**cfg)
    assert not sdk.mock_calls
    robot.connect()
    try:
        sdk.rm_create_robot_arm.assert_called_once_with("127.0.0.1", 8081)
        with pytest.raises(NotImplementedError):
            robot.send_action({"arm": {"joint_position": [0] * 6}})
    finally:
        robot.disconnect()


def test_dispatch(moving):
    robot, sdk = moving
    arm = robot.children["arm"]
    assert BaseArm.backends()["rm_api2"] is BaseArm.backends()["realman_rm65"]
    assert arm.settle_samples == 11
    robot.get_observation()
    delta = np.deg2rad([0.5, 0, 0, 0, 0, -0.5])
    applied = robot.send_action({"arm": {"joint_position": delta}})
    np.testing.assert_allclose(applied["arm"]["joint_position"], delta, atol=1e-7)
    sdk.rm_movej.assert_called_once_with(
        [0.5, 0, 0, 0, 0, -0.5], v=5, r=0, connect=0, block=10
    )
    assert arm.is_robot_up()
    sdk.reset_mock()
    robot.reset()
    assert not sdk.mock_calls
    robot.disconnect()
    robot.disconnect()
    sdk.rm_set_arm_stop.assert_not_called()
    sdk.rm_delete_robot_arm.assert_called_once()


def test_motion_settings_reach_the_controller(pair):
    from rlinf.robotics.robot import Robot

    _, sdk = pair
    sdk.rm_get_joint_min_pos.return_value = (0, [-190] * 6)
    sdk.rm_get_joint_max_pos.return_value = (0, [190] * 6)
    sdk.rm_get_current_arm_state.return_value[1]["joint"] = [0] * 6

    def arrive(joint, **_):
        sdk.rm_get_current_arm_state.return_value[1]["joint"] = list(joint)
        return 0

    sdk.rm_movej.side_effect = arrive
    robot = Robot.of_type(
        "RealManRM65",
        address="127.0.0.1",
        allow_motion=True,
        max_step_deg=0.5,
        speed_percent=3,
        settle_window_s=0.3,
    )
    robot.connect()
    try:
        arm = robot.children["arm"]
        assert arm.settle_samples == 16
        with pytest.raises(ValueError, match="max_step_deg=0.5"):
            arm.reset_joint(np.deg2rad([0.6, 0, 0, 0, 0, 0]))
        arm.reset_joint(np.deg2rad([0.25, 0, 0, 0, 0, 0]))
        sdk.rm_movej.assert_called_once_with(
            [0.25, 0, 0, 0, 0, 0], v=3, r=0, connect=0, block=10
        )
    finally:
        robot.disconnect()


def _drift(sdk, robot):
    robot.get_observation()
    sdk.rm_get_current_arm_state.return_value[1]["joint"][0] = 0.03


@pytest.mark.parametrize(
    "setup,action,error",
    [
        (None, [0] * 5, ValueError),
        (None, [np.nan] * 6, ValueError),
        (None, ["0"] * 6, ValueError),
        (None, [np.deg2rad(1.001)] + [0] * 5, ValueError),
        (
            lambda sdk, _: sdk.rm_get_joint_max_pos.configure_mock(
                return_value=(0, [0.05] * 6)
            ),
            [0.001] * 6,
            ValueError,
        ),
        (
            lambda sdk, _: sdk.rm_get_joint_max_pos.configure_mock(
                return_value=(-2, [])
            ),
            [0.001] * 6,
            RuntimeError,
        ),
        (
            lambda sdk, _: sdk.rm_get_current_arm_state.return_value[1].update(
                err={"err_len": 1, "err": ["4097"]}
            ),
            [0] * 6,
            RuntimeError,
        ),
        (_drift, [0] * 6, RuntimeError),
    ],
    ids=["shape", "nan", "string", "step", "limit", "limit-read", "fault", "drift"],
)
def test_rejected_target_does_not_move(moving, setup, action, error):
    robot, sdk = moving
    if setup is not None:
        setup(sdk, robot)
    with pytest.raises(error):
        robot.send_action({"arm": {"joint_position": action}})
    with pytest.raises(KeyError):
        robot.send_action({"arm": {"joint_velocity": [0] * 6}})
    sdk.rm_movej.assert_not_called()


def _lagging_state(sdk, frames):
    """Return each joint frame once, then repeat the last one."""
    base = sdk.rm_get_current_arm_state.return_value[1]
    states = iter(frames)
    sdk.rm_get_current_arm_state.side_effect = lambda: (
        0,
        dict(base, joint=next(states, frames[-1])),
    )


@pytest.mark.parametrize(
    "readings,extra",
    [
        ([0.70, 0.85, 0.90], 0),
        ([0.25, 0.25, 0.25, 0.25, 0.25, 0.30], 0),
        # Leaving the target restarts the settle window.
        ([0.30] * 10 + [0.20, 0.30], 0),
        # Slow motion within tolerance does not count as settled.
        ([0.300 + 0.002 * i for i in range(10)] + [0.309], -5),
    ],
)
def test_waits_for_arrival_after_early_movej_return(moving, readings, extra):
    robot, sdk = moving
    sdk.rm_movej.side_effect = None
    # Consecutive readings can agree before the last part of a small move.
    frames = [[0.0] * 6] + [[q] + [0.0] * 5 for q in readings]
    _lagging_state(sdk, frames)
    robot.send_action({"arm": {"joint_position": np.deg2rad(frames[-1])}})
    samples = robot.children["arm"].settle_samples
    assert sdk.rm_get_current_arm_state.call_count == len(frames) - 1 + samples + extra
    sdk.rm_set_arm_stop.assert_not_called()


@pytest.mark.parametrize("plateau, count", [(0.183, 14), (0.194, 8)])
def test_arrival_waits_for_late_wrist_motion(moving, plateau, count):
    robot, sdk = moving
    sdk.rm_movej.side_effect = None
    # A late J6 correction after a plateau near the target, using the observed
    # endpoints of an RM65-BI move. The intermediate samples are synthetic.
    target = [0.0] * 5 + [0.202]
    frames = [[0.0] * 6] + [[0.0] * 5 + [plateau]] * count + [[0.0] * 5 + [0.204]]
    _lagging_state(sdk, frames)
    robot.send_action({"arm": {"joint_position": np.deg2rad(target)}})
    assert sdk.rm_get_current_arm_state.call_count > 1 + count
    sdk.rm_set_arm_stop.assert_not_called()


@pytest.mark.parametrize(
    "reply,error,message",
    [
        ("unsettled", TimeoutError, "settle"),
        (-5, RuntimeError, "stop request accepted"),
        (OSError("lost reply"), OSError, "lost reply"),
        (False, RuntimeError, "move failed"),
    ],
)
def test_failed_move_stops_and_latches(moving, monkeypatch, reply, error, message):
    robot, sdk = moving
    arm = robot.children["arm"]
    if reply == "unsettled":
        # MoveJ reports success but the arm stays put.
        monkeypatch.setattr(arm, "ARRIVAL_TIMEOUT_S", 0.05)
        sdk.rm_movej.side_effect = None
    else:
        sdk.rm_movej.side_effect = [reply]
    with pytest.raises(error, match=message):
        robot.send_action(STEP)
    assert not robot.is_connected
    # Reconnecting and clearing controller errors keeps the motion latch.
    robot.connect()
    arm.clear_errors()
    assert not arm.is_robot_up()
    health = arm.diagnose()
    assert not health.healthy and health.level == FaultLevel.UNRECOVERABLE_FAULT
    with pytest.raises(RuntimeError, match="unresolved"):
        robot.send_action(STEP)
    sdk.rm_movej.assert_called_once()
    sdk.rm_set_arm_stop.assert_called_once_with()


@pytest.mark.parametrize(
    "movej,stop,error",
    [
        (KeyboardInterrupt, [0], KeyboardInterrupt),
        (KeyboardInterrupt, [-1, 0], KeyboardInterrupt),
        (-1, [KeyboardInterrupt, 0], KeyboardInterrupt),
        (-1, [-1, -1], RuntimeError),
        (-1, [OSError("link down"), 0], RuntimeError),
    ],
    ids=[
        "interrupt",
        "interrupt-stop-fails",
        "interrupt-during-stop",
        "stop-fails",
        "stop-raises",
    ],
)
def test_stop_and_release_after_interrupt_or_failure(moving, movej, stop, error):
    robot, sdk = moving
    if movej is KeyboardInterrupt:
        sdk.rm_movej.side_effect = movej
    else:
        sdk.rm_movej.side_effect = None
        sdk.rm_movej.return_value = movej
    sdk.rm_set_arm_stop.side_effect = stop
    with pytest.raises(error):
        robot.send_action(STEP)
    # A failed stop is retried once on disconnect, then the controller is released.
    assert sdk.rm_set_arm_stop.call_count == len(stop)
    assert not robot.is_connected
    robot.disconnect()
    sdk.rm_delete_robot_arm.assert_called_once()
    calls = [call[0] for call in sdk.method_calls]
    assert calls[calls.index("rm_movej") :] == (
        ["rm_movej"] + ["rm_set_arm_stop"] * len(stop) + ["rm_delete_robot_arm"]
    )


def test_clear_errors(moving):
    robot, sdk = moving
    arm = robot.children["arm"]
    assert arm.clear_errors() is True
    sdk.rm_clear_system_err.return_value = 1
    with pytest.raises(RuntimeError, match="clear failed"):
        arm.clear_errors()
    robot.disconnect()
    with pytest.raises(ConnectionError):
        arm.clear_errors()
    sdk.rm_movej.assert_not_called()


@pytest.mark.parametrize("stage", [None, "create", "identify", "release"])
def test_controller_claim(pair, stage):
    first, sdk = pair
    if stage == "create":
        sdk.rm_create_robot_arm.return_value.id = -1
    if stage == "identify":
        sdk.rm_get_robot_info.return_value = (-1, {})
    if stage == "release":
        sdk.rm_delete_robot_arm.return_value = -1
    if stage is None:
        # One controller may expose several ports; the address is claimed once.
        first.connect()
        second = type(first).declare("127.0.0.1", port=8081)
        with pytest.raises(RuntimeError, match="already holds"):
            second.connect()
        first.disconnect()
    else:
        with pytest.raises((ConnectionError, RuntimeError), match="failed"):
            first.connect()
            first.disconnect()
    sdk.rm_create_robot_arm.return_value.id = 2
    sdk.rm_get_robot_info.return_value = (0, {"arm_model": "RM_65", "arm_dof": 6})
    sdk.rm_delete_robot_arm.return_value = 0
    other = type(first).declare("127.0.0.1")
    other.connect()
    other.disconnect()
    sdk.rm_set_arm_stop.assert_not_called()
