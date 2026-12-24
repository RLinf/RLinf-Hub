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

"""Check the registered task with real RLinf discovery and the in-memory SDK."""

import os
import sys
from pathlib import Path
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import rlinf
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError
from realman import mock, register, task
from realman.robot import RM65Config
from rlinf.robotics.discovery import RobotDiscovery

CENTER = [0, 0, 0, 0, 0, 0]
GOAL = [0.1480261796169252, -0.012517043034718935, 0.8297256460585462]
CHECK = Mock()


def site_check(start, end):
    """Segment check that tests import through ``segment_check``."""
    return CHECK(start, end)


SITE_CHECK = f"{__name__}:site_check"


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr("rlinf.robotics.parts.claims._CLAIM_DIR", str(tmp_path))
    monkeypatch.setenv("REPO_PATH", str(Path(rlinf.__file__).resolve().parents[1]))
    monkeypatch.setenv("RM65_WEIGHTS", str(tmp_path / "weights.pt"))
    monkeypatch.setenv("RM65_RUN_DIR", str(tmp_path))
    monkeypatch.delenv("RLINF_ROBOT_MOCKS", raising=False)
    (tmp_path / "weights.pt").write_bytes(b"fixture")
    monkeypatch.setattr(
        "realman.robot._client", lambda: pytest.fail("controller opened")
    )
    CHECK.reset_mock(return_value=True, side_effect=True)
    CHECK.return_value = True


@pytest.fixture
def mocks(monkeypatch):
    monkeypatch.setenv("RLINF_ROBOT_MOCKS", "1")


def create_env(hardware, params, env_cfg=None):
    register()
    discovery = RobotDiscovery.registry["RealManRM65"].discovery_cls
    info = discovery.enumerate(0, [hardware]).infos[0]
    return gym.make(
        task.REAL_ID,
        override_cfg=params,
        robot_info=info,
        worker_info=None,
        env_idx=0,
        env_cfg=env_cfg or {"teleop": "none"},
    )


def make_env(**overrides):
    params = {"center_deg": CENTER, "horizon": 3, **overrides}
    return create_env(task.OFFLINE_HARDWARE, params)


def recipe(name, *overrides):
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
        version_base=None,
    ):
        return compose(config_name=name, overrides=list(overrides))


def stock_evaluation(cfg):
    env = cfg.env.eval
    hardware = cfg.cluster.node_groups[0].hardware
    assert hardware.type == "RealManRM65" and env.init_params.id == task.REAL_ID
    params = OmegaConf.to_container(env.override_cfg, resolve=True)
    return create_env(RM65Config(**hardware.configs[0]), params, env)


def test_simulated_episode(mocks):
    env = make_env()
    robot = env.unwrapped.robot
    assert not robot.is_connected
    with env:
        state, _ = env.reset()
        assert env.observation_space.contains(state)
        first_frame = state["frames"]["goal_error"].copy()
        np.testing.assert_allclose(
            np.rad2deg(state["state"]["arm_joint_position"]), CENTER, atol=1e-5
        )
        state, *_ = env.step(np.ones(6, dtype=np.float32))
        np.testing.assert_allclose(
            np.rad2deg(state["state"]["arm_joint_position"]),
            np.array(CENTER) + 0.34,
            atol=1e-5,
        )
        assert not np.array_equal(first_frame, state["frames"]["goal_error"])
        again, _ = env.reset()
        for key in again["state"]:
            assert again["state"][key].dtype == np.float32
        np.testing.assert_allclose(
            np.rad2deg(again["state"]["arm_joint_position"]), CENTER, atol=1e-5
        )
        env.unwrapped.request_stop()
        with pytest.raises(RuntimeError, match="Stop requested"):
            env.step(np.ones(6, dtype=np.float32))
        with pytest.raises(RuntimeError, match="stopped"):
            env.reset()
    assert not robot.is_connected
    # Each in-memory controller owns its joints.
    with make_env() as first, make_env() as second:
        first.reset()
        second.reset()
        first.step(np.ones(6))
        np.testing.assert_allclose(second.unwrapped._read(), CENTER, atol=1e-5)


def test_mock_selection(monkeypatch):
    from realman.robot import vendor_sdk

    with pytest.raises(ValueError, match="RLINF_ROBOT_MOCKS=1"):
        make_env()
    # check_robot_parts sets the flag after importing extensions.
    before = sys.modules.get("Robotic_Arm.rm_robot_interface")
    monkeypatch.setenv("RLINF_ROBOT_MOCKS", "1")
    assert vendor_sdk().RoboticArm is mock.RoboticArm
    assert sys.modules.get("Robotic_Arm.rm_robot_interface") is before
    monkeypatch.setenv("RLINF_ROBOT_MOCKS", "true")
    with pytest.raises(ValueError, match="RLINF_ROBOT_MOCKS"):
        vendor_sdk()


@pytest.mark.parametrize(
    "params, message",
    [
        ({"center_deg": [0] * 5}, "center_deg"),
        ({"goal_m": [np.nan, 0, 0]}, "goal_m"),
        ({"horizon": 0}, "horizon"),
        ({"tolerance_m": 0.2}, "tolerance_m"),
        ({"step_deg": 0}, "step_deg"),
        ({"joint_range_deg": 0.0001}, "joint_range_deg"),
        ({"joint_range_deg": np.inf}, "joint_range_deg"),
        ({"is_dummy": 1}, "is_dummy"),
        ({"trace_path": "relative.csv"}, "absolute"),
    ],
)
def test_reach_config_validation(params, message):
    with pytest.raises((TypeError, ValueError), match=message):
        task.ReachConfig(**{"center_deg": CENTER, **params})
    for spec in ("no_colon", "realman.mock:missing"):
        with pytest.raises((TypeError, ValueError), match="segment_check"):
            task.load_segment_check(spec)


def test_unreachable_goal_rejected_before_connect(mocks):
    with pytest.raises(ValueError, match="distance"):
        make_env(goal_m=[0, 0, 10])


def test_stop_during_feedback_prevents_dispatch(mocks, monkeypatch):
    with make_env() as env:
        arm_env = env.unwrapped
        env.reset()
        read = arm_env._read

        def stop_while_reading():
            value = read()
            arm_env.request_stop()
            return value

        monkeypatch.setattr(arm_env, "_read", stop_while_reading)
        monkeypatch.setattr(
            arm_env.robot, "send_action", lambda *_: pytest.fail("action sent")
        )
        with pytest.raises(RuntimeError, match="Stop requested"):
            env.step(np.ones(6, dtype=np.float32))


def test_joint_range_bounds_the_policy(mocks):
    with make_env(horizon=100) as env:
        env.reset()
        arm = env.unwrapped
        for _ in range(70):
            # J6 rotates the flange, leaving the XYZ goal unmet.
            env.step(np.array([0, 0, 0, 0, 0, 1], dtype=np.float32))
        limit = arm.config.joint_range_deg
        assert limit - 0.001 < abs(arm.q[5] - arm.center[5]) <= limit


def test_extra_task_registration(monkeypatch):
    register()
    key = "RM65Extra-v0"
    monkeypatch.setattr(task, "TASKS", {**task.TASKS, key: task.RM65ReachTask})
    try:
        register()
        register()
        assert gym.spec(key).entry_point == gym.spec(task.REAL_ID).entry_point
        monkeypatch.setattr(gym.spec(key), "entry_point", "other:task")
        with pytest.raises(ValueError, match=key):
            register()
    finally:
        gym.registry.pop(key, None)


def test_small_joint_range(mocks, monkeypatch):
    original = task.flange_pose

    def bounded(fk, q):
        assert np.max(np.abs(q)) <= 1
        return original(fk, q)

    monkeypatch.setattr("realman.reach.flange_pose", bounded)
    with make_env(joint_range_deg=1) as env:
        env.reset(seed=42)
        assert env.unwrapped.distance > 0.005


def test_training_resets_sample_a_repeatable_sequence(mocks):
    sequences = []
    for _ in range(2):
        with make_env(seed=42) as env:
            goals = [env.reset()[0]["state"]["goal_position"] for _ in range(3)]
            assert not np.array_equal(goals[0], goals[1])
            sequences.append(goals)
    np.testing.assert_array_equal(*sequences)


@pytest.mark.parametrize("bad", [[1] * 5, [np.nan] * 6, [1.0 + 1e-9] * 6, ["0"] * 6])
def test_reject_bad_policy_action(mocks, bad):
    with make_env() as env:
        env.reset()
        with pytest.raises(ValueError, match=r"\[-1, 1\]"):
            env.step(bad)
        with pytest.raises(gym.error.ResetNeeded):
            env.step(np.zeros(6))


def test_mock_geometry_agrees_with_sdk():
    sdk = pytest.importorskip("Robotic_Arm.rm_robot_interface")
    from realman.reach import kinematics

    real = kinematics()
    for joints in np.random.default_rng(42).uniform(-120, 120, (100, 6)):
        expected = real.rm_algo_forward_kinematics(joints.tolist(), 0)
        actual = mock.Algo.rm_algo_forward_kinematics(joints, 0)
        np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert sdk.Algo is not mock.Algo


@pytest.fixture
def stock_env(mocks, monkeypatch):
    from rlinf.envs.real.env import RealWorldEnv

    register()
    pytest.importorskip("cv2")
    # Never invoke the upstream ROS process cleanup in CPU tests.
    monkeypatch.setattr(RealWorldEnv, "realworld_setup", staticmethod(lambda: None))
    return RealWorldEnv


def test_stock_env_worker_contract(stock_env):
    from rlinf.robotics.actions import ActionKind, ActionPart

    training = recipe("rm65_mock_sac_mlp_reach")
    assert training.actor.model.obs_dim == 19 and training.actor.model.action_dim == 6
    assert training.algorithm.loss_type == "embodied_sac"
    cfg = training.env.train
    with stock_env(cfg, 1, 0, 1, None) as vector:
        obs, _ = vector.reset(seed=42)
        env = vector.env.envs[0].unwrapped
        assert env.action_parts() == (ActionPart("arm", 6, ActionKind.JOINT_DELTA),)
        assert obs["states"].shape == (1, 19)
        assert obs["main_images"].shape == (1, 32, 32, 3)
        expected = np.concatenate(
            (np.deg2rad(env.q), env.pose, env.goal, (env.goal - env.pose[:3]) / 0.03)
        ).astype(np.float32)
        np.testing.assert_allclose(obs["states"][0].numpy(), expected)
        initial_goal = env.goal.copy()
        hold = np.zeros((1, 6), dtype=np.float32)
        for _ in range(cfg.max_episode_steps):
            _, _, terminated, truncated, info = vector.step(hold)
        assert truncated.item() and not terminated.item()
        assert not info["final_info"]["episode"]["success_once"].item()
        assert not np.array_equal(env.goal, initial_goal)
        env.goal = env.pose[:3].copy()
        _, reward, terminated, truncated, info = vector.step(hold)
        assert terminated.item() and not truncated.item()
        assert reward.item() == 1
        assert info["final_info"]["episode"]["success_once"].item()
        assert info["final_info"]["dense_reward"][0] != 1


def test_mock_evaluation_recipe(mocks):
    cfg = recipe("rm65_mock_eval")
    hw = cfg.cluster.node_groups[0].hardware.configs[0]
    assert hw.address == "192.0.2.1" and hw.allow_motion is True
    params = cfg.env.eval.override_cfg
    assert params.is_dummy is True and params.center_deg == CENTER
    assert params.goal_m == GOAL and params.segment_check is None
    assert cfg.env.eval.max_episode_steps == params.horizon == 100
    with stock_evaluation(cfg) as env:
        obs, info = env.reset()
        assert env.observation_space.contains(obs)
        assert info["distance_m"] == pytest.approx(0.150, abs=1e-4)


@pytest.fixture
def hardware_eval(monkeypatch):
    monkeypatch.setattr("realman.robot.vendor_sdk", lambda: mock)
    monkeypatch.setenv("RM65_ADDRESS", "127.0.0.1")
    return recipe("rm65_real_eval", f"env.eval.override_cfg.segment_check={SITE_CHECK}")


@pytest.fixture
def device(monkeypatch, hardware_eval):
    class Device(mock.RoboticArm):
        def rm_create_robot_arm(self, address, port):
            assert address == "127.0.0.1"
            return super().rm_create_robot_arm(address, port)

    device = Device()
    device.joints = CENTER.copy()
    device.rm_movej = Mock(wraps=device.rm_movej)
    device.rm_set_arm_stop = Mock(return_value=0)
    monkeypatch.setattr("realman.robot._client", lambda: device)
    hardware_eval.cluster.node_groups[0].hardware.configs[0].allow_motion = True
    return device


def test_hardware_recipe_defaults(hardware_eval, monkeypatch):
    hw = hardware_eval.cluster.node_groups[0].hardware.configs[0]
    assert hw.allow_motion is False and hw.address == "127.0.0.1"
    params = recipe("rm65_real_eval").env.eval.override_cfg
    assert params.is_dummy is False and params.goal_seed is None
    assert params.center_deg == CENTER and params.goal_m == GOAL
    assert params.segment_check is None
    monkeypatch.delenv("RM65_ADDRESS")
    hw = recipe("rm65_real_eval").cluster.node_groups[0].hardware.configs[0]
    with pytest.raises(InterpolationResolutionError, match="RM65_ADDRESS"):
        _ = hw.address


def test_hardware_runs_without_segment_check(device, hardware_eval, tmp_path):
    hardware_eval.env.eval.override_cfg.segment_check = None
    with stock_evaluation(hardware_eval) as env:
        env.reset()
        env.step(np.ones(6))
        assert env.unwrapped.steps == 1
    CHECK.assert_not_called()
    device.rm_movej.assert_called_once()
    header, start, step = (tmp_path / "rm65_distance.csv").read_text().splitlines()
    assert header == "step,distance_mm"
    assert start.startswith("0,150.") and step.startswith("1,")


def test_segment_check_gates_each_move(device, hardware_eval):
    CHECK.side_effect = [True, False]
    with stock_evaluation(hardware_eval) as env:
        env.reset()
        CHECK.assert_not_called()
        env.step(np.ones(6))
        with pytest.raises(RuntimeError, match="segment_check"):
            env.step(np.zeros(6))
        assert not env.unwrapped.robot.is_connected
    start, end = CHECK.call_args_list[0].args
    np.testing.assert_allclose(start, np.deg2rad(CENTER), atol=1e-6)
    np.testing.assert_allclose(device.joints, np.rad2deg(end), atol=1e-5)
    device.rm_movej.assert_called_once()


@pytest.mark.parametrize(
    "case", ["disabled", "mock_flag", "trace", "recovery", "random_goal"]
)
def test_hardware_defaults_deny_connection(hardware_eval, case, monkeypatch):
    hw = hardware_eval.cluster.node_groups[0].hardware.configs[0]
    params = hardware_eval.env.eval.override_cfg
    if case != "disabled":
        hw.allow_motion = True
    if case == "recovery":
        hw.enable_fault_recovery = True
    if case == "mock_flag":
        monkeypatch.setenv("RLINF_ROBOT_MOCKS", "1")
    if case == "trace":
        params.trace_path = "relative.csv"
    if case == "random_goal":
        params.goal_m = None
    with pytest.raises(ValueError):
        stock_evaluation(hardware_eval)


@pytest.mark.parametrize("case", ["start", "trace"])
def test_reset_refuses_to_start(device, hardware_eval, tmp_path, case):
    trace = tmp_path / "rm65_distance.csv"
    if case == "start":
        device.joints[0] += 1
        error, match = RuntimeError, "Measured start"
    else:
        trace.write_text("previous")
        error, match = FileExistsError, None
    with stock_evaluation(hardware_eval) as env, pytest.raises(error, match=match):
        env.reset()
    device.rm_movej.assert_not_called()
    if case == "trace":
        assert trace.read_text() == "previous"


def test_policy_observes_measured_position(device, hardware_eval):
    def biased(joint, **kwargs):
        device.joints = list(joint)
        device.joints[0] -= 0.008
        return 0

    device.rm_movej.side_effect = biased
    with stock_evaluation(hardware_eval) as env:
        env.reset()
        obs, *_ = env.step(np.ones(6))
        q = np.rad2deg(obs["state"]["arm_joint_position"])
        assert q[0] == pytest.approx(0.332, abs=1e-5)
        device.rm_movej.assert_called_once()


@pytest.mark.parametrize(
    "case, message",
    [
        ("stale", r"J1 shifted by \+0\.030"),
        ("late_drift", "since the last observation"),
        ("stop", "Stop requested"),
        ("timeout", "move failed"),
    ],
)
def test_hardware_faults(device, hardware_eval, case, message):
    def drift(*_):
        device.joints[0] += 0.03
        return True

    if case == "stale":
        CHECK.side_effect = drift
    if case == "late_drift":

        def read_limits():
            drift()
            return 0, [360.0] * 6

        device.rm_get_joint_max_pos = read_limits
    with stock_evaluation(hardware_eval) as env:
        env.reset()
        if case == "stop":
            env.unwrapped.request_stop()
        if case == "timeout":
            device.rm_movej.return_value = -5
        with pytest.raises(RuntimeError, match=message):
            env.step(np.ones(6))
        assert not env.unwrapped.robot.is_connected
        if case == "timeout":
            device.rm_movej.assert_called_once()
            device.rm_set_arm_stop.assert_called_once()
        else:
            device.rm_movej.assert_not_called()


@pytest.mark.skipif(
    not os.getenv("RM65_BENCHMARK_WEIGHTS"), reason="requires a trained SAC checkpoint"
)
def test_seeded_benchmark(stock_env):
    """Compare a trusted full checkpoint with random actions on identical goals."""
    import torch
    from rlinf.models.embodiment.mlp_policy.mlp_policy import MLPPolicy

    weights = Path(os.environ["RM65_BENCHMARK_WEIGHTS"]).resolve(strict=True)
    cfg = recipe("rm65_mock_eval").env.eval
    cfg.override_cfg.goal_seed = None
    cfg.override_cfg.goal_m = None  # sample a new goal for every seed
    agent = MLPPolicy(19, 6, 1, add_value_head=False, add_q_head=True)
    agent.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    agent.eval()
    rng = torch.Generator().manual_seed(12345)
    with stock_env(cfg, 1, 0, 1, None) as env, torch.inference_mode():
        for policy in ("sac", "random"):
            successes = 0
            for seed in range(300000, 300100):
                obs, _ = env.reset(seed=seed)
                for _ in range(cfg.max_episode_steps):
                    if policy == "sac":
                        action, _ = agent.predict_action_batch(obs, mode="eval")
                    else:
                        action = torch.rand(6, generator=rng) * 2 - 1
                    obs, _, reached, timeout, info = env.step(action.reshape(1, 6))
                    if reached.item() or timeout.item():
                        success = info["episode"]["success_once"].item()
                        assert (
                            success
                            == reached.item()
                            == (info["distance_m"][0] <= cfg.override_cfg.tolerance_m)
                        )
                        successes += int(success)
                        break
                else:
                    pytest.fail(f"Missing episode boundary for seed {seed}")
            print(f"{policy}: {successes}/100")
