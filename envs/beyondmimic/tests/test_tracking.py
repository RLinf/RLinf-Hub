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

import os
from pathlib import Path

import numpy as np
import pytest
from beyondmimic_hub.tracking import train, validate
from omegaconf import OmegaConf


@pytest.fixture
def config(tmp_path):
    cfg = OmegaConf.load(Path(__file__).parents[1] / "configs/g1.yaml")
    cfg.motion = str(tmp_path / "motion.npz")
    cfg.output_dir = str(tmp_path / "start")
    return cfg


def write_motion(path, **changes):
    xyz = np.zeros((2, 30, 3))
    fields = {
        "fps": 50,
        "joint_pos": np.zeros((2, 29)),
        "joint_vel": np.zeros((2, 29)),
        "body_pos_w": xyz,
        "body_lin_vel_w": xyz,
        "body_ang_vel_w": xyz,
        "body_quat_w": np.tile([1.0, 0.0, 0.0, 0.0], (2, 30, 1)),
    }
    np.savez(path, **(fields | changes))


def test_device_contract(config):
    write_motion(config.motion)
    validate(config)
    config.device = "cuda"
    with pytest.raises(ValueError, match="gpu_rank"):
        validate(config)
    config.gpu_rank = 0
    validate(config)
    config.device = "cpu"
    with pytest.raises(ValueError, match="gpu_rank"):
        validate(config)


@pytest.mark.parametrize(
    "key,value",
    [
        ("fps", 30),
        ("joint_pos", np.zeros((2, 28))),
        ("body_quat_w", np.zeros((2, 29, 4))),
        ("joint_vel", np.full((2, 29), np.nan)),
    ],
)
def test_bad_motion(config, key, value):
    write_motion(config.motion, **{key: value})
    with pytest.raises(ValueError):
        validate(config)


@pytest.mark.parametrize(
    "key,value", [("iterations", 0), ("num_envs", -1), ("seed", True)]
)
def test_bad_run(config, key, value):
    config[key] = value
    with pytest.raises(ValueError, match=key):
        validate(config)


def test_missing_resume(config):
    config.resume = config.motion
    with pytest.raises(FileNotFoundError):
        validate(config)


@pytest.mark.skipif(not os.getenv("BEYONDMIMIC_MOTION"), reason="Requires a G1 motion")
def test_cpu_update_and_resume(config, tmp_path):
    config.motion = os.environ["BEYONDMIMIC_MOTION"]
    for iteration, folder in enumerate(("first", "second"), start=1):
        config.output_dir = str(tmp_path / folder)
        validate(config)
        result = train(config)
        assert result["iterations_completed"] == iteration
        assert result["transitions"] == 48
        assert result["max_actor_delta"] > 0
        config.resume = result["checkpoint"]
        assert Path(config.resume).is_file()

        with pytest.raises(FileExistsError):
            validate(config)
