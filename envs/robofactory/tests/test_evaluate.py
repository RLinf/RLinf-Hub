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
from gymnasium.spaces import Box
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from robofactory_rlinf.evaluate import evaluate, random_policy

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_random_policy_repeats_with_same_space_seed():
    action_space = Box(-1, 1, shape=(16,), dtype=np.float32)
    action_space.seed(9)
    action = random_policy(np.zeros(76), action_space)
    action_space.seed(9)
    assert action_space.contains(action)
    np.testing.assert_array_equal(action, random_policy(np.zeros(76), action_space))


@pytest.mark.skipif(
    os.environ.get("ROBOFACTORY_LIVE_TESTS") != "1",
    reason="requires installed RoboFactory, SAPIEN, and the official table asset",
)
def test_live_rollout_matches_native_observations_and_reports_episode_metrics():
    import gymnasium as gym
    from robofactory.tasks import TwoRobotsStackCubeEnv

    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        cfg = compose(
            config_name="two_robots_stack_cube",
            overrides=["episodes=1", "max_episode_steps=4"],
        )
    native = gym.make(**OmegaConf.to_container(cfg.env.init_params, resolve=True))
    try:
        assert isinstance(native.unwrapped, TwoRobotsStackCubeEnv)
        np.random.seed(cfg.seed)
        native_obs, _ = native.reset(seed=cfg.seed)
        native_actions = {
            name: space.low + fraction * (space.high - space.low)
            for (name, space), fraction in zip(
                native.action_space.spaces.items(), (0.25, 0.75), strict=True
            )
        }
        joint_action = np.concatenate(tuple(native_actions.values()))
        expected_states = []
        for _ in range(cfg.max_episode_steps):
            expected_states.append(native_obs[0].cpu().numpy().copy())
            native_obs, _, _, truncated, info = native.step(native_actions)
        assert truncated
        assert not info["success"].item()
    finally:
        native.close()

    def fixed_policy(states, action_space):
        assert states.shape == (76,)
        assert action_space.shape == (16,)
        np.testing.assert_allclose(states, expected_states.pop(0), atol=1e-6)
        return joint_action

    assert evaluate(cfg, fixed_policy) == [
        {"seed": 0, "steps": 4, "success": False, "return": 0.0}
    ]
    assert not expected_states
