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
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from humanoid_mimicgen_hub.replay import Episode
from hydra import compose, initialize_config_dir


def test_replay_dataset_override():
    configs = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(configs)):
        recipe = compose(
            config_name="pushbutton_replay", overrides=["dataset=recorded"]
        )
    assert recipe.dataset == "recorded"


@pytest.mark.parametrize("task_name", ["LMPushButton", "LMPickPlace"])
def test_recorded_episode_contract(monkeypatch, tmp_path, task_name):
    dataset = tmp_path / "episode"
    states = np.array([[1.0, 2.0], [3.0, 4.0]])
    actions = np.array([[0.5, -0.5]])
    frames = {
        "data/demo_1/states": states,
        "data/demo_1/wbc_goal": actions,
        "data/demo_1/model_file": "scene.xml",
    }
    recorded = {"robot": "G1", "task_name": task_name}
    config = SimpleNamespace(**recorded, controller_initial_base_height=0.8)
    playback = SimpleNamespace(
        ActionEnv=Mock(),
        PlaybackConfig=SimpleNamespace(from_dict=Mock(return_value=config)),
        get_task_success=Mock(return_value=True),
        load_playback_dataset=Mock(return_value=([7], frames, recorded)),
    )
    runtime = SimpleNamespace(get_env=Mock())
    monkeypatch.setitem(sys.modules, "humanoidmimicgen.dataset_playback", playback)
    monkeypatch.setitem(sys.modules, "humanoidmimicgen.wbc_runtime", runtime)

    if task_name != "LMPushButton":
        with pytest.raises(ValueError, match="Expected G1 LMPushButton"):
            Episode(dataset)
        runtime.get_env.assert_not_called()
        return

    env = playback.ActionEnv.return_value
    env.step_recorded.return_value = (
        None,
        np.float32(0.75),
        np.bool_(False),
        np.bool_(True),
        {},
    )
    env.base_env.sim.get_state.return_value = states[1:]
    episode = Episode(dataset)
    playback.load_playback_dataset.assert_called_once_with(
        dataset, 1, action_source="recorded"
    )
    runtime.get_env.assert_called_once_with(config, onscreen=False, offscreen=False)
    env.reset.assert_called_once_with(seed=7)
    (restored,), _ = env.reset_to.call_args
    np.testing.assert_array_equal(restored["states"], states[0])
    assert restored["model_file"] == "scene.xml"

    action = episode.actions[0]
    state, reward, terminated, truncated, success = episode.step(action)
    env.step_recorded.assert_called_once_with(action)
    playback.get_task_success.assert_called_once_with(env)
    np.testing.assert_array_equal(state, states[1])
    assert type(reward) is float and reward == 0.75
    assert terminated is False and truncated is True and success is True
    episode.close()
    env.close.assert_called_once_with()
