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

"""CPU tests for QC chunk boundary preservation."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from prepare_pickcube_demos import (
    _pack_episode,
    _replay_episode,
    restore_pickcube_start,
)
from qc.chunking import mask_inactive_action, replace_batch_rows, summarize_chunk


def test_chunk_boundary_mask_and_observation_are_per_environment():
    observations = [
        {"states": torch.tensor([[10.0], [20.0]])},
        {"states": torch.tensor([[11.0], [21.0]])},
        {"states": torch.tensor([[12.0], [22.0]])},
        {"states": torch.tensor([[13.0], [23.0]])},
    ]
    result = summarize_chunk(
        observations,
        torch.tensor([[1.0, 2.0, 9.0, 9.0], [1.0, 2.0, 3.0, 4.0]]),
        torch.tensor([[False, True, False, False], [False, False, False, False]]),
        torch.tensor([[False, False, False, False], [False, False, True, False]]),
    )

    assert result["executed_mask"].tolist() == [
        [True, True, False, False],
        [True, True, True, False],
    ]
    assert result["rewards"].tolist() == [[1.0, 2.0, 0.0, 0.0], [1.0, 2.0, 3.0, 0.0]]
    assert result["terminations"].tolist() == [[False, False, False, True], [False] * 4]
    assert result["truncations"].tolist() == [[False] * 4, [False, False, False, True]]
    assert result["final_observation"]["states"].tolist() == [[11.0], [22.0]]


def test_terminal_episode_info_replaces_only_finished_rows():
    current = {
        "episode": {"return": torch.tensor([99.0, 12.0])},
        "success": torch.tensor([False, False]),
    }
    boundary = {
        "episode": {"return": torch.tensor([3.0, 7.0])},
        "success": torch.tensor([True, True]),
    }

    merged = replace_batch_rows(current, boundary, torch.tensor([True, False]))

    assert merged["episode"]["return"].tolist() == [3.0, 12.0]
    assert merged["success"].tolist() == [True, False]


def test_done_environment_rows_receive_no_later_policy_action():
    action = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    masked = mask_inactive_action(action, torch.tensor([False, True]))
    assert masked.tolist() == [[0.0, 0.0], [3.0, 4.0]]


def test_paired_demo_chunks_preserve_primitive_transitions():
    actions = torch.arange(28, dtype=torch.float32).reshape(7, 4)
    states = [torch.full((1, 42), float(step)) for step in range(6)]
    rewards = torch.arange(5, dtype=torch.float32)
    h1 = _pack_episode(actions, states, rewards, True, False, 1, 50)
    h4 = _pack_episode(actions, states, rewards, True, False, 4, 50)

    mask = h4.forward_inputs["executed_mask"].reshape(-1)
    assert mask.tolist() == [True, True, True, True, True, False, False, False]
    torch.testing.assert_close(
        h4.actions.reshape(-1, 4)[mask], h1.actions.reshape(-1, 4)
    )
    torch.testing.assert_close(h4.rewards.reshape(-1)[mask], h1.rewards.reshape(-1))
    torch.testing.assert_close(h4.curr_obs["states"], h1.curr_obs["states"][::4])
    torch.testing.assert_close(h4.next_obs["states"], h1.next_obs["states"][[3, 4]])
    assert h4.terminations.flatten().tolist() == [False] * 7 + [True]
    assert not h4.truncations.any()


def test_demo_reset_observation_ignores_stale_grasp_contact():
    env = Mock()
    base = env.env.unwrapped
    base.get_info.return_value = {"is_grasped": torch.tensor([True])}
    base.get_obs.side_effect = lambda info: info["is_grasped"].unsqueeze(-1)
    env._wrap_obs.side_effect = lambda obs, infos: {"states": obs}
    episode = {"episode_seed": 17, "reset_kwargs": {}}
    source = {"env_states": {"actors": {"cube": torch.arange(2).numpy()}}}

    obs = restore_pickcube_start(env, source, episode)

    env.reset.assert_called_once_with(seed=17, options={})
    restored_cube = base.set_state_dict.call_args.args[0]["actors"]["cube"]
    assert restored_cube.tolist() == [0]
    assert obs["states"].tolist() == [[False]]


def test_demo_replay_stores_bounded_actions_for_both_horizons():
    env = Mock()
    env.env.action_space.shape = (4,)
    env.env.action_space.low = [-1.0] * 4
    env.env.action_space.high = [1.0] * 4
    env.cfg.max_episode_steps = 50
    env.env.unwrapped.get_info.return_value = {"is_grasped": torch.tensor([False])}
    env._wrap_obs.return_value = {"states": torch.zeros(1, 42)}
    env.step.return_value = (
        {"states": torch.ones(1, 42)},
        torch.tensor([0.5]),
        torch.tensor([True]),
        torch.tensor([False]),
        {"success": torch.tensor([True])},
    )
    raw = torch.tensor([[2.0, -3.0, 0.2, 4.0]])
    source = {"env_states": {}, "actions": raw.numpy()}
    episode = {"episode_seed": 17, "reset_kwargs": {}}

    chunks, steps = _replay_episode(env, source, episode)

    assert steps == 1
    torch.testing.assert_close(env.step.call_args.args[0], raw)
    for horizon, chunk in chunks.items():
        torch.testing.assert_close(
            chunk.actions.reshape(horizon, 4)[0], torch.tensor([1.0, -1.0, 0.2, 1.0])
        )
        assert chunk.forward_inputs["executed_mask"].sum().item() == 1


def test_pickcube_boolean_sparse_reward_is_numeric():
    from qc.env import QCManiskillEnv

    env = object.__new__(QCManiskillEnv)
    env.cfg = SimpleNamespace(reward_mode="raw")
    env.use_rel_reward = False
    env.prev_step_reward = torch.zeros(2)

    actual = env._calc_step_reward(torch.tensor([False, True]), {})
    torch.testing.assert_close(actual, torch.tensor([0.0, 1.0]))


@pytest.mark.parametrize("reset_rows", [None, [0]])
def test_pickcube_reset_clears_stale_grasp_only_for_reset_rows(reset_rows):
    pytest.importorskip("mani_skill")
    from qc.env import QCManiskillEnv

    env = object.__new__(QCManiskillEnv)
    env.cfg = SimpleNamespace(
        init_params=SimpleNamespace(id="PickCube-v1"), wrap_obs_mode="simple"
    )
    env.seed = 12
    env.use_fixed_reset_state_ids = False
    env.record_metrics = False
    env.prev_step_reward = torch.ones(2)
    sdk = Mock(spec=["reset", "unwrapped"])
    sdk.unwrapped = SimpleNamespace(num_envs=2, device="cpu", obs_mode="state")
    sdk.unwrapped.get_obs = lambda info: info["is_grasped"].unsqueeze(1)
    stale = torch.tensor([True, True])
    sdk.reset.return_value = stale.unsqueeze(1), {"is_grasped": stale}
    env.env = sdk

    options = None if reset_rows is None else {"env_idx": torch.tensor(reset_rows)}
    observations, info = env.reset(options=options)

    expected = torch.tensor([False, reset_rows is not None])
    torch.testing.assert_close(info["is_grasped"], expected)
    torch.testing.assert_close(observations["states"], expected.unsqueeze(1))
    assert stale.all()
