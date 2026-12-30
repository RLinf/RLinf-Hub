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

"""ManiSkill chunk adapter that stops each replay row at its first boundary."""

from __future__ import annotations

from typing import Any

import torch
from mani_skill.utils.common import torch_clone_dict
from rlinf.envs.sim.maniskill.maniskill_env import ManiskillEnv

from .chunking import mask_inactive_action, replace_batch_rows, summarize_chunk


class QCManiskillEnv(ManiskillEnv):
    """Preserve executed-step masks while keeping RLinf's chunk-tail done API."""

    def __init__(
        self,
        cfg,
        num_envs,
        seed_offset,
        total_num_processes,
        worker_info,
        record_metrics=True,
    ):
        if cfg.ignore_terminations:
            raise ValueError("QC requires env.ignore_terminations=false")
        super().__init__(
            cfg,
            num_envs,
            seed_offset,
            total_num_processes,
            worker_info,
            record_metrics=record_metrics,
        )

    def _calc_step_reward(self, reward: torch.Tensor, info: dict) -> torch.Tensor:
        """Convert ManiSkill's Boolean sparse success reward before subtraction."""
        if reward.dtype == torch.bool:
            reward = reward.float()
        return super()._calc_step_reward(reward, info)

    def reset(
        self,
        *,
        seed: int | list[int] | None = None,
        options: dict | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Clear stale PickCube contacts from reset observations."""
        observations, info = super().reset(seed=seed, options=options)
        if (
            self.cfg.init_params.id != "PickCube-v1"
            or self.env.unwrapped.obs_mode != "state"
        ):
            return observations, info

        env_idx = (options or {}).get("env_idx", slice(None))
        grasped = info["is_grasped"]
        if not grasped[env_idx].any():
            return observations, info

        # PickCube starts ungrasped, but CPU contact forces can survive reset.
        info["is_grasped"] = grasped.clone()
        info["is_grasped"][env_idx] = False
        raw_obs = self.env.unwrapped.get_obs(info)
        return self._wrap_obs(raw_obs, infos=info), info

    def chunk_step(self, chunk_actions):
        """Execute active rows and retain the first terminal state in each chunk."""
        if not isinstance(chunk_actions, torch.Tensor):
            chunk_actions = torch.as_tensor(chunk_actions, device=self.device)
        chunk_actions = chunk_actions.to(self.device)
        if chunk_actions.ndim != 3 or chunk_actions.shape[0] != self.num_envs:
            raise ValueError(
                f"actions must have shape [num_envs, chunk, action_dim], got {tuple(chunk_actions.shape)}"
            )

        active = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        observations: list[dict[str, Any]] = []
        rewards: list[torch.Tensor] = []
        terminations: list[torch.Tensor] = []
        truncations: list[torch.Tensor] = []
        infos: list[dict[str, Any]] = []
        terminal_info = None
        for action in chunk_actions.unbind(dim=1):
            executed = active.clone()
            action = mask_inactive_action(action, executed)
            obs, reward, terminated, truncated, info = self.step(
                action, auto_reset=False
            )
            boundary = (terminated | truncated) & executed
            if boundary.any():
                terminal_info = (
                    torch_clone_dict(info)
                    if terminal_info is None
                    else replace_batch_rows(terminal_info, info, boundary)
                )
            active &= ~boundary
            observations.append(obs)
            rewards.append(reward)
            terminations.append(terminated & executed)
            truncations.append(truncated & executed)
            infos.append(info)

        rewards_tensor = torch.stack(rewards, dim=1)
        terminations_tensor = torch.stack(terminations, dim=1)
        truncations_tensor = torch.stack(truncations, dim=1)
        result = summarize_chunk(
            observations, rewards_tensor, terminations_tensor, truncations_tensor
        )
        dones = result["terminations"][:, -1] | result["truncations"][:, -1]
        final_info = infos[-1]
        if terminal_info is not None and dones.any():
            final_info = replace_batch_rows(final_info, terminal_info, dones)
        if dones.any() and self.auto_reset:
            observations[-1], final_info = self._handle_auto_reset(
                dones, result["final_observation"], final_info
            )
        elif dones.any():
            final_info["final_observation"] = result["final_observation"]
            final_info["_final_observation"] = dones

        final_info["executed_mask"] = result["executed_mask"]
        infos[-1] = final_info
        return (
            observations,
            result["rewards"],
            result["terminations"],
            result["truncations"],
            infos,
        )
