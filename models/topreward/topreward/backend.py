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

"""The Wan world model scored by :class:`TOPRewardModel` instead of a ResNet."""

from __future__ import annotations

from typing import Optional, Sequence

from omegaconf import OmegaConf
from rlinf.envs.sim.world_model.backend.wan import WanBackend

from .reward_model import TOPRewardModel

BACKEND_NAME = "wan_topreward"


class WanTopRewardBackend(WanBackend):
    """``WanBackend`` whose reward model is a frozen VLM.

    Generation is unchanged. ``env.reward_model`` takes the keyword arguments of
    :class:`TOPRewardModel`, with ``from_pretrained`` as the VLM path.
    """

    _reward_model: Optional[TOPRewardModel] = None

    @staticmethod
    def load_reward_model(cfg) -> TOPRewardModel:
        rm_cfg = OmegaConf.to_container(cfg.reward_model, resolve=True)
        rm_cfg.pop("type", None)
        return TOPRewardModel(
            model_path=rm_cfg.pop("from_pretrained"),
            chunk=cfg.chunk,
            **rm_cfg,
        )

    def reward_instructions(self, env) -> list[str]:
        # The env builds the reward model after the backend, so it is picked up here,
        # before the first score and therefore before any history needs dropping.
        self._reward_model = env.reward_model
        return [
            env.task_descriptions[env_idx]
            for env_idx in range(env.num_envs)
            for _ in range(self.chunk)
        ]

    def close_session(self, env_ids: Sequence[int]) -> None:
        super().close_session(env_ids)
        # The env closes a slot's session when it restarts that slot, so the frames
        # cached for scoring must not carry into the next episode.
        if self._reward_model is not None:
            self._reward_model.reset_history(list(env_ids))
