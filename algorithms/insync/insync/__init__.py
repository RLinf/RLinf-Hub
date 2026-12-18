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

"""InSync EB-ALFRED single-turn planner extension entry point for RLinf."""

REWARD_NAME = "insync"
DATASET_NAME = "insync"
ADVANTAGE_NAME = "insync_turn"


def register() -> None:
    """Register the reward, the planner prompt dataset and the turn-level advantage in this process."""
    from rlinf.algorithms.registry import register_advantage
    from rlinf.algorithms.rewards import register_reward, reward_registry
    from rlinf.data.datasets.vlm.registry import VLMDatasetRegistry

    from .advantage import compute_insync_turn_advantages
    from .dataset import InsyncPlannerDataset
    from .reward import InsyncReward

    # register_reward asserts the name is free, so another reward class already
    # registered as "insync" fails here instead of being kept silently.
    if reward_registry.get(REWARD_NAME) is not InsyncReward:
        register_reward(REWARD_NAME, InsyncReward)
    VLMDatasetRegistry.register(DATASET_NAME)(InsyncPlannerDataset)
    register_advantage(ADVANTAGE_NAME, dynamic=True, requires_group_baseline=True)(
        compute_insync_turn_advantages
    )
