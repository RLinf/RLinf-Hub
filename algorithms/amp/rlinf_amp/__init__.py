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

"""RLinf extension for the H1 transition discriminator."""

__all__ = ["register"]


def _build_discriminator(cfg, torch_dtype):
    from .reward import StyleDiscriminator

    return StyleDiscriminator().to(dtype=torch_dtype)


def register() -> None:
    """Expose the reward and discriminator to RLinf in each process."""
    from rlinf.algorithms.rewards import register_reward, reward_registry
    from rlinf.models import _MODEL_REGISTRY, register_model

    from .reward import H1StyleReward

    name = "amp_h1"
    if _MODEL_REGISTRY.get(name, _build_discriminator) is not _build_discriminator:
        raise ValueError(f"Conflicting model registration for {name}")
    if reward_registry.get(name, H1StyleReward) is not H1StyleReward:
        raise ValueError(f"Conflicting reward registration for {name}")
    register_model(name, _build_discriminator, category="reward", force=True)
    if name not in reward_registry:
        register_reward(name, H1StyleReward)
