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

"""RLinf extension entry point for the TOPReward frozen-VLM world-model reward."""

__all__ = ["register"]


def register() -> None:
    """Register the ``wan_topreward`` world-model backend; safe to call repeatedly."""
    from rlinf.envs.sim.world_model.registry import register_backend

    from .backend import BACKEND_NAME, WanTopRewardBackend

    register_backend(BACKEND_NAME)(WanTopRewardBackend)
