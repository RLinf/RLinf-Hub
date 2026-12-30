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

"""QC tensor components and lazy RLinf extension registration."""

from .model import QCFlowActorCritic, score_action_candidates, select_best_chunk
from .targets import chunked_td_target

__all__ = [
    "QCFlowActorCritic",
    "chunked_td_target",
    "register",
    "score_action_candidates",
    "select_best_chunk",
]


def register() -> None:
    """Register the QC policy and lazy ManiSkill vector environment factory."""
    from rlinf.envs.install.manifest import EnvManifest
    from rlinf.envs.registry import EnvRegistry
    from rlinf.models import register_model

    from .policy import build_qc_policy

    register_model("qc_flow", build_qc_policy, category="embodied", force=True)
    EnvRegistry.register(
        EnvManifest(
            name="qc_maniskill",
            mode="vector",
            loader="qc.env:QCManiskillEnv",
        ),
        override=True,
    )
