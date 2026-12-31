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

"""Per-environment episode state for chunked LingBot-VA rollouts."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LingbotVAEpisodeState:
    """Episode state carried between LingBot-VA inference chunks.

    Attributes:
        prompt: Instruction the native server was reset with.
        first_obs: Camera inputs of the initial observation. Every chunk
            request resends them, as the LingBot-VA client does; the native
            server only reads them for the first chunk.
        first_chunk: True until the first action chunk was generated.
        prev_model_action: Full native action chunk ``(C, F, S)`` that produced
            the previously executed controls.
        pending_kv: Key-frame observations and the action chunk they follow,
            waiting for the next ``predict_action_batch`` call.
    """

    prompt: str | None = None
    first_obs: dict[str, np.ndarray] | None = None
    first_chunk: bool = True
    prev_model_action: np.ndarray | None = None
    pending_kv: tuple[list[dict[str, np.ndarray]], np.ndarray] | None = field(
        default=None
    )

    def reset(self, prompt: str) -> None:
        """Start a new episode for ``prompt``."""
        self.prompt = prompt
        self.first_obs = None
        self.first_chunk = True
        self.prev_model_action = None
        self.pending_kv = None
