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

import json
import random

from omegaconf import DictConfig


def states() -> bytes:
    rows = [
        f"{suite}_t{task}:{trial}"
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
        for task in range(10)
        for trial in range(35)
    ]
    random.Random(0).shuffle(rows)
    return "".join(
        json.dumps({"prompt": row, "answer": row}) + "\n" for row in rows
    ).encode()


def check_staleness(cfg: DictConfig) -> None:
    """Reject obvious queue overcommit; slow episodes may still expire."""
    rb, batch = cfg.rollout_buffer, int(cfg.data.rollout_batch_size)
    buffered = (
        int(rb.max_buffered_groups) if rb.max_buffered_groups is not None else 2 * batch
    )
    depth = (int(rb.max_inflight_groups) + buffered) / batch
    if depth > int(cfg.agentloop.max_actor_accept_staleness):
        raise ValueError(
            f"(max_inflight_groups + max_buffered_groups) / rollout_batch_size = {depth:g} steps of "
            f"groups ahead exceeds max_actor_accept_staleness {cfg.agentloop.max_actor_accept_staleness}"
        )
