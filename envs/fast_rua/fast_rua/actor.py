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
import os

import torch
from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor


class RecipeActor(MAFSDPActor):
    def get_step_batch(self, channel):
        batch, results = super().get_step_batch(channel)
        self.received_groups = len(results)
        return batch, results

    def _sample(self):
        # Compare local shards without materializing a full FSDP parameter.
        parts = []
        for param in self.model.parameters():
            if param.requires_grad:
                local = param.to_local() if hasattr(param, "to_local") else param
                parts.append(local.detach().flatten()[:256].clone())
        return torch.cat(parts)

    def run_training(
        self, input_channel, do_offload=False, version=None, payload_channels=None
    ):
        before = self._sample()
        result = super().run_training(
            input_channel, do_offload, version, payload_channels
        )
        after = self._sample()
        row = {
            "rank": torch.distributed.get_rank(),
            "version": version,
            "groups": self.received_groups,
            "changed": bool(torch.isfinite(after).all() and (before != after).any()),
        }
        with open(
            os.path.join(os.environ["RUA_OUTPUT"], f"updates.{os.getpid()}.jsonl"), "a"
        ) as f:
            f.write(json.dumps(row) + "\n")
        return result
