# Copyright 2027 The RLinf Authors.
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

"""Learner checkpoints. Simulator and replay are rebuilt on warm resume."""

import torch

from .train import REVISION


def save(path, models, learner, iteration, steps, state, seed, elapsed):
    temporary = path.with_suffix(".tmp")
    ema = learner.policy_average
    torch.save(
        {
            "version": 1,
            "revision": REVISION,
            "seed": seed,
            "iteration": iteration,
            "sim_steps": steps,
            "elapsed": elapsed,
            "schedule": state,
            "models": {name: obj.state_dict() for name, obj in models.items()},
            "soap_steps": learner.opt_pi.steps,
            "ema_updates": ema.updates,
            "averaged_updates": ema.averaged_updates,
            "norms": learner._gn_ring,
            "position": learner._gn_pos,
        },
        temporary,
    )
    temporary.replace(path)


def restore(cfg, models, learner):
    ck = torch.load(cfg.resume, weights_only=True, map_location=learner._gn_ring.device)
    if (
        ck.get("version") != 1
        or ck.get("revision") != REVISION
        or ck.get("seed") != cfg.seed
        or not 0 < ck["iteration"] < cfg.iterations
    ):
        raise ValueError("Incompatible checkpoint or invalid target iteration")
    for name, obj in models.items():
        obj.load_state_dict(ck["models"][name])
    learner.opt_pi.steps = ck["soap_steps"]
    learner.policy_average.updates = ck["ema_updates"]
    learner.policy_average.averaged_updates = ck["averaged_updates"]
    learner._gn_ring.copy_(ck["norms"])
    learner._gn_pos = ck["position"]
    return ck["iteration"], ck["sim_steps"], ck["schedule"], ck["elapsed"]
