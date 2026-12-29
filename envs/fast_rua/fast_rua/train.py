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

import os
from pathlib import Path

import hydra
import torch.multiprocessing as mp
from rlinf.config import validate_cfg
from rlinf.data.datasets.reasoning import create_reasoning_datasets
from rlinf.models.tokenization.hf import hf_tokenizer
from rlinf.runners.async_agent_runner import AsyncAgentRunner
from rlinf.scheduler import Cluster, NodePlacementStrategy
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.workers.rollout.utils import (
    get_rollout_backend_worker,
    launch_session_server,
)
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker

from .actor import RecipeActor
from .inputs import check_staleness, states
from .loop import FastRuaAgentLoopWorker


@hydra.main(version_base="1.3", config_path="../configs", config_name="grpo")
def main(cfg) -> None:
    mp.set_start_method("spawn", force=True)
    check_staleness(cfg)
    cfg = validate_cfg(cfg)
    output = Path(os.environ["RUA_OUTPUT"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "states.jsonl").write_bytes(states())
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = ModelParallelComponentPlacement(cfg, cluster)
    rollout_strategy = placement.get_strategy("rollout")
    rollout_group = (
        get_rollout_backend_worker(cfg)
        .create_group(cfg, placement)
        .launch(
            cluster, name=cfg.rollout.group_name, placement_strategy=rollout_strategy
        )
    )
    rollout_placements = rollout_strategy.get_placement(cluster)
    agentloop_group = FastRuaAgentLoopWorker.create_group(cfg, placement).launch(
        cluster,
        name=cfg.agentloop.group_name,
        placement_strategy=NodePlacementStrategy(
            [p.cluster_node_rank for p in rollout_placements]
        ),
    )
    session_server, session_router = launch_session_server(
        cfg, cluster, rollout_strategy
    )
    actor_group = RecipeActor.create_group(cfg, placement).launch(
        cluster,
        name=cfg.actor.group_name,
        placement_strategy=placement.get_strategy("actor"),
    )
    tokenizer = hf_tokenizer(cfg.actor.tokenizer.tokenizer_model)
    train_ds, val_ds = create_reasoning_datasets(cfg, tokenizer)
    rollout_buffer = RolloutBufferWorker.create_group(cfg, train_ds).launch(
        cluster, name="RolloutBuffer", placement_strategy=NodePlacementStrategy([0])
    )
    runner = AsyncAgentRunner(
        cfg=cfg,
        placement=placement,
        train_dataset=train_ds,
        val_dataset=val_ds,
        rollout=rollout_group,
        inference=None,
        actor=actor_group,
        reward=None,
        agent_loop=agentloop_group,
        tool_workers={},
        rollout_buffer=rollout_buffer,
        session_server=session_server,
        session_router=session_router,
    )
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
