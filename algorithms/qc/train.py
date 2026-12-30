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

"""Launch Q-Chunking through RLinf's embodied runner and FSDP worker."""

from __future__ import annotations

import json
import os
from pathlib import Path

import hydra
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from qc import register
from qc.worker import QCFlowFSDPPolicy
from rlinf.config import validate_cfg
from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.scheduler import Cluster
from rlinf.utils.logging import get_logger
from rlinf.utils.placement import EmbodiedComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

_CONFIG_DIR = str(Path(__file__).resolve().parent / "configs")
logger = get_logger()


def validate_demo_reward_mode(cfg) -> None:
    """Prevent mixing demonstration and online rewards from different modes."""
    demos = cfg.algorithm.get("demo_buffer")
    if demos is None or not demos.get("load_path"):
        return
    path = Path(demos.load_path).parent / "manifest.json"
    expected = cfg.env.train.init_params.reward_mode
    if not path.is_file():
        if expected != "normalized_dense":
            raise ValueError(
                f"Expected a demonstration manifest at {path} for {expected} rewards"
            )
        return
    mode = json.loads(path.read_text(encoding="utf-8")).get(
        "reward_mode", "normalized_dense"
    )
    if mode != expected:
        raise ValueError(f"{path} records {mode} rewards, but training uses {expected}")


@hydra.main(version_base="1.1", config_path=_CONFIG_DIR, config_name="qc_maniskill")
def main(cfg) -> None:
    """Register QC and launch actor, rollout, env, and embodied runner groups."""
    extension = os.environ.get("RLINF_EXT_MODULE")
    if extension not in (None, "qc"):
        raise ValueError(f"Expected RLINF_EXT_MODULE='qc', got {extension!r}.")
    os.environ["RLINF_EXT_MODULE"] = "qc"
    register()
    only_eval = cfg.runner.only_eval
    if only_eval:
        checkpoint = cfg.runner.ckpt_path
        if not checkpoint or not Path(checkpoint).is_file():
            raise ValueError(
                "Set runner.ckpt_path to an existing full_weights.pt file."
            )
        cfg.runner.task_type = "embodied_eval"
        cfg.rollout.model = cfg.actor.model
    else:
        validate_demo_reward_mode(cfg)
    cfg = validate_cfg(cfg)
    logger.info(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(
        cluster_cfg=cfg.cluster,
        distributed_log_dir=cfg.runner.per_worker_log_path,
    )
    placement = EmbodiedComponentPlacement(cfg, cluster)

    rollout_group = MultiStepRolloutWorker.create_group(cfg, placement).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=placement.get_strategy("rollout"),
    )
    env_group = EnvWorker.create_group(cfg).launch(
        cluster,
        name=cfg.env.group_name,
        placement_strategy=placement.get_strategy("env"),
    )

    if only_eval:
        runner = EmbodiedEvalRunner(cfg=cfg, rollout=rollout_group, env=env_group)
    else:
        actor_group = QCFlowFSDPPolicy.create_group(cfg).launch(
            cluster,
            name=cfg.actor.group_name,
            placement_strategy=placement.get_strategy("actor"),
        )
        runner = EmbodiedRunner(
            cfg=cfg, actor=actor_group, rollout=rollout_group, env=env_group
        )
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
