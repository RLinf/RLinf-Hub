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


"""Train FlashSAC on one GPU with the synchronous RLinf runner."""

from pathlib import Path

import hydra
import torch.multiprocessing as mp
from flashsac.benchmark import checkpoint_rounds, method_name
from flashsac.worker import FlashSACFSDPPolicy, validate_flashsac
from rlinf.config import validate_cfg
from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import EmbodiedComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.rollout.utils import get_rollout_backend_worker


class BenchmarkRunner(EmbodiedRunner):
    """Apply the same environment-step schedule to validation and checkpointing."""

    def _maybe_eval_and_checkpoint(self, step):
        # RLinf increments global_step before this hook. Its step argument is zero-based.
        if self.global_step not in self.checkpoints:
            return {}
        return super()._maybe_eval_and_checkpoint(step)


@hydra.main(version_base="1.3", config_path="configs", config_name="maniskill_flashsac")
def main(cfg) -> None:
    run(cfg)


def run(cfg, *, actor_cls=None, rollout_cls=None):
    method = method_name(cfg)
    points = checkpoint_rounds(cfg) if "benchmark" in cfg else None
    if method == "flashsac":
        validate_flashsac(cfg)
        actor_cls = actor_cls or FlashSACFSDPPolicy
    elif points is None:
        raise ValueError(f"Use +experiment={method} for the PickCube baseline")
    elif method == "ppo4":
        from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

        actor_cls = EmbodiedFSDPActor
    else:
        from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy

        actor_cls = EmbodiedSACFSDPPolicy
    # Ray workers can start in a different directory from the driver.
    cfg.runner.logger.log_path = str(Path(cfg.runner.logger.log_path).resolve())
    cfg = validate_cfg(cfg)
    cluster = Cluster(
        cluster_cfg=cfg.cluster, distributed_log_dir=cfg.runner.per_worker_log_path
    )
    placement = EmbodiedComponentPlacement(cfg, cluster)
    actor = actor_cls.create_group(cfg).launch(
        cluster,
        name=cfg.actor.group_name,
        placement_strategy=placement.get_strategy("actor"),
    )
    rollout = (
        (rollout_cls or get_rollout_backend_worker(cfg))
        .create_group(cfg, placement)
        .launch(
            cluster,
            name=cfg.rollout.group_name,
            placement_strategy=placement.get_strategy("rollout"),
        )
    )
    env = EnvWorker.create_group(cfg).launch(
        cluster,
        name=cfg.env.group_name,
        placement_strategy=placement.get_strategy("env"),
    )
    runner_cls = BenchmarkRunner if points is not None else EmbodiedRunner
    runner = runner_cls(cfg=cfg, actor=actor, rollout=rollout, env=env, reward=None)
    if points is not None:
        runner.checkpoints = points
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
