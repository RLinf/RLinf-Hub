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

"""Launch a single RLinf worker for the BeyondMimic tracking task."""

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from beyondmimic_hub.tracking import train, validate


def launch(cfg: DictConfig):
    import ray
    from rlinf.scheduler import (
        Cluster,
        NodePlacementStrategy,
        PackedPlacementStrategy,
        Worker,
    )

    class TrackingWorker(Worker):
        def run_ppo(self, config):
            return train(config)

    placement = (
        NodePlacementStrategy([0])
        if cfg.device == "cpu"
        else PackedPlacementStrategy(cfg.gpu_rank, cfg.gpu_rank)
    )
    try:
        group = TrackingWorker.create_group().launch(
            Cluster(num_nodes=1), name="g1_tracking", placement_strategy=placement
        )
        [result] = group.run_ppo(cfg).wait()
        return result
    finally:
        ray.shutdown()


@hydra.main(version_base="1.3", config_path="../configs", config_name="g1")
def main(cfg: DictConfig) -> None:
    for key in ("motion", "output_dir", "resume"):
        if cfg[key] is not None:
            cfg[key] = to_absolute_path(cfg[key])
    validate(cfg)
    print(launch(cfg))


if __name__ == "__main__":
    main()
