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
"""Launch a synchronous FastTD3 job."""

import logging
from contextlib import ExitStack
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
from omegaconf import DictConfig
from rlinf.utils.ext_module import load_user_extension_module

from . import checked_loss
from .device import check_stream, cuda_active, execution
from .learning import Settings
from .session import managed_env, start


def validate(cfg: DictConfig) -> Settings:
    """Check all task overrides before allocating scheduler or simulation resources."""
    expected = {"backend", "worker", "steps", "checkpoint", "resume", "training"}
    if set(cfg) != expected:
        raise ValueError(f"Missing or unknown options: {sorted(set(cfg) ^ expected)}")
    if type(cfg.worker) is not bool:
        raise ValueError("worker must be true or false")
    if type(cfg.steps) is not int or cfg.steps < 1:
        raise ValueError("steps must be a positive integer")
    for key in ("checkpoint", "resume"):
        path = cfg[key]
        if path is not None and (not isinstance(path, str) or not path.strip()):
            raise ValueError(f"{key} must be a path or null")
    names = {field.name for field in fields(Settings)}
    if not isinstance(cfg.training, DictConfig):
        raise TypeError("training must be a mapping")
    if set(cfg.training) != names:
        raise ValueError(
            f"Missing or unknown training options: {sorted(set(cfg.training) ^ names)}"
        )
    settings = Settings(**cfg.training)
    if cfg.backend not in ("cpu", "cuda"):
        raise ValueError("Expected backend=cpu or cuda")
    if cfg.backend == "cuda" and (cfg.worker or settings.n != 1):
        raise ValueError("CUDA supports only worker=false and training.n=1")
    load_user_extension_module()
    checked_loss()
    return settings


def train(cfg: DictConfig) -> dict:
    """Run additional vector steps and report cumulative update counts."""
    c = validate(cfg)
    with ExitStack() as resources:
        with execution(cfg.backend) as device:
            run = start(c, cfg.resume, device=device)
            with managed_env(run.env):
                check_stream()
                reward = 0.0
                for _ in range(cfg.steps):
                    result = run.step()
                    check_stream()
                    reward += result["reward"]
                    if device.type == "cpu":
                        logging.getLogger(__name__).info(
                            "step %d %s", run.steps, result
                        )
                if cfg.checkpoint:
                    path = Path(cfg.checkpoint)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    staging = resources.enter_context(
                        TemporaryDirectory(dir=path.parent)
                    )
                    pending = Path(staging) / path.name
                    run.save(pending)
                    check_stream()
                summary = {
                    "transitions": run.steps * c.worlds,
                    "critic": run.agent.updates,
                    "actor": run.agent.updates // c.delay,
                    "discarded": run.discarded,
                    "run_reward_sum": float(reward),
                }
        if cfg.checkpoint:
            if cuda_active():
                # An outer scope can still fail. Publish only a fresh name,
                # atomically refusing even dangling links or racing writers.
                path.hardlink_to(pending)
            else:
                pending.replace(path)
        return summary


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    """Dispatch one blocking training call."""
    validate(cfg)
    if cfg.worker:
        from rlinf.scheduler import Cluster, NodePlacementStrategy

        from .worker import FastTD3Worker

        group = FastTD3Worker.create_group().launch(
            cluster=Cluster(num_nodes=1),
            placement_strategy=NodePlacementStrategy([0]),
            name="FastTD3",
        )
        try:
            result = group.fit(cfg).wait()[0]
        finally:
            group.shutdown()
    else:
        result = train(cfg)
    logging.getLogger(__name__).info("FastTD3 %s", result)


if __name__ == "__main__":
    main()
