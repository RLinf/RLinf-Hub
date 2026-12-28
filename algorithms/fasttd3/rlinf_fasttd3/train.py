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
from dataclasses import fields
from pathlib import Path

import hydra
from omegaconf import DictConfig
from rlinf.utils.ext_module import load_user_extension_module

from . import checked_loss
from .device import execution
from .learning import Settings
from .session import managed_env, start


def validate(cfg: DictConfig) -> Settings:
    """Check all task overrides before allocating scheduler or simulation resources."""
    expected = {"backend", "worker", "steps", "checkpoint", "resume", "training"}
    if set(cfg) != expected:
        missing = sorted(expected - set(cfg))
        unknown = sorted(set(cfg) - expected)
        raise ValueError(
            f"Invalid top-level config keys: missing={missing}, unknown={unknown}"
        )
    if type(cfg.worker) is not bool:
        raise ValueError(
            f"Expected worker to be bool, got {type(cfg.worker).__name__} ({cfg.worker!r})"
        )
    if type(cfg.steps) is not int or cfg.steps < 1:
        raise ValueError(f"Expected steps to be int >= 1, got {cfg.steps!r}")
    for key in ("checkpoint", "resume"):
        path = cfg[key]
        if path is not None and (not isinstance(path, str) or not path.strip()):
            raise ValueError(
                f"Expected {key} to be a non-empty string path or null, got {path!r}"
            )
    names = {field.name for field in fields(Settings)}
    if not isinstance(cfg.training, DictConfig):
        raise TypeError(
            f"Expected training to be DictConfig, got {type(cfg.training).__name__}"
        )
    if set(cfg.training) != names:
        missing = sorted(names - set(cfg.training))
        unknown = sorted(set(cfg.training) - names)
        raise ValueError(
            f"Invalid training config keys: missing={missing}, unknown={unknown}"
        )
    settings = Settings(**cfg.training)
    if cfg.backend not in ("cpu", "cuda"):
        raise ValueError(f"Expected backend to be 'cpu' or 'cuda', got {cfg.backend!r}")
    if cfg.backend == "cuda" and cfg.worker:
        raise ValueError(
            f"Expected worker=false when backend='cuda', got worker={cfg.worker!r}"
        )
    if cfg.backend == "cuda" and settings.n != 1:
        raise ValueError(
            f"Expected training.n=1 when backend='cuda', got training.n={settings.n!r}"
        )
    load_user_extension_module()
    checked_loss()
    return settings


def train(cfg: DictConfig) -> dict:
    """Run additional vector steps and report cumulative update counts."""
    c = validate(cfg)
    with execution(cfg.backend) as device:
        run = start(c, cfg.resume, device=device)
        with managed_env(run.env):
            reward = 0.0
            for _ in range(cfg.steps):
                result = run.step()
                reward += result["reward"]
                if device.type == "cpu":
                    logging.getLogger(__name__).info("step %d %s", run.steps, result)
            if cfg.checkpoint:
                run.save(Path(cfg.checkpoint))
            return {
                "transitions": run.steps * c.worlds,
                "critic": run.agent.updates,
                "actor": run.agent.updates // c.delay,
                "discarded": run.discarded,
                "run_reward_sum": float(reward),
            }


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
