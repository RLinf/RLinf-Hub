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
"""Train a distributional stochastic policy on Hopper."""

import logging
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import fields
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig
from rlinf.utils.ext_module import load_user_extension_module

from . import checked_loss
from .learning import Recipe
from .session import Session


def validate(cfg: DictConfig) -> Recipe:
    """Check inputs before scheduling a worker."""
    if (
        set(cfg) != {"backend", "worker", "steps", "training", "checkpoint", "resume"}
        or type(cfg.worker) is not bool
    ):
        raise ValueError(
            f"Expected backend, worker, steps, training, checkpoint and resume, got {cfg!r}"
        )
    if cfg.backend not in ("cpu", "cuda") or (cfg.backend == "cuda" and cfg.worker):
        raise ValueError(
            f"Use backend=cpu or backend=cuda worker=false, got {cfg.backend=}, {cfg.worker=}"
        )
    if type(cfg.steps) is not int or cfg.steps < 1:
        raise ValueError(f"Expected positive integer steps, got {cfg.steps!r}")
    for path in (cfg.checkpoint, cfg.resume):
        if path is not None and (not isinstance(path, str) or not path.strip()):
            raise ValueError(f"Expected a path or null, got {path!r}")
    keys = {f.name for f in fields(Recipe)}
    if not isinstance(cfg.training, DictConfig) or set(cfg.training) != keys:
        raise ValueError(f"Expected training keys {sorted(keys)}, got {cfg.training!r}")
    recipe = Recipe(**cfg.training)
    load_user_extension_module()
    checked_loss()
    return recipe


@contextmanager
def execution(backend: str) -> Iterator[torch.device]:
    """Run Torch and Warp on the same stream for the direct CUDA recipe."""
    if backend == "cpu":
        yield torch.device("cpu")
        return
    platform = torch.get_device_module("cuda")
    if backend != "cuda" or not platform.is_available() or platform.device_count() != 1:
        raise RuntimeError(
            f"The direct CUDA recipe requires one visible CUDA device, got {backend=}, count={platform.device_count()}"
        )
    import warp as wp

    wp.init()
    if wp.get_cuda_device_count() != 1:
        raise RuntimeError(
            f"Expected one CUDA device visible to Warp, got {wp.get_cuda_device_count()}"
        )
    device = torch.device("cuda", platform.current_device())
    stream = platform.current_stream(device)
    with wp.ScopedStream(wp.stream_from_torch(stream)):
        yield device
        stream.synchronize()


def environment(device: torch.device, seed: int, worlds: int, horizon: int):
    """Build the same Hopper environment for training and evaluation."""
    from rlinf.envs.sim.mujoco_warp.mujoco_warp_env import MujocoWarpEnv

    return MujocoWarpEnv(
        {
            "task_name": "hopper",
            "device": str(device),
            "max_episode_steps": horizon,
            "seed": seed,
        },
        num_envs=worlds,
    )


def train(cfg: DictConfig) -> dict:
    """Run additional vector steps, resuming into fresh worlds if requested."""
    c = validate(cfg)

    with (
        execution(cfg.backend) as device,
        closing(environment(device, c.seed, c.worlds, c.horizon)) as env,
    ):
        run = Session(c, env, cfg.resume, device=device)
        reward = 0.0
        for _ in range(cfg.steps):
            stats = run.step()
            reward += stats["reward"]
        if cfg.checkpoint:
            run.save(Path(cfg.checkpoint))
        return {
            "transitions": run.steps * c.worlds,
            "updates": run.agent.updates,
            "run_reward_sum": float(reward),
            "last": {
                k: v.item() if torch.is_tensor(v) else v for k, v in stats.items()
            },
        }


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    """Dispatch a CPU worker or train directly on CPU or CUDA."""
    validate(cfg)
    if cfg.worker:
        from rlinf.scheduler import Cluster, NodePlacementStrategy

        from .worker import FastSACWorker

        group = FastSACWorker.create_group().launch(
            cluster=Cluster(num_nodes=1),
            placement_strategy=NodePlacementStrategy([0]),
            name="FastSAC",
        )
        try:
            result = group.fit(cfg).wait()[0]
        finally:
            group.shutdown()
    else:
        result = train(cfg)
    logging.getLogger(__name__).info("FastSAC %s", result)


if __name__ == "__main__":
    main()
