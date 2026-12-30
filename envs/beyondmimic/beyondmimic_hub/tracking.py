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

"""Run mjlab's G1 tracker with a local 50 Hz reference motion."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

TASK = "Mjlab-Tracking-Flat-Unitree-G1"


def validate(cfg: DictConfig) -> None:
    for key, minimum in (("num_envs", 1), ("iterations", 1), ("seed", 0)):
        value = cfg[key]
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {key}: {value!r}")
    if cfg.device == "cpu":
        if cfg.gpu_rank is not None:
            raise ValueError("Omit gpu_rank on CPU")
    elif cfg.device != "cuda" or type(cfg.gpu_rank) is not int or cfg.gpu_rank < 0:
        raise ValueError("Choose cpu or cuda with a nonnegative host gpu_rank")
    path = Path(cfg.output_dir) / "policy.pt"
    if path.exists():
        raise FileExistsError(f"Use a new output_dir to avoid overwriting {path}")
    if cfg.resume is not None and not Path(cfg.resume).is_file():
        raise FileNotFoundError(cfg.resume)
    with np.load(cfg.motion, allow_pickle=False) as motion:
        if np.asarray(motion["fps"]).item() != 50:
            raise ValueError("Expected 50 Hz mjlab motion")
        frames = len(motion["joint_pos"])
        if frames < 2:
            raise ValueError("Expected at least two motion frames")
        for key in (
            "joint_pos",
            "joint_vel",
            "body_pos_w",
            "body_quat_w",
            "body_lin_vel_w",
            "body_ang_vel_w",
        ):
            a = motion[key]
            shape = (
                (frames, 29)
                if key.startswith("joint")
                else (frames, 30, 4 if key == "body_quat_w" else 3)
            )
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Expected finite {key} with shape {shape}")


def make_env(cfg: DictConfig):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    env_cfg = load_env_cfg(TASK)
    env_cfg.seed = cfg.seed
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.commands["motion"].motion_file = cfg.motion
    # The default 20 iterations hit MuJoCo Warp's line-search limit on dance1.
    env_cfg.sim.mujoco.ls_iterations = 60
    return ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)


def train(cfg: DictConfig) -> dict:
    import torch
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

    torch.manual_seed(cfg.seed)
    agent = load_rl_cfg(TASK)
    agent.logger = "tensorboard"
    env = make_env(cfg)
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)

        def runner():
            obj = load_runner_cls(TASK)(wrapped, asdict(agent), None, cfg.device)
            obj.export_onnx_on_save = False
            return obj

        learner = runner()
        if cfg.resume is not None:
            # Load on CPU so Adam keeps its scalar step counters on the host.
            learner.load(cfg.resume, map_location="cpu")
            # RSL-RL saves the last zero-based iteration and starts at this index.
            learner.current_learning_iteration += 1
        policy = learner.alg.get_policy()
        initial = [p.detach().clone() for p in policy.parameters()]
        learner.learn(
            num_learning_iterations=cfg.iterations, init_at_random_ep_len=False
        )
        deltas = torch.stack(
            [
                (p.detach() - v).abs().max()
                for p, v in zip(policy.parameters(), initial, strict=True)
            ]
        )
        if not deltas.isfinite().all() or deltas.max() == 0:
            raise RuntimeError("PPO produced a nonfinite or unchanged policy")
        folder = Path(cfg.output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "policy.pt"
        if path.exists():
            raise FileExistsError(f"Use a new output_dir to avoid overwriting {path}")
        learner.save(str(path))
        restored = runner()
        restored.load(str(path), map_location="cpu")
        if restored.current_learning_iteration != learner.current_learning_iteration:
            raise RuntimeError("Checkpoint iteration mismatch")
        torch.testing.assert_close(
            restored.alg.save(), learner.alg.save(), rtol=0, atol=0
        )
        return {
            "iterations_completed": learner.current_learning_iteration + 1,
            "transitions": cfg.num_envs * agent.num_steps_per_env * cfg.iterations,
            "max_actor_delta": deltas.max().item(),
            "checkpoint": str(path),
        }
    finally:
        env.close()
