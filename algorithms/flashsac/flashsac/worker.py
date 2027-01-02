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


"""Single-device, synchronous FlashSAC learner for the RLinf embodied runner."""

import math
from collections import defaultdict
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf
from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy

from .normalization import RewardNormalizer
from .update import FlashSACUpdate, build_optimizers, build_schedule


def validate_flashsac(cfg: DictConfig) -> None:
    """Reject unsupported execution modes before creating workers."""
    for name in ("project_after_step", "collect_diagnostics"):
        value = cfg.algorithm.get(name, False)
        if type(value) is not bool:
            raise ValueError(f"algorithm.{name} must be a boolean, got {value!r}")
    for key in (
        "algorithm.actor_update_period",
        "algorithm.updates_per_1024",
        "actor.global_batch_size",
        "actor.micro_batch_size",
    ):
        value = OmegaConf.select(cfg, key)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer, got {value!r}")
    expected = {
        "actor.fsdp_config.use_orig_params": True,
        "actor.fsdp_config.sharding_strategy": "no_shard",
        "actor.fsdp_config.grad_scaler.enabled": False,
        "actor.fsdp_config.amp_autocast.enabled": False,
        "actor.enable_offload": False,
        "actor.optim.clip_grad": None,
        "actor.critic_optim.clip_grad": None,
        "rollout.pipeline_stage_num": 1,
        "env.train.rollout_epoch": 1,
        "rollout.collect_transitions": True,
        "rollout.collect_prev_infos": False,
        "rollout.collect_final_values": False,
        "rollout.sampling_params.do_sample": True,
        "rollout.sampling_params.temperature_train": 1.0,
        "rollout.sampling_params.temperature_eval": 0.0,
        "algorithm.entropy_tuning.alpha_type": "exp",
    }
    for key, required in expected.items():
        actual = OmegaConf.select(cfg, key)
        # Temperature may be written as 1 or 1.0, but never as true.
        valid_type = type(actual) is type(required) or (
            isinstance(required, float) and type(actual) is int
        )
        if not valid_type or actual != required:
            raise ValueError(f"FlashSAC requires {key}={required!r}, got {actual!r}")
    if cfg.actor.micro_batch_size != cfg.actor.global_batch_size:
        raise ValueError(
            "Cross-batch normalization requires actor.micro_batch_size == "
            f"actor.global_batch_size, got {cfg.actor.micro_batch_size} and "
            f"{cfg.actor.global_batch_size}"
        )


def update_credit(total: int, count: int, warmup: int, rate: int) -> int:
    """Return new credit in units of 1/1024 update, excluding warmup."""
    return (max(0, total + count - warmup) - max(0, total - warmup)) * rate


class FlashSACFSDPPolicy(EmbodiedSACFSDPPolicy):
    def build_optimizers(
        self, model, main_optim_config, param_filters, filtered_optim_config
    ):
        return build_optimizers(
            model, main_optim_config.lr, filtered_optim_config["critic"].lr
        )

    def build_lr_schedulers(self):
        schedule = self.cfg.algorithm.schedule
        self.lr_scheduler = build_schedule(self.optimizer, schedule)
        self.qf_lr_scheduler = build_schedule(self.qf_optimizer, schedule)
        self.alpha_lr_scheduler = build_schedule(self.alpha_optimizer, schedule)

    def init_worker(self):
        validate_flashsac(self.cfg)
        shards = self._rollout_geometry.shards_per_actor()
        if self._world_size != 1 or shards != 1:
            raise ValueError(
                "FlashSAC requires one learner and one ordered rollout shard, "
                f"got {self._world_size} learners and {shards} shards"
            )
        super().init_worker()
        # The base SAC initializer copies parameters, but not persistent buffers.
        with torch.no_grad():
            for dest, src in zip(
                self.target_model.buffers(), self.model.buffers(), strict=True
            ):
                dest.copy_(src)
        algo, model = self.cfg.algorithm, self.cfg.actor.model
        self.total_env_steps = 0
        self.update_budget = 0
        self.normalizer = RewardNormalizer(
            self.cfg.env.train.total_num_envs, algo.gamma, model.max_return, self.device
        )
        self.updater = FlashSACUpdate(
            self.model,
            self.target_model,
            self.entropy_temp,
            self.optimizer,
            self.qf_optimizer,
            self.alpha_optimizer,
            self.target_entropy,
            algo.gamma,
            algo.tau,
            model.num_bins,
            model.max_return,
            project_after_step=algo.get("project_after_step", True),
            collect_diagnostics=algo.get("collect_diagnostics", False),
        )

    async def recv_rollout_trajectories(self, input_channel):
        trajectory = await input_channel.get(async_op=True).async_wait()
        self._ingest(trajectory)

    def _ingest(self, trajectory):
        rewards = trajectory.rewards.squeeze(-1).to(self.device)
        length = rewards.shape[0]
        # The first done flag belongs to the preceding rollout boundary.
        self.normalizer.update(
            rewards,
            trajectory.terminations[-length:].squeeze(-1).to(self.device),
            trajectory.truncations[-length:].squeeze(-1).to(self.device),
        )
        self.replay_buffer.add_trajectories([trajectory])
        self.update_budget += update_credit(
            self.total_env_steps,
            rewards.numel(),
            self.cfg.actor.model.warmup_transitions,
            self.cfg.algorithm.updates_per_1024,
        )
        self.total_env_steps += rewards.numel()
        self.model.set_env_steps(self.total_env_steps)

    def _update_batch(self, batch):
        actor_step = self.update_step % self.cfg.algorithm.actor_update_period == 0
        rewards = batch["rewards"].to(self.device).reshape(-1)
        metrics = self.updater.step(
            batch["curr_obs"]["states"].to(self.device),
            batch["next_obs"]["states"].to(self.device),
            batch["actions"].to(self.device).reshape(rewards.numel(), -1),
            self.normalizer.normalize_rewards(rewards),
            batch["terminations"].to(self.device).reshape(-1),
            update_actor=actor_step,
        )
        if actor_step:
            self.lr_scheduler.step()
            self.alpha_lr_scheduler.step()
        self.qf_lr_scheduler.step()
        self.update_step += 1
        return metrics

    def run_training(self):
        self.model.train()
        values = defaultdict(list)
        updates = self.update_budget // 1024
        for _ in range(updates):
            batch = self.replay_buffer.sample(self.cfg.actor.global_batch_size)
            for key, value in self._update_batch(batch).items():
                values[key].append(value)
            self.update_budget -= 1024

        metrics = {
            key: torch.stack(items).mean().item() for key, items in values.items()
        }
        metrics.update(
            total_env_steps=self.total_env_steps,
            update_step=self.update_step,
            updates=updates,
            actor_lr=self.lr_scheduler.get_last_lr()[0],
            critic_lr=self.qf_lr_scheduler.get_last_lr()[0],
            alpha_lr=self.alpha_lr_scheduler.get_last_lr()[0],
            alpha=self.entropy_temp.alpha,
            reward_var=self.normalizer.rms.var.item(),
            max_abs_return=self.normalizer.max_abs_return.item(),
        )
        if self.updater.collect_diagnostics:
            metrics["reward_scale"] = self.normalizer.scale.item()
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f"Non-finite FlashSAC metrics: {metrics}")
        return metrics

    def _resume_config(self):
        # Runner limits and evaluation cadence may change on restart.
        return OmegaConf.to_container(
            OmegaConf.create(
                {
                    "algorithm": self.cfg.algorithm,
                    "actor": self.cfg.actor,
                    "env": self.cfg.env.train,
                }
            ),
            resolve=False,
        )

    def save_checkpoint(self, save_base_path, step):
        super().save_checkpoint(save_base_path, step)
        state = {
            "config": self._resume_config(),
            "total_env_steps": self.total_env_steps,
            "update_step": self.update_step,
            "update_budget": self.update_budget,
            "normalizer": self.normalizer.state_dict(),
            "grad_scaler": self.grad_scaler.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "device_rng": self.torch_platform.get_rng_state(self.device),
            "replay_rng": {
                name: buf.random_generator.get_state()
                for name, buf in self.replay_buffer.buffers.items()
            },
        }
        torch.save(state, Path(save_base_path) / "sac_components/flashsac_state.pt")

    def load_checkpoint(self, load_base_path):
        self._restore(load_base_path, restart_simulator=True)

    def _restore(self, load_base_path, *, restart_simulator):
        state = torch.load(
            Path(load_base_path) / "sac_components/flashsac_state.pt",
            map_location="cpu",
            weights_only=True,
        )
        saved, current = state["config"], self._resume_config()
        if saved != current:
            changed = [
                f"{section}.{key}"
                for section, values in current.items()
                for key in sorted(values.keys() | saved.get(section, {}).keys())
                if key not in values
                or key not in saved.get(section, {})
                or values[key] != saved[section][key]
            ]
            raise ValueError(
                "FlashSAC training configuration differs from checkpoint in "
                + ", ".join(changed or ["actor, algorithm or env"])
            )
        super().load_checkpoint(load_base_path)
        self.total_env_steps = state["total_env_steps"]
        self.update_step = state["update_step"]
        self.update_budget = state["update_budget"]
        self.model.set_env_steps(self.total_env_steps)
        self.normalizer.load_state_dict(state["normalizer"])
        if restart_simulator:
            # The fresh rollout process also starts with no cached Zeta noise.
            self.normalizer.reset_returns()
        self.grad_scaler.load_state_dict(state["grad_scaler"])
        for name, buf in self.replay_buffer.buffers.items():
            buf.random_generator.set_state(state["replay_rng"][name])
        torch.set_rng_state(state["cpu_rng"])
        self.torch_platform.set_rng_state(state["device_rng"], self.device)
        self.logger.info(
            f"FlashSAC restored env_steps={self.total_env_steps} updates={self.update_step} "
            f"credit={self.update_budget} critic_lr={self.qf_lr_scheduler.get_last_lr()[0]} "
            f"reward_count={self.normalizer.rms.count.item()} replay={self.replay_buffer.total_samples}"
        )
