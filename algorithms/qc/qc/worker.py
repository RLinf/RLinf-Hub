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

"""QC FSDP worker reusing RLinf's embodied SAC replay lifecycle."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.nested_dict_process import put_tensor_device, split_dict_to_chunk
from rlinf.utils.utils import collect_param_names_need_sync
from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy

from .model import select_best_chunk
from .targets import chunked_td_target


class QCFlowFSDPPolicy(EmbodiedSACFSDPPolicy):
    """Train a BC-Flow actor and action-chunk critic from mixed replay."""

    def setup_model_and_optimizer(self, initialize_target: bool = False) -> None:
        """Build actor and target with separate actor and critic optimizers."""
        flow_init = self.cfg.actor.get("flow_init_path")
        if flow_init:
            torch.manual_seed(int(self.cfg.actor.seed) + self._rank)
        module = self.model_provider_func()
        target_module = self.model_provider_func() if initialize_target else None
        if flow_init:
            weights = torch.load(flow_init, map_location="cpu", weights_only=True)
            module.core.flow_velocity.load_state_dict(weights, strict=True)
        self.param_names_need_sync = collect_param_names_need_sync(module)
        self.model = self._strategy.wrap_model(
            model=module, device_mesh=self._device_mesh
        )
        if self.torch_dtype is None:
            self.torch_dtype = next(self.model.parameters()).dtype
        if initialize_target:
            self.target_model = self._strategy.wrap_model(
                model=target_module, device_mesh=self._device_mesh
            )
            self.target_model.requires_grad_(False)
            self.target_model_initialized = True

        optimizers = self.build_optimizers(
            model=self.model,
            main_optim_config=self.cfg.actor.optim,
            param_filters={"critic": ["q_head"]},
            filtered_optim_config={"critic": self.cfg.actor.critic_optim},
        )
        self.optimizer, self.qf_optimizer = optimizers
        self.use_dsrl = False
        self.entropy_temp = None
        self.alpha_optimizer = None
        self.build_lr_schedulers()
        self.grad_scaler = self.build_grad_scaler(
            self.cfg.actor.fsdp_config.grad_scaler
        )

    def build_lr_schedulers(self) -> None:
        self.lr_scheduler = self.build_lr_scheduler(
            self.optimizer, self.cfg.actor.optim
        )
        self.qf_lr_scheduler = self.build_lr_scheduler(
            self.qf_optimizer, self.cfg.actor.critic_optim
        )

    def forward_critic(self, batch: dict) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute twin-Q regression against the exact h-step target."""
        rewards = batch["rewards"].to(dtype=torch.float32)
        terminations = batch["terminations"].bool()
        truncations = batch["truncations"].bool()
        executed_mask = batch["forward_inputs"].get("executed_mask")
        if executed_mask is None:
            raise ValueError(
                "QC replay requires forward_inputs.executed_mask for every chunk. "
                "Include it in both online and demonstration trajectories."
            )
        executed_mask = executed_mask.bool()
        rewards = rewards.masked_fill(~executed_mask, 0)
        gamma = self._env_values("gamma", batch.get("env_index"), torch.float32)
        if isinstance(gamma, torch.Tensor) and gamma.ndim == 2:
            gamma = gamma.squeeze(-1)

        with torch.no_grad():
            proposals = self.model(
                forward_type=ForwardType.DEFAULT,
                obs=batch["next_obs"],
                candidate_count=self.cfg.actor.model.get("num_candidates", 8),
            )
            next_actions, _ = select_best_chunk(
                proposals["candidates"], proposals["q_values"]
            )
            target_heads = self.target_model(
                forward_type=ForwardType.SAC_Q,
                obs=batch["next_obs"],
                actions=next_actions,
            )
            bootstrap = target_heads.min(dim=1).values.squeeze(-1)
            target = chunked_td_target(
                rewards,
                terminations,
                truncations,
                bootstrap,
                gamma,
                executed_mask=executed_mask,
            )

        data_heads = self.model(
            forward_type=ForwardType.SAC_Q,
            obs=batch["curr_obs"],
            actions=batch["actions"],
        ).squeeze(-1)
        target = target.to(dtype=data_heads.dtype).unsqueeze(-1)
        loss = F.mse_loss(data_heads, target.expand_as(data_heads))
        return loss, {"q_data": data_heads.mean().detach().item()}

    def forward_actor(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Apply flow matching to replay action chunks."""
        output = self.model(
            forward_type=ForwardType.DEFAULT,
            obs=batch["curr_obs"],
            actions=batch["actions"],
            executed_mask=batch["forward_inputs"].get("executed_mask"),
        )
        loss = output["loss"]
        return loss, loss.new_zeros(()), {"flow_matching_loss": loss.detach().item()}

    def update_one_epoch(self, train_actor: bool = True) -> dict[str, float]:
        """Update both critics and the BC-Flow actor from one Replay batch."""
        per_rank_batch = self.cfg.actor.global_batch_size // self._world_size
        batch_count = per_rank_batch // self.cfg.actor.micro_batch_size
        global_batch = next(self.buffer_dataloader_iter)
        micro_batches = split_dict_to_chunk(global_batch, batch_count)
        micro_batches = [
            put_tensor_device(batch, self.device) for batch in micro_batches
        ]

        self.optimizer.zero_grad(set_to_none=True)
        self.qf_optimizer.zero_grad()
        critic_losses = []
        q_values = []
        for batch in micro_batches:
            loss, metrics = self.forward_critic(batch)
            (loss / self.gradient_accumulation).backward()
            critic_losses.append(loss.detach())
            q_values.append(metrics["q_data"])
        critic_grad_norm = self.clip_optimizer_grad_norm(
            self.qf_optimizer, self.cfg.actor.critic_optim.clip_grad
        )
        self.qf_optimizer.step()
        self.qf_optimizer.zero_grad(set_to_none=True)
        self.qf_lr_scheduler.step()

        update_actor, update_target = self._get_update_flags(train_actor=train_actor)
        metrics = {
            "qc/critic_loss": torch.stack(critic_losses).mean().item(),
            "qc/q_data": float(np.mean(q_values)),
            "critic/grad_norm": float(critic_grad_norm),
            "critic/lr": self.qf_optimizer.param_groups[0]["lr"],
        }
        if update_actor:
            self.optimizer.zero_grad()
            actor_losses = []
            for batch in micro_batches:
                loss, _, _ = self.forward_actor(batch)
                (loss / self.gradient_accumulation).backward()
                actor_losses.append(loss.detach())
            actor_grad_norm = self.clip_optimizer_grad_norm(
                self.optimizer, self.cfg.actor.optim.clip_grad
            )
            self.optimizer.step()
            self.lr_scheduler.step()
            metrics.update(
                {
                    "qc/flow_loss": torch.stack(actor_losses).mean().item(),
                    "actor/grad_norm": float(actor_grad_norm),
                    "actor/lr": self.optimizer.param_groups[0]["lr"],
                }
            )
        if self.target_model_initialized and update_target:
            self.soft_update_target_model()
        return metrics
