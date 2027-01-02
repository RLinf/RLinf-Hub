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


"""One full-batch FlashSAC update, shared by the worker and parity tests."""

import math
from dataclasses import dataclass

import torch
from rlinf.models.embodiment.base_policy import ForwardType
from torch import nn

from .distributional import (
    categorical_critic_loss,
    project_categorical_td_target,
    select_min_q_log_probs,
)
from .exploration import temperature_loss
from .layers import normalize_parameters


def build_optimizers(model: nn.Module, actor_lr: float, critic_lr: float):
    actor = set(model.actor_net.parameters())
    critic = set(model.q_head.parameters())
    trainable = {p for p in model.parameters() if p.requires_grad}
    if not actor or not critic or actor & critic or actor | critic != trainable:
        raise ValueError("Actor and critic must partition all trainable parameters")
    # Preserve parameter order for the optimizer checkpoint.
    return (
        torch.optim.Adam(model.actor_net.parameters(), lr=actor_lr, weight_decay=0.0),
        torch.optim.Adam(model.q_head.parameters(), lr=critic_lr, weight_decay=0.0),
    )


def build_schedule(optimizer, schedule):
    """Step each schedule only when its corresponding optimizer steps."""
    peak = optimizer.param_groups[0]["lr"]
    warmup = schedule.warmup_steps
    decay = schedule.decay_steps
    if not 0 <= warmup < decay or peak <= 0:
        raise ValueError(f"Invalid FlashSAC schedule: {warmup=}, {decay=}, {peak=}")

    def scale(step):
        if step < warmup:
            lr = schedule.initial_lr + (peak - schedule.initial_lr) * step / warmup
        else:
            progress = min(1.0, (step - warmup) / (decay - warmup))
            lr = schedule.end_lr + (peak - schedule.end_lr) * 0.5 * (
                1.0 + math.cos(math.pi * progress)
            )
        return lr / peak

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


@dataclass
class FlashSACUpdate:
    model: nn.Module
    target: nn.Module
    temperature: nn.Module
    actor_optimizer: torch.optim.Optimizer
    critic_optimizer: torch.optim.Optimizer
    alpha_optimizer: torch.optim.Optimizer
    target_entropy: float
    gamma: float
    tau: float
    num_bins: int
    max_return: float
    project_after_step: bool = True
    collect_diagnostics: bool = False

    @torch.no_grad()
    def _finish_step(self, module, prefix, metrics):
        # Initialization stays identical in both arms of the projection ablation.
        if self.project_after_step:
            normalize_parameters(module)
        if self.collect_diagnostics:
            params = list(module.parameters())
            grads = [p.grad for p in params if p.grad is not None]
            metrics[f"{prefix}_weight_norm"] = torch.nn.utils.get_total_norm(params)
            metrics[f"{prefix}_grad_norm"] = torch.nn.utils.get_total_norm(grads)

    def _update_actor(self, obs, both):
        self.actor_optimizer.zero_grad(set_to_none=True)
        action, logp, _ = self.model(ForwardType.SAC, obs=both, training=True)
        size = obs.shape[0]
        entropy = -logp[:size].detach().mean()
        # Keep the action gradient but never optimize Q in this pass.
        self.model.q_head.requires_grad_(False)
        try:
            qs = self.model(
                ForwardType.SAC_Q,
                obs={"states": obs},
                actions=action[:size],
                training=False,
            )
            loss = (
                logp[:size] * self.temperature.compute_alpha().detach()
                - torch.minimum(qs[:, 0], qs[:, 1])
            ).mean()
            loss.backward()
        finally:
            self.model.q_head.requires_grad_(True)
        self.actor_optimizer.step()
        metrics = {}
        self._finish_step(self.model.actor_net, "actor", metrics)

        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss = temperature_loss(
            self.temperature.base_alpha, entropy, self.target_entropy
        )
        alpha_loss.backward()
        self.alpha_optimizer.step()
        return {
            **metrics,
            "actor_loss": loss.detach(),
            "entropy": entropy,
            "alpha_loss": alpha_loss.detach(),
        }

    def step(self, obs, nxt, actions, rewards, terminated, *, update_actor: bool):
        """Use the current and next states together for cross-batch statistics."""
        size = obs.shape[0]
        both = {"states": torch.cat((obs, nxt))}
        self.critic_optimizer.zero_grad(set_to_none=True)
        metrics = self._update_actor(obs, both) if update_actor else {}

        with torch.no_grad():
            next_actions, logp, _ = self.model(
                ForwardType.SAC, obs={"states": nxt}, training=False
            )
            joint_actions = torch.cat((actions, next_actions))
            q, dist = self.target(
                ForwardType.SAC_Q,
                obs=both,
                actions=joint_actions,
                training=True,
                return_distribution=True,
            )
            selected = select_min_q_log_probs(q[:, size:], dist[:, size:])
            probs = project_categorical_td_target(
                selected,
                rewards,
                terminated,
                self.temperature.compute_alpha() * logp,
                self.gamma,
                self.num_bins,
                -self.max_return,
                self.max_return,
            )

        qs, dist = self.model(
            ForwardType.SAC_Q,
            obs=both,
            actions=joint_actions,
            training=True,
            return_distribution=True,
        )
        loss = categorical_critic_loss(dist[:, :size], probs)
        loss.backward()
        self.critic_optimizer.step()
        self._finish_step(self.model.q_head, "critic", metrics)
        if self.collect_diagnostics:
            metrics["target_mass_low"] = probs[:, 0].mean()
            metrics["target_mass_high"] = probs[:, -1].mean()
        with torch.no_grad():
            # Target BN statistics come from its forward pass, never from EMA.
            for dest, src in zip(
                self.target.q_head.parameters(),
                self.model.q_head.parameters(),
                strict=True,
            ):
                dest.lerp_(src, self.tau)
        metrics["critic_loss"] = loss.detach()
        metrics["q_mean"] = qs[:, :size].detach().mean()
        return metrics
