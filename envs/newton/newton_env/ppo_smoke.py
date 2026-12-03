# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Train a small policy on Newton via RLinf's EnvWorker and PPO losses."""

import asyncio
import json
import math

import hydra
import ray
import torch
from omegaconf import DictConfig
from rlinf.algorithms.registry import calculate_adv_and_returns, policy_loss
from rlinf.data.schema.embodied_types import PolicyInput
from rlinf.scheduler import Channel, Cluster, Worker, infer_batch_size
from rlinf.utils.placement import HybridComponentPlacement
from torch import nn
from torch.distributions import Normal, TanhTransform, kl_divergence

from .worker import NewtonEnvWorker


class SphereActorCritic(nn.Module):
    """Map six Newton state features to an XYZ policy and a value estimate."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Linear(6, 32), nn.Tanh())
        self.actor = nn.Linear(32, 3)
        self.critic = nn.Linear(32, 1)

    def forward(self, states: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        """Return the pre-squash action distribution and a scalar value per state."""
        features = self.features(states)
        return Normal(self.actor(features), 0.45), self.critic(features)


def _action_logprobs(distribution: Normal, latents: torch.Tensor) -> torch.Tensor:
    transform = TanhTransform()
    return distribution.log_prob(latents) - transform.log_abs_det_jacobian(
        latents, transform(latents)
    )


def _policy_batch_size(request: PolicyInput) -> int:
    return infer_batch_size(request.obs)


class PpoSmokeRollout(Worker):
    """Keep one policy and optimizer across successive Newton rollouts."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg
        torch.manual_seed(cfg.ppo.seed)
        self.model = SphereActorCritic()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=cfg.ppo.learning_rate
        )

    def collect_and_update(
        self, observations: Channel, actions: Channel
    ) -> dict[str, float]:
        """Run one horizon and one optimizer step in the rollout actor."""
        env_cfg = self.cfg.env.train
        horizon = env_cfg.max_steps_per_rollout_epoch
        batch_size = env_cfg.total_num_envs
        model = self.model
        optimizer = self.optimizer

        states, latents, old_logprobs, values, rewards, dones = [], [], [], [], [], []
        with torch.no_grad():
            for step in range(horizon + 1):
                request = self.recv_from(
                    group_name=self.cfg.env.group_name,
                    channel=observations,
                    tag="train_policy",
                    route_key=0,
                    batch_size=batch_size,
                    infer_batch_size_fn=_policy_batch_size,
                )
                if request.is_last != (step == horizon):
                    raise RuntimeError(
                        f"Unexpected RLinf rollout boundary at step {step}"
                    )
                env_part = request.env_parts[0]
                if env_part is not None:
                    rewards.append(env_part.transition.rewards)
                observation = torch.tensor(request.obs["states"], dtype=torch.float32)
                distribution, value = model(observation)
                values.append(value)
                dones.append(request.dones)
                if request.is_last:
                    break
                latent = distribution.sample()
                states.append(observation)
                latents.append(latent)
                old_logprobs.append(_action_logprobs(distribution, latent))
                self.send_to(
                    group_name=self.cfg.env.group_name,
                    channel=actions,
                    data=latent.tanh().unsqueeze(1),
                    tag="policy",
                    route_key=0,
                )

        reward_batch = torch.stack(rewards)
        done_batch = torch.stack(dones)
        value_batch = torch.stack(values)
        if (
            reward_batch.shape != (horizon, batch_size, 1)
            or not torch.isfinite(reward_batch).all()
            or not reward_batch.ne(0).any()
            or reward_batch.gt(0).any()
            or done_batch.any()
        ):
            raise RuntimeError(
                "Expected finite Newton height penalties and no done flags before the time limit"
            )

        reward_type = "step_level"
        gae = calculate_adv_and_returns(
            task_type="embodied",
            adv_type="gae",
            reward_type=reward_type,
            rewards=reward_batch,
            dones=done_batch,
            values=value_batch,
            gamma=self.cfg.ppo.gamma,
            gae_lambda=self.cfg.ppo.gae_lambda,
            loss_mask=torch.ones_like(reward_batch, dtype=torch.bool),
        )
        flat_states = torch.cat(states)
        flat_latents = torch.cat(latents)
        behavior_logprobs = torch.cat(old_logprobs)
        distribution, predicted_values = model(flat_states)
        logprobs = _action_logprobs(distribution, flat_latents)
        torch.testing.assert_close(logprobs, behavior_logprobs, atol=1e-6, rtol=1e-5)
        clip_ratio = 0.2
        loss, metrics = policy_loss(
            task_type="embodied",
            loss_type="actor_critic",
            reward_type=reward_type,
            logprob_type="action_level",
            single_action_dim=3,
            logprobs=logprobs,
            old_logprobs=behavior_logprobs,
            advantages=gae["advantages"].flatten(0, 1),
            returns=gae["returns"].flatten(0, 1),
            values=predicted_values,
            prev_values=value_batch[:-1].flatten(0, 1),
            clip_ratio_low=clip_ratio,
            clip_ratio_high=clip_ratio,
            value_clip=0.2,
            huber_delta=1.0,
        )
        if not torch.isfinite(loss):
            raise RuntimeError("PPO loss must be finite before updating the policy")
        actor_before = model.actor.weight.detach().clone()
        critic_before = model.critic.weight.detach().clone()
        optimizer.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        actor_delta = (model.actor.weight.detach() - actor_before).abs().max().item()
        critic_delta = (model.critic.weight.detach() - critic_before).abs().max().item()
        with torch.no_grad():
            updated_distribution, _ = model(flat_states)
            kl = kl_divergence(distribution, updated_distribution).sum(-1).mean()
            updated_logprobs = _action_logprobs(updated_distribution, flat_latents)
            ratios = (updated_logprobs - behavior_logprobs).sum(-1).exp()
            clipped_fraction = (
                ((ratios < 1 - clip_ratio) | (ratios > 1 + clip_ratio)).float().mean()
            )
        adam_step = int(optimizer.state[model.actor.weight]["step"].item())
        critic_step = int(optimizer.state[model.critic.weight]["step"].item())
        if (
            min(actor_delta, critic_delta, grad_norm.item()) <= 0
            or adam_step != critic_step
        ):
            raise RuntimeError(
                "Expected nonzero gradients and an Adam update to both output heads"
            )
        result = {
            "adam_step": adam_step,
            "loss": loss.item(),
            "policy_loss": metrics["actor/policy_loss"],
            "value_loss": metrics["critic/value_loss"],
            "grad_norm": grad_norm.item(),
            "actor_delta": actor_delta,
            "critic_delta": critic_delta,
            "mean_reward": reward_batch.mean().item(),
            "min_reward": reward_batch.min().item(),
            "max_reward": reward_batch.max().item(),
            "post_update_kl": kl.item(),
            "post_update_clipped_fraction": clipped_fraction.item(),
        }
        if (
            not all(math.isfinite(value) for value in result.values())
            or not torch.isfinite(ratios).all()
        ):
            raise RuntimeError("Non-finite PPO metrics or post-update action ratios")
        return result


@hydra.main(version_base="1.3", config_path="../configs", config_name="ppo_smoke")
def main(cfg: DictConfig) -> None:
    """Launch one Newton worker and run successive PPO updates."""
    env_cfg = cfg.env.train
    horizon = env_cfg.max_steps_per_rollout_epoch
    updates = cfg.ppo.updates
    if type(updates) is not int or updates < 1:
        raise ValueError(f"ppo.updates must be a positive integer, got {updates!r}")
    if (
        not 1 < horizon < env_cfg.max_episode_steps
        or env_cfg.rollout_epoch != 1
        or cfg.rollout.pipeline_stage_num != 1
        or cfg.actor.model.num_action_chunks != 1
        or cfg.actor.model.action_dim != 3
    ):
        raise ValueError(
            "Expected one pre-truncation rollout with one XYZ action per step"
        )

    async def wait_for_update(env_result, rollout_result):
        return await asyncio.wait_for(
            asyncio.gather(env_result.async_wait(), rollout_result.async_wait()),
            timeout=120,
        )

    try:
        cluster = Cluster(cluster_cfg=cfg.cluster)
        placement = HybridComponentPlacement(cfg, cluster)
        env = NewtonEnvWorker.create_group(cfg).launch(
            cluster=cluster,
            name=cfg.env.group_name,
            placement_strategy=placement.get_strategy("env"),
            isolate_gpu=False,
        )
        rollout = PpoSmokeRollout.create_group(cfg).launch(
            cluster=cluster,
            name=cfg.rollout.group_name,
            placement_strategy=placement.get_strategy("rollout"),
        )
        observations = Channel.create("NewtonPPOObservations")
        actions = Channel.create("NewtonPPOActions")
        env.init_worker().wait()
        for update in range(1, updates + 1):
            env_result = env.interact(
                input_channel=actions, rollout_channel=observations, reward_channel=None
            )
            rollout_result = rollout.collect_and_update(observations, actions)
            _, [metrics] = asyncio.run(wait_for_update(env_result, rollout_result))
            if metrics["adam_step"] != update:
                raise RuntimeError(
                    f"Expected Adam step {update}, got {metrics['adam_step']}"
                )
            print(
                f"Newton PPO round {update}/{updates} {json.dumps(metrics)}", flush=True
            )
        print(
            f"Newton PPO update passed on {env_cfg.device}. "
            f"Samples: {updates * horizon * env_cfg.total_num_envs}. "
            f"Optimizer steps: {updates}."
        )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
