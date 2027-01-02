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

"""Single-step, state-based FlashSAC adapter for RLinf."""

from typing import Any

import torch
from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from torch import nn

from .exploration import RolloutSampler
from .layers import FlashSACActor, FlashSACDoubleCritic


class FlashSACPolicy(nn.Module, BasePolicy):
    """Expose SAC forwards and rollout sampling without sharing exploration state."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        *,
        actor_hidden_dim: int = 128,
        critic_hidden_dim: int = 256,
        actor_num_blocks: int = 2,
        critic_num_blocks: int = 2,
        num_bins: int = 101,
        max_return: float = 5.0,
        warmup_transitions: int = 100_000,
        zeta_mu: float = 2.0,
        zeta_max: int = 16,
    ) -> None:
        super().__init__()
        if min(obs_dim, action_dim, actor_hidden_dim, critic_hidden_dim) < 1:
            raise ValueError(
                f"Expected positive dimensions, got {obs_dim=}, {action_dim=}, {actor_hidden_dim=}, {critic_hidden_dim=}"
            )
        if min(actor_num_blocks, critic_num_blocks, warmup_transitions) < 0:
            raise ValueError(
                f"Expected nonnegative block counts and warmup, got {actor_num_blocks=}, {critic_num_blocks=}, {warmup_transitions=}"
            )
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_action_chunks = 1
        self.actor_net = FlashSACActor(
            obs_dim, action_dim, actor_hidden_dim, actor_num_blocks
        )
        self.q_head = FlashSACDoubleCritic(
            obs_dim,
            action_dim,
            critic_hidden_dim,
            critic_num_blocks,
            num_bins=num_bins,
            min_value=-max_return,
            max_value=max_return,
        )
        # The learner publishes its transition count with the weights. Noise
        # stays local to the rollout worker across those publications.
        self.register_buffer("env_steps", torch.zeros((), dtype=torch.int64))
        self.sampler: RolloutSampler | None = None
        self.warmup_transitions = warmup_transitions
        self.zeta_mu = zeta_mu
        self.zeta_max = zeta_max
        self.torch_compile_enabled = False

    def set_env_steps(self, steps: int) -> None:
        """Set completed transitions on the learner before publishing weights."""
        if steps < 0:
            raise ValueError(f"Expected nonnegative transition count, got {steps}")
        self.env_steps.fill_(steps)

    def _states(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        states = obs["states"]
        if states.ndim != 2 or states.shape[-1] != self.obs_dim:
            raise ValueError(f"Expected states [B, {self.obs_dim}], got {states.shape}")
        return states.to(self.actor_net.embed.weight)

    def forward(self, forward_type: ForwardType = ForwardType.DEFAULT, **kwargs: Any):
        """Dispatch only the two SAC routes supported by this policy."""
        if forward_type == ForwardType.SAC:
            return self.sac_forward(**kwargs)
        if forward_type == ForwardType.SAC_Q:
            return self.sac_q_forward(**kwargs)
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        raise NotImplementedError(f"Unsupported FlashSAC forward type {forward_type}")

    def default_forward(self, **kwargs: Any) -> None:
        """Reject calls that would require an on-policy objective."""
        raise NotImplementedError(
            "FlashSAC requires ForwardType.SAC or ForwardType.SAC_Q"
        )

    def sac_forward(
        self, obs: dict[str, torch.Tensor], *, training: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Return actions, joint log probabilities and no shared features."""
        actions, logp = self.actor_net(self._states(obs), training=training)
        return actions, logp, None

    def sac_q_forward(
        self,
        obs: dict[str, torch.Tensor],
        actions: torch.Tensor,
        shared_feature: torch.Tensor | None = None,
        detach_encoder: bool = False,
        *,
        training: bool = False,
        return_distribution: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return [B, 2] Q values or the native [2, B] and [2, B, N] pair."""
        del detach_encoder  # The two networks have no shared encoder.
        if shared_feature is not None:
            raise NotImplementedError("FlashSAC uses independent state features")
        states = self._states(obs)
        expected = (states.shape[0], self.action_dim)
        if actions.shape != expected:
            raise ValueError(f"Expected actions {expected}, got {actions.shape}")
        values, log_probs = self.q_head(states, actions.to(states), training=training)
        if return_distribution:
            return values, log_probs
        return values.transpose(0, 1)

    @torch.inference_mode()
    def predict_action_batch(
        self,
        env_obs: dict[str, torch.Tensor],
        *,
        mode: str | None = None,
        temperature: float | None = None,
        calculate_logprobs: bool = False,
        calculate_values: bool = False,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Produce one action per environment for transition-only collection."""
        if calculate_logprobs or calculate_values:
            raise NotImplementedError(
                "FlashSAC requires rollout.collect_prev_infos=false"
            )
        # External models receive sampling parameters even when mode is absent.
        if mode is None and temperature in (0.0, 1.0):
            mode = "train" if temperature == 1.0 else "eval"
        if mode not in ("train", "eval"):
            raise ValueError(
                f"Expected train/eval mode or temperature 1/0, got {mode=}, {temperature=}"
            )
        if temperature is not None and temperature != float(mode == "train"):
            raise ValueError(f"Incompatible rollout {mode=} and {temperature=}")

        states = self._states(env_obs)
        if mode == "eval":
            mean, _ = self.actor_net.get_mean_and_std(states, training=False)
            actions = mean.tanh()
        else:
            if self.sampler is None:
                self.sampler = RolloutSampler(
                    states.shape[0],
                    self.action_dim,
                    warmup_transitions=self.warmup_transitions,
                    mu=self.zeta_mu,
                    max_n=self.zeta_max,
                    device=states.device,
                )
            actions = self.sampler.sample(
                self.actor_net,
                states,
                training=True,
                env_steps=int(self.env_steps.item()),
            )
            self.env_steps.add_(states.shape[0])

        inputs = {"action": actions, "model_action": actions}
        return actions.unsqueeze(1), {"forward_inputs": inputs}

    def enable_torch_compile(self, mode: str = "max-autotune-no-cudagraphs") -> None:
        """Compile the rollout network while leaving the sampling state eager."""
        if not self.torch_compile_enabled:
            self.actor_net.get_mean_and_std = torch.compile(
                self.actor_net.get_mean_and_std, mode=mode
            )
            self.torch_compile_enabled = True
