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

"""FlashSAC state policies with projected weights and two independent Q heads.

Architecture and update conventions follow Holiday-Robot/FlashSAC. The actor
and critic share a block implementation, with a leading head axis for the critic.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal, TanhTransform

from .distributional import categorical_expectation


class UnitLinear(nn.Linear):
    """Bias-free actor projection with orthogonal initialization."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__(input_dim, output_dim, bias=False)
        nn.init.orthogonal_(self.weight)


class EnsembleUnitLinear(nn.Module):
    """Apply independent weight matrices to [heads, batch, features]."""

    def __init__(self, input_dim: int, output_dim: int, *, heads: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(heads, output_dim, input_dim))
        for matrix in self.weight.unbind():
            nn.init.orthogonal_(matrix)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight.transpose(1, 2))


class UnitBatchNorm(nn.Module):
    """Batch normalization with explicit control over running statistics."""

    def __init__(self, dim: int, *, heads: int | None = None) -> None:
        super().__init__()
        shape = (dim,) if heads is None else (heads, dim)
        self.weight = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape))
        self.register_buffer("running_mean", torch.zeros(shape))
        self.register_buffer("running_var", torch.ones(shape))
        self.momentum = 0.01
        self.eps = 1e-5

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        """Reduce the batch axis only, keeping each critic's statistics separate."""
        if (
            x.ndim != self.weight.ndim + 1
            or x.shape[:-2] + x.shape[-1:] != self.weight.shape
        ):
            raise ValueError(
                f"Expected [..., B, D] matching {self.weight.shape}, got {x.shape}"
            )
        if training and x.shape[-2] < 2:
            raise ValueError(
                f"Training BatchNorm requires at least two samples, got {x.shape}"
            )
        if x.ndim == 2:
            return F.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=training,
                momentum=self.momentum,
                eps=self.eps,
            )

        if training:
            mean = x.mean(dim=1)
            var = x.var(dim=1, correction=0)
            # Normalize with population variance but store the unbiased estimate.
            batch = x.shape[1]
            with torch.no_grad():
                self.running_mean.lerp_(mean.to(self.running_mean), self.momentum)
                unbiased = var * (batch / (batch - 1))
                self.running_var.lerp_(unbiased.to(self.running_var), self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        normalized = (x - mean[:, None]) * torch.rsqrt(var[:, None] + self.eps)
        return normalized * self.weight[:, None] + self.bias[:, None]


class UnitRMSNorm(nn.Module):
    """Normalize the last feature axis of each sample independently."""

    def __init__(self, dim: int, *, heads: int | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.ones((dim,) if heads is None else (heads, dim))
        )
        self.eps = 1e-6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight.ndim == 1:
            return F.rms_norm(x, self.weight.shape, self.weight, self.eps)
        # Keep the reference backward accumulation order for projected Adam.
        rms = ((x * x).mean(-1, keepdim=True) + self.eps).sqrt()
        return (x / rms) * self.weight[:, None]


@torch.no_grad()
def normalize_parameters(module: nn.Module) -> None:
    """Project a network once at initialization and after each optimizer step."""
    for layer in module.modules():
        if isinstance(layer, (UnitLinear, EnsembleUnitLinear)):
            layer.weight.copy_(F.normalize(layer.weight, dim=-1, eps=1e-8))
        elif isinstance(layer, (UnitBatchNorm, UnitRMSNorm)):
            energy = layer.weight.square()
            if isinstance(layer, UnitBatchNorm):
                energy = energy + layer.bias.square()
            scale = math.sqrt(energy.shape[-1]) * torch.rsqrt(
                energy.sum(-1, keepdim=True) + 1e-8
            )
            layer.weight.mul_(scale)
            if isinstance(layer, UnitBatchNorm):
                layer.bias.mul_(scale)


class FlashSACBlock(nn.Module):
    """Expand the feature vector fourfold and add the reduced branch to its input."""

    def __init__(self, dim: int, *, heads: int | None = None) -> None:
        super().__init__()
        wide = 4 * dim
        if heads is None:
            self.expand = UnitLinear(dim, wide)
            self.reduce = UnitLinear(wide, dim)
        else:
            self.expand = EnsembleUnitLinear(dim, wide, heads=heads)
            self.reduce = EnsembleUnitLinear(wide, dim, heads=heads)
        self.wide_norm = UnitBatchNorm(wide, heads=heads)
        self.out_norm = UnitBatchNorm(dim, heads=heads)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        hidden = F.relu(self.wide_norm(self.expand(x), training))
        return x + F.relu(self.out_norm(self.reduce(hidden), training))


class NormalTanhPolicy(nn.Module):
    """Map features to a squashed diagonal Gaussian with log std in [-10, 2]."""

    def __init__(self, hidden_dim: int, action_dim: int) -> None:
        super().__init__()
        self.mean = UnitLinear(hidden_dim, action_dim)
        self.mean_bias = nn.Parameter(torch.zeros(action_dim))
        self.log_std = UnitLinear(hidden_dim, action_dim)
        self.log_std_bias = nn.Parameter(torch.zeros(action_dim))

    def get_mean_and_std(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pre-squash parameters for both training and rollout sampling."""
        mean = F.linear(x, self.mean.weight, self.mean_bias)
        raw = F.linear(x, self.log_std.weight, self.log_std_bias)
        return mean, (-10.0 + 6.0 * (1.0 + raw.tanh())).exp()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return reparameterized actions and joint log densities after tanh."""
        dist = Normal(*self.get_mean_and_std(x), validate_args=False)
        raw = dist.rsample()
        actions = raw.tanh()
        # Build the density branch first to match the reference gradient order.
        logp = dist.log_prob(raw)
        # Use pre-squash values even when tanh rounds to exactly +/-1.
        correction = TanhTransform().log_abs_det_jacobian(raw, actions)
        return actions, (logp - correction).sum(-1)


class EnsembleCategoricalValue(nn.Module):
    """Return per-critic expectations and log probabilities on a common support."""

    def __init__(
        self, hidden_dim: int, num_bins: int, min_value: float, max_value: float
    ) -> None:
        super().__init__()
        if num_bins < 2 or not min_value < max_value:
            raise ValueError(
                f"Expected at least two ordered atoms, got {num_bins} on [{min_value}, {max_value}]"
            )
        self.logits = EnsembleUnitLinear(hidden_dim, num_bins, heads=2)
        self.bias = nn.Parameter(torch.zeros(2, num_bins))
        atoms = torch.linspace(min_value, max_value, num_bins, dtype=torch.float32)
        self.register_buffer("bin_values", atoms.reshape(1, 1, -1))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.logits(features) + self.bias[:, None]
        log_probs = logits.log_softmax(dim=-1)
        return categorical_expectation(log_probs, self.bin_values), log_probs


class FlashSACActor(nn.Module):
    """State-only actor. Rollouts use get_mean_and_std with frozen statistics."""

    def __init__(
        self, obs_dim: int, action_dim: int, hidden_dim: int = 128, num_blocks: int = 2
    ) -> None:
        super().__init__()
        self.input_norm = UnitBatchNorm(obs_dim)
        self.embed = UnitLinear(obs_dim, hidden_dim)
        self.actor_blocks = nn.ModuleList(
            FlashSACBlock(hidden_dim) for _ in range(num_blocks)
        )
        self.post_norm = UnitRMSNorm(hidden_dim)
        self.policy = NormalTanhPolicy(hidden_dim, action_dim)
        normalize_parameters(self)

    def _features(self, observations: torch.Tensor, training: bool) -> torch.Tensor:
        x = self.embed(self.input_norm(observations, training))
        for block in self.actor_blocks:
            x = block(x, training)
        return self.post_norm(x)

    def get_mean_and_std(
        self, observations: torch.Tensor, training: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Provide unsampled parameters to the rollout sampler."""
        return self.policy.get_mean_and_std(self._features(observations, training))

    def forward(
        self, observations: torch.Tensor, training: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample fresh actions for SAC optimization, independent of rollout noise."""
        return self.policy(self._features(observations, training))


class FlashSACDoubleCritic(nn.Module):
    """Evaluate the same state-action pairs with two categorical critics."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        num_bins: int = 101,
        min_value: float = -5.0,
        max_value: float = 5.0,
    ) -> None:
        super().__init__()
        self.input_norm = UnitBatchNorm(obs_dim + action_dim, heads=2)
        self.embed = EnsembleUnitLinear(obs_dim + action_dim, hidden_dim, heads=2)
        self.critic_blocks = nn.ModuleList(
            FlashSACBlock(hidden_dim, heads=2) for _ in range(num_blocks)
        )
        self.post_norm = UnitRMSNorm(hidden_dim, heads=2)
        self.value = EnsembleCategoricalValue(
            hidden_dim, num_bins, min_value, max_value
        )
        normalize_parameters(self)

    def forward(
        self, observations: torch.Tensor, actions: torch.Tensor, training: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return Q values [2, B] and log probabilities [2, B, num_bins]."""
        pairs = torch.cat((observations, actions), dim=-1).expand(2, -1, -1)
        x = self.embed(self.input_norm(pairs, training))
        for block in self.critic_blocks:
            x = block(x, training)
        return self.value(self.post_norm(x))
