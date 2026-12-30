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

"""Least-squares motion discriminator and bounded AMP reward."""

import torch
from omegaconf import DictConfig
from torch import nn

PAIR_DIM = 98


def _check_pairs(pairs: torch.Tensor, label: str, minimum: int = 1) -> None:
    if pairs.ndim != 2 or pairs.size(1) != PAIR_DIM or len(pairs) < minimum:
        raise ValueError(
            f"Expected at least {minimum} finite {label} pairs of width {PAIR_DIM}, got shape {tuple(pairs.shape)}"
        )
    if not torch.isfinite(pairs).all():
        raise ValueError(f"Expected finite {label} pairs, found non-finite entries")


class StyleDiscriminator(nn.Module):
    """Distinguish reference H1 motion from policy transitions."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("center", torch.zeros(PAIR_DIM))
        self.register_buffer("scale", torch.ones(PAIR_DIM))
        self.net = nn.Sequential(nn.Linear(PAIR_DIM, 64), nn.ELU(), nn.Linear(64, 1))

    @torch.no_grad()
    def fit_normalizer(self, examples: torch.Tensor) -> None:
        """Estimate feature scales from reference transitions."""
        _check_pairs(examples, "H1", minimum=2)
        self.center.copy_(examples.mean(dim=0))
        self.scale.copy_(examples.std(dim=0).clamp_min(0.1))

    def forward(self, samples: torch.Tensor) -> torch.Tensor:
        """Compute a discriminator logit for each pair."""
        samples = samples.to(self.center)
        features = ((samples - self.center) / self.scale).clamp(-5, 5)
        return self.net(features).squeeze(-1)

    def style(self, samples: torch.Tensor) -> torch.Tensor:
        """Convert logits to bounded motion scores."""
        return (1.0 - 0.25 * (self(samples) - 1.0).square()).clamp_min(0.0)


def update_discriminator(
    discriminator: StyleDiscriminator,
    optimizer: torch.optim.Optimizer,
    expert: torch.Tensor,
    generated: torch.Tensor,
) -> tuple[float, float]:
    """Fit the discriminator on equal numbers of expert and policy transitions."""
    _check_pairs(expert, "expert")
    _check_pairs(generated, "policy")
    indices = torch.randint(len(expert), (len(generated),), device=expert.device)
    positive = expert[indices].detach().to(discriminator.center.device).requires_grad_()
    real = discriminator(positive)
    fake = discriminator(generated.detach())
    gradient = torch.autograd.grad(real.sum(), positive, create_graph=True)[0]
    penalty = gradient.square().sum(-1).mean()
    loss = (
        0.5 * ((real - 1).square().mean() + (fake + 1).square().mean()) + 5.0 * penalty
    )
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite discriminator loss")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item(), penalty.item()


class H1StyleReward:
    """Score adjacent H1 observations with the discriminator trained by PPO's driver."""

    def __init__(self, cfg: DictConfig) -> None:
        from rlinf.models import get_model

        self.discriminator = get_model(cfg.discriminator)
        if not isinstance(self.discriminator, StyleDiscriminator):
            raise TypeError(
                f"Expected {cfg.discriminator.model_type!r} to build StyleDiscriminator, got {type(self.discriminator).__name__}"
            )

    @torch.no_grad()
    def get_reward(self, pairs: torch.Tensor, ended: torch.Tensor) -> torch.Tensor:
        """Return one style score per transition, excluding cross-episode pairs."""
        if not isinstance(pairs, torch.Tensor) or not isinstance(ended, torch.Tensor):
            raise TypeError("AMP expects H1 transition tensors, not text rollouts")
        _check_pairs(pairs, "H1")
        if ended.dtype != torch.bool or ended.shape != (len(pairs),):
            raise ValueError(
                f"Expected {len(pairs)} boolean reset flags, got {ended.dtype} with shape {tuple(ended.shape)}"
            )
        return (
            self.discriminator.style(pairs)
            .to(pairs)
            .masked_fill(ended.to(pairs.device), 0.0)
        )


def mix_rewards(task: torch.Tensor, style: torch.Tensor, weight: float) -> torch.Tensor:
    """Combine the environment and motion scores before PPO computes returns."""
    if task.ndim != 1 or task.shape != style.shape or not task.numel():
        raise ValueError(
            f"Expected matching nonempty task reward and style vectors, got {tuple(task.shape)} and {tuple(style.shape)}"
        )
    if not torch.isfinite(task).all() or not torch.isfinite(style).all():
        raise ValueError("Expected finite task rewards and style scores")
    if type(weight) not in (int, float) or not 0 <= weight <= 1:
        raise ValueError(f"Expected style weight in [0, 1], got {weight}")
    return (1 - weight) * task + weight * style
