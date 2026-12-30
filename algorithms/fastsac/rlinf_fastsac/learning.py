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
"""One-step distributional FastSAC for normalized Hopper actions."""

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import get_type_hints

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import checked_loss


@dataclass(frozen=True)
class Recipe:
    """Hopper configuration. Capacity counts vector steps."""

    seed: int
    worlds: int
    horizon: int
    capacity: int
    batch: int
    warmup: int
    gamma: float
    atoms: int
    lower: float
    upper: float
    width: int
    lr: float
    tau: float
    initial_alpha: float
    entropy_ratio: float

    def __post_init__(self):
        for name, kind in get_type_hints(type(self)).items():
            value = getattr(self, name)
            if kind is int:
                if type(value) is not int or value < (0 if name == "seed" else 1):
                    raise ValueError(f"Invalid integer {name}={value!r}")
            elif type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Expected finite {name}, got {value!r}")
        if self.atoms < 2 or self.lower >= self.upper:
            raise ValueError(
                f"Invalid categorical support, got {self.atoms=}, {self.lower=}, {self.upper=}"
            )
        if not (0 < self.gamma <= 1 and 0 < self.tau <= 1):
            raise ValueError(
                f"Expected gamma and tau in (0, 1], got {self.gamma=}, {self.tau=}"
            )
        if max(self.warmup, self.batch) > self.capacity * self.worlds:
            raise ValueError(
                f"Replay capacity below batch or warmup, got {self.capacity=}, {self.worlds=}, {self.batch=}, {self.warmup=}"
            )
        if min(self.lr, self.initial_alpha, self.entropy_ratio) <= 0:
            raise ValueError(
                f"Expected positive lr, initial_alpha and entropy_ratio, got {self.lr=}, {self.initial_alpha=}, {self.entropy_ratio=}"
            )


def soft_targets(
    logits: Tensor,
    support: Tensor,
    reward: Tensor,
    discount: Tensor,
    log_prob: Tensor,
    alpha: Tensor,
) -> Tensor:
    """Keep separate categorical targets. Replay zeros discount on termination."""
    shifted = reward - discount * alpha * log_prob
    z = shifted[:, None] + discount[:, None] * support
    pos = ((z - support[0]) / (support[1] - support[0])).clamp(0, support.numel() - 1)
    left = pos.long()
    fraction = pos - left
    probabilities = logits.softmax(-1)
    output = torch.zeros_like(probabilities)
    for indices, mass in (
        (left, 1 - fraction),
        ((left + 1).clamp_max(support.numel() - 1), fraction),
    ):
        output.scatter_add_(-1, indices.expand_as(output), probabilities * mass)
    return output


class Learner:
    """Use one checkpointed generator for exploration, replay and policy updates."""

    def __init__(self, c: Recipe, obs: int, low: Tensor, high: Tensor):
        from rlinf.models.embodiment.modules.entropy_tunning import EntropyTemperature

        if (
            type(obs) is not int
            or obs < 1
            or low.ndim != 1
            or low.shape != high.shape
            or not low.numel()
        ):
            raise ValueError(
                f"Expected positive obs and nonempty matching vectors, got {obs=}, {low.shape=}, {high.shape=}"
            )
        if low.device != high.device or not (low == -1).all() or not (high == 1).all():
            raise ValueError(
                f"Expected colocated action bounds [-1, 1], got {low} and {high}"
            )
        self.c = c
        self.loss = checked_loss()
        self.rng = torch.Generator(device=low.device).manual_seed(c.seed + 1)
        self.support = torch.linspace(c.lower, c.upper, c.atoms, device=low.device)
        self.target_entropy = -len(low) * c.entropy_ratio

        def net(inputs, outputs):
            return nn.Sequential(
                nn.Linear(inputs, c.width),
                nn.LayerNorm(c.width),
                nn.SiLU(),
                nn.Linear(c.width, c.width),
                nn.SiLU(),
                nn.Linear(c.width, outputs),
            )

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(c.seed)
            self.actor = net(obs, 2 * len(low))
            self.q = nn.ModuleList(net(obs + len(low), c.atoms) for _ in range(2))
        self.actor.to(low.device)
        self.q.to(low.device)
        self.target = deepcopy(self.q).requires_grad_(False)
        self.temperature = EntropyTemperature(
            initial_alpha=c.initial_alpha, alpha_type="exp", device=low.device
        )
        self.policy = torch.optim.Adam(self.actor.parameters(), lr=c.lr)
        self.critic = torch.optim.Adam(self.q.parameters(), lr=c.lr)
        self.tuner = torch.optim.Adam(self.temperature.parameters(), lr=c.lr)
        self.updates = 0

    def sample(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """Reparameterize a diagonal Gaussian and include the tanh Jacobian."""
        mean, raw = self.actor(obs).chunk(2, dim=-1)
        log_std = -1.5 + 3.5 * raw.tanh()
        noise = torch.randn(mean.shape, generator=self.rng, device=mean.device)
        z = mean + noise * log_std.exp()
        normal = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        jacobian = 2 * (math.log(2) - z - F.softplus(-2 * z))
        return z.tanh(), (normal - jacobian).sum(-1)

    @staticmethod
    def logits(nets: nn.ModuleList, obs: Tensor, actions: Tensor) -> Tensor:
        inputs = torch.cat((obs, actions), dim=-1)
        return torch.stack([head(inputs) for head in nets])

    @staticmethod
    def optimize(
        optimizer: torch.optim.Optimizer, module: nn.Module, loss: Tensor
    ) -> None:
        if loss.is_cuda:
            torch._assert_async(loss.isfinite(), "Nonfinite training loss")
        elif not loss.isfinite():
            raise FloatingPointError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if loss.is_cuda:
            norm = torch.stack([p.grad.norm() for p in module.parameters()]).norm()
            torch._assert_async(norm.isfinite(), "Nonfinite gradient")
        else:
            nn.utils.clip_grad_norm_(
                module.parameters(), math.inf, error_if_nonfinite=True
            )
        optimizer.step()

    def update(self, batch: list[Tensor]) -> dict:
        """Update both critics, entropy temperature, actor and target critics."""
        x, a, r, discount, y = batch
        alpha = self.temperature.compute_alpha()
        with torch.no_grad():
            b, log_prob = self.sample(y)
            targets = soft_targets(
                self.logits(self.target, y, b),
                self.support,
                r,
                discount,
                log_prob,
                alpha,
            )
        prediction = self.logits(self.q, x, a).log_softmax(-1)
        critic_loss = -(targets * prediction).sum(-1).mean(1).sum()
        self.optimize(self.critic, self.q, critic_loss)
        action, log_prob = self.sample(x)
        alpha_loss = -(alpha * (log_prob.detach() + self.target_entropy)).mean()
        self.optimize(self.tuner, self.temperature, alpha_loss)
        self.q.requires_grad_(False)
        try:
            values = self.logits(self.q, x, action).softmax(-1) @ self.support
            alpha = self.temperature.compute_alpha().detach()
            loss, stats = self.loss(
                twin_q_values=values, log_prob=log_prob, alpha=alpha
            )
            self.optimize(self.policy, self.actor, loss)
        finally:
            self.q.requires_grad_(True)
        with torch.no_grad():
            for dst, src in zip(
                self.target.parameters(), self.q.parameters(), strict=True
            ):
                dst.lerp_(src, self.c.tau)
        self.updates += 1
        return dict(
            stats,
            critic_loss=critic_loss.detach()
            if critic_loss.is_cuda
            else critic_loss.item(),
            alpha=alpha.detach() if alpha.is_cuda else alpha.item(),
            alpha_loss=alpha_loss.detach() if alpha_loss.is_cuda else alpha_loss.item(),
        )
