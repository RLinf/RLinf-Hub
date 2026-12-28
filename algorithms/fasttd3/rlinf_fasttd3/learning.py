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
"""Synchronous categorical TD3 on CPU or CUDA."""

import math
from copy import deepcopy
from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn

from .device import CPU, require_device


@dataclass(frozen=True)
class Settings:
    """Fixed recipe, with capacity per world and warmup in completed rows."""

    task: str
    seed: int
    worlds: int
    horizon: int
    capacity: int
    batch: int
    warmup: int
    n: int
    gamma: float
    atoms: int
    lower: float
    upper: float
    width: int
    lr: float
    tau: float
    delay: int
    exploration: float
    smoothing: float
    clip: float

    def __post_init__(self):
        if self.task not in ("hopper", "humanoid"):
            raise ValueError(
                f"Expected task to be 'hopper' or 'humanoid', got {self.task!r}"
            )
        for field in fields(self):
            key, kind = field.name, field.type
            if key == "task":
                continue
            x = getattr(self, key)
            if kind is int:
                if type(x) is not int:
                    raise ValueError(
                        f"Expected int for {key}, got {type(x).__name__} ({x!r})"
                    )
                minimum = 0 if key == "seed" else 1
                if x < minimum:
                    raise ValueError(f"Expected {key} >= {minimum}, got {x!r}")
            elif kind is float:
                if type(x) not in (int, float) or not math.isfinite(x):
                    raise ValueError(f"Expected finite float for {key}, got {x!r}")
                if type(x) is int:
                    object.__setattr__(self, key, float(x))
        max_rows = self.worlds * self.capacity
        if self.batch > max_rows:
            raise ValueError(
                f"Expected batch <= worlds * capacity ({max_rows}), got batch={self.batch!r}"
            )
        if self.warmup > max_rows:
            raise ValueError(
                f"Expected warmup <= worlds * capacity ({max_rows}), got warmup={self.warmup!r}"
            )
        if self.n > self.capacity:
            raise ValueError(
                f"Expected n <= capacity ({self.capacity}), got n={self.n!r}"
            )
        if self.atoms < 2:
            raise ValueError(f"Expected atoms >= 2, got atoms={self.atoms!r}")
        if self.lower >= self.upper:
            raise ValueError(
                f"Expected lower < upper, got lower={self.lower!r}, upper={self.upper!r}"
            )
        if not 0 < self.gamma <= 1:
            raise ValueError(f"Expected 0 < gamma <= 1, got gamma={self.gamma!r}")
        if not 0 < self.tau <= 1:
            raise ValueError(f"Expected 0 < tau <= 1, got tau={self.tau!r}")
        if self.lr <= 0:
            raise ValueError(f"Expected lr > 0, got lr={self.lr!r}")
        for name in ("exploration", "smoothing", "clip"):
            value = getattr(self, name)
            if value < 0:
                raise ValueError(f"Expected {name} >= 0, got {name}={value!r}")


def project(prob: Tensor, support: Tensor, reward: Tensor, discount: Tensor) -> Tensor:
    """Project both heads onto equally spaced atoms and select a whole distribution."""
    target = reward[:, None] + discount[:, None] * support
    position = (
        (target - support[0]) * (len(support) - 1) / (support[-1] - support[0])
    ).clamp(0, len(support) - 1)
    left = position.long()
    frac = position - left
    result = torch.zeros_like(prob)
    result.scatter_add_(-1, left.expand_as(prob), prob * (1 - frac))
    result.scatter_add_(
        -1, (left + 1).clamp_max(len(support) - 1).expand_as(prob), prob * frac
    )
    a, b = result
    return torch.where(((a @ support) < (b @ support))[:, None], a, b)


class Replay:
    """One circular array per world. Publish a start only when its target is known."""

    def __init__(
        self,
        c: Settings,
        obs: int,
        act: int,
        device: torch.device = CPU,
    ):
        require_device(device, c.n)
        self.c = c
        self.writes = 0
        self.count = torch.zeros(c.worlds, dtype=torch.long, device=device)
        self.pending = []
        self.data = [
            torch.zeros(c.capacity, c.worlds, *dims, device=device)
            for dims in [(obs,), (act,), (), (), (obs,)]
        ]

    def add(
        self, s: Tensor, a: Tensor, r: Tensor, y: Tensor, term: Tensor, timeout: Tensor
    ) -> None:
        """Flush only the affected worlds on termination or truncation."""
        if self.c.n == 1:
            # All worlds publish together. Preserve world-major sampling order.
            row = self.writes % self.c.capacity
            for buf, x in zip(
                self.data, (s, a, r, self.c.gamma * (~term), y), strict=True
            ):
                buf[row].copy_(x)
            self.writes += 1
            self.count.add_(1)
            return
        self.pending.append(
            (
                s.clone(),
                a.clone(),
                torch.zeros_like(r),
                torch.ones_like(r),
                torch.ones_like(term),
            )
        )
        for index, (state, action, total, weight, active) in enumerate(self.pending):
            age = len(self.pending) - index
            total.add_(weight * r)
            weight.mul_(self.c.gamma * (~term))
            ready = active & (term | timeout | (age == self.c.n))
            ids = ready.nonzero().flatten()
            pos = self.count[ids] % self.c.capacity
            for buf, x in zip(
                self.data, (state, action, total, weight, y), strict=True
            ):
                buf[pos, ids] = x[ids]
            self.count[ids] += 1
            active[ids] = False
        if len(self.pending) == self.c.n:
            self.pending.pop(0)

    def sample(self, rng: torch.Generator) -> list[Tensor] | None:
        """Draw uniformly from complete transitions across all streams."""
        if self.c.n == 1:
            rows = min(self.writes, self.c.capacity)
            size = rows * self.c.worlds
            if size < max(self.c.warmup, self.c.batch):
                return None
            idx = torch.randint(
                size, (self.c.batch,), generator=rng, device=self.count.device
            )
            row, world = idx % rows, idx // rows
            return [x[row, world] for x in self.data]
        sizes = self.count.clamp_max(self.c.capacity)
        size = int(sizes.sum())
        if size < max(self.c.warmup, self.c.batch):
            return None
        offsets = sizes.cumsum(0)
        idx = torch.randint(size, (self.c.batch,), generator=rng)
        world = torch.searchsorted(offsets, idx, right=True)
        row = idx - (offsets - sizes)[world]
        return [x[row, world] for x in self.data]


def finite(x: Tensor) -> None:
    """Reject nonfinite values without reading CUDA scalars on the host."""
    if x.is_cuda:
        torch._assert_async(x.isfinite().all(), "Nonfinite FastTD3 tensor")
    elif not x.isfinite().all():
        raise FloatingPointError("Nonfinite FastTD3 tensor")


def check_gradients(module: nn.Module) -> None:
    """Check the aggregate gradient norm before updating parameters."""
    if next(module.parameters()).is_cuda:
        finite(torch.stack([p.grad.norm() for p in module.parameters()]).norm())
    else:
        nn.utils.clip_grad_norm_(module.parameters(), math.inf, error_if_nonfinite=True)


class Learner:
    """Bounded online actor and two lagged categorical critics."""

    def __init__(self, c: Settings, obs: int, low: Tensor, high: Tensor):
        from . import checked_loss

        self.loss = checked_loss()
        self.c = c
        self.low, self.high = low, high
        self.support = torch.linspace(c.lower, c.upper, c.atoms, device=low.device)
        self.rng = torch.Generator(device=low.device).manual_seed(c.seed + 1)

        def net(inputs, outputs):
            return nn.Sequential(
                nn.Linear(inputs, c.width),
                nn.ReLU(),
                nn.Linear(c.width, c.width),
                nn.ReLU(),
                nn.Linear(c.width, outputs),
            )

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(c.seed)
            self.actor = nn.Sequential(net(obs, len(low)), nn.Tanh())
            self.q = nn.ModuleList([net(obs + len(low), c.atoms) for _ in range(2)])
        self.actor.to(low.device)
        self.q.to(low.device)
        self.target = deepcopy(self.q).requires_grad_(False)
        self.policy = torch.optim.Adam(self.actor.parameters(), lr=c.lr)
        self.critic = torch.optim.Adam(self.q.parameters(), lr=c.lr)
        self.updates = 0

    def action(
        self, state: Tensor, noise: float = 0.0, clip: float = math.inf
    ) -> Tensor:
        """Smooth in normalized coordinates before mapping to actuator limits."""
        x = self.actor(state)
        if noise:
            x = x + (
                torch.randn(x.shape, generator=self.rng, device=x.device) * noise
            ).clamp(-clip, clip)
        return torch.lerp(self.low, self.high, (x.clamp(-1, 1) + 1) / 2)

    def update(self, batch: list[Tensor]) -> dict:
        """Fit twin critics, then optionally optimize the registered policy loss."""
        s, a, r, discount, y = batch
        c = self.c
        with torch.no_grad():
            z = torch.cat((y, self.action(y, c.smoothing, c.clip)), 1)
            prob = torch.stack([q(z) for q in self.target]).softmax(-1)
            label = project(prob, self.support, r, discount)
        x = torch.cat((s, a), 1)
        loss = -sum((label * q(x).log_softmax(-1)).sum(-1).mean() for q in self.q)
        finite(loss)
        self.critic.zero_grad()
        loss.backward()
        check_gradients(self.q)
        self.critic.step()
        self.updates += 1
        metrics = {"critic_loss": loss.detach() if loss.is_cuda else loss.item()}
        if self.updates % c.delay == 0:
            x = torch.cat((s, self.action(s)), 1)
            values = torch.stack([q(x).softmax(-1) @ self.support for q in self.q])
            objective, stats = self.loss(twin_q_values=values)
            self.policy.zero_grad()
            objective.backward(inputs=list(self.actor.parameters()))
            check_gradients(self.actor)
            self.policy.step()
            metrics.update(stats)
        with torch.no_grad():
            for dst, src in zip(
                self.target.parameters(), self.q.parameters(), strict=True
            ):
                dst.lerp_(src, c.tau)
        return metrics
