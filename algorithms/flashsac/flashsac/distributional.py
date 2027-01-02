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

"""Categorical return distributions for the two FlashSAC critics."""

import torch


def categorical_expectation(
    log_probs: torch.Tensor, bin_values: torch.Tensor
) -> torch.Tensor:
    """Compute each Q value without breaking the actor's gradient through actions."""
    if bin_values.numel() != log_probs.shape[-1]:
        raise ValueError(
            f"Expected {log_probs.shape[-1]} bin values, got {bin_values.shape}"
        )
    return (log_probs.exp() * bin_values.reshape(-1)).sum(dim=-1)


def select_min_q_log_probs(
    q_values: torch.Tensor, log_probs: torch.Tensor
) -> torch.Tensor:
    """Pick the lower-mean critic's entire distribution for each sample."""
    if (
        log_probs.ndim != 3
        or log_probs.shape[0] != 2
        or q_values.shape != log_probs.shape[:2]
    ):
        raise ValueError(
            f"Expected [2, B] and [2, B, N], got {q_values.shape} and {log_probs.shape}"
        )
    heads = q_values.argmin(dim=0)
    samples = torch.arange(heads.numel(), device=heads.device)
    return log_probs[heads, samples]


@torch.no_grad()
def project_categorical_td_target(
    target_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    alpha_log_prob: torch.Tensor,
    gamma: float,
    num_bins: int = 101,
    min_value: float = -5.0,
    max_value: float = 5.0,
) -> torch.Tensor:
    """Project the entropy-adjusted Bellman target onto equally spaced atoms.

    Args:
        target_log_probs: Selected next-state log probabilities of shape [B, N].
        rewards: Scaled rewards of shape [B] or [B, 1].
        terminated: True terminations only. Time limits still bootstrap.
        alpha_log_prob: Temperature times the joint next-action log probability.
        gamma: Effective discount, including the horizon for n-step returns.
        num_bins: Number of support atoms.
        min_value: Lowest return on the support.
        max_value: Highest return on the support.

    Returns:
        Detached target probabilities of shape [B, N].
    """
    if num_bins < 2 or min_value >= max_value:
        raise ValueError(
            f"Expected num_bins >= 2 and min_value < max_value, got "
            f"{num_bins} bins on [{min_value}, {max_value}]"
        )
    if target_log_probs.ndim != 2 or target_log_probs.shape[1] != num_bins:
        raise ValueError(
            f"Expected target_log_probs [B, {num_bins}], got {target_log_probs.shape}"
        )
    batch = target_log_probs.shape[0]
    for name, value in (
        ("rewards", rewards),
        ("terminated", terminated),
        ("alpha_log_prob", alpha_log_prob),
    ):
        if value.shape not in ((batch,), (batch, 1)):
            raise ValueError(
                f"Expected {name} [{batch}] or [{batch}, 1], got {value.shape}"
            )

    # Keep fractional bin indices in at least FP32 under mixed precision.
    dtype = torch.promote_types(target_log_probs.dtype, torch.float32)
    probs = target_log_probs.to(dtype).exp()
    atoms = torch.linspace(
        min_value, max_value, num_bins, dtype=dtype, device=probs.device
    )
    continuation = gamma * (atoms - alpha_log_prob.reshape(-1, 1).to(dtype))
    returns = rewards.reshape(-1, 1).to(dtype) + torch.where(
        terminated.reshape(-1, 1).bool(), 0.0, continuation
    )

    width = (max_value - min_value) / (num_bins - 1)
    positions = ((returns - min_value) / width).clamp(0, num_bins - 1)
    lower = positions.floor().long()
    upper = (lower + 1).clamp_max(num_bins - 1)
    fraction = positions - lower
    # Multiple atoms may land on the same bin, especially at the support limits.
    target = torch.zeros_like(probs)
    target.scatter_add_(1, lower, probs * (1 - fraction))
    target.scatter_add_(1, upper, probs * fraction)
    return target


def categorical_critic_loss(
    pred_log_probs: torch.Tensor, target_probs: torch.Tensor
) -> torch.Tensor:
    """Sum cross-entropy over atoms and average over the two critics and batch."""
    if (
        pred_log_probs.ndim != 3
        or pred_log_probs.shape[0] != 2
        or target_probs.shape != pred_log_probs.shape[1:]
    ):
        raise ValueError(
            f"Expected pred_log_probs [2, B, N] and target_probs [B, N], "
            f"got {pred_log_probs.shape} and {target_probs.shape}"
        )
    return -(pred_log_probs * target_probs.detach()).sum(dim=-1).mean()
