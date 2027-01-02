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

"""MimicNow's differentiable imagined-return objective."""

_registered = None


def actor_loss(*, imagined_returns=None, **kwargs):
    """Reduce one discounted, survival-weighted return per imagined trajectory."""
    if imagined_returns is None or kwargs:
        raise NotImplementedError("Expected only imagined_returns, without masks")
    if imagined_returns.ndim != 1 or not imagined_returns.numel():
        raise ValueError("Expected imagined_returns with shape [batch]")
    if not imagined_returns.is_floating_point():
        raise TypeError("Expected floating point returns")
    loss = -imagined_returns.mean()
    return loss, {"actor_loss": loss.detach()}


def checked_loss():
    from rlinf.algorithms.registry import get_policy_loss

    if _registered is None or get_policy_loss("mimicnow") is not _registered:
        raise RuntimeError(
            "Missing or conflicting mimicnow loss. Set RLINF_EXT_MODULE=rlinf_mimicnow"
        )
    return _registered


def register() -> None:
    global _registered
    from rlinf.algorithms.registry import LOSS_REGISTRY, register_policy_loss

    if "mimicnow" not in LOSS_REGISTRY:
        _registered = register_policy_loss("mimicnow")(actor_loss)
    checked_loss()


def load_loss():
    from rlinf.utils.ext_module import load_user_extension_module

    load_user_extension_module()
    return checked_loss()


def imagined_return(rewards, survival, bootstrap, gamma):
    """Include the terminating reward, then mask future rewards and bootstrap."""
    import torch

    if (
        rewards.ndim != 2
        or not rewards.numel()
        or survival.shape != rewards.shape
        or bootstrap.shape != rewards.shape[1:]
    ):
        raise ValueError("Expected rewards and survival [H,B], bootstrap [B]")
    if not 0 <= gamma <= 1:
        raise ValueError("Invalid discount")
    horizon = len(rewards)
    weights = torch.cat((torch.ones_like(rewards[:1]), survival[:-1]))
    discounts = (
        gamma
        ** torch.arange(horizon, device=rewards.device, dtype=torch.float32)[:, None]
    )
    return (discounts * weights * rewards).sum(0) + gamma**horizon * survival[
        -1
    ] * bootstrap, weights
