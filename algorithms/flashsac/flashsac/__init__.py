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

"""FlashSAC for RLinf."""


def build_model(cfg, torch_dtype):
    import torch

    from .policy import FlashSACPolicy

    if torch_dtype != torch.float32:
        raise ValueError(f"FlashSAC requires torch.float32, got {torch_dtype}")
    if type(cfg.num_action_chunks) is not int or cfg.num_action_chunks != 1:
        raise ValueError(f"Expected num_action_chunks=1, got {cfg.num_action_chunks!r}")
    return FlashSACPolicy(
        cfg.obs_dim,
        cfg.action_dim,
        actor_hidden_dim=cfg.actor_hidden_dim,
        critic_hidden_dim=cfg.critic_hidden_dim,
        actor_num_blocks=cfg.actor_num_blocks,
        critic_num_blocks=cfg.critic_num_blocks,
        num_bins=cfg.num_bins,
        max_return=cfg.max_return,
        warmup_transitions=cfg.warmup_transitions,
        zeta_mu=cfg.zeta_mu,
        zeta_max=cfg.zeta_max,
    )


def register() -> None:
    """Restore the builder after a registry reset without replacing a different model."""
    from rlinf.config import (
        EMBODIED_MODEL,
        MODEL_OBS_CONTRACT,
        ObsContract,
        SupportedModel,
    )
    from rlinf.models import _MODEL_REGISTRY, register_model

    name = "flashsac_policy"
    builder = _MODEL_REGISTRY.get(name)
    if builder is not None and builder is not build_model:
        raise ValueError(
            f"{name} is already registered to another builder: {builder!r}"
        )
    kind = SupportedModel.models.get(name)
    if (
        builder is build_model
        and kind in EMBODIED_MODEL
        and MODEL_OBS_CONTRACT.get(kind) == ObsContract.STATE
    ):
        return
    # RLinf can retain the model type when only the builder table was cleared.
    register_model(
        name,
        build_model,
        category="embodied",
        force=builder is not None or kind is not None,
        obs_contract=ObsContract.STATE,
    )
