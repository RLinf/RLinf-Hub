# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Single source for the bounded GiGPO recipe's explicitly supported settings."""

import math
import os
from collections.abc import Mapping
from pathlib import Path

DEFAULT_INVALID_ACTION_PENALTY_COEF = 0.1
DEFAULT_MAX_NEW_TOKENS = 256


def validate_supported_optimizer(optim_cfg: Mapping) -> dict[str, float]:
    """Validate the implemented policy-only SGD contract before model setup."""
    if not isinstance(optim_cfg, Mapping):
        raise TypeError(
            f"actor.optim must be a mapping, got {type(optim_cfg).__name__}"
        )
    optimizer = str(optim_cfg.get("optimizer", "adamw")).lower()
    if optimizer != "sgd":
        raise NotImplementedError(
            f"GiGPO recipe supports optimizer='sgd'; got {optimizer!r}"
        )
    unsupported = [
        key
        for key in ("adam_beta1", "adam_beta2", "adam_eps", "min_lr", "betas", "eps")
        if key in optim_cfg
    ]
    if unsupported:
        raise NotImplementedError(
            f"GiGPO SGD does not consume optimizer fields {unsupported!r}"
        )
    weight_decay = float(optim_cfg.get("weight_decay", 0.0))
    momentum = float(optim_cfg.get("momentum", 0.0))
    scheduler = str(optim_cfg.get("lr_scheduler", "constant")).lower()
    warmup = float(optim_cfg.get("lr_warmup_steps_ratio", 0.0))
    learning_rate = float(optim_cfg.get("lr", 0.0))
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError(
            f"actor.optim.lr must be finite and positive, got {learning_rate!r}"
        )
    if weight_decay != 0.0:
        raise NotImplementedError(
            f"GiGPO SGD requires weight_decay=0.0; got {weight_decay!r}"
        )
    if momentum != 0.0:
        raise NotImplementedError(f"GiGPO SGD requires momentum=0.0; got {momentum!r}")
    if scheduler != "constant" or warmup != 0.0:
        raise NotImplementedError(
            "GiGPO SGD supports only a constant scheduler with zero warmup; "
            f"got lr_scheduler={scheduler!r}, lr_warmup_steps_ratio={warmup!r}"
        )
    return {"lr": learning_rate, "momentum": momentum, "weight_decay": weight_decay}


def validate_native_runner_critic_config(cfg: Mapping) -> None:
    """Require the official disabled-critic node for policy-only GRPO."""
    if not isinstance(cfg, Mapping):
        raise TypeError("native Runner config must be a mapping")
    critic = cfg.get("critic")
    if not isinstance(critic, Mapping):
        raise TypeError("native Runner config requires a critic mapping")
    if critic.get("use_critic_model") is not False:
        raise ValueError("GiGPO requires critic.use_critic_model=false")


def validate_online_config(cfg: Mapping) -> dict[str, float]:
    """Validate the explicit narrow config contract for online_alfworld.py."""
    if not isinstance(cfg, Mapping):
        raise TypeError(f"online config must be a mapping, got {type(cfg).__name__}")
    validate_native_runner_critic_config(cfg)
    task_type = cfg.runner.get("task_type")
    if task_type != "reasoning":
        raise ValueError(f"expected runner.task_type='reasoning', got {task_type!r}")
    seq_length = int(cfg.actor.model.seq_length)
    max_prompt_length = int(cfg.data.max_prompt_length)
    if seq_length <= max_prompt_length:
        raise ValueError(
            f"expected actor.model.seq_length ({seq_length}) > "
            f"data.max_prompt_length ({max_prompt_length})"
        )
    if int(cfg.data.rollout_batch_size) < 1:
        raise ValueError(
            f"expected data.rollout_batch_size >= 1, got {cfg.data.rollout_batch_size!r}"
        )
    if int(cfg.algorithm.group_size) < 1:
        raise ValueError(
            f"expected algorithm.group_size >= 1, got {cfg.algorithm.group_size!r}"
        )
    if cfg.actor.model.precision not in ("fp32", "bf16"):
        raise NotImplementedError(
            f"online acceptance supports fp32 or bf16, got {cfg.actor.model.precision!r}"
        )
    mode = str(cfg.gigpo.get("rollout_mode", "free_form"))
    if mode not in ("free_form", "constrained"):
        raise ValueError(f"unknown rollout_mode: {mode!r}")
    return validate_supported_optimizer(cfg.actor.optim)


def resolve_reference_root(gigpo_cfg: Mapping) -> Path:
    """Resolve the pinned GiGPO reference checkout without private paths."""
    configured = gigpo_cfg.get("reference_root", None)
    if isinstance(configured, str):
        configured = configured.strip()
    if configured:
        return Path(configured)
    env_root = os.environ.get("GIGPO_REFERENCE_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    return Path(gigpo_cfg["root"]) / "GiGPO"
