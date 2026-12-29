# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Native RLinf FSDP2 Actor backend for GiGPO multi-turn ALFWorld training."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rlinf.data.schema.actor_batch import DynamicActorBatch, TokenRows
    from rlinf.scheduler import Channel

import torch
from rlinf.data.schema.reasoning_results import DynamicRolloutResult
from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

from .config import validate_supported_optimizer
from .estimator import estimator_batch
from .online import constrained_token_statistics
from .production import finalize_worker_batch, require_sampling_distribution


def native_rollout_sync_destination(
    actor_rank: int,
    actor_world_size: int,
    rollout_model_instances: int,
    rollout_worker_processes: int,
) -> int:
    """Resolve the root WorkerAddress rank used by GiGPO's custom HF worker.

    Unlike RLinf's built-in multi-process rollout engines, this adapter owns
    exactly one HF model in the root Rollout WorkerGroup process. Its address
    is ``GiGPORollout:0`` rather than a nested engine/TP child address.
    """
    if (
        actor_rank,
        actor_world_size,
        rollout_model_instances,
        rollout_worker_processes,
    ) != (0, 1, 1, 1):
        raise NotImplementedError(
            "native GiGPO HF sync currently requires Actor rank 0/world size 1 "
            "and one root Rollout worker process; got "
            f"actor rank/world={actor_rank}/{actor_world_size}, "
            f"rollout instances/processes={rollout_model_instances}/{rollout_worker_processes}"
        )
    return 0


class GiGPOMAFSDPActor(MAFSDPActor):
    """Preserve native lifecycle/training; align metadata and sampling distribution."""

    def policy_version(self) -> int:
        """Return the number of completed optimizer steps for native weight sync."""
        return int(self.optimizer_steps)

    def _setup_rollout_weight_dst_ranks(self) -> None:
        """Target this adapter's root HF Worker, not an RLinf engine child."""
        super()._setup_rollout_weight_dst_ranks()
        placement = self._component_placement
        self._weight_dst_rank_in_rollout = native_rollout_sync_destination(
            actor_rank=int(self._rank),
            actor_world_size=int(self._world_size),
            rollout_model_instances=int(placement.rollout_num_model_instances),
            rollout_worker_processes=int(placement.rollout_num_worker_processes),
        )

    def build_optimizer(
        self, model: torch.nn.Module, enable_critic_warmup: bool = False
    ) -> torch.optim.Optimizer:
        """Use the recipe's explicitly supported policy-only SGD optimizer."""
        if enable_critic_warmup:
            raise NotImplementedError("GiGPO SGD does not support critic warmup")
        return torch.optim.SGD(
            model.parameters(), **validate_supported_optimizer(self.cfg.actor.optim)
        )

    def __init__(self, cfg, placement):
        require_sampling_distribution(cfg.algorithm)
        super().__init__(cfg, placement)
        if self.pack_traj or self.enable_dynamic_batch_size:
            raise ValueError(
                "GiGPO legal-action backend requires pack_traj=False and fixed microbatches"
            )
        if self.enable_dp_load_balance:
            raise ValueError(
                "cross-rank group balancing is not validated by this backend"
            )

    def model_provider_func(self) -> torch.nn.Module:
        model = super().model_provider_func()
        if self.cfg.actor.get("gigpo_disable_dropout", False):
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.p = 0.0
        return model

    def get_step_batch(
        self, channel: Channel
    ) -> tuple[DynamicActorBatch, list[DynamicRolloutResult]]:
        batch, results = super().get_step_batch(channel)
        return finalize_worker_batch(
            batch, results, self.cfg.algorithm.group_size
        ), results

    def compute_advantages_and_returns(
        self, batch: DynamicActorBatch
    ) -> DynamicActorBatch:
        if "extra:policy_version" in batch:
            versions = batch["extra:policy_version"].unique().tolist()
            if versions != [self.optimizer_steps]:
                raise RuntimeError(
                    f"expected synchronized Actor policy version {self.optimizer_steps}, got {versions}"
                )
        prepared = estimator_batch(batch, self.cfg.algorithm)
        return super().compute_advantages_and_returns(prepared)

    def compute_logprobs(
        self, logits: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Match HF generation's float32 normalization of BF16 scores."""
        from rlinf.utils.utils import compute_logprobs_from_logits

        return compute_logprobs_from_logits(
            logits.float(), target, op_type=self.entropy_op_type
        )

    def forward_batch(
        self, m_batch: DynamicActorBatch, calculate_entropy: bool = False
    ) -> TokenRows | tuple[TokenRows, TokenRows]:
        if self.cfg.gigpo.get("rollout_mode", "free_form") == "free_form":
            return super().forward_batch(m_batch, calculate_entropy)
        device = (
            torch.device(self.torch_device_type, self.torch_platform.current_device())
            if self.torch_platform is not None and self.torch_device_type
            else torch.device("cpu")
        )
        width = max(map(len, m_batch["input_ids"]))
        keys = (
            "input_ids",
            "attention_mask",
            "position_ids",
            "response_mask",
            "prompt_lengths",
            "response_lengths",
        )
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        dense = DynamicRolloutResult.materialize_actor_batch(
            {k: m_batch[k] for k in keys}, width, pad, device
        )
        dense["extra:constraint_id"] = torch.arange(
            len(m_batch["input_ids"]), device=device
        )
        constraints = [
            [line[line >= 0].tolist() for line in matrix]
            for matrix in m_batch["gigpo_constraints"]
        ]
        with self.amp_context:
            logits = self.model(
                input_ids=dense["input_ids"],
                attention_mask=dense["attention_mask"],
                position_ids=dense["position_ids"],
                use_cache=False,
            ).logits
        lp, entropy = constrained_token_statistics(logits, dense, constraints)
        lengths = list(map(len, m_batch["input_ids"]))
        lprows = [v[:n] for v, n in zip(lp, lengths)]
        if calculate_entropy:
            return lprows, [v[:n] for v, n in zip(entropy, lengths)]
        return lprows
