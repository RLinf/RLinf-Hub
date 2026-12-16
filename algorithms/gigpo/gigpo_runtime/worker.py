# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Native RLinf FSDP2 legal-command backend; experiment controls live in tools."""

import torch
from rlinf.data.schema.reasoning_results import DynamicRolloutResult
from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

from .online import constrained_token_statistics
from .production import finalize_worker_batch, require_sampling_temperature


class GiGPOMAFSDPActor(MAFSDPActor):
    """Preserve native lifecycle/training; align metadata and sampling distribution."""

    def __init__(self, cfg, placement):
        require_sampling_temperature(cfg.algorithm)
        super().__init__(cfg, placement)
        if self.pack_traj or self.enable_dynamic_batch_size:
            raise ValueError(
                "GiGPO legal-action backend requires pack_traj=False and fixed microbatches"
            )
        if self.enable_dp_load_balance:
            raise ValueError(
                "cross-rank group balancing is not validated by this backend"
            )

    def model_provider_func(self):
        model = super().model_provider_func()
        if self.cfg.actor.get("gigpo_disable_dropout", False):
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.p = 0.0
        return model

    def get_step_batch(self, channel):
        batch, results = super().get_step_batch(channel)
        return finalize_worker_batch(
            batch, results, self.cfg.algorithm.group_size
        ), results

    def compute_logprobs(self, logits, target):
        """Match HF generation's float32 normalization of BF16 scores."""
        from rlinf.utils.utils import compute_logprobs_from_logits

        return compute_logprobs_from_logits(
            logits.float(), target, op_type=self.entropy_op_type
        )

    def forward_batch(self, m_batch, calculate_entropy=False):
        if self.cfg.gigpo.get("rollout_mode", "free_form") == "free_form":
            return super().forward_batch(m_batch, calculate_entropy)
        device = self.torch_platform.current_device()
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
