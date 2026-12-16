# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Policy-only SGD Actor with bounded online-learning measurements."""

import hashlib
import json
import os
import traceback
from pathlib import Path

import torch

from .estimator import estimator_batch
from .worker import GiGPOMAFSDPActor


class GiGPOOnlineActor(GiGPOMAFSDPActor):
    """Keep native FSDP training and measure each real optimizer update."""

    def __init__(self, cfg, placement):
        super().__init__(cfg, placement)
        if any(
            float(cfg.algorithm.get(k, 0.0))
            for k in ("entropy_bonus", "kl_beta", "reinpp_kl_beta")
        ):
            raise ValueError(
                "policy-only verification requires auxiliary losses disabled"
            )
        self.online_steps = []
        self.online_dispatch = []
        self.logprob_checks = []
        self._alignment_max = 0.0
        self._alignment_sum = 0.0
        self._alignment_tokens = 0
        self._alignment_worst = None

    def _phase_error(self, stage, exc):
        error = {
            "__gigpo_phase_error__": True,
            "stage": stage,
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        root = os.environ.get("GIGPO_DIAGNOSTIC_DIR")
        if root:
            path = Path(root)
            path.mkdir(parents=True, exist_ok=True)
            (path / ("actor-" + stage + "-error.json")).write_text(
                json.dumps(error, indent=2) + "\n"
            )
        return error

    def init_worker(self):
        try:
            return super().init_worker()
        # Preserve arbitrary remote failures in the diagnostic envelope.
        except Exception as exc:  # noqa: BLE001
            return self._phase_error("init_worker", exc)

    def run_inference(self, input_channel, output_channel, compute_ref_logprobs):
        try:
            return super().run_inference(
                input_channel, output_channel, compute_ref_logprobs
            )
        # Preserve arbitrary remote failures in the diagnostic envelope.
        except Exception as exc:  # noqa: BLE001
            return self._phase_error("run_inference", exc)

    def run_training(self, input_channel):
        try:
            return super().run_training(input_channel)
        # Preserve arbitrary remote failures in the diagnostic envelope.
        except Exception as exc:  # noqa: BLE001
            return self._phase_error("run_training", exc)

    def compute_advantages_and_returns(self, batch):
        if batch.get("advantages") is not None:
            raise ValueError("online learning requires dynamic advantage dispatch")
        versions = batch["extra:policy_version"].unique().tolist()
        if versions != [self.optimizer_steps]:
            raise RuntimeError(
                "Actor batch does not match the synchronized policy version"
            )
        batch = super().compute_advantages_and_returns(
            estimator_batch(batch, self.cfg.algorithm)
        )
        self.online_dispatch.append(
            {
                "policy_versions": versions,
                "advantage_estimator": self.cfg.algorithm.adv_type,
                "joint_advantage": [
                    float(a[m][0])
                    for a, m in zip(batch["advantages"], batch["response_mask"])
                ],
            }
        )
        return batch

    def forward_batch(self, m_batch, calculate_entropy=False):
        result = super().forward_batch(m_batch, calculate_entropy)
        if (
            self.cfg.gigpo.get("measure_behavior_alignment", True)
            and torch.is_grad_enabled()
            and "rollout_logprobs" in m_batch
        ):
            self._measure_behavior_alignment(
                result[0] if calculate_entropy else result, m_batch
            )
        return result

    def _measure_behavior_alignment(self, logprobs, m_batch):
        """Compare the training forward with the recorded behavior logprobs."""
        differences = []
        for actual, behavior, mask in zip(
            logprobs, m_batch["rollout_logprobs"], m_batch["response_mask"]
        ):
            mask = mask.to(actual.device)
            differences.append(
                (actual.detach()[mask] - behavior.to(actual.device)[mask]).abs()
            )
        errors = torch.cat(differences)
        # Native DP alignment pads shorter ranks with zero-loss token rows.
        if errors.numel() == 0:
            return
        if not bool(torch.isfinite(errors).all()):
            raise RuntimeError("nonfinite behavior/actor logprob discrepancy")
        maximum = float(errors.max())
        if self._alignment_worst is None or maximum > self._alignment_max:
            offset = int(errors.argmax())
            for row, values in enumerate(differences):
                if offset < values.numel():
                    break
                offset -= values.numel()
            positions = m_batch["response_mask"][row].nonzero().flatten()
            position = int(positions[offset])
            ids = m_batch["input_ids"][row].detach().cpu().to(torch.int64)
            self._alignment_worst = {
                "trajectory_index": int(m_batch["gigpo_trace_trajectory_index"][row]),
                "turn_index": int(m_batch["gigpo_trace_turn_index"][row]),
                "policy_version": int(m_batch["gigpo_trace_policy_version"][row]),
                "input_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                "token_position": position,
                "response_position": position - int(m_batch["prompt_lengths"][row]),
                "token_id": int(ids[position]),
                "mask_value": bool(m_batch["response_mask"][row][position]),
                "actor_logprob": float(logprobs[row].detach()[position]),
                "behavior_logprob": float(m_batch["rollout_logprobs"][row][position]),
                "absolute_error": maximum,
            }
        self._alignment_max = max(self._alignment_max, maximum)
        self._alignment_sum += float(errors.sum())
        self._alignment_tokens += errors.numel()

    def inference_step(self, batch, compute_ref_logprobs):
        probabilities, reference = super().inference_step(batch, compute_ref_logprobs)
        differences = [
            (actual[mask.cpu()] - behavior[mask.cpu()]).abs()
            for actual, behavior, mask in zip(
                probabilities, batch["rollout_logprobs"], batch["response_mask"]
            )
        ]
        errors = torch.cat(differences)
        check = {
            "max_abs_error": float(errors.max()),
            "mean_abs_error": float(errors.mean()),
            "response_tokens": errors.numel(),
        }
        if not bool(torch.isfinite(errors).all()):
            raise RuntimeError("nonfinite behavior/actor logprob discrepancy")
        self.logprob_checks.append(check)
        return probabilities, reference

    def build_optimizer(self, model, enable_critic_warmup=False):
        if enable_critic_warmup:
            raise NotImplementedError("critic warmup is unsupported")
        return torch.optim.SGD(
            model.parameters(),
            lr=self.cfg.actor.optim.lr,
            momentum=0.0,
            weight_decay=0.0,
        )

    def optimizer_step(self):
        def local(value):
            return value.to_local() if hasattr(value, "to_local") else value

        before = [local(p.detach()).clone() for p in self.model.parameters()]
        grads = [local(p.grad) for p in self.model.parameters() if p.grad is not None]
        if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
            raise RuntimeError("online gradients are missing or nonfinite")
        result = super().optimizer_step()
        delta = max(
            float((local(p.detach()) - old).abs().max())
            for p, old in zip(self.model.parameters(), before)
        )
        if self._alignment_tokens:
            self.logprob_checks.append(
                {
                    "max_abs_error": self._alignment_max,
                    "mean_abs_error": self._alignment_sum / self._alignment_tokens,
                    "response_tokens": self._alignment_tokens,
                    "worst_token": self._alignment_worst,
                    "source": "training_forward_vs_recorded_behavior",
                }
            )
            self._alignment_max = 0.0
            self._alignment_sum = 0.0
            self._alignment_tokens = 0
            self._alignment_worst = None
        self.online_steps.append(
            {
                "gradient_norm": float(result[0]),
                "max_parameter_delta": delta,
                "finite_gradients": True,
                "gradient_devices": sorted({g.device.type for g in grads}),
                "gradient_dtypes": sorted({str(g.dtype) for g in grads}),
            }
        )
        return result

    def online_evidence(self):
        """Return measurements without materializing a full parameter vector."""
        from rlinf.hybrid_engines.fsdp import FSDPModule

        parameter_dtypes = sorted({str(p.dtype) for p in self.model.parameters()})
        optimizer_dtypes = sorted(
            {
                str(p.dtype)
                for group in self.optimizer.param_groups
                for p in group["params"]
            }
        )
        return {
            "is_fsdp2": isinstance(self.model, FSDPModule),
            "optimizer_steps": self.optimizer_steps,
            "backend": type(self._strategy).__name__,
            "model_wrapper": type(self.model).__name__,
            "peak_device_allocated_bytes": self.torch_platform.max_memory_allocated(),
            "peak_device_reserved_bytes": self.torch_platform.max_memory_reserved(),
            "steps": self.online_steps,
            "logprob_checks": self.logprob_checks,
            "dispatch": self.online_dispatch,
            "attention_backend": self.model.config._attn_implementation,
            "model_parameter_dtypes": parameter_dtypes,
            "optimizer_parameter_dtypes": optimizer_dtypes,
            "native_training_module": self.run_training.__func__.__module__,
        }
