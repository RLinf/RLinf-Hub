# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Grouped ALFWorld inputs and reward validation for RLinf ReasoningRunner."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rlinf.scheduler import Channel
    from rlinf.scheduler.worker.worker_group import WorkerGroup

from dataclasses import dataclass
from pathlib import Path

import torch
from rlinf.runners.reasoning_runner import ReasoningRunner
from rlinf.scheduler import Worker
from torchdata.stateful_dataloader import StatefulDataLoader

from .seeds import derive_seed
from .sync_diagnostics import emit_sync_event


def _sync_event(stage: str, **fields) -> None:
    """Best-effort structured stage marker for Actor/Rollout correlation."""
    emit_sync_event("driver", stage, **fields)


@dataclass(frozen=True)
class AlfworldGroupRequest:
    """An environment task, without treating episode turns as dataset prompts."""

    gamefile: str
    output_dir: str
    step_cap: int
    seed: int
    policy_version: int


def actor_policy_version(actor: WorkerGroup) -> int:
    """Require every native Actor rank to report the same completed update."""
    versions = actor.policy_version().wait()
    if not versions or any(type(v) is not int or v < 0 for v in versions):
        raise ValueError(f"expected nonnegative Actor versions, got {versions!r}")
    if len(set(versions)) != 1:
        raise RuntimeError(
            f"expected identical Actor policy versions, got {versions!r}"
        )
    return versions[0]


class GiGPOReasoningRunner(ReasoningRunner):
    """Reuse native run/init/train/sync with complete environment-group inputs."""

    def __init__(self, cfg, placement, train_dataset, rollout, actor, reward):
        if placement.rollout_num_model_instances != 1:
            raise NotImplementedError(
                "HF/ALFWorld adapter supports one rollout instance"
            )
        if cfg.runner.resume_dir is not None:
            raise NotImplementedError("ALFWorld environment resume is not supported")
        super().__init__(
            cfg, placement, train_dataset, None, rollout, None, actor, reward
        )
        self.sync_receipts = []

    def _build_dataloader(self, train_dataset, val_dataset, collate_fn=None):
        self.train_dataset, self.val_dataset = train_dataset, val_dataset
        self.train_dataloader = StatefulDataLoader(
            train_dataset,
            batch_size=int(self.cfg.data.rollout_batch_size),
            shuffle=False,
            num_workers=0,
            drop_last=True,
        )
        if not len(self.train_dataloader):
            raise ValueError("expected at least one complete ALFWorld group batch")

    def _put_batch(self, batch, split_size=None):
        for group, gamefile in enumerate(batch):
            self.dataloader_channel.put(
                AlfworldGroupRequest(
                    gamefile=str(gamefile),
                    output_dir=str(
                        Path(self.cfg.runner.output_dir)
                        / f"step-{self.global_steps}-g{group}"
                    ),
                    step_cap=int(self.cfg.gigpo.rollout_step_cap),
                    seed=derive_seed(
                        int(self.cfg.actor.seed), "training", self.global_steps, group
                    ),
                    policy_version=self.global_steps
                    * int(self.cfg.algorithm.n_minibatches),
                ),
                async_op=True,
            )

    def _sync_weights(self):
        _sync_event("runner_sync_begin", step=self.global_steps)
        version = actor_policy_version(self.actor)
        expected = self.global_steps * int(self.cfg.algorithm.n_minibatches)
        if version != expected:
            raise RuntimeError(
                f"expected Actor policy version {expected}, got {version}"
            )
        self.rollout.prepare_policy_version(version).wait()
        _sync_event("runner_prepare_complete", version=version)
        _sync_event("actor_sync_call_begin", version=version)
        try:
            super()._sync_weights()
        except BaseException as exc:
            _sync_event("runner_sync_error", version=version, error=repr(exc))
            raise
        _sync_event("actor_sync_call_return", version=version)
        self.sync_receipts.extend(self.rollout.sync_evidence().wait())
        _sync_event("runner_sync_complete", version=version)


class AlfworldRewardWorker(Worker):
    """Validate and forward the actual environment returns through native channels."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def init_worker(self) -> None:
        """Environment rewards are already computed by the rollout owner."""

    @Worker.timer("compute_rewards")
    def compute_rewards(self, input_channel: Channel, output_channel: Channel) -> dict:
        from .production import validate_rollout_alignment

        rows = 0
        for _ in range(int(self.cfg.data.rollout_batch_size)):
            result = input_channel.get()
            validate_rollout_alignment(result)
            batch = result.to_actor_batch()
            if not bool(torch.isfinite(batch["rewards"]).all()):
                raise ValueError("expected finite environment returns")
            rows += result.num_sequence
            output_channel.put(result)
        return {"rows": rows}
