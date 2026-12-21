# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Scheduler-managed HF/ALFWorld rollout owner for the FSDP integration."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

    from rlinf.scheduler import Channel

import json
import threading
import time
import traceback
from pathlib import Path

from rlinf.scheduler import Worker
from rlinf.utils.utils import clear_memory

from .config import resolve_reference_root
from .seeds import derive_environment_seed
from .sync_diagnostics import emit_sync_event as _emit_sync_event
from .sync_diagnostics import install_collective_observers, summarize_tensors


def _sync_event(stage: str, **fields) -> None:
    """Emit best-effort JSON diagnostics without changing sync behavior."""
    _emit_sync_event("rollout", stage, **fields)


def resolve_worker_device(
    requested_device: str,
    torch_device_type: str | None,
    torch_platform: Any,
):
    """Resolve 'auto' to the active accelerator or CPU on accelerator-free hosts."""
    import torch

    if requested_device == "auto":
        if torch_platform is not None and torch_device_type:
            return torch.device(torch_device_type, torch_platform.current_device())
        return torch.device("cpu")
    return torch.device(requested_device)


class GiGPOAlfworldRolloutWorker(Worker):
    def __init__(self, cfg):
        from .production import require_sampling_distribution

        require_sampling_distribution(cfg.algorithm)
        super().__init__()
        self.cfg = cfg
        self._policy_lock = threading.RLock()
        self._policy_model = None
        self._tokenizer = None
        self.policy_version = 0
        self._pending_policy_version = None
        self._policy_ready = True
        self._last_sync_receipt = None

    def init_worker(self) -> None:
        """Initialize the HF sampler before native Runner starts the Actor."""
        _sync_event(
            "rollout_init_begin", worker=str(getattr(self, "worker_address", None))
        )
        self._ensure_policy()
        _sync_event(
            "rollout_init_complete",
            worker=str(getattr(self, "worker_address", None)),
            rank=getattr(self, "_rank", None),
            world_size=getattr(self, "_world_size", None),
        )

    def prepare_policy_version(self, version: int) -> None:
        """Bind the next native transfer to the Actor's completed update count."""
        if type(version) is not int or version < self.policy_version:
            raise ValueError(
                f"expected policy version >= {self.policy_version}, got {version!r}"
            )
        self._pending_policy_version = version

    def sync_model_from_actor(self) -> dict:
        """Receive the pinned Actor's buckets without a driver state-dict copy."""
        from .weight_sync import apply_actor_buckets

        with self._policy_lock:
            if self._pending_policy_version is None:
                raise RuntimeError("prepare_policy_version must precede weight sync")
            self._policy_ready = False
            self._ensure_policy()

            def buckets() -> Iterator[dict[str, Any]]:
                group = self.cfg.actor.group_name
                worker = str(getattr(self, "worker_address", None))
                install_collective_observers(self, "rollout")
                _sync_event(
                    "recv_begin",
                    group=group,
                    src_rank=0,
                    worker=worker,
                    rank=getattr(self, "_rank", None),
                    world_size=getattr(self, "_world_size", None),
                )
                try:
                    first = self.recv(group, 0)
                except BaseException as exc:
                    _sync_event(
                        "recv_error",
                        group=group,
                        src_rank=0,
                        error=repr(exc),
                        traceback=traceback.format_exc(),
                    )
                    raise
                _sync_event("recv_return", group=group, src_rank=0)
                length = first.get("bucket_length", 1)
                count = int(length.item()) if hasattr(length, "item") else length
                _sync_event(
                    "bucket_received",
                    index=0,
                    bucket_count=count,
                    **summarize_tensors(first),
                )
                yield first
                if type(count) is not int or count < 1:
                    raise ValueError(f"expected positive bucket count, got {count!r}")
                for _ in range(count - 1):
                    index = _ + 1
                    _sync_event(
                        "recv_begin",
                        group=group,
                        src_rank=0,
                        bucket_index=index,
                        worker=worker,
                    )
                    try:
                        bucket = self.recv(group, 0)
                    except BaseException as exc:
                        _sync_event(
                            "recv_error",
                            group=group,
                            src_rank=0,
                            bucket_index=index,
                            error=repr(exc),
                            traceback=traceback.format_exc(),
                        )
                        raise
                    _sync_event(
                        "recv_return", group=group, src_rank=0, bucket_index=index
                    )
                    _sync_event(
                        "bucket_received", index=index, **summarize_tensors(bucket)
                    )
                    yield bucket

            _sync_event(
                "model_load_begin", target_tensors=len(self._policy_model.state_dict())
            )
            receipt = apply_actor_buckets(self._policy_model, buckets())
            _sync_event("model_load_complete", **receipt)
            self.policy_version = self._pending_policy_version
            self._pending_policy_version = None
            self._policy_ready = True
            self._last_sync_receipt = {
                "status": "PASS",
                "policy_version": self.policy_version,
                "rollout_precision": self._precision,
                "transport": "native FSDP Actor buckets",
                **receipt,
            }
            return self._last_sync_receipt

    def sync_evidence(self) -> dict:
        """Return the most recent completed native weight-transfer receipt."""
        if self._last_sync_receipt is None:
            raise RuntimeError("expected a completed native weight transfer")
        return dict(self._last_sync_receipt)

    def onload_kv_cudagraph(self) -> None:
        """HF creates per-call KV caches; keep only the synchronized weights."""
        self._ensure_policy()

    def stop(self) -> None:
        """Release the sampler at native Runner completion."""
        self.release_policy()

    @Worker.timer("rollout")
    def rollout(self, input_channel: Channel, output_channel: Channel) -> dict:
        """Collect complete ALFWorld groups for the native ReasoningRunner."""
        from .native_runner import AlfworldGroupRequest

        summaries = []
        for _ in range(int(self.cfg.data.rollout_batch_size)):
            request = input_channel.get()
            if not isinstance(request, AlfworldGroupRequest):
                raise TypeError(
                    f"expected AlfworldGroupRequest, got {type(request).__name__}"
                )
            if request.gamefile != self.cfg.gigpo.gamefile:
                raise ValueError(
                    f"expected gamefile {self.cfg.gigpo.gamefile}, got {request.gamefile}"
                )
            if request.policy_version != self.policy_version:
                raise RuntimeError(
                    f"expected synchronized policy version {request.policy_version}, got {self.policy_version}"
                )
            summaries.append(
                self.collect(
                    output_channel, request.output_dir, request.step_cap, request.seed
                )
            )
        return {"groups": len(summaries), "rows": sum(s["rows"] for s in summaries)}

    def _ensure_policy(self):
        if self._policy_model is None:
            import torch
            from rlinf.utils.attention import resolve_attn_implementation
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from .production import resolve_rollout_precision

            path = self.cfg.actor.model.model_path
            self._precision = resolve_rollout_precision(self.cfg)
            dtype = torch.float32 if self._precision == "fp32" else torch.bfloat16
            self._tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self._tokenizer.pad_token = self._tokenizer.eos_token
            self._policy_model = AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                attn_implementation=resolve_attn_implementation(),
                torch_dtype=dtype,
            ).eval()
            requested_device = self.cfg.gigpo.get("rollout_device", "cpu")
            device = resolve_worker_device(
                requested_device, self.torch_device_type, self.torch_platform
            )
            self._policy_model.to(device)

    def precision(self) -> str:
        """Report the sampling dtype that produced the recorded behavior logprobs."""
        self._ensure_policy()
        return self._precision

    def release_policy(self) -> None:
        """Release rollout weights before starting a colocated training Actor."""
        with self._policy_lock:
            self._policy_model = None
            if self.policy_version > 0:
                self._policy_ready = False
            clear_memory(sync=False)

    def collect(
        self,
        channel: Channel,
        output_dir: str | Path,
        step_cap: int | None = None,
        seed_offset: int = 0,
    ) -> dict[str, Any]:
        with self._policy_lock:
            if not self._policy_ready:
                raise RuntimeError(
                    "sampling requires a complete successful weight transfer"
                )
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=False)
            try:
                return self._collect(channel, output_dir, step_cap, seed_offset)
            # Preserve arbitrary remote failures in the diagnostic envelope.
            except Exception as exc:
                out = Path(output_dir)
                error = {
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                    "output_dir": str(out),
                }
                (out / "worker_error.json").write_text(
                    json.dumps(error, indent=2) + "\n"
                )
                raise

    def _collect(self, channel, output_dir, step_cap, seed_offset):
        import torch
        import yaml
        from agent_system.environments.env_manager import AlfWorldEnvironmentManager
        from agent_system.environments.env_package.alfworld import (
            alfworld_projection,
            build_alfworld_envs,
        )
        from omegaconf import OmegaConf

        from .alfworld import build_alfworld_batch
        from .online import (
            AlfworldFreeFormPolicy,
            AlfworldRolloutOwner,
            ConstrainedCausalPolicy,
        )
        from .production import to_rollout_result

        out = Path(output_dir)
        self._ensure_policy()
        tokenizer, model = self._tokenizer, self._policy_model
        cap = self.cfg.gigpo.rollout_step_cap if step_cap is None else step_cap
        if type(cap) is not int or cap <= 0:
            raise ValueError("positive explicit rollout cap required")
        started = time.perf_counter()
        game = self.cfg.gigpo.gamefile
        reference_root = resolve_reference_root(self.cfg.gigpo)
        ecfg = yaml.safe_load(
            (
                reference_root
                / "agent_system/environments/env_package/alfworld/configs/config_tw.yaml"
            ).read_text()
        )
        ecfg["dataset"]["eval_id_data_path"] = str(Path(game).parent)
        ecfg["dataset"]["num_eval_games"] = 1
        ecfg["env"]["domain_randomization"] = False
        ecfg[ecfg["general"]["training_method"]]["training"][
            "max_nb_steps_per_episode"
        ] = cap
        config = out / "environment.yaml"
        config.write_text(yaml.safe_dump(ecfg))
        group_size = int(self.cfg.algorithm.group_size)
        environment_seed = derive_environment_seed(seed_offset, "environment")
        envs = build_alfworld_envs(
            str(config),
            seed=environment_seed,
            env_num=1,
            group_n=group_size,
            resources_per_worker={"num_cpus": 0.1, "num_gpus": 0},
            is_train=False,
            env_kwargs={"eval_dataset": "eval_in_distribution"},
        )
        try:
            manager = AlfWorldEnvironmentManager(
                envs,
                alfworld_projection,
                OmegaConf.create(
                    {"env": {"history_length": self.cfg.gigpo.get("history_length", 0)}}
                ),
            )
            mode = self.cfg.gigpo.get("rollout_mode", "free_form")
            if mode == "free_form":
                policy = AlfworldFreeFormPolicy(
                    model,
                    tokenizer,
                    use_chat_template=self.cfg.gigpo.get("use_chat_template", True),
                    max_new_tokens=self.cfg.gigpo.get("max_new_tokens", 256),
                )
            elif mode == "constrained":
                policy = ConstrainedCausalPolicy(
                    model,
                    tokenizer,
                    use_chat_template=self.cfg.gigpo.get("use_chat_template", False),
                )
            else:
                raise ValueError("unknown rollout mode: " + str(mode))
            owner = AlfworldRolloutOwner(
                manager,
                policy,
                game,
                tuple("worker-" + str(i) for i in range(group_size)),
                cap,
                seed_offset=seed_offset,
            )
            try:
                rows, manifest = owner.collect()
                for entry in manifest:
                    entry["environment_seed"] = environment_seed
                    entry["group_seed"] = seed_offset
            except Exception as exc:
                rows = list(owner.records)
                raw_path = out / "raw_trajectories.jsonl"
                raw_path.write_text(
                    "".join(json.dumps(x, allow_nan=False) + "\n" for x in rows)
                )
                (out / "rollout_error.json").write_text(
                    json.dumps(
                        {
                            "exception_type": type(exc).__name__,
                            "message": str(exc),
                            "raw_trajectory_file": str(raw_path),
                            "row_count": len(rows),
                        },
                        indent=2,
                        allow_nan=False,
                    )
                    + "\n"
                )
                raise
            # Persist actual model/environment exchanges before batch validation.
            raw_path = out / "raw_trajectories.jsonl"
            raw_path.write_text(
                "".join(json.dumps(x, allow_nan=False) + "\n" for x in rows)
            )
            (out / "environment_manifest.json").write_text(
                json.dumps(manifest, indent=2, allow_nan=False) + "\n"
            )
            try:
                batch, _order, catalog = build_alfworld_batch(
                    rows,
                    manifest,
                    rollout_step_cap=cap,
                    invalid_action_penalty_coef=float(
                        self.cfg.gigpo.get("invalid_action_penalty_coef", 0.1)
                    ),
                )
            except Exception as exc:
                (out / "batch_construction_error.json").write_text(
                    json.dumps(
                        {
                            "exception_type": type(exc).__name__,
                            "message": str(exc),
                            "raw_trajectory_file": str(raw_path),
                            "row_count": len(rows),
                            "invalid_action_rows": [
                                {
                                    "episode": r.get("episode"),
                                    "turn": r.get("turn"),
                                    "action_type": type(r.get("action")).__name__,
                                    "action": r.get("action"),
                                    "action_valid": r.get("is_action_valid"),
                                    "response_text": r.get("response_text"),
                                }
                                for r in rows
                                if type(r.get("action")) is not str
                                or not r.get("action")
                            ],
                        },
                        indent=2,
                        allow_nan=False,
                    )
                    + "\n"
                )
                raise
            catalog["generation_mode"] = mode
            catalog["rollout_precision"] = self._precision
            catalog["attention_backend"] = model.config._attn_implementation
            batch["extra:policy_version"] = torch.full(
                (len(rows),), self.policy_version, dtype=torch.int64
            )
            torch.save(batch, out / "actor_batch.pt")
            (out / "trajectories.jsonl").write_text(raw_path.read_text())
            for name, value in [("manifest", manifest), ("catalog", catalog)]:
                (out / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n")
            result = to_rollout_result(batch, catalog, group_size)
            result.version_start = [self.policy_version] * len(rows)
            result.version_end = [self.policy_version] * len(rows)
            channel.put(result)
            summary = {
                "status": "PASS",
                "worker_class": type(self).__name__,
                "rows": len(rows),
                "policy_version": self.policy_version,
                "seed_offset": seed_offset,
                "environment_seed": environment_seed,
                "rollout_step_cap": cap,
                "elapsed_seconds": time.perf_counter() - started,
                "generation_mode": mode,
                "rollout_precision": self._precision,
                "attention_backend": model.config._attn_implementation,
                "valid_response_fraction": sum(x["is_action_valid"] for x in rows)
                / len(rows),
                "admissible_action_fraction": sum(x["action_admissible"] for x in rows)
                / len(rows),
                "response_tokens": sum(len(x["response_token_ids"]) for x in rows),
                "manifest": manifest,
                "real_model_generated": all(x["model_generated"] for x in rows),
                "output": str(out),
                "transport": "actual RLinf Channel; native DynamicRolloutResult",
            }
            (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            return summary
        finally:
            envs.close()
