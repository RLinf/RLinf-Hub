# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Scheduler-managed HF/ALFWorld rollout owner for the FSDP integration."""

import json
import os
import threading
import time
import traceback
from pathlib import Path

from rlinf.scheduler import Worker


class GiGPOAlfworldRolloutWorker(Worker):
    def __init__(self, cfg):
        from .production import require_sampling_temperature

        require_sampling_temperature(cfg.algorithm)
        super().__init__()
        self.cfg = cfg
        self._policy_lock = threading.RLock()
        self._policy_model = None
        self._tokenizer = None
        self.policy_version = 0

    def _ensure_policy(self):
        if self._policy_model is None:
            import torch
            from rlinf.utils.attention import resolve_attn_implementation
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from .production import resolve_rollout_precision

            torch.set_num_threads(self.cfg.gigpo.get("cpu_threads", 1))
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
            self._policy_model.to(
                torch.device(self.cfg.gigpo.get("rollout_device", "cpu"))
            )

    def precision(self):
        """Report the sampling dtype that produced the recorded behavior logprobs."""
        self._ensure_policy()
        return self._precision

    def release_policy(self):
        """Release rollout weights before starting a colocated training Actor."""
        import gc

        with self._policy_lock:
            self._policy_model = None
            gc.collect()
            if self.torch_platform.is_available():
                self.torch_platform.empty_cache()

    def load_policy(self, state_dict, version):
        import torch

        try:
            if type(version) is not int or version < 0:
                raise ValueError("explicit policy version required")
            with self._policy_lock:
                self._ensure_policy()
                self._policy_model.load_state_dict(state_dict, strict=True)
                actual = self._policy_model.state_dict()
                # The transfer is exact in its own dtype; storage may be narrower.
                if set(actual) != set(state_dict) or any(
                    not torch.equal(actual[k].cpu(), v.to(actual[k].dtype).cpu())
                    for k, v in state_dict.items()
                ):
                    raise RuntimeError("rollout weight transfer mismatch")
                self.policy_version = version
                return {
                    "status": "PASS",
                    "policy_version": version,
                    "state_tensors": len(actual),
                    "rollout_precision": self._precision,
                    "max_weight_error": 0.0,
                }
        # Preserve arbitrary remote failures in the diagnostic envelope.
        except Exception as exc:  # noqa: BLE001
            return {
                "__gigpo_phase_error__": True,
                "stage": "policy_sync",
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }

    def collect(self, channel, output_dir, step_cap=None, seed_offset=0):
        with self._policy_lock:
            try:
                return self._collect(channel, output_dir, step_cap, seed_offset)
            # Preserve arbitrary remote failures in the diagnostic envelope.
            except Exception as exc:  # noqa: BLE001
                error = {
                    "type": "GiGPOWorkerFailure",
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                    "output_dir": str(output_dir),
                }
                out = Path(output_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / "worker_error.json").write_text(
                    json.dumps(error, indent=2) + "\n"
                )
                channel.put({"__gigpo_worker_error__": True, **error})
                return {"status": "FAILED", "worker_error": True, "output": str(out)}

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

        torch.set_num_threads(self.cfg.gigpo.get("cpu_threads", 1))
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=False)
        root = Path(self.cfg.gigpo.root)
        self._ensure_policy()
        tokenizer, model = self._tokenizer, self._policy_model
        cap = self.cfg.gigpo.rollout_step_cap if step_cap is None else step_cap
        if type(cap) is not int or cap <= 0:
            raise ValueError("positive explicit rollout cap required")
        started = time.perf_counter()
        game = self.cfg.gigpo.gamefile
        ecfg = yaml.safe_load(
            (
                Path(self.cfg.gigpo.get("reference_root", str(root / "repos/GiGPO")))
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
        envs = build_alfworld_envs(
            str(config),
            seed=0,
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
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "transport": "actual RLinf Channel; native DynamicRolloutResult",
            }
            (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            return summary
        finally:
            envs.close()
