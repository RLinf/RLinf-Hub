# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Bounded online ALFWorld baseline, native FSDP2 updates and paired evaluation."""

import argparse
import hashlib
import importlib
import json
import os
import signal
import time
import traceback
from contextlib import contextmanager
from pathlib import Path


def wait_worker_result(pending, timeout_seconds):
    """Wait for a Ray WorkerGroup result before receiving its Channel payload."""
    deadline = time.monotonic() + float(timeout_seconds)
    while not pending.done():
        if time.monotonic() >= deadline:
            raise TimeoutError("rollout worker did not finish before bounded wait")
        time.sleep(0.1)
    return pending.wait()


def raise_worker_failure(summary, result):
    """Raise a serialized worker exception after receiving its Channel envelope."""
    if isinstance(result, dict) and result.get("__gigpo_worker_error__") is True:
        raise RuntimeError(
            "rollout worker failed: {}: {}\n{}".format(
                result.get("exception_type"),
                result.get("message"),
                result.get("traceback", ""),
            )
        )
    if isinstance(summary, dict) and summary.get("status") != "PASS":
        raise RuntimeError(f"rollout worker returned non-PASS status: {summary}")


def wait_phase(handle, stage):
    """Wait for a Hub phase and preserve its original remote exception."""
    global _ACTIVE_PHASE_HANDLE
    _ACTIVE_PHASE_HANDLE = handle
    try:
        result = handle.wait()
    finally:
        _ACTIVE_PHASE_HANDLE = None
    values = result if isinstance(result, list) else [result]
    for value in values:
        if isinstance(value, dict) and value.get("__gigpo_phase_error__"):
            raise RuntimeError(
                "{} failed: {}: {}\n{}".format(
                    value.get("stage", stage),
                    value.get("exception_type"),
                    value.get("message"),
                    value.get("traceback", ""),
                )
            )
    return result


def _raise_worker_failure_signal(
    sig: int, evidence: dict[str, object], handle: object | None
) -> None:
    """Record early or in-flight WorkerGroup failures before raising."""
    remote_error = getattr(handle, "_wait_error", None) if handle is not None else None
    stage = evidence.get("stage") or "startup"
    evidence["worker_signal"] = {
        "signal": int(sig),
        "stage": stage,
        "remote_error_type": type(remote_error).__name__ if remote_error else None,
        "remote_error": str(remote_error) if remote_error else None,
    }
    raise RuntimeError(
        "RLinf WorkerGroup reported SIGUSR1 at stage {}: {}".format(
            stage, remote_error or "remote Ray error unavailable"
        )
    )


_ACTIVE_PHASE_HANDLE = None


def close_worker_groups(groups):
    """Close only this run's native groups and retain every cleanup failure."""
    errors = []
    for name, group in groups:
        if group is None:
            continue
        try:
            group._close()
        # Preserve arbitrary remote failures in the diagnostic envelope.
        except Exception as exc:  # noqa: BLE001
            errors.append(
                {
                    "worker_group": name,
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }
            )
    return errors


def check_limits(baseline_groups, updates, step_cap):
    """Reject runs outside the bounded acceptance envelope."""
    if not (1 <= baseline_groups <= 16 and 0 <= updates <= 20 and 1 <= step_cap <= 50):
        raise ValueError("limits: 1..16 baseline groups, 0..20 updates, 1..50 steps")


def load_config(path: str):
    """Compose a portable Hydra config, including comparison defaults."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    path = Path(path).resolve()
    with initialize_config_dir(version_base=None, config_dir=str(path.parent)):
        cfg = compose(config_name=path.stem)
    OmegaConf.set_struct(cfg, False)
    return cfg


def collect_package_source_hashes() -> dict[str, str]:
    """Hash every Python module in the gigpo package by POSIX relative path."""
    package_root = Path(__file__).resolve().parents[1]
    return {
        path.relative_to(package_root).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(package_root.rglob("*.py"))
    }


def resolve_rollout_device(
    updates: int,
    expected_gpus: int,
    device_type: str | None,
    torch_platform,
) -> str:
    """Validate available accelerators and select a portable rollout device."""
    device_count = torch_platform.device_count() if torch_platform is not None else 0
    if updates and (
        not device_type or device_type == "cpu" or device_count != expected_gpus
    ):
        raise RuntimeError(
            f"expected {expected_gpus} accelerator devices of type {device_type}, "
            f"found {device_count}"
        )
    return "auto" if updates else "cpu"


def prepare_online_config(
    cfg,
    *,
    updates: int,
    expected_gpus: int,
    precision: str | None = None,
    rollout_groups: int | None = None,
    device_type: str | None = None,
    torch_platform=None,
) -> dict[str, float]:
    """Apply explicit narrow validation and CLI overrides before cluster launch."""
    from rlinf.algorithms.registry import ADV_REGISTRY
    from rlinf.scheduler.cluster.utils import load_user_extension_module

    from gigpo import register
    from gigpo.runtime.config import validate_online_config
    from gigpo.runtime.estimator import configure_estimator
    from gigpo.runtime.production import (
        require_group_split,
        require_sampling_distribution,
    )

    previous_extension = os.environ.get("RLINF_EXT_MODULE")
    if previous_extension not in (None, "gigpo", "gigpo.runtime"):
        raise RuntimeError(
            f"RLINF_EXT_MODULE is {previous_extension!r}; expected 'gigpo' or 'gigpo.runtime'"
        )
    os.environ.setdefault("RLINF_EXT_MODULE", "gigpo")
    try:
        register()
        load_user_extension_module()
        if rollout_groups is not None:
            if type(rollout_groups) is not int or rollout_groups < 1:
                raise ValueError("rollout_groups must be a positive integer")
            cfg.data.rollout_batch_size = rollout_groups
        if expected_gpus != 1:
            raise NotImplementedError(
                f"single-GPU GiGPO recipe supports expected_gpus=1; got {expected_gpus!r}"
            )
        if precision is not None:
            if precision not in ("fp32", "bf16"):
                raise ValueError("precision must be fp32 or bf16")
            cfg.actor.model.precision = "fp32"
            cfg.actor.fsdp_config.mixed_precision.param_dtype = (
                "bf16" if precision == "bf16" else "fp32"
            )
            cfg.actor.fsdp_config.mixed_precision.reduce_dtype = "fp32"
            cfg.actor.fsdp_config.mixed_precision.buffer_dtype = (
                "bf16" if precision == "bf16" else "fp32"
            )
            cfg.actor.fsdp_config.amp_autocast.enabled = precision == "bf16"
            cfg.actor.fsdp_config.amp_autocast.precision = precision
        optimizer_config = validate_online_config(cfg)
        configure_estimator(cfg.algorithm)
        adv_type = str(cfg.algorithm.adv_type)
        if adv_type not in ADV_REGISTRY:
            raise ValueError(
                f"unregistered algorithm.adv_type {adv_type!r}; "
                f"registered: {sorted(ADV_REGISTRY)}"
            )
        require_sampling_distribution(cfg.algorithm)
        cfg.gigpo.rollout_device = resolve_rollout_device(
            updates, expected_gpus, device_type, torch_platform
        )
        if updates == 0:
            cfg.gigpo.cpu_threads = 4
        cfg.actor.optim.total_training_steps = max(1, updates)
        require_group_split(int(cfg.data.rollout_batch_size), expected_gpus)
        return optimizer_config
    except Exception:
        if previous_extension is None:
            os.environ.pop("RLINF_EXT_MODULE", None)
        else:
            os.environ["RLINF_EXT_MODULE"] = previous_extension
        raise


@contextmanager
def preserve_process_state():
    """Restore RLinf and Python process globals after a bounded run."""
    import torch
    from rlinf.scheduler import Cluster

    env_keys = ("RLINF_EXT_MODULE", "GIGPO_DIAGNOSTIC_DIR", "RAY_ADDRESS")
    previous_env = {key: os.environ.get(key) for key in env_keys}
    previous_namespace = Cluster.NAMESPACE
    previous_threads = torch.get_num_threads()
    previous_sigusr1 = signal.getsignal(signal.SIGUSR1)
    try:
        yield
    finally:
        Cluster.NAMESPACE = previous_namespace
        torch.set_num_threads(previous_threads)
        signal.signal(signal.SIGUSR1, previous_sigusr1)
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run(
    config,
    output: Path,
    baseline_groups: int,
    updates: int,
    step_cap: int,
    replay_artifact: Path | list[Path] | None = None,
    expected_gpus: int = 1,
    precision: str | None = None,
    rollout_groups: int | None = None,
    baseline_artifact: list[Path] | None = None,
):
    """Run the bounded workflow while restoring process-wide settings."""
    with preserve_process_state():
        return _run_impl(
            config,
            output,
            baseline_groups,
            updates,
            step_cap,
            replay_artifact,
            expected_gpus,
            precision,
            rollout_groups,
            baseline_artifact,
        )


def _run_impl(
    config,
    output: Path,
    baseline_groups: int,
    updates: int,
    step_cap: int,
    replay_artifact: Path | list[Path] | None = None,
    expected_gpus: int = 1,
    precision: str | None = None,
    rollout_groups: int | None = None,
    baseline_artifact: list[Path] | None = None,
):
    """Execute online-only validation; stop after a zero-success baseline."""
    import ray
    import rlinf
    import rlinf.scheduler.worker.worker as rlinf_worker_module
    import torch
    from omegaconf import OmegaConf
    from rlinf.scheduler import Channel, Cluster, NodePlacementStrategy, Worker
    from rlinf.utils.attention import resolve_attn_implementation
    from rlinf.utils.logging import get_logger
    from rlinf.utils.placement import ModelParallelComponentPlacement

    from gigpo.runtime.production import (
        merge_rollout_results,
        require_matching_attention,
        require_matching_precision,
        resolve_rollout_precision,
        to_rollout_result,
    )
    from gigpo.runtime.provenance import verify_rlinf_provenance
    from gigpo.runtime.seeds import derive_seed
    from gigpo.scripts.estimator_evidence import advantage_evidence, step_evidence

    check_limits(baseline_groups, updates, step_cap)
    if replay_artifact is not None and baseline_artifact is not None:
        raise ValueError("replay and baseline reuse are mutually exclusive")
    if replay_artifact is not None and updates != 1:
        raise ValueError(
            "replay actor validation supports exactly one optimizer update"
        )
    output.mkdir(parents=True, exist_ok=False)
    cfg = load_config(config)
    logger = get_logger()
    optimizer_config = prepare_online_config(
        cfg,
        updates=updates,
        expected_gpus=expected_gpus,
        precision=precision,
        rollout_groups=rollout_groups,
        device_type=Worker.torch_device_type,
        torch_platform=Worker.torch_platform,
    )
    rollout_precision = resolve_rollout_precision(cfg)
    attention_backend = resolve_attn_implementation()
    recompute_logprobs = bool(cfg.algorithm.get("recompute_logprobs", False))
    groups_per_step = int(cfg.data.rollout_batch_size)
    expected_root = os.environ.get("RLINF_EXPECTED_ROOT") or None
    expected_sha = os.environ.get("RLINF_EXPECTED_SHA") or None
    rlinf_provenance = verify_rlinf_provenance(
        rlinf,
        rlinf_worker_module,
        expected_root=expected_root,
        expected_sha=expected_sha,
    )
    torch.set_num_threads(1)
    mode = str(cfg.gigpo.get("rollout_mode", "free_form"))
    if mode not in ("free_form", "constrained"):
        raise ValueError("unknown rollout_mode: " + mode)
    evidence = {
        "status": "RUNNING",
        "scope": "online " + mode + " model sampling",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "baseline": [],
        "training": [],
        "post_eval": [],
        "advantage_estimator": cfg.algorithm.adv_type,
        "requested_updates": updates,
        "runtime_source_sha256": collect_package_source_hashes(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "device": (
            Worker.torch_platform.get_device_name()
            if updates and Worker.torch_platform is not None
            else "cpu"
        ),
        "model_path": cfg.actor.model.model_path,
        "history_length": cfg.gigpo.history_length,
        "precision": precision or str(cfg.actor.model.precision),
        "rollout_precision": rollout_precision,
        "attention_backend": attention_backend,
        "recompute_logprobs": recompute_logprobs,
        "rollout_groups_per_step": groups_per_step,
        "model_weight_precision": str(cfg.actor.model.precision),
        "fsdp_param_dtype": str(cfg.actor.fsdp_config.mixed_precision.param_dtype),
        "fsdp_reduce_dtype": str(cfg.actor.fsdp_config.mixed_precision.reduce_dtype),
        "amp_autocast": dict(cfg.actor.fsdp_config.amp_autocast),
        "expected_actor_gpus": expected_gpus,
        "generation_mode": mode,
        "group_size": int(cfg.algorithm.group_size),
        "data_origin": "persisted_real_rollout_replay"
        if replay_artifact
        else "fresh_online",
        "fresh_online_learning": replay_artifact is None,
        "rlinf_provenance": rlinf_provenance,
        "seed_base": int(cfg.actor.seed),
        "optimizer": optimizer_config,
        "configured_rollout_step_cap": int(cfg.gigpo.rollout_step_cap),
    }
    OmegaConf.save(cfg, output / "resolved_config.yaml", resolve=True)
    begin = time.perf_counter()
    seed_assignments: dict[int, tuple[int, str, int, int]] = {}

    def group_seed(namespace: str, index: int, group: int) -> int:
        identity = (int(cfg.actor.seed), namespace, index, group)
        seed = derive_seed(*identity)
        previous = seed_assignments.get(seed)
        if previous is not None and previous != identity:
            raise RuntimeError(
                f"derived sampling seed collision: {previous!r} vs {identity!r}"
            )
        seed_assignments[seed] = identity
        return seed

    def save():
        evidence["elapsed_seconds"] = time.perf_counter() - begin
        (output / "summary.json").write_text(json.dumps(evidence, indent=2) + "\n")
        logger.info(
            "GiGPO run status=%s stage=%s",
            evidence["status"],
            evidence.get("stage"),
        )

    cluster = None
    rollout = None
    actor = None
    previous_sigusr1 = None
    try:
        os.environ["GIGPO_DIAGNOSTIC_DIR"] = str(output)
        Cluster.NAMESPACE = "GiGPOOnline_" + str(
            os.environ.get("SLURM_JOB_ID", os.getpid())
        )
        cluster = Cluster(num_nodes=1)
        previous_sigusr1 = signal.getsignal(signal.SIGUSR1)

        def worker_failure_signal(sig, _frame):
            _raise_worker_failure_signal(sig, evidence, _ACTIVE_PHASE_HANDLE)

        signal.signal(signal.SIGUSR1, worker_failure_signal)
        os.environ["RAY_ADDRESS"] = ray.get_runtime_context().gcs_address
        rollout_module, rollout_name = cfg.rollout.worker_class.split(":")
        rollout_cls = getattr(importlib.import_module(rollout_module), rollout_name)
        rollout = rollout_cls.create_group(cfg).launch(
            cluster,
            name=cfg.rollout.group_name,
            placement_strategy=NodePlacementStrategy([0]),
            catch_system_failure=False,
        )
        raw = Channel.create("GiGPOOnlineRaw")
        inferred = Channel.create("GiGPOOnlineInferred")

        def evaluate_results(results, summaries, data_origin):
            batch = merge_rollout_results(results, cfg.algorithm.group_size)
            advantages = advantage_evidence(batch, cfg.algorithm)
            manifest = [entry for summary in summaries for entry in summary["manifest"]]
            record = {
                "rollout": summaries[0] if len(summaries) == 1 else summaries,
                "returns": [x["outcome"] for x in manifest],
                "wins": sum(x["termination_code"] == 1 for x in manifest),
                "rollout_groups": len(results),
                "data_origin": data_origin,
                **advantages,
            }
            return record

        def collect(name, seed_namespace, seed_index):
            results, summaries, group_seeds = [], [], []
            for group in range(groups_per_step):
                label = name if group == 0 else f"{name}-g{group}"
                seed = group_seed(seed_namespace, seed_index, group)
                group_seeds.append(seed)
                pending = rollout.collect(raw, str(output / label), step_cap, seed)
                # Surface Ray/ObjectRef errors before receiving from an empty Channel.
                received = wait_worker_result(
                    pending, cfg.gigpo.get("worker_timeout_seconds", 1800)
                )
                received = received if isinstance(received, list) else [received]
                if len(received) != 1:
                    raise RuntimeError(
                        f"one collect call must produce exactly one rollout group, got {len(received)}"
                    )
                summaries.extend(received)
                results.extend(raw.get() for _ in received)
            for summary in summaries:
                raise_worker_failure(summary, None)
            for result in results:
                raise_worker_failure(None, result)
            if len(results) != groups_per_step:
                raise RuntimeError(
                    f"collected {len(results)} rollout groups but data.rollout_batch_size is {groups_per_step}; "
                    "they must match so every data-parallel rank receives its share"
                )
            record = evaluate_results(results, summaries, "fresh_online")
            record["seed_namespace"] = seed_namespace
            record["seed_index"] = seed_index
            record["group_seeds"] = group_seeds
            save()
            return results, record

        def load_replay(artifact):
            stored_batch = load_replay_batch(artifact / "actor_batch.pt")
            stored_catalog = json.loads((artifact / "catalog.json").read_text())
            stored_summary = json.loads((artifact / "summary.json").read_text())
            stored_run = json.loads((artifact.parent / "summary.json").read_text())
            if (
                stored_summary.get("status") != "PASS"
                or stored_summary.get("real_model_generated") is not True
            ):
                raise ValueError(
                    "replay artifact must be a persisted real model rollout"
                )
            if (
                Path(stored_run.get("model_path", "")).resolve()
                != Path(cfg.actor.model.model_path).resolve()
            ):
                raise ValueError(
                    "replay artifact model path differs from the configured actor model"
                )
            if stored_run.get("generation_mode") != "free_form":
                raise ValueError("replay artifact run was not sampled free-form")
            if int(stored_summary.get("rows", -1)) != len(stored_batch["input_ids"]):
                raise ValueError("replay artifact row count differs from its summary")
            if stored_catalog.get("generation_mode") != "free_form":
                raise ValueError(
                    "replay actor validation requires free-form trajectories"
                )
            recorded = stored_catalog.get("rollout_precision") or stored_summary.get(
                "rollout_precision"
            )
            require_matching_precision(recorded, rollout_precision)
            # Retained pre-backend-metadata artifacts were explicitly eager.
            require_matching_attention(
                stored_catalog.get("attention_backend", "eager"), attention_backend
            )
            if int(stored_summary.get("policy_version", -1)) != 0:
                raise ValueError(
                    "persisted baseline/replay must use the initial policy version 0"
                )
            result = to_rollout_result(
                stored_batch, stored_catalog, cfg.algorithm.group_size
            )
            result.version_start = [
                int(stored_summary.get("policy_version", 0))
            ] * result.num_sequence
            result.version_end = list(result.version_start)
            return result, stored_summary

        evidence["stage"] = "baseline"
        replay_results = None
        if replay_artifact is not None:
            artifacts = [
                Path(p).resolve()
                for p in (
                    replay_artifact
                    if isinstance(replay_artifact, list)
                    else [replay_artifact]
                )
            ]
            if len(artifacts) != groups_per_step:
                raise ValueError(
                    f"replay needs one artifact per collected rollout group: {len(artifacts)} artifacts "
                    f"for data.rollout_batch_size={groups_per_step}"
                )
            if len(set(artifacts)) != len(artifacts):
                raise ValueError("replay artifacts must be distinct rollout groups")
            loaded = [load_replay(path) for path in artifacts]
            replay_results = [result for result, _ in loaded]
            replay_record = evaluate_results(
                replay_results,
                [summary for _, summary in loaded],
                "persisted_real_rollout_replay",
            )
            replay_record["artifacts"] = [str(path) for path in artifacts]
            evidence["baseline"].append(replay_record)
            save()
        elif baseline_artifact is not None:
            artifacts = [Path(path).resolve() for path in baseline_artifact]
            if len(artifacts) != baseline_groups * groups_per_step or len(
                set(artifacts)
            ) != len(artifacts):
                raise ValueError(
                    "baseline reuse requires distinct version-0 artifacts for every baseline group"
                )
            loaded = [load_replay(path) for path in artifacts]
            for i in range(baseline_groups):
                chunk = loaded[i * groups_per_step : (i + 1) * groups_per_step]
                record = evaluate_results(
                    [item[0] for item in chunk],
                    [item[1] for item in chunk],
                    "persisted_initial_baseline",
                )
                record["artifacts"] = [
                    str(path)
                    for path in artifacts[
                        i * groups_per_step : (i + 1) * groups_per_step
                    ]
                ]
                evidence["baseline"].append(record)
                save()
        else:
            for i in range(baseline_groups):
                _, record = collect("baseline-" + str(i), "paired_evaluation", i)
                evidence["baseline"].append(record)
                save()
        if not any(x["wins"] for x in evidence["baseline"]):
            evidence.update(
                status="BLOCKED_MODEL_CAPABILITY",
                reason="No genuine successful baseline episode; no ineffective training retry",
            )
            return evidence
        if updates == 0:
            evidence.update(
                status="BASELINE_ONLY",
                reason="CPU capability baseline only; native GPU Actor was not started",
            )
            return evidence
        evidence["stage"] = "actor_start"
        # Free baseline generation weights before constructing the native Actor.
        wait_phase(rollout.release_policy(), "release_rollout_policy")
        module, name = cfg.actor.worker_class.split(":")
        actor_cls = getattr(importlib.import_module(module), name)
        placement = ModelParallelComponentPlacement(cfg, cluster)
        actor = actor_cls.create_group(cfg, placement).launch(
            cluster,
            name=cfg.actor.group_name,
            placement_strategy=placement.get_strategy("actor"),
            catch_system_failure=False,
        )
        evidence["stage"] = "actor_init"
        save()
        wait_phase(actor.init_worker(), "init_worker")
        initial_ranks = wait_phase(actor.online_evidence(), "actor_evidence")
        initial_ranks = (
            initial_ranks if isinstance(initial_ranks, list) else [initial_ranks]
        )
        if len(initial_ranks) != expected_gpus or not all(
            x["is_fsdp2"] for x in initial_ranks
        ):
            raise RuntimeError("expected one native FSDP2 Actor rank per allocated GPU")
        if any(x["attention_backend"] != attention_backend for x in initial_ranks):
            raise RuntimeError("Actor and Rollout attention backends differ")

        def synchronize():
            rank_state = wait_phase(actor.online_evidence(), "actor_evidence")
            rank_state = rank_state if isinstance(rank_state, list) else [rank_state]
            versions = {x["optimizer_steps"] for x in rank_state}
            if len(rank_state) != expected_gpus or len(versions) != 1:
                raise RuntimeError(
                    f"Actor ranks disagree on optimizer/policy version: {versions}"
                )
            version = versions.pop()
            wait_phase(
                rollout.prepare_policy_version(version), "prepare_policy_version"
            )
            sender = actor.sync_model_to_rollout()
            sync = wait_phase(rollout.sync_model_from_actor(), "policy_sync")[0]
            wait_phase(sender, "sync_model_to_rollout")
            wait_phase(actor.del_reshard_state_dict(), "del_reshard_state_dict")
            if isinstance(sync, dict) and sync.get("__gigpo_phase_error__"):
                raise RuntimeError(f"policy_sync failed: {sync}")
            return sync

        for i in range(updates):
            evidence["stage"] = "online_update_" + str(i)
            if replay_artifact is None:
                sync = synchronize()
                results, record = collect("train-" + str(i), "training", i)
            else:
                sync = {
                    "status": "SKIPPED",
                    "reason": "replay validation uses the recorded behavior policy at version 0",
                }
                results = replay_results
                record = dict(evidence["baseline"][0])
                record["data_origin"] = "persisted_real_rollout_replay"
            previous_ranks = wait_phase(actor.online_evidence(), "actor_evidence")
            previous_ranks = (
                previous_ranks if isinstance(previous_ranks, list) else [previous_ranks]
            )
            for result in results:
                raw.put(result)
            evidence["stage"] = "actor_inference"
            save()
            if recompute_logprobs:
                inference_evidence = wait_phase(
                    actor.run_inference(raw, inferred, False), "run_inference"
                )
                record["actor_inference"] = inference_evidence
                evidence["stage"] = "actor_training"
                save()
                metrics = wait_phase(actor.run_training(inferred), "run_training")[0]
            else:
                record["actor_inference"] = "NATIVE_RECORDED_BEHAVIOR_LOGPROBS"
                metrics = wait_phase(actor.run_training(raw), "run_training")[0]
            import math

            final_loss = float(metrics[1][0]["actor/final_loss"])
            if not math.isfinite(final_loss):
                raise RuntimeError(f"policy loss must be finite; got {final_loss!r}")
            rank_measurements = wait_phase(actor.online_evidence(), "actor_evidence")
            rank_measurements = (
                rank_measurements
                if isinstance(rank_measurements, list)
                else [rank_measurements]
            )
            if len(rank_measurements) != expected_gpus:
                raise RuntimeError("Actor evidence omitted one or more FSDP ranks")
            rank_versions = {x["optimizer_steps"] for x in rank_measurements}
            if rank_versions != {i + 1}:
                raise RuntimeError(
                    f"Actor ranks did not complete the same optimizer step: {rank_versions}"
                )
            cumulative_ranks = rank_measurements
            rank_measurements = step_evidence(previous_ranks, cumulative_ranks, i + 1)
            measurement = rank_measurements[0]
            record["actor_rank_evidence"] = [
                {
                    "rank": rank,
                    "optimizer_steps": item["optimizer_steps"],
                    "steps": item["steps"],
                    "logprob_checks": item["logprob_checks"],
                    "dispatch": item["dispatch"],
                    "peak_device_allocated_bytes": item["peak_device_allocated_bytes"],
                    "peak_device_reserved_bytes": item["peak_device_reserved_bytes"],
                }
                for rank, item in enumerate(rank_measurements)
            ]
            global_joint_advantage = [
                value
                for rank_state in rank_measurements
                for dispatch in rank_state["dispatch"]
                for value in dispatch["joint_advantage"]
            ]
            record.update(
                policy_sync=sync,
                metrics=metrics,
                optimizer=measurement["steps"][-1],
                actor_dispatch={
                    **measurement["dispatch"][-1],
                    "joint_advantage": global_joint_advantage,
                },
                optimizer_steps=measurement["optimizer_steps"],
            )
            expected_advantage = torch.tensor(record["joint_advantage"])
            actual_advantage = torch.tensor(global_joint_advantage)
            if expected_advantage.shape != actual_advantage.shape or not torch.allclose(
                expected_advantage.sort().values,
                actual_advantage.sort().values,
                atol=1e-6,
                rtol=0,
            ):
                raise RuntimeError(
                    "current Actor dispatch differs from the collected batch"
                )
            record["effective_update"] = (
                record["optimizer"]["gradient_norm"] > 0
                and record["optimizer"]["sampled_parameter_delta"] > 0
                and any(value != 0 for value in record["joint_advantage"])
            )
            evidence["training"].append(record)
            evidence["completed_updates"] = len(evidence["training"])
            evidence["effective_updates"] = sum(
                item["effective_update"] for item in evidence["training"]
            )
            save()
        evidence["stage"] = "post_eval"
        final_sync = synchronize()
        evidence["final_policy_sync"] = final_sync
        save()
        if cfg.gigpo.get("save_final_checkpoint", False):
            checkpoint = output / "checkpoint"
            wait_phase(
                actor.save_checkpoint(str(checkpoint), updates), "save_checkpoint"
            )
            evidence["final_checkpoint"] = {
                "path": str(checkpoint),
                "policy_version": updates,
                "backend": "native_fsdp",
            }
            save()
        if replay_artifact is None:
            for i in range(baseline_groups):
                _, record = collect("post-" + str(i), "paired_evaluation", i)
                evidence["post_eval"].append(record)
                save()
        else:
            evidence["post_eval_status"] = "NOT_RUN_REPLAY_VALIDATION_ONLY"
        final_ranks = wait_phase(actor.online_evidence(), "actor_evidence")
        evidence["actor_ranks"] = (
            final_ranks if isinstance(final_ranks, list) else [final_ranks]
        )
        evidence["actor"] = evidence["actor_ranks"][0]
        evidence["optimizer"] = evidence["actor"]["optimizer"]
        evidence["seed_assignments"] = [
            {"seed": seed, "identity": list(identity)}
            for seed, identity in sorted(seed_assignments.items())
        ]
        if evidence["effective_updates"] == updates and any(
            x["optimizer"]["gradient_norm"] > 0
            and x["optimizer"]["sampled_parameter_delta"] > 0
            and len(set(x["returns"])) > 1
            for x in evidence["training"]
        ):
            evidence["status"] = (
                "REPLAY_VALIDATION_PASS" if replay_artifact is not None else "PASS"
            )
        else:
            evidence.update(
                status="PARTIAL_ONLINE_SIGNAL",
                reason="Online training did not yield heterogeneous nonzero update",
            )
        return evidence
    except Exception:
        evidence.update(status="FAILED", error=traceback.format_exc())
        raise
    finally:
        if cluster is not None:
            cleanup_errors = close_worker_groups(
                (("rollout", rollout), ("actor", actor))
            )
            if cleanup_errors:
                evidence["cleanup_errors"] = cleanup_errors
            ray.shutdown()
        if previous_sigusr1 is not None:
            signal.signal(signal.SIGUSR1, previous_sigusr1)
        save()


def load_replay_batch(path: Path):
    """Load tensor-only rollout evidence without executing pickled globals."""
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def main():
    """Run the bounded experiment from an explicit portable configuration."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline-groups", type=int, default=2)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--step-cap", type=int, default=16)
    parser.add_argument(
        "--replay-artifact",
        type=Path,
        nargs="+",
        default=None,
        help="one persisted real rollout group per rollout worker; requires one optimizer update",
    )
    parser.add_argument(
        "--baseline-artifact",
        type=Path,
        nargs="+",
        default=None,
        help="reuse version-0 baseline groups; all training rollouts remain fresh",
    )
    parser.add_argument("--expected-gpus", type=int, default=1)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default=None)
    parser.add_argument(
        "--rollout-groups",
        type=int,
        default=None,
        help="rollout groups collected per step; must equal the rollout worker count",
    )
    args = parser.parse_args()
    os.environ.setdefault("RAY_ADDRESS", "local")
    os.environ.setdefault(
        "RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES", str(12 * 1024**3)
    )
    os.environ.setdefault(
        "RAY_OVERRIDE_RESOURCES",
        json.dumps({"CPU": int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))}),
    )
    result = run(
        args.config,
        args.output,
        args.baseline_groups,
        args.updates,
        args.step_cap,
        replay_artifact=args.replay_artifact,
        expected_gpus=args.expected_gpus,
        precision=args.precision,
        rollout_groups=args.rollout_groups,
        baseline_artifact=args.baseline_artifact,
    )
    if result["status"] == "FAILED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
