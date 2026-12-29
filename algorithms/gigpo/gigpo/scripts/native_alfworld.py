# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Launch complete ALFWorld groups through the native RLinf Runner."""

import argparse
import importlib
import json
import os
from pathlib import Path


def _cleanup_log(level, message, *args, exc_info=False):
    try:
        from rlinf.utils.logging import get_logger

        logger = get_logger(__name__)
        getattr(logger, level)(message, *args, exc_info=exc_info)
    except Exception:  # noqa: BLE001 - logging must not mask original failures.
        return


def _cleanup_and_write_receipt(
    groups, runner, output_dir, training_failed, finish_metric_logger=True
):
    """Attempt every cleanup independently and preserve in-flight failures."""
    cleanup_errors = []
    worker_group_results = []
    for role, group in zip(reversed(groups[0]), reversed(groups[1])):
        if getattr(group, "_gigpo_cleanup_complete", False):
            worker_group_results.append({"name": role, "status": "ALREADY_CLOSED"})
            continue
        try:
            group._close()
            group._gigpo_cleanup_complete = True
            worker_group_results.append({"name": role, "status": "PASS"})
        except Exception as exc:  # noqa: BLE001 - finish all cleanup actions.
            cleanup_errors.append(exc)
            fallback_results = []
            for index, worker_info in enumerate(getattr(group, "_workers", [])):
                try:
                    import ray

                    ray.kill(worker_info.worker, no_restart=True)
                    fallback_results.append({"rank": index, "status": "KILL_REQUESTED"})
                except Exception as kill_exc:  # noqa: BLE001 - continue every rank.
                    cleanup_errors.append(kill_exc)
                    fallback_results.append(
                        {
                            "rank": index,
                            "status": "FAIL",
                            "exception_type": type(kill_exc).__name__,
                            "message": str(kill_exc),
                        }
                    )
            worker_group_results.append(
                {
                    "name": role,
                    "status": "FAIL",
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "fallback_kill_attempts": fallback_results,
                }
            )
    metric_logger_status = "not_started"
    metric_logger = (
        getattr(runner, "metric_logger", None) if runner is not None else None
    )
    if finish_metric_logger and metric_logger is not None:
        if getattr(metric_logger, "_gigpo_finished", False):
            metric_logger_status = "ALREADY_FINISHED"
        else:
            try:
                metric_logger.finish()
                metric_logger._gigpo_finished = True
                metric_logger_status = "PASS"
            except Exception as exc:  # noqa: BLE001 - independent cleanup step.
                cleanup_errors.append(exc)
                metric_logger_status = "FAIL"
    elif metric_logger is not None:
        metric_logger_status = "ALREADY_FINISHED_BY_RUNNER"
    cleanup_report = {
        "status": "FAIL" if cleanup_errors else "PASS",
        "worker_groups": worker_group_results,
        "metric_logger": metric_logger_status,
        "training_exception_in_flight": training_failed,
        "cleanup_errors": [
            {"exception_type": type(exc).__name__, "message": str(exc)}
            for exc in cleanup_errors
        ],
    }
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "cleanup_report.json").write_text(
            json.dumps(cleanup_report, indent=2) + "\n"
        )
    except Exception as exc:  # noqa: BLE001 - receipt I/O must not mask training.
        cleanup_report["status"] = "FAIL"
        cleanup_report["receipt_write_error"] = {
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
        _cleanup_log("exception", "failed to persist cleanup receipt", exc_info=True)
        if not training_failed:
            cleanup_errors.append(exc)
    for exc in cleanup_errors:
        _cleanup_log("warning", "native GiGPO cleanup failed: %s", exc)
    return cleanup_report, cleanup_errors


def reserve_output_directory(output_dir: str | Path) -> Path:
    """Atomically claim a fresh root; never overwrite another run's receipts."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    return output


def preflight_native_config(cfg) -> dict[str, float]:
    """Apply explicit preflight checks and worker extension setup before launch."""
    from rlinf.algorithms.registry import ADV_REGISTRY
    from rlinf.scheduler.cluster.utils import load_user_extension_module

    from gigpo.runtime import register
    from gigpo.runtime.config import validate_online_config
    from gigpo.runtime.estimator import configure_estimator
    from gigpo.runtime.production import require_sampling_distribution

    previous_extension = os.environ.get("RLINF_EXT_MODULE")
    if previous_extension not in (None, "gigpo", "gigpo.runtime"):
        raise RuntimeError(
            f"RLINF_EXT_MODULE is {previous_extension!r}; expected 'gigpo' or 'gigpo.runtime'"
        )
    os.environ.setdefault("RLINF_EXT_MODULE", "gigpo")
    try:
        register()
        load_user_extension_module()
        optimizer_config = validate_online_config(cfg)
        configure_estimator(cfg.algorithm)
        adv_type = str(cfg.algorithm.adv_type)
        if adv_type not in ADV_REGISTRY:
            raise ValueError(
                f"unregistered algorithm.adv_type {adv_type!r}; "
                f"registered: {sorted(ADV_REGISTRY)}"
            )
        require_sampling_distribution(cfg.algorithm)
        if not (
            1 <= int(cfg.runner.max_steps) <= 20
            and 1 <= int(cfg.gigpo.rollout_step_cap) <= 50
        ):
            raise ValueError("expected 1..20 updates and 1..50 ALFWorld steps")
        return optimizer_config
    except Exception:
        if previous_extension is None:
            os.environ.pop("RLINF_EXT_MODULE", None)
        else:
            os.environ["RLINF_EXT_MODULE"] = previous_extension
        raise


def run(config: str) -> dict:
    """Launch native worker groups and run the configured bounded training loop."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from rlinf.scheduler import Cluster, NodePlacementStrategy
    from rlinf.utils.placement import ModelParallelComponentPlacement

    from gigpo.runtime.native_runner import GiGPOReasoningRunner

    path = Path(config).resolve()
    with initialize_config_dir(config_dir=str(path.parent), version_base=None):
        cfg = compose(config_name=path.stem)
    OmegaConf.set_struct(cfg, False)
    previous_extension = os.environ.get("RLINF_EXT_MODULE")
    preflight_native_config(cfg)
    try:
        reserve_output_directory(cfg.runner.output_dir)
    except Exception:
        if previous_extension is None:
            os.environ.pop("RLINF_EXT_MODULE", None)
        else:
            os.environ["RLINF_EXT_MODULE"] = previous_extension
        raise
    cluster = Cluster(num_nodes=int(cfg.cluster.num_nodes))
    placement = ModelParallelComponentPlacement(cfg, cluster)
    groups = []
    group_names = []
    runner = None
    metric_logger_finished = False
    try:
        for role in ("rollout", "actor", "reward"):
            module, name = cfg[role].worker_class.split(":")
            cls = getattr(importlib.import_module(module), name)
            args = (cfg, placement) if role == "actor" else (cfg,)
            strategy = (
                placement.get_strategy(role)
                if role != "reward"
                else NodePlacementStrategy([0])
            )
            group = cls.create_group(*args).launch(
                cluster,
                name=cfg[role].group_name,
                placement_strategy=strategy,
                catch_system_failure=False,
            )
            groups.append(group)
            group_names.append(role)
        rollout, actor, reward = groups
        dataset = [str(cfg.gigpo.gamefile)] * (
            int(cfg.runner.max_steps) * int(cfg.data.rollout_batch_size)
        )
        runner = GiGPOReasoningRunner(cfg, placement, dataset, rollout, actor, reward)
        runner.init_workers()
        if os.environ.get("GIGPO_SYNC_ONLY") == "1":
            runner._sync_weights()
            summary = {
                "mode": "first_sync_diagnostic",
                "sync_status": "PASS",
                "steps": 0,
                "sync_receipts": runner.sync_receipts,
            }
            receipt_path = Path(cfg.runner.output_dir) / "sync_diagnostic.json"
        else:
            runner.run()
            metric_logger_finished = True
            summary = {
                "steps": runner.global_steps,
                "sync_receipts": runner.sync_receipts,
            }
            receipt_path = Path(cfg.runner.output_dir) / "native_summary.json"
        receipt_path.write_text(json.dumps(summary, indent=2) + "\n")
        return summary
    finally:
        import sys

        failed = sys.exc_info()[0] is not None
        _, cleanup_errors = _cleanup_and_write_receipt(
            (group_names, groups),
            runner,
            Path(cfg.runner.output_dir),
            failed,
            finish_metric_logger=not metric_logger_finished,
        )
        if previous_extension is None:
            os.environ.pop("RLINF_EXT_MODULE", None)
        else:
            os.environ["RLINF_EXT_MODULE"] = previous_extension
        if cleanup_errors and not failed:
            raise ExceptionGroup(
                "native GiGPO WorkerGroup cleanup failed", cleanup_errors
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    run(parser.parse_args().config)


if __name__ == "__main__":
    main()
