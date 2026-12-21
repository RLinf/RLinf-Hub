# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Best-effort per-Ray-worker structured logging for weight sync diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from rlinf.scheduler import Worker, WorkerAddress

import json
import logging
import math
import os
import socket
import threading
import time
import traceback
from pathlib import Path

_LOCK = threading.Lock()
_LOGGER = logging.getLogger("gigpo.weight_sync")


def _display_identity(value):
    """Format RLinf address objects using stable names rather than reprs."""
    get_name = getattr(value, "get_name", None)
    if callable(get_name):
        return get_name()
    address = getattr(value, "address", None)
    if address is not None:
        return _display_identity(address)
    if isinstance(value, (list, tuple)):
        return [_display_identity(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return type(value).__name__


def emit_sync_event(role: str, stage: str, **fields: Any) -> None:
    """Write one JSON event when GIGPO_SYNC_LOG_DIR is set."""
    log_dir = os.environ.get("GIGPO_SYNC_LOG_DIR")
    if not log_dir:
        return
    try:
        actor_id = None
        try:
            import ray

            if ray.is_initialized():
                actor_id = str(ray.get_runtime_context().get_actor_id())
        except Exception as exc:  # noqa: BLE001 - Ray context is optional.
            actor_id = f"unavailable:{type(exc).__name__}"
        record = {
            "event": "gigpo_weight_sync",
            "run_id": os.environ.get(
                "GIGPO_SYNC_RUN_ID", os.environ.get("SLURM_JOB_ID", "local")
            ),
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "ray_actor_id": actor_id,
            "role": role,
            "stage": stage,
            "time": time.time(),
            **fields,
        }
        encoded = json.dumps(record, sort_keys=True, default=str) + "\n"
        try:
            _LOGGER.info("GIGPO_SYNC %s", encoded.rstrip())
        except Exception as exc:  # noqa: BLE001 - logger failure is non-fatal.
            record["logger_error"] = type(exc).__name__
        if log_dir:
            path = Path(log_dir)
            path.mkdir(parents=True, exist_ok=True)
            log_file = path / f"{role}-pid{os.getpid()}-{socket.gethostname()}.jsonl"
            with _LOCK:
                descriptor = os.open(
                    log_file, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600
                )
                try:
                    os.write(descriptor, encoded.encode("utf-8"))
                finally:
                    os.close(descriptor)
    except Exception:  # noqa: BLE001 - diagnostic I/O cannot alter training.
        # Never mask the transport exception or make optional evidence fatal.
        return


def install_collective_observers(worker: Worker, role: str) -> None:
    """Observe RLinf collective seams only when GIGPO_SYNC_LOG_DIR is enabled."""
    if not os.environ.get("GIGPO_SYNC_LOG_DIR"):
        return
    original_get_group = getattr(worker, "_get_collective_group", None)
    if original_get_group is None or getattr(
        original_get_group, "_gigpo_observed", False
    ):
        return

    def observed_get_group(peer_address: WorkerAddress) -> Any:
        try:
            worker._setup_managers()
            collective = worker._collective
            for proxy, proxy_name, stage in (
                (collective._coll_manager, "get_collective_group", "manager_get_group"),
                (
                    collective._coll_manager,
                    "register_collective_group",
                    "manager_register_group",
                ),
                (
                    collective._coll_manager,
                    "get_master_port_info",
                    "manager_get_master_port",
                ),
                (
                    collective._coll_manager,
                    "set_master_port_info",
                    "manager_set_master_port",
                ),
                (
                    collective._worker_manager,
                    "get_worker_info",
                    "worker_manager_get_info",
                ),
            ):
                method = getattr(proxy, proxy_name, None)
                if method is None or getattr(method, "_gigpo_observed", False):
                    continue

                def wrap_manager_call(
                    original: Callable[..., Any], event_stage: str
                ) -> Callable[..., Any]:
                    call_state = {"count": 0, "last_log": 0.0}

                    def observed(*args: Any, **kwargs: Any) -> Any:
                        call_state["count"] += 1
                        now = time.monotonic()
                        sampled = (
                            call_state["count"] == 1
                            or now - call_state["last_log"] >= 1.0
                        )
                        if sampled:
                            call_state["last_log"] = now
                            emit_sync_event(
                                role,
                                event_stage + "_begin",
                                args=_display_identity(args),
                                call_count=call_state["count"],
                            )
                        started = time.monotonic()
                        try:
                            result = original(*args, **kwargs)
                        except BaseException as exc:
                            emit_sync_event(
                                role,
                                event_stage + "_error",
                                elapsed=time.monotonic() - started,
                                error=repr(exc),
                                traceback=traceback.format_exc(),
                            )
                            raise
                        if sampled or result is not None:
                            emit_sync_event(
                                role,
                                event_stage + "_return",
                                elapsed=time.monotonic() - started,
                                is_none=result is None,
                                call_count=call_state["count"],
                            )
                        return result

                    observed._gigpo_observed = True
                    return observed

                setattr(proxy, proxy_name, wrap_manager_call(method, stage))
            address = getattr(worker, "worker_address", None)
            emit_sync_event(
                role,
                "collective_group_lookup_begin",
                local=_display_identity(address),
                peer=_display_identity(peer_address),
            )
            started = time.monotonic()
            group = original_get_group(peer_address)
            emit_sync_event(
                role,
                "collective_group_lookup_return",
                elapsed=time.monotonic() - started,
                group=getattr(group, "_group_name", None),
                local=_display_identity(address),
                peer=_display_identity(peer_address),
            )
            if not getattr(group, "_gigpo_observed", False):
                original_init_group = group._init_group

                def observed_init_group(*args: Any, **kwargs: Any) -> Any:
                    emit_sync_event(
                        role,
                        "collective_group_init_begin",
                        group=getattr(group, "_group_name", None),
                        members=[
                            _display_identity(item)
                            for item in getattr(group, "_worker_addresses", [])
                        ],
                    )
                    started_init = time.monotonic()
                    try:
                        result = original_init_group(*args, **kwargs)
                    except BaseException as exc:
                        emit_sync_event(
                            role,
                            "collective_group_init_error",
                            group=getattr(group, "_group_name", None),
                            elapsed=time.monotonic() - started_init,
                            error=repr(exc),
                            traceback=traceback.format_exc(),
                        )
                        raise
                    info = getattr(group, "_group_info", None)
                    emit_sync_event(
                        role,
                        "collective_group_init_return",
                        group=getattr(group, "_group_name", None),
                        elapsed=time.monotonic() - started_init,
                        rank=getattr(group, "_rank", None),
                        world_size=getattr(info, "world_size", None),
                        members=[
                            _display_identity(item)
                            for item in getattr(info, "workers", [])
                        ],
                    )
                    return result

                group._init_group = observed_init_group
                group._gigpo_observed = True
            return group
        except BaseException as exc:
            emit_sync_event(
                role,
                "collective_group_lookup_error",
                peer=_display_identity(peer_address),
                error=repr(exc),
                traceback=traceback.format_exc(),
            )
            raise

    observed_get_group._gigpo_observed = True
    worker._get_collective_group = observed_get_group


def summarize_tensors(payload: Any) -> dict:
    """Return payload metadata only; never inspect tensor values."""
    values = list(payload.values()) if isinstance(payload, dict) else [payload]
    tensors = [
        value
        for value in values
        if hasattr(value, "numel") and hasattr(value, "element_size")
    ]
    tensor_count = len(tensors)
    numel = sum(int(tensor.numel()) for tensor in tensors)
    byte_count = sum(
        int(tensor.numel()) * int(tensor.element_size()) for tensor in tensors
    )
    dtypes = {str(tensor.dtype) for tensor in tensors}
    shapes = [list(tensor.shape) for tensor in tensors]
    bytes_exact = True
    dtype_sizes = {
        "torch.bool": 1,
        "torch.uint8": 1,
        "torch.int8": 1,
        "torch.float16": 2,
        "torch.bfloat16": 2,
        "torch.int16": 2,
        "torch.float32": 4,
        "torch.int32": 4,
        "torch.float64": 8,
        "torch.int64": 8,
        "torch.complex64": 8,
        "torch.complex128": 16,
    }
    # Colocated RLinf sends PyTorch CUDA IPC reducer tuples. Inspect only their
    # public shape/dtype descriptor fields; never rebuild or map the IPC handle.
    for value in values:
        if (
            isinstance(value, tuple)
            and len(value) == 2
            and getattr(value[0], "__name__", "") == "rebuild_cuda_tensor"
        ):
            args = value[1]
            shape = list(args[1])
            dtype = str(args[5])
            count = math.prod(shape)
            tensor_count += 1
            numel += count
            if dtype in dtype_sizes:
                byte_count += count * dtype_sizes[dtype]
            else:
                bytes_exact = False
            dtypes.add(dtype)
            shapes.append(shape)
    return {
        "tensor_count": tensor_count,
        "numel": numel,
        "bytes": byte_count if bytes_exact else None,
        "bytes_exact": bytes_exact,
        "dtypes": sorted(dtypes),
        "shapes": sorted(shapes),
    }
