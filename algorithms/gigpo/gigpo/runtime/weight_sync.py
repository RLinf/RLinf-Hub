# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Apply the pinned FSDP Actor's native weight buckets to an HF model."""

from collections.abc import Iterable

import torch


def apply_actor_buckets(model: torch.nn.Module, buckets: Iterable[dict]) -> dict:
    """Validate complete, unique coverage before publishing a policy version.

    Colocated Actors send CUDA IPC reduction handles; disaggregated Actors send
    tensors. A failed transfer invalidates the receiver until a complete retry.
    """
    target = model.state_dict()
    seen = set()
    expected_count = None
    count = 0
    max_error = 0.0
    with torch.no_grad():
        for bucket in buckets:
            count += 1
            payload = dict(bucket)
            if count == 1:
                length = payload.pop("bucket_length", 1)
                expected_count = (
                    int(length.item()) if torch.is_tensor(length) else length
                )
                if type(expected_count) is not int or expected_count < 1:
                    raise ValueError(f"expected positive bucket count, got {length!r}")
            if count > expected_count:
                raise ValueError(
                    f"expected {expected_count} buckets, got at least {count}"
                )
            for name, value in payload.items():
                if name not in target or name in seen:
                    raise ValueError(f"expected unique model weight name, got {name!r}")
                if not torch.is_tensor(value):
                    rebuild, args = value
                    args = list(args)
                    # torch.multiprocessing.reductions.rebuild_cuda_tensor.
                    if target[name].device.type == "cuda":
                        args[6] = target[name].device.index
                    value = rebuild(*args)
                dest = target[name]
                if value.shape != dest.shape:
                    raise ValueError(
                        f"weight {name}: expected shape {tuple(dest.shape)}, got {tuple(value.shape)}"
                    )
                cast = value.to(device=dest.device, dtype=dest.dtype)
                if not bool(torch.isfinite(cast).all()):
                    raise ValueError(f"weight {name}: expected finite values")
                dest.copy_(cast)
                if dest.numel():
                    ref = value.to(device=dest.device, dtype=torch.float32)
                    error = float((dest.float() - ref).abs().max())
                else:
                    error = 0.0
                max_error = max(max_error, error)
                seen.add(name)
    if count != expected_count or seen != set(target):
        raise ValueError(
            f"incomplete weight transfer: expected {expected_count} buckets/{len(target)} tensors, "
            f"got {count}/{len(seen)}; missing={sorted(set(target) - seen)}"
        )
    return {"state_tensors": len(seen), "buckets": count, "max_weight_error": max_error}
