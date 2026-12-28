# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Single-device execution context for CPU and CUDA."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

CPU = torch.device("cpu")
_active = ContextVar("fasttd3_device", default=CPU)


def require_device(device: torch.device, n: int) -> None:
    """Validate execution device and multi-step return compatibility."""
    if device.type == "cuda" and n != 1:
        raise ValueError(f"Expected training.n == 1 on CUDA, got training.n={n!r}")
    active = _active.get()
    if device != active:
        raise RuntimeError(f"Expected execution device {active}, got {device}")


@contextmanager
def execution(backend: str) -> Iterator[torch.device]:
    """Bind CPU or one visible CUDA device and share its Torch stream with Warp."""
    if backend not in ("cpu", "cuda"):
        raise ValueError(f"Expected backend to be 'cpu' or 'cuda', got {backend!r}")
    if _active.get() != CPU:
        raise RuntimeError(
            f"Nested execution({backend!r}) is not supported while {_active.get()} is active"
        )
    if backend == "cpu":
        yield CPU
        return

    platform = torch.get_device_module("cuda")
    if torch.version.cuda is None or not platform.is_available():
        raise RuntimeError(
            "Expected CUDA-enabled PyTorch with an available GPU for backend='cuda', "
            f"got torch.version.cuda={torch.version.cuda!r}, "
            f"is_available={platform.is_available()}, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    count = platform.device_count()
    if count != 1:
        raise RuntimeError(
            f"Expected exactly 1 visible CUDA device (set CUDA_VISIBLE_DEVICES=<id>), got {count}"
        )
    device = torch.device("cuda", platform.current_device())

    import warp as wp

    wp.init()
    wp_count = wp.get_cuda_device_count()
    if wp_count != 1:
        raise RuntimeError(
            f"Expected Warp to see exactly 1 CUDA device, got {wp_count}"
        )
    stream = platform.current_stream(device)
    shared = wp.stream_from_torch(stream)
    token = _active.set(device)
    try:
        with wp.ScopedStream(shared):
            yield device
            stream.synchronize()
    finally:
        _active.reset(token)
