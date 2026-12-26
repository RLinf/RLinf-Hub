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
"""Direct execution on a single externally allocated accelerator."""

import os
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from uuid import UUID

import torch

CPU = torch.device("cpu")
_active = ContextVar("fasttd3_device", default=CPU)


_verify = ContextVar[Callable[[], None] | None]("fasttd3_stream", default=None)
_failed = False


def cuda_active() -> bool:
    """Return whether a CUDA scope still owns the final synchronization."""
    return _active.get().type == "cuda"


def check_stream() -> None:
    """Check the active binding without synchronizing the device."""
    verify = _verify.get()
    if verify is not None:
        verify()


def require_device(device: torch.device, n: int) -> None:
    """Refuse simulation outside the selected execution context."""
    check_stream()
    if device != _active.get() or (device.type == "cuda" and n != 1):
        raise RuntimeError("Incompatible FastTD3 execution device or horizon")


def check_identity(
    expected: str, pci: str, torch_uuid: str, warp_uuid: str, warp_pci: str
) -> None:
    """Match full GPU identifiers and the Warp PCI address to the allocation."""
    if not expected.startswith("GPU-") or not pci or not warp_pci:
        raise RuntimeError("Missing allocation identity")
    if (
        UUID(expected[4:]) != UUID(torch_uuid.removeprefix("GPU-"))
        or expected.lower() != warp_uuid.lower()
        or pci.upper() != warp_pci.upper()
    ):
        raise RuntimeError("CUDA allocation identity mismatch")


@contextmanager
def execution(backend: str) -> Iterator[torch.device]:
    """Keep the Torch stream alive across Warp creation, training and teardown."""
    global _failed
    if _failed:
        raise RuntimeError("Failed CUDA session requires process exit")
    if _active.get() != CPU:
        if backend != "cuda":
            raise RuntimeError("Cannot switch backend inside CUDA execution")
        try:
            check_stream()
            yield _active.get()
            check_stream()
        except BaseException:
            _failed = True
            raise
        return
    if backend == "cpu":
        yield torch.device("cpu")
        return
    if backend != "cuda":
        raise ValueError("Expected backend=cpu or cuda")
    if (
        os.getenv("FASTTD3_EXCLUSIVE") != "1"
        or os.getenv("LOCAL_RANK") != "0"
        or os.getenv("WORLD_SIZE", "1") != "1"
        or os.getenv("RAY_ACTOR") == "1"
    ):
        raise RuntimeError(
            "CUDA requires an external exclusive allocation and a single direct process"
        )
    expected = os.getenv("FASTTD3_GPU_UUID", "")
    pci = os.getenv("FASTTD3_PCI_BUS_ID", "")
    if not expected or not pci:
        raise RuntimeError("Missing external GPU UUID or PCI bus ID")
    if sys.platform != "linux" or torch.version.cuda is None:
        raise RuntimeError("CUDA requires Linux and CUDA-enabled PyTorch")
    platform = torch.get_device_module("cuda")
    if not platform.is_available() or platform.device_count() != 1:
        raise RuntimeError("Exactly one CUDA device must be visible")
    device = torch.device("cuda", platform.current_device())
    if device.index != int(os.environ["LOCAL_RANK"]):
        raise RuntimeError("Unexpected CUDA local rank")
    import warp as wp

    wp.init()
    if wp.get_cuda_device_count() != 1:
        raise RuntimeError("Warp must see exactly one CUDA device")
    gpu = wp.get_device(str(device))
    check_identity(
        expected,
        pci,
        str(platform.get_device_properties(device).uuid),
        gpu.uuid,
        gpu.pci_bus_id,
    )
    stream = platform.current_stream(device)
    shared = wp.stream_from_torch(stream)
    handle = stream.cuda_stream or 0

    def verify() -> None:
        if _failed:
            raise RuntimeError("Failed CUDA session requires process exit")
        current = platform.current_stream(device)
        active = wp.get_stream(gpu)
        if (
            platform.current_device() != device.index
            or current.device != device
            or wp.get_cuda_device() != gpu
            or active.device != gpu
            or (current.cuda_stream or 0) != handle
            or (active.cuda_stream or 0) != handle
        ):
            raise RuntimeError("Current Torch and Warp stream mismatch")

    if shared.device != gpu or (shared.cuda_stream or 0) != handle:
        raise RuntimeError("Warp stream device or handle mismatch")
    # ScopedStream.__exit__ calls the driver. After an asynchronous failure
    # only unwind host state and require the process to terminate.
    scope = wp.ScopedStream(shared)
    token = _active.set(device)
    binding = _verify.set(verify)
    try:
        scope.__enter__()
        verify()
        yield device
        verify()
        stream.synchronize()
        scope.__exit__(None, None, None)
    except BaseException:
        _failed = True
        raise
    finally:
        _verify.reset(binding)
        _active.reset(token)
