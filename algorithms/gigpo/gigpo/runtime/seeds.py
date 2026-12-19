# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

"""Stable, domain-separated seeds for environment and model sampling."""


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager


def derive_seed(base_seed: int, *coordinates: str | int) -> int:
    """Derive a stable 63-bit seed from a full rollout identity."""
    if type(base_seed) is not int or base_seed < 0:
        raise ValueError(f"base_seed must be a nonnegative integer, got {base_seed!r}")
    if not coordinates or any(type(value) not in (str, int) for value in coordinates):
        raise ValueError(
            "seed coordinates must be a nonempty tuple of strings/integers"
        )
    payload = json.dumps(
        ["rlinf-gigpo-seed-v1", base_seed, *coordinates],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def derive_environment_seed(base_seed: int, *coordinates: str | int) -> int:
    """Derive a stable seed accepted by NumPy RandomState used by TextWorld."""
    return derive_seed(base_seed, *coordinates) & 0xFFFFFFFF


@contextmanager
def isolated_torch_rng(seed: int, device: str | torch.device) -> Iterator[None]:
    """Seed only the sampling call and restore process RNG states afterward."""
    import torch

    devices = []
    device_index = None
    device = torch.device(device)
    device_module = torch.get_device_module(device)
    if device.type != "cpu":
        device_index = device.index
        if device_index is None:
            device_index = device_module.current_device()
        devices = [device_index]
    with torch.random.fork_rng(devices=devices, enabled=True, device_type=device.type):
        torch.random.default_generator.manual_seed(seed)
        if device_index is not None:
            device_module.default_generators[device_index].manual_seed(seed)
        yield
