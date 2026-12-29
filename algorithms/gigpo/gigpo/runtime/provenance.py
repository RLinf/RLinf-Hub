# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Optional, verifiable provenance checks for source and installed RLinf."""

from __future__ import annotations

import importlib.metadata
import subprocess
from pathlib import Path
from types import ModuleType


def _git_root(path: Path) -> Path | None:
    for parent in (path, *path.parents):
        if (parent / ".git").exists():
            return parent
    return None


def _git_sha(root: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def verify_rlinf_provenance(
    package_module: ModuleType,
    worker_module: ModuleType,
    *,
    expected_root: str | None = None,
    expected_sha: str | None = None,
) -> dict:
    """Allow standard installs; verify every provenance value a caller supplies."""
    package_path = Path(package_module.__file__).resolve()
    worker_path = Path(worker_module.__file__).resolve()
    root = Path(expected_root).expanduser().resolve() if expected_root else None
    if root is not None:
        for label, module_path in (("package", package_path), ("worker", worker_path)):
            if root not in module_path.parents:
                raise RuntimeError(
                    f"RLinf expected root {root} does not contain {label} module {module_path}"
                )
    source_root = root or _git_root(package_path)
    actual_sha = _git_sha(source_root) if source_root is not None else None
    if expected_sha:
        if actual_sha is None:
            raise RuntimeError(
                f"RLINF_EXPECTED_SHA={expected_sha!r} was supplied but RLinf source "
                "does not expose a readable Git checkout"
            )
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"RLinf expected SHA {expected_sha!r}, actual checkout is {actual_sha!r}"
            )
    try:
        version = importlib.metadata.version("rlinf")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {
        "package_module": str(package_path),
        "worker_module": str(worker_path),
        "version": version,
        "source_root": str(source_root) if source_root else None,
        "actual_sha": actual_sha,
        "expected_root": str(root) if root else None,
        "expected_sha": expected_sha,
        "root_match": root is not None,
        "sha_match": expected_sha is not None,
    }
