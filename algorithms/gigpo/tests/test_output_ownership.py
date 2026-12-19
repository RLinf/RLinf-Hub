# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Collision rejection preserves prior run bytes before any resource launch."""

import ast

import pytest
from gigpo.scripts.native_alfworld import reserve_output_directory


@pytest.mark.parametrize("kind", ["empty", "nonempty", "file", "symlink"])
def test_existing_output_is_never_reused(tmp_path, kind):
    output = tmp_path / "run"
    if kind == "file":
        output.write_bytes(b"previous")
    elif kind == "symlink":
        target = tmp_path / "target"
        target.mkdir()
        output.symlink_to(target, target_is_directory=True)
    else:
        output.mkdir()
        if kind == "nonempty":
            for name in (
                "cleanup_report.json",
                "native_summary.json",
                "worker_error.json",
            ):
                (output / name).write_bytes(b"historical sentinel")
    before = (
        {f.name: f.read_bytes() for f in output.iterdir()}
        if output.is_dir()
        else output.read_bytes()
    )
    with pytest.raises(FileExistsError):
        reserve_output_directory(output)
    after = (
        {f.name: f.read_bytes() for f in output.iterdir()}
        if output.is_dir()
        else output.read_bytes()
    )
    assert before == after


def test_fresh_output_has_single_owner(tmp_path):
    output = tmp_path / "parent/run"
    assert reserve_output_directory(output) == output
    with pytest.raises(FileExistsError):
        reserve_output_directory(output)


def test_public_preflight_and_worker_claim_precede_resource_or_error_region():
    import inspect

    from gigpo.runtime.rollout_worker import GiGPOAlfworldRolloutWorker
    from gigpo.scripts import native_alfworld

    run = ast.parse(inspect.getsource(native_alfworld.run))
    calls = {
        n.func.id: n.lineno
        for n in ast.walk(run)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert calls["reserve_output_directory"] < calls["Cluster"]
    source = inspect.getsource(GiGPOAlfworldRolloutWorker.collect)
    assert source.index("exist_ok=False") < source.index("try:")
    assert "exist_ok=True" not in source
