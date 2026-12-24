# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Exercise real pytest child-process outcomes, not simulated parity results."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from . import reference_oracle

PROJECT = Path(__file__).parents[1]
PARITY_FILES = [
    PROJECT / "tests" / name
    for name in (
        "test_reference_parity.py",
        "test_official_three_way.py",
        "test_numerical_boundaries.py",
        "test_numerical_known_limit.py",
    )
]


def run_pytest(env, targets, block_tensordict=False):
    code = ""
    if block_tensordict:
        # Failure injection blocks imports only; no reference algorithm is replaced.
        code = """
import importlib.abc
import sys
class MissingTensorDict(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "tensordict" or fullname.startswith("tensordict."):
            raise ModuleNotFoundError("test: tensordict deliberately unavailable")
sys.meta_path.insert(0, MissingTensorDict())
"""
    code += "\nimport pytest, sys\nsys.exit(pytest.main(sys.argv[1:]))"
    return subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            "-q",
            "-p",
            "no:cacheprovider",
            *map(str, targets),
        ],
        cwd=PROJECT.parents[1],
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize("required", [False, True])
def test_missing_source_pytest_exit(tmp_path, required):
    env = {
        **os.environ,
        "GIGPO_REFERENCE_ROOT": str(tmp_path / "missing"),
        "GIGPO_REQUIRE_REFERENCE_PARITY": "1" if required else "0",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = run_pytest(env, PARITY_FILES)
    assert (result.returncode != 0) == required, result.stdout + result.stderr
    if required:
        assert "reference parity was explicitly enabled" in result.stdout
    else:
        assert "2 passed, 5 skipped" in result.stdout


@pytest.mark.parametrize("required", [False, True])
def test_missing_reference_dependency_pytest_exit(required):
    import importlib.util

    if importlib.util.find_spec("rlinf") is None:
        pytest.skip("rlinf is required to execute integration_tests/test_alfworld.py")
    if not reference_oracle.reference_source_available(required=False):
        pytest.skip("real pinned reference needed for dependency-failure probe")
    env = {
        **os.environ,
        "GIGPO_REQUIRE_REFERENCE_PARITY": "1" if required else "0",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = run_pytest(
        env,
        [
            str(PROJECT / "integration_tests/test_alfworld.py")
            + "::test_controlled_numeric_fixture_against_original"
        ],
        block_tensordict=True,
    )
    assert (result.returncode != 0) == required, result.stdout + result.stderr
    assert ("tensordict" if required else "skipped") in result.stdout


def test_real_reference_pytest_exit():
    if not reference_oracle.reference_source_available(
        required=False, dependencies=("tensordict", "verl")
    ):
        pytest.skip("optional real pinned reference dependencies unavailable")
    result = run_pytest(
        {
            **os.environ,
            "GIGPO_REQUIRE_REFERENCE_PARITY": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        PARITY_FILES,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "7 passed" in result.stdout
    assert "skipped" not in result.stdout


@pytest.mark.parametrize("initial", [False, True])
def test_reference_loader_restores_bytecode_on_first_and_cached_load(
    monkeypatch, initial
):
    if not reference_oracle.reference_source_available():
        pytest.skip("optional reference unavailable")
    monkeypatch.setattr(sys, "dont_write_bytecode", initial)
    monkeypatch.delitem(sys.modules, "gigpo_pinned_reference_core", raising=False)
    original_verl = sys.modules.get("verl")
    for _ in range(2):
        reference_oracle._load_official_module()
        assert sys.dont_write_bytecode is initial
        assert sys.modules.get("verl") is original_verl


def test_reference_loader_restores_state_on_import_failure(monkeypatch):
    if not reference_oracle.reference_source_available():
        pytest.skip("optional reference unavailable")
    monkeypatch.delitem(sys.modules, "gigpo_pinned_reference_core", raising=False)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    original = reference_oracle.importlib.util.module_from_spec
    original_verl = sys.modules.get("verl")

    def fail_loading(spec):
        module = original(spec)

        def fail_exec(module):
            raise ImportError("deliberate loader failure")

        monkeypatch.setattr(spec.loader, "exec_module", fail_exec)
        return module

    monkeypatch.setattr(
        reference_oracle.importlib.util, "module_from_spec", fail_loading
    )
    with pytest.raises(ImportError, match="deliberate loader failure"):
        reference_oracle._load_official_module()
    assert sys.dont_write_bytecode is False
    assert sys.modules.get("verl") is original_verl
    assert "gigpo_pinned_reference_core" not in sys.modules
