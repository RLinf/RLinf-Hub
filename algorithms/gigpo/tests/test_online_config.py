# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Offline regression for architecture context limits and portable online entry."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gigpo.math import ContractError
from gigpo.runtime.config import validate_native_runner_critic_config
from gigpo.runtime.online import context_window
from omegaconf import OmegaConf


class ContextWindowTests(unittest.TestCase):
    def test_gpt2_and_qwen_contexts(self):
        for values, expected in [
            ({"n_positions": 1024}, 1024),
            ({"max_position_embeddings": 32768}, 32768),
        ]:
            self.assertEqual(
                context_window(SimpleNamespace(to_dict=lambda values=values: values)),
                expected,
            )

    def test_declared_limit_takes_precedence(self):
        values = {"max_position_embeddings": 4096, "n_positions": 1024}
        self.assertEqual(context_window(SimpleNamespace(to_dict=lambda: values)), 4096)

    def test_missing_or_invalid_context_rejected(self):
        for value in [None, 0, -1, True, "1024"]:
            with self.assertRaises(ContractError):
                context_window(
                    SimpleNamespace(
                        to_dict=lambda value=value: {"max_position_embeddings": value}
                    )
                )

    def test_replay_ingress_is_explicitly_bounded(self):
        tree = ast.parse(
            (Path(__file__).parents[1] / "gigpo/scripts/online_alfworld.py").read_text()
        )
        source = (
            Path(__file__).parents[1] / "gigpo/scripts/online_alfworld.py"
        ).read_text()
        self.assertIn("replay_artifact is not None and updates != 1", source)
        self.assertTrue(
            any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "load"
                for node in ast.walk(tree)
            )
        )

    def test_rollout_worker_is_selected_by_config(self):
        config = OmegaConf.load(
            Path(__file__).parents[1] / "configs/online_alfworld.yaml"
        )
        self.assertEqual(
            config.rollout.worker_class,
            "gigpo.runtime.rollout_worker:GiGPOAlfworldRolloutWorker",
        )
        self.assertIs(config.critic.use_critic_model, False)
        validate_native_runner_critic_config(config)

    def test_native_runner_critic_preflight_rejects_invalid_configs(self):
        for config in (
            OmegaConf.create({}),
            OmegaConf.create({"critic": None}),
            OmegaConf.create({"critic": {}}),
            OmegaConf.create({"critic": {"use_critic_model": True}}),
        ):
            with (
                self.subTest(config=config),
                self.assertRaises((TypeError, ValueError)),
            ):
                validate_native_runner_critic_config(config)

    def test_environment_overrides_keep_scalar_types(self):
        path = Path(__file__).parents[1] / "configs/online_alfworld.yaml"
        with patch.dict(
            "os.environ",
            {
                "GIGPO_STEP_ADVANTAGE_W": "0.25",
                "GIGPO_SEED": "2027",
                "GIGPO_ESTIMATOR": "gigpo",
            },
        ):
            config = OmegaConf.load(path)
            self.assertIs(type(config.algorithm.step_advantage_w), float)
            self.assertEqual(config.algorithm.step_advantage_w, 0.25)
            self.assertIs(type(config.actor.seed), int)
            self.assertEqual(config.actor.seed, 2027)
            self.assertIs(type(config.algorithm.normalize_advantages), bool)

    def test_reference_root_fallback_matches_workspace_and_ignores_empty_string(self):
        from gigpo.runtime.config import resolve_reference_root

        path = Path(__file__).parents[1] / "configs/online_alfworld.yaml"
        workspace = "/tmp/gigpo-workspace-test"
        with patch.dict(
            "os.environ",
            {
                "GIGPO_WORKSPACE": workspace,
                "GIGPO_MODEL_PATH": "/tmp/model",
                "GIGPO_GAMEFILE": "/tmp/game.tw-pddl",
            },
            clear=True,
        ):
            cfg = OmegaConf.load(path)
            self.assertEqual(
                resolve_reference_root(cfg.gigpo), Path(workspace) / "GiGPO"
            )
            cfg.gigpo.reference_root = ""
            self.assertEqual(
                resolve_reference_root(cfg.gigpo), Path(workspace) / "GiGPO"
            )
        with patch.dict(
            "os.environ",
            {
                "GIGPO_WORKSPACE": workspace,
                "GIGPO_REFERENCE_ROOT": "",
                "GIGPO_MODEL_PATH": "/tmp/model",
                "GIGPO_GAMEFILE": "/tmp/game.tw-pddl",
            },
            clear=True,
        ):
            cfg = OmegaConf.load(path)
            self.assertEqual(
                resolve_reference_root(cfg.gigpo), Path(workspace) / "GiGPO"
            )
        with patch.dict(
            "os.environ",
            {
                "GIGPO_WORKSPACE": workspace,
                "GIGPO_REFERENCE_ROOT": "/tmp/custom-gigpo-ref",
                "GIGPO_MODEL_PATH": "/tmp/model",
                "GIGPO_GAMEFILE": "/tmp/game.tw-pddl",
            },
            clear=True,
        ):
            cfg = OmegaConf.load(path)
            self.assertEqual(
                resolve_reference_root(cfg.gigpo), Path("/tmp/custom-gigpo-ref")
            )

    def test_package_source_hashes_cover_math_runtime_and_scripts(self):
        from gigpo.scripts.online_alfworld import collect_package_source_hashes

        hashes = collect_package_source_hashes()
        for expected in (
            "__init__.py",
            "math/core.py",
            "runtime/online.py",
            "runtime/rollout_worker.py",
            "runtime/weight_sync.py",
            "scripts/online_alfworld.py",
        ):
            self.assertIn(expected, hashes)
            self.assertEqual(len(hashes[expected]), 64)


class OutputOwnershipAndReplaySafetyTests(unittest.TestCase):
    def test_existing_output_is_never_reused(self):
        import tempfile

        from gigpo.scripts.native_alfworld import reserve_output_directory

        for kind in ("empty", "nonempty", "file", "symlink"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                tmp_path = Path(directory)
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
                with self.assertRaises(FileExistsError):
                    reserve_output_directory(output)
                after = (
                    {f.name: f.read_bytes() for f in output.iterdir()}
                    if output.is_dir()
                    else output.read_bytes()
                )
                self.assertEqual(before, after)

    def test_fresh_output_has_single_owner(self):
        import tempfile

        from gigpo.scripts.native_alfworld import reserve_output_directory

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "parent/run"
            self.assertEqual(reserve_output_directory(output), output)
            with self.assertRaises(FileExistsError):
                reserve_output_directory(output)

    def test_public_preflight_and_worker_claim_precede_resource_or_error_region(self):
        import inspect

        from gigpo.scripts import native_alfworld

        run = ast.parse(inspect.getsource(native_alfworld.run))
        calls = {
            n.func.id: n.lineno
            for n in ast.walk(run)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        self.assertLess(calls["reserve_output_directory"], calls["Cluster"])
        worker_source = (
            Path(__file__).parents[1] / "gigpo/runtime/rollout_worker.py"
        ).read_text(encoding="utf-8")
        collect_tree = ast.parse(worker_source)
        collect_node = next(
            node
            for node in ast.walk(collect_tree)
            if isinstance(node, ast.FunctionDef) and node.name == "collect"
        )
        collect_src = ast.get_source_segment(worker_source, collect_node)
        self.assertLess(collect_src.index("exist_ok=False"), collect_src.index("try:"))
        self.assertNotIn("exist_ok=True", collect_src)

    def test_replay_tensor_rows_round_trip(self):
        import tempfile

        import torch
        from gigpo.scripts.online_alfworld import load_replay_batch

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "actor_batch.pt"
            expected = {
                "input_ids": [torch.tensor([1, 2, 3])],
                "response_mask": [torch.tensor([False, True, True])],
                "idx_to_traj": [0],
            }
            torch.save(expected, path)
            loaded = load_replay_batch(path)
            self.assertTrue(
                torch.equal(loaded["input_ids"][0], expected["input_ids"][0])
            )
            self.assertTrue(
                torch.equal(loaded["response_mask"][0], expected["response_mask"][0])
            )
            self.assertEqual(loaded["idx_to_traj"], [0])

    def test_replay_executable_pickle_is_rejected_without_running_it(self):
        import os
        import pickle
        import tempfile

        import torch
        from gigpo.scripts.online_alfworld import load_replay_batch

        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "must-not-be-created"

            class UnsafePayload:
                def __reduce__(self):
                    return os.mkdir, (str(marker),)

            path = Path(directory) / "actor_batch.pt"
            torch.save({"payload": UnsafePayload()}, path)
            with self.assertRaises(pickle.UnpicklingError):
                load_replay_batch(path)
            self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
