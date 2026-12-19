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

    def test_wp3_environment_overrides_keep_scalar_types(self):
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


if __name__ == "__main__":
    unittest.main()
