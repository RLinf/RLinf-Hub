# Copyright 2027 The RLinf Authors.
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


"""Offline checks for the PickCube training schedule and independent evaluation."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from flashsac.benchmark import checkpoint_rounds, steps_per_round


@pytest.fixture
def compose_recipe(monkeypatch):
    rlinf = pytest.importorskip("rlinf")
    from hydra import compose, initialize_config_dir

    examples = Path(rlinf.__file__).resolve().parents[1] / "examples/embodiment"
    folder = Path(__file__).resolve().parents[1] / "configs"
    monkeypatch.setenv("EMBODIED_PATH", str(examples))
    monkeypatch.setenv("REPO_PATH", str(examples.parents[1]))

    def recipe(name="flashsac"):
        primary = {"flashsac": "flashsac", "ppo4": "ppo_mlp", "sac": "sac_mlp"}[name]
        base = folder if name == "flashsac" else examples / "config"
        overrides = [f"+experiment={name}"]
        if base != folder:
            overrides.append(f"hydra.searchpath=[{folder.as_uri()}]")
        with initialize_config_dir(version_base="1.3", config_dir=str(base)):
            return compose(config_name=f"maniskill_{primary}", overrides=overrides)

    return recipe


@pytest.mark.parametrize(
    "method,stride,rounds",
    [("flashsac", 8192, 6250), ("ppo4", 51200, 1000), ("sac", 64, 16000)],
)
def test_pickcube_recipes(compose_recipe, method, stride, rounds):
    cfg = compose_recipe(method)
    assert steps_per_round(cfg) == stride
    assert cfg.runner.max_epochs == cfg.runner.max_steps == rounds
    assert cfg.actor.model.action_dim == 4
    assert cfg.actor.model.policy_setup == "panda-ee-dpos"
    assert (
        cfg.env.train.init_params.control_mode
        == cfg.env.eval.init_params.control_mode
        == "pd_ee_delta_pos"
    )
    assert cfg.env.eval.total_num_envs == 16
    early = [204800 * i for i in range(1, 26)]
    late = [10240000 * i for i in range(1, 6)]
    expected = early[:5] if method == "sac" else early + late
    assert [s * stride for s in sorted(checkpoint_rounds(cfg))] == expected
    if method == "flashsac":
        from flashsac.worker import update_credit, validate_flashsac

        validate_flashsac(cfg)
        assert cfg.algorithm.collect_diagnostics is True
        updates = update_credit(
            0,
            rounds * stride,
            cfg.actor.model.warmup_transitions,
            cfg.algorithm.updates_per_1024,
        )
        assert updates // 1024 == cfg.algorithm.schedule.decay_steps == 99804


def test_invalid_schedule(compose_recipe):
    cfg = compose_recipe()
    cfg.env.train.rollout_epoch = 0
    with pytest.raises(ValueError, match="rollout_epoch"):
        checkpoint_rounds(cfg)
    cfg.env.train.rollout_epoch = 1
    cfg.runner.save_interval = 625
    with pytest.raises(ValueError, match="save_interval"):
        checkpoint_rounds(cfg)
    cfg.runner.save_interval = 25
    cfg.benchmark.env_steps[0] += 1
    with pytest.raises(ValueError, match="8192"):
        checkpoint_rounds(cfg)


def test_checkpoint_hook_uses_completed_rounds(compose_recipe, monkeypatch):
    from train_flashsac import BenchmarkRunner, EmbodiedRunner

    parent = Mock(return_value={"eval": 1})
    monkeypatch.setattr(EmbodiedRunner, "_maybe_eval_and_checkpoint", parent)
    runner = object.__new__(BenchmarkRunner)
    runner.checkpoints = checkpoint_rounds(compose_recipe())
    for completed in range(1, 6251):
        runner.global_step = completed
        result = runner._maybe_eval_and_checkpoint(completed - 1)
        assert bool(result) == (completed in runner.checkpoints)
    assert [args[0][0] + 1 for args in parent.call_args_list] == sorted(
        runner.checkpoints
    )


def test_checkpoint_discovery(tmp_path):
    from evaluate import checkpoints

    with pytest.raises(FileNotFoundError, match="checkpoints"):
        checkpoints(tmp_path)
    for step in (100, 25):
        weights = (
            tmp_path
            / "checkpoints"
            / f"global_step_{step}"
            / "actor/model_state_dict/full_weights.pt"
        )
        weights.parent.mkdir(parents=True)
        with pytest.raises(FileNotFoundError, match="full_weights.pt"):
            checkpoints(tmp_path)
        weights.touch()
    assert [step for step, _ in checkpoints(tmp_path)] == [25, 100]


def test_independent_evaluation(monkeypatch):
    import evaluate

    monkeypatch.setattr(evaluate, "EPISODES", 2)
    monkeypatch.setattr(evaluate, "HORIZON", 2)
    states = {"states": torch.zeros(2, 42)}
    env, policy = Mock(), Mock()
    env.reset.return_value = states, {}
    policy.predict_action_batch.return_value = torch.zeros(2, 1, 4), {}
    no = torch.zeros(2, 1, dtype=torch.bool)
    reward = torch.tensor([[1.0], [0.0]])
    first = {"success": torch.tensor([True, False])}
    last = {
        "success": torch.tensor([False, True]),
        "episode": {
            "episode_len": torch.tensor([2, 2]),
            "return": torch.tensor([2.0, 0.0]),
            "success_once": torch.tensor([True, True]),
            "success_at_end": torch.tensor([False, True]),
        },
    }
    env.chunk_step.side_effect = [
        ([states], reward, no, no, [first]),
        ([states], reward, no, ~no, [{"final_info": last, **first}]),
    ]
    row = evaluate.evaluate_policy(env, policy, None)
    assert row["success_once_rate"] == 1
    assert row["success_at_end_rate"] == 0.5
    assert row["mean_return"] == 1
    assert all(
        call.kwargs == {"mode": "eval"}
        for call in policy.predict_action_batch.call_args_list
    )
    states["states"][0, 0] = 1
    with pytest.raises(RuntimeError, match="Reset states changed"):
        evaluate.evaluate_policy(env, policy, row["reset_sha256"])
