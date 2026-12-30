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

from pathlib import Path

import pytest
import rlinf
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from qc import register
from rlinf.config import SupportedModel
from rlinf.envs import EnvRegistry
from train import validate_demo_reward_mode


def test_register_is_idempotent_and_exposes_qc_components():
    register()
    register()

    assert SupportedModel("qc_flow").value == "qc_flow"
    assert EnvRegistry.get("qc_maniskill").loader == "qc.env:QCManiskillEnv"


def test_pickcube_pilot_config_composes_with_rlinf(monkeypatch):
    rlinf_root = Path(rlinf.__file__).resolve().parents[1]
    monkeypatch.setenv("EMBODIED_PATH", str(rlinf_root / "examples" / "embodiment"))
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
        cfg = compose(
            config_name="qc_maniskill_pilot",
            overrides=["actor.seed=4321", "actor.model.num_action_chunks=1"],
        )

    assert cfg.actor.model.num_action_chunks == 1
    assert cfg.rollout.seed == cfg.env.train.seed == cfg.env.eval.seed == 4321
    assert cfg.env.train.total_num_envs == 1
    assert cfg.env.train.init_params.sim_backend == "cpu"
    assert cfg.algorithm.replay_buffer.min_buffer_size == 1


def test_sparse_reward_is_shared_and_rejects_dense_demonstrations(
    monkeypatch, tmp_path
):
    rlinf_root = Path(rlinf.__file__).resolve().parents[1]
    monkeypatch.setenv("EMBODIED_PATH", str(rlinf_root / "examples" / "embodiment"))
    monkeypatch.setenv("QC_REWARD_MODE", "sparse")
    monkeypatch.setenv("QC_DEMO_PATH", str(tmp_path / "h4"))
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
        cfg = compose(config_name="qc_maniskill_pilot")

    assert (
        cfg.env.train.init_params.reward_mode
        == cfg.env.eval.init_params.reward_mode
        == "sparse"
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="records normalized_dense rewards"):
        validate_demo_reward_mode(cfg)
    manifest.write_text('{"reward_mode": "sparse"}', encoding="utf-8")
    validate_demo_reward_mode(cfg)
    monkeypatch.delenv("QC_REWARD_MODE")
    assert (
        OmegaConf.select(cfg, "env.train.init_params.reward_mode") == "normalized_dense"
    )
