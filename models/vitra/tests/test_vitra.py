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

"""Offline RLinf contract tests using a deterministic stand-in for diffusion."""

import json
from pathlib import Path
from types import SimpleNamespace

import gpu_smoke
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from rlinf.config import SupportedModel, validate_only_eval_rollout_model
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf_vitra import build_vitra, register
from rlinf_vitra.adapter import VitraPolicy, _validate_stats


class Predictor:
    def __init__(self):
        self.calls = []

    def predict_action(self, **kwargs):
        self.calls.append(kwargs)
        return np.ones((1, 16, 192), dtype=np.float32)


class Stats:
    def normalize_state(self, x):
        return x + 1

    def unnormalize_action(self, x):
        return x * 2 + 3


@pytest.fixture
def policy():
    return VitraPolicy(Predictor(), Stats(), lambda image, target: image)


@pytest.fixture
def obs():
    return {
        "main_images": np.zeros((2, 8, 8, 3), dtype=np.uint8),
        "states": np.tile(np.arange(122), (2, 1)),
        "hand_mask": [[True, False], [False, True]],
        "fov": [[1, 0.8]] * 2,
        "task_descriptions": ["left", "right"],
    }


def test_registration():
    register()
    register()
    assert SupportedModel.get("vitra").value == "vitra"
    assert callable(build_vitra)


def test_hydra_rollout_config(policy, obs, tmp_path, monkeypatch):
    monkeypatch.setenv("HUB", str(Path(__file__).resolve().parents[3]))
    (tmp_path / "eval.yaml").write_text(
        "defaults:\n  - vitra@rollout.model\n  - _self_\n"
        "hydra:\n  searchpath:\n    - file://${oc.env:HUB}/models/vitra/configs\n",
        encoding="utf-8",
    )
    with initialize_config_dir(version_base=None, config_dir=str(tmp_path)):
        cfg = compose(config_name="eval").rollout.model
    validate_only_eval_rollout_model(cfg)
    assert cfg.model_type == "vitra" and cfg.load_to_device and not cfg.is_lora
    # MultiStepRolloutWorker forwards text sampling options without mode for extensions.
    actions, _ = policy.predict_action_batch(
        obs, do_sample=False, temperature=0.0, top_k=1, top_p=0.95, max_new_tokens=7
    )
    assert actions.shape == (2, cfg.num_action_chunks, cfg.action_dim)
    for call in policy.policy.calls:
        assert call["num_ddim_steps"] == 10 and call["sample_times"] == 1
        assert (
            not {"do_sample", "temperature", "top_k", "top_p", "max_new_tokens"}
            & call.keys()
        )
    cfg.num_action_chunks = 1
    with pytest.raises(ValueError, match="num_action_chunks"):
        build_vitra(cfg)


def test_both_hands(policy, obs):
    obs["hand_mask"] = [[True, True]] * 2
    actions, _ = policy.predict_action_batch(obs)
    assert torch.all(actions == 5)
    for call in policy.policy.calls:
        mask = call["action_mask_torch"]
        assert mask[..., :102].all() and not mask[..., 102:].any()
        assert call["current_state_mask"].sum() == 102


def test_batch(policy, obs):
    actions, info = policy.predict_action_batch(obs)
    assert actions.shape == (2, 16, 102)
    assert actions.dtype == torch.float32 and actions.device.type == "cpu"
    assert info["prev_logprobs"] is None and info["prev_values"] is None
    assert torch.equal(info["forward_inputs"]["action"], actions.flatten(1))
    for i, call in enumerate(policy.policy.calls):
        assert call["instruction"] == obs["task_descriptions"][i]
        expected = torch.zeros(1, 212)
        expected[:, i * 51 : i * 51 + 51] = torch.arange(1, 52) + 61 * i
        assert torch.equal(call["current_state"], expected)
        assert torch.equal(call["current_state_mask"], expected.bool())
        assert torch.equal(
            call["action_mask_torch"], expected[:, None, :192].bool().expand(1, 16, 192)
        )
        assert torch.equal(actions[i], 5 * expected[:, :102].bool().expand(16, 102))


@pytest.mark.parametrize(
    "key,value",
    [
        ("states", torch.zeros(2, 102)),
        ("hand_mask", [[False, False]] * 2),
        ("fov", [[90, 60]] * 2),
        ("main_images", torch.zeros(2, 8, 8, 3)),
        ("task_descriptions", "lr"),
    ],
)
def test_invalid_input(policy, obs, key, value):
    obs[key] = value
    with pytest.raises(ValueError):
        policy.predict_action_batch(obs)


@pytest.mark.parametrize(
    "options",
    [{"mode": "train"}, {"calculate_values": True}, {"calculate_logprobs": True}],
)
def test_inference_only(policy, obs, options):
    with pytest.raises(NotImplementedError):
        policy.predict_action_batch(obs, **options)
    with pytest.raises(NotImplementedError):
        policy()


def test_camera_angles_use_original_size(tmp_path, monkeypatch):
    import hashlib

    from gpu_smoke import observation
    from PIL import Image

    monkeypatch.chdir(tmp_path)
    examples = tmp_path / "examples"
    examples.mkdir()
    image = Image.new("RGB", (12, 16))
    exif = image.getexif()
    exif[274] = 8
    image.save(examples / "camera.jpg", exif=exif)
    hand = {
        "transl": np.zeros(3),
        "global_orient": np.eye(3),
        "hand_pose": np.tile(np.eye(3), (15, 1, 1)),
        "beta": np.zeros(10),
    }
    path = examples / "camera.npy"
    np.save(path, {"right": [hand], "fov_x": 90})
    obs = observation(
        "camera", "right", "test", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert obs["main_images"].shape == (1, 12, 16, 3)
    np.testing.assert_allclose(obs["fov"], [[np.pi / 2, 2 * np.arctan(16 / 12)]])


def test_missing_extension(monkeypatch):
    monkeypatch.delenv("RLINF_EXT_MODULE", raising=False)
    with pytest.raises(RuntimeError, match="RLINF_EXT_MODULE"):
        gpu_smoke.main()


def test_missing_builder(monkeypatch):
    register()
    monkeypatch.setenv("RLINF_EXT_MODULE", "rlinf_vitra")
    platform = SimpleNamespace(
        get_device_name=lambda: "test", is_available=lambda: True
    )
    monkeypatch.setattr(
        gpu_smoke,
        "Worker",
        SimpleNamespace(torch_device_type="cuda", torch_platform=platform),
    )
    monkeypatch.setattr(gpu_smoke, "get_model", lambda cfg: None)
    with pytest.raises(RuntimeError, match="returned None"):
        gpu_smoke.main()


@pytest.mark.parametrize("case", ["shape", "nan", "inactive", "empty"])
def test_bad_smoke_output(case):
    active = np.repeat([True, False], 51)
    actions = torch.zeros(1, 16, 102)
    actions[..., :51] = 1
    if case == "shape":
        actions = actions[:, 0]
    elif case == "nan":
        actions[0, 0, 0] = torch.nan
    elif case == "inactive":
        actions[..., 51] = 1
    else:
        actions.zero_()
    with pytest.raises(RuntimeError):
        gpu_smoke.validate_actions(actions, active)


@pytest.mark.parametrize("dtype,precision", [(torch.float16, "fp32"), (None, "bf16")])
def test_precision_before_imports(dtype, precision):
    cfg = OmegaConf.create(
        {"num_action_chunks": 16, "action_dim": 102, "precision": precision}
    )
    with pytest.raises(ValueError, match="fp32"):
        build_vitra(cfg, dtype)


def test_action_type(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "state_encoder": {"state_dim": 212},
                "action_model": {"action_dim": 192},
                "fwd_pred_next_n": 16,
                "vla_name": "VITRA_Paligemma",
                "loss_type": "human",
                "train_dataset": {"action_type": "keypoints"},
            }
        )
    )
    cfg = OmegaConf.create(
        {"num_action_chunks": 16, "action_dim": 102, "config_file": str(path)}
    )
    with pytest.raises(ValueError, match="keypoints"):
        build_vitra(cfg)


@pytest.mark.parametrize(
    "field", ["action_mean", "state_mean", "action_std", "state_std"]
)
def test_statistics(field):
    stats = SimpleNamespace(
        action_mean=np.zeros(102),
        state_mean=np.zeros(122),
        action_std=np.ones(102),
        state_std=np.ones(122),
    )
    _validate_stats(stats)
    setattr(stats, field, np.zeros(1))
    with pytest.raises(ValueError, match=field):
        _validate_stats(stats)


@pytest.mark.parametrize("key", ["states", "fov"])
def test_bool_input(policy, obs, key):
    obs[key] = torch.ones_like(torch.as_tensor(obs[key]), dtype=torch.bool)
    with pytest.raises(ValueError, match=key):
        policy.predict_action_batch(obs)


@pytest.mark.parametrize("shape", [(2, 0, 8, 3), (2, 8, 0, 3)])
def test_empty_image(policy, obs, shape):
    obs["main_images"] = torch.zeros(shape, dtype=torch.uint8)
    with pytest.raises(ValueError, match="nonempty"):
        policy.predict_action_batch(obs)


def test_bfloat_state(policy, obs):
    obs["states"] = torch.as_tensor(obs["states"], dtype=torch.bfloat16)
    policy.predict_action_batch(obs)
    assert policy.policy.calls[0]["current_state"].dtype == torch.float32


@pytest.mark.parametrize("mode", [ForwardType.DEFAULT, ForwardType.REFL])
def test_forward_type(policy, mode):
    with pytest.raises(NotImplementedError):
        policy(mode)


def test_unregistered_extension(monkeypatch):
    monkeypatch.setenv("RLINF_EXT_MODULE", "rlinf_vitra")

    def missing(name):
        raise NotImplementedError(name)

    monkeypatch.setattr(gpu_smoke, "load_user_extension_module", lambda: None)
    monkeypatch.setattr(gpu_smoke, "SupportedModel", SimpleNamespace(get=missing))
    with pytest.raises(RuntimeError, match="registration failed"):
        gpu_smoke.main()


def test_hidden_device(monkeypatch):
    register()
    monkeypatch.setenv("RLINF_EXT_MODULE", "rlinf_vitra")
    platform = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setattr(
        gpu_smoke,
        "Worker",
        SimpleNamespace(torch_device_type="cuda", torch_platform=platform),
    )
    with pytest.raises(RuntimeError, match="requires CUDA"):
        gpu_smoke.main()
