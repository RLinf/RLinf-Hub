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

"""Offline CPU contract tests for the LingBot-VA RLinf-Hub adapter."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from lingbot_va import register
from lingbot_va.adapter import LingbotVAActionModel, select_executable_actions
from lingbot_va.backend import (
    NativeRuntimeError,
    _recv_frame,
    _send_frame,
)
from lingbot_va.observation import (
    AGENT_VIEW_KEY,
    WRIST_VIEW_KEY,
    format_env_observation,
    format_raw_step_observation,
)
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT = "put both the alphabet soup and the tomato sauce in the basket"


def _raw_images(
    height: int = 8, width: int = 8, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    agent = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    wrist = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    return agent, wrist


def _env_obs(agent: np.ndarray, wrist: np.ndarray, prompt: str = PROMPT) -> dict:
    # RLinf LiberoEnv rotates the rendered frames by 180 degrees.
    main = torch.from_numpy(np.ascontiguousarray(agent[::-1, ::-1]))
    hand = torch.from_numpy(np.ascontiguousarray(wrist[::-1, ::-1]))
    return {
        "main_images": main.unsqueeze(0),
        "wrist_images": hand.unsqueeze(0),
        "states": torch.zeros((1, 7), dtype=torch.float32),
        "task_descriptions": [prompt],
    }


def _raw_step_obs(agent: np.ndarray, wrist: np.ndarray) -> dict:
    return {
        "agentview_image": agent,
        "robot0_eye_in_hand_image": wrist,
        "robot0_eef_pos": np.zeros(3, dtype=np.float32),
    }


def _model_cfg(reset_seed: int | None = 100) -> OmegaConf:
    return OmegaConf.create(
        {
            "model_type": "lingbotva",
            "precision": "bf16",
            "action_dim": 7,
            "action_per_frame": 4,
            "frame_chunk_size": 4,
            "num_action_chunks": None,
            "lingbotva": {
                "repo_path": "/nonexistent/lingbot-va",
                "python_executable": sys.executable,
                "model_root": "/nonexistent/weights",
                "reset_seed": reset_seed,
            },
        }
    )


class FakeBackend:
    """Records adapter requests and returns scripted native action chunks."""

    def __init__(self, actions: list[np.ndarray]) -> None:
        self.actions = list(actions)
        self.calls: list[tuple] = []
        self.info = {"device": "fake"}
        self.pid = 4242

    def reset(self, prompt: str, seed: int | None = None) -> None:
        self.calls.append(("reset", prompt, seed))

    def action_generation(self, obs: dict, prompt: str) -> np.ndarray:
        self.calls.append(
            (
                "action_generation",
                prompt,
                {key: value.copy() for key, value in obs.items()},
            )
        )
        return self.actions.pop(0)

    def kv_update(self, frames: list[dict], state: np.ndarray) -> None:
        self.calls.append(("kv_update", len(frames), np.asarray(state).copy()))

    def close(self) -> None:
        self.calls.append(("close",))


def test_registration_is_idempotent() -> None:
    from rlinf.config import SupportedModel
    from rlinf.models import _MODEL_REGISTRY

    register()
    register()
    assert SupportedModel.get("lingbotva").value == "lingbotva"
    assert "lingbotva" in _MODEL_REGISTRY


def test_format_env_observation_restores_horizontal_axis() -> None:
    agent, wrist = _raw_images()
    obs = _env_obs(agent, wrist)
    formatted = format_env_observation(obs, 0, PROMPT)
    assert set(formatted) == {AGENT_VIEW_KEY, WRIST_VIEW_KEY}
    # LingBot-VA's LIBERO client only flips vertically.
    assert np.array_equal(formatted[AGENT_VIEW_KEY], agent[::-1])
    assert np.array_equal(formatted[WRIST_VIEW_KEY], wrist[::-1])
    assert formatted[AGENT_VIEW_KEY].flags["C_CONTIGUOUS"]
    assert formatted[AGENT_VIEW_KEY].dtype == np.uint8


def test_format_env_observation_validates_inputs() -> None:
    agent, wrist = _raw_images()
    obs = _env_obs(agent, wrist)
    with pytest.raises(ValueError, match="non-empty task prompt"):
        format_env_observation(obs, 0, "")
    with pytest.raises(ValueError, match="main_images"):
        format_env_observation({"wrist_images": obs["wrist_images"]}, 0, PROMPT)
    float_images = obs["main_images"].to(torch.float32)
    with pytest.raises(ValueError, match="uint8"):
        format_env_observation({**obs, "main_images": float_images}, 0, PROMPT)
    gray = torch.zeros((1, 8, 8, 1), dtype=torch.uint8)
    with pytest.raises(ValueError, match="HWC RGB"):
        format_env_observation({**obs, "main_images": gray}, 0, PROMPT)


def test_format_raw_step_observation_flips_vertically() -> None:
    agent, wrist = _raw_images(seed=3)
    formatted = format_raw_step_observation(_raw_step_obs(agent, wrist))
    assert np.array_equal(formatted[AGENT_VIEW_KEY], agent[::-1])
    assert np.array_equal(formatted[WRIST_VIEW_KEY], wrist[::-1])
    with pytest.raises(ValueError, match="agentview_image"):
        format_raw_step_observation({"agentview_image": agent})


def test_select_executable_actions_first_chunk_skips_leading_frame() -> None:
    raw = np.arange(7 * 4 * 4, dtype=np.float32).reshape(7, 4, 4)
    first = select_executable_actions(raw, first_chunk=True)
    later = select_executable_actions(raw, first_chunk=False)
    assert first.shape == (12, 7)
    assert later.shape == (16, 7)
    assert first.dtype == np.float32
    # Execution order is frame-major, then controls inside a frame.
    assert np.array_equal(first[0], raw[:, 1, 0])
    assert np.array_equal(first[4], raw[:, 2, 0])
    assert np.array_equal(first[11], raw[:, 3, 3])
    assert np.array_equal(later[0], raw[:, 0, 0])
    assert np.array_equal(later[15], raw[:, 3, 3])


def test_predict_action_batch_runs_native_chunk_protocol() -> None:
    agent, wrist = _raw_images(seed=1)
    obs = _env_obs(agent, wrist)
    chunk0 = np.arange(7 * 4 * 4, dtype=np.float32).reshape(7, 4, 4) / 100.0
    chunk1 = chunk0 + 1.0
    model = LingbotVAActionModel(_model_cfg())
    backend = FakeBackend([chunk0, chunk1])
    model._backend = backend

    model.reset_episode(0, PROMPT)
    actions0, result0 = model.predict_action_batch(obs, mode="eval")
    assert actions0.shape == (1, 12, 7)
    assert actions0.dtype == torch.float32
    assert torch.equal(result0["forward_inputs"]["action"], actions0)
    assert backend.calls[0] == ("reset", PROMPT, 100)
    kind, prompt, native_obs = backend.calls[1]
    assert kind == "action_generation" and prompt == PROMPT
    assert np.array_equal(native_obs[AGENT_VIEW_KEY], agent[::-1])
    expected0 = select_executable_actions(chunk0, first_chunk=True)
    assert np.array_equal(actions0[0].numpy(), expected0)
    state = model._episode_states[0]
    assert not state.first_chunk
    assert np.array_equal(state.prev_model_action, chunk0)

    raw_steps = []
    for step in range(12):
        a, w = _raw_images(seed=10 + step)
        raw_steps.append(_raw_step_obs(a, w))
    model.record_chunk_observations(0, raw_steps, state.prev_model_action)
    assert state.pending_kv is not None and len(state.pending_kv[0]) == 12

    # The next call advances the KV cache with the 12 executed key frames and
    # resends the episode's initial observation.
    other_agent, other_wrist = _raw_images(seed=99)
    actions1, _ = model.predict_action_batch(
        _env_obs(other_agent, other_wrist), mode="eval"
    )
    assert actions1.shape == (1, 16, 7)
    kind, frames, kv_state = backend.calls[2]
    assert kind == "kv_update" and frames == 12
    assert np.array_equal(kv_state, chunk0)
    kind, prompt, resent_obs = backend.calls[3]
    assert kind == "action_generation"
    assert np.array_equal(resent_obs[AGENT_VIEW_KEY], agent[::-1])
    expected1 = select_executable_actions(chunk1, first_chunk=False)
    assert np.array_equal(actions1[0].numpy(), expected1)
    assert state.pending_kv is None


def test_adapter_rejects_missing_observation_history() -> None:
    agent, wrist = _raw_images()
    obs = _env_obs(agent, wrist)
    chunk = np.zeros((7, 4, 4), dtype=np.float32)
    model = LingbotVAActionModel(_model_cfg(reset_seed=None))
    backend = FakeBackend([chunk, chunk])
    model._backend = backend
    model.reset_episode(0, PROMPT)
    model.predict_action_batch(obs, mode="eval")
    assert backend.calls[0] == ("reset", PROMPT, None)
    with pytest.raises(RuntimeError, match="record_chunk_observations"):
        model.predict_action_batch(obs, mode="eval")
    with pytest.raises(RuntimeError, match="before the episode was started"):
        fresh = LingbotVAActionModel(_model_cfg())
        fresh._backend = FakeBackend([])
        fresh.record_chunk_observations(0, [_raw_step_obs(agent, wrist)], chunk)


def test_adapter_supports_only_single_env_eval() -> None:
    from rlinf.models.embodiment.base_policy import ForwardType

    model = LingbotVAActionModel(_model_cfg())
    with pytest.raises(NotImplementedError):
        model.forward(ForwardType.DEFAULT)
    with pytest.raises(NotImplementedError):
        model.default_forward()
    agent, wrist = _raw_images()
    obs = _env_obs(agent, wrist)
    model._backend = FakeBackend([])
    with pytest.raises(NotImplementedError, match="mode='eval'"):
        model.predict_action_batch(obs, mode="train")
    batched = {**obs, "states": torch.zeros((2, 7), dtype=torch.float32)}
    with pytest.raises(ValueError, match="batch size 2"):
        model.predict_action_batch(batched, mode="eval")


def test_adapter_limits_chunk_length_when_configured() -> None:
    cfg = _model_cfg()
    cfg.num_action_chunks = 8
    model = LingbotVAActionModel(cfg)
    model._backend = FakeBackend([np.zeros((7, 4, 4), dtype=np.float32)])
    agent, wrist = _raw_images()
    model.reset_episode(0, PROMPT)
    actions, _ = model.predict_action_batch(_env_obs(agent, wrist), mode="eval")
    assert actions.shape == (1, 8, 7)


def test_adapter_rejects_mis_shaped_action_chunks() -> None:
    with pytest.raises(ValueError, match="3 dims"):
        select_executable_actions(np.zeros((7, 4), dtype=np.float32), first_chunk=True)
    agent, wrist = _raw_images()
    model = LingbotVAActionModel(_model_cfg())
    # A native chunk whose action dimension is six instead of the configured seven.
    model._backend = FakeBackend([np.zeros((6, 4, 4), dtype=np.float32)])
    model.reset_episode(0, PROMPT)
    with pytest.raises(RuntimeError, match=r"expected \(7, 4, 4\)"):
        model.predict_action_batch(_env_obs(agent, wrist), mode="eval")


def test_reset_episode_restarts_the_episode() -> None:
    agent, wrist = _raw_images()
    chunk = np.zeros((7, 4, 4), dtype=np.float32)
    model = LingbotVAActionModel(_model_cfg())
    backend = FakeBackend([chunk, chunk])
    model._backend = backend
    model.reset_episode(0, PROMPT)
    model.predict_action_batch(_env_obs(agent, wrist), mode="eval")
    model.reset_episode(0, PROMPT)
    actions, _ = model.predict_action_batch(_env_obs(agent, wrist), mode="eval")
    assert actions.shape == (1, 12, 7)
    assert [call[0] for call in backend.calls] == [
        "reset",
        "action_generation",
        "reset",
        "action_generation",
    ]


def test_native_worker_config_validation() -> None:
    from lingbot_va.backend import NativeLingbotVABackend

    cfg = OmegaConf.create({"model_type": "lingbotva"})
    with pytest.raises(ValueError, match="lingbotva"):
        NativeLingbotVABackend.from_config(cfg)
    cfg = OmegaConf.create(
        {"lingbotva": {"repo_path": "/x", "python_executable": "/python"}}
    )
    with pytest.raises(ValueError, match="lingbotva.model_root"):
        NativeLingbotVABackend.from_config(cfg)


def test_frame_protocol_roundtrip_through_subprocess() -> None:
    code = """
import sys
from lingbot_va.backend import _recv_frame, _send_frame
input_stream = sys.stdin.buffer
output_stream = sys.stdout.buffer
while True:
    message = _recv_frame(input_stream)
    if message is None:
        break
    message["echoed"] = True
    _send_frame(output_stream, message)
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    process = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
    )
    try:
        payload = {"op": "echo", "array": np.arange(6, dtype=np.float32).reshape(2, 3)}
        _send_frame(process.stdin, payload)
        reply = _recv_frame(process.stdout)
        assert reply["echoed"] is True
        assert np.array_equal(reply["array"], payload["array"])
    finally:
        process.stdin.close()
        process.wait(timeout=30)
    assert process.returncode == 0


def test_native_worker_reports_startup_failure() -> None:
    script = """
import sys
sys.stdout.write("not a frame")
sys.stdout.flush()
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert _recv_frame(process.stdout) is None
    process.stdin.close()
    process.wait(timeout=30)
    assert issubclass(NativeRuntimeError, RuntimeError)


def test_configs_load_without_resolving_environment() -> None:
    model_cfg = OmegaConf.load(PROJECT_ROOT / "configs" / "lingbot_va.yaml")
    assert model_cfg.model_type == "lingbotva"
    assert model_cfg.precision == "bf16"
    assert model_cfg.num_action_chunks is None
    assert model_cfg.lingbotva.config_name == "libero"
    assert model_cfg.lingbotva.device_profile == "ascend"
    assert model_cfg.action_dim == 7
    eval_cfg = OmegaConf.load(PROJECT_ROOT / "configs" / "libero_10_eval.yaml")
    assert eval_cfg.env.task_suite_name == "libero_10"
    assert eval_cfg.env.num_steps_wait == 5
    assert eval_cfg.env.reset_gripper_open is False
    assert eval_cfg.env.init_params.camera_heights == 128
    assert eval_cfg.env.use_subproc_vector_env is False
    assert eval_cfg.eval.max_chunks is None
