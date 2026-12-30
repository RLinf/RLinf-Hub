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


import asyncio
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from rlinf.models.embodiment.base_policy import BasePolicy
from roboarena.policy_client import WebsocketClientPolicy
from roboarena.policy_server import PolicyServerConfig
from roboarena_hub.serve import ArenaPolicy, build_server
from scripts.test_policy_server import _make_dummy_observation
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError
from websockets.frames import CloseCode
from websockets.sync.client import connect


class Probe(BasePolicy):
    def default_forward(self, **kwargs):
        raise NotImplementedError

    def predict_action_batch(self, env_obs, *, mode):
        assert mode == "eval" and torch.is_inference_mode_enabled()
        assert set(env_obs) == {
            "main_images",
            "wrist_images",
            "states",
            "task_descriptions",
        }
        assert env_obs["task_descriptions"] == ["move"]
        assert env_obs["main_images"].shape == (1, 4, 4, 3)
        assert torch.all(env_obs["main_images"] == 2)
        assert torch.all(env_obs["wrist_images"] == 1)
        torch.testing.assert_close(
            env_obs["states"], torch.arange(8, dtype=torch.float32)[None]
        )
        return torch.zeros(1, 2, 8), {}


def observation():
    return {
        "prompt": "move",
        "observation/exterior_image_1_left": np.full((4, 4, 3), 2, np.uint8),
        "observation/wrist_image_left": np.ones((4, 4, 3), np.uint8),
        "observation/joint_position": np.arange(7, dtype=np.float32),
        "observation/gripper_position": np.array([7.0]),
    }


def run_on_loopback(policy, run_client, **camera_config):
    async def run():
        server = build_server(policy, image_size=4, horizon=2, port=0, **camera_config)
        async with serve(
            server._handler, server._host, server._port, compression=None
        ) as listener:
            await asyncio.wait_for(
                asyncio.to_thread(run_client, listener.sockets[0].getsockname()[1]), 10
            )

    asyncio.run(run())


@pytest.mark.parametrize(
    ("main_camera", "wrist_camera", "exterior_count", "needs_wrist", "stereo"),
    [
        (
            "observation/exterior_image_1_left",
            "observation/wrist_image_left",
            1,
            True,
            False,
        ),
        (
            "observation/wrist_image_right",
            "observation/exterior_image_2_left",
            2,
            True,
            True,
        ),
        (
            "observation/exterior_image_1_right",
            "observation/exterior_image_2_right",
            2,
            False,
            True,
        ),
    ],
)
def test_official_client_server(
    main_camera, wrist_camera, exterior_count, needs_wrist, stereo
):
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/server.yaml")
    assert cfg.horizon == 1 and cfg.image_size == 224
    assert cfg.main_camera == "observation/exterior_image_1_left"
    assert cfg.wrist_camera == "observation/wrist_image_left"

    def run_client(port):
        client = WebsocketClientPolicy("127.0.0.1", port)
        try:
            meta = client.get_server_metadata()
            assert meta["action_space"] == "joint_position" and meta[
                "image_resolution"
            ] == [4, 4]
            assert meta["needs_wrist_camera"] is needs_wrist
            assert meta["n_external_cameras"] == exterior_count
            assert meta["needs_stereo_camera"] is stereo
            assert not meta["needs_session_id"]
            inputs = _make_dummy_observation(PolicyServerConfig(**meta))
            inputs[main_camera].fill(2)
            inputs[wrist_camera].fill(1)
            inputs["prompt"] = "move"
            inputs["observation/joint_position"] = np.arange(7, dtype=np.float32)
            inputs["observation/gripper_position"] = np.array([7.0], dtype=np.float32)
            output = client.infer(inputs)["actions"]
            assert output.shape == (2, 8) and output.dtype == np.float32
            assert client.reset({}) == "reset successful"
        finally:
            client._ws.close()

    run_on_loopback(
        Probe(), run_client, main_camera=main_camera, wrist_camera=wrist_camera
    )


def test_reset_discards_queued_actions_between_episodes_and_connections():
    class QueuedProbe(Probe):
        def __init__(self):
            self.queue = deque()

        def reset(self):
            self.queue.clear()

        def predict_action_batch(self, env_obs, *, mode):
            if not self.queue:
                target = env_obs["states"].expand(2, 8).unsqueeze(0)
                self.queue.extend([target, target + 1])
            return self.queue.popleft(), {}

    def check_chunk(client, start, expected_offset=0):
        state = np.arange(8, dtype=np.float32) + start
        inputs = {
            **observation(),
            "observation/joint_position": state[:7],
            "observation/gripper_position": state[7:],
        }
        chunk = client.infer(inputs)["actions"]
        np.testing.assert_array_equal(chunk, np.tile(state + expected_offset, (2, 1)))

    def run_client(port):
        client = WebsocketClientPolicy("127.0.0.1", port)
        try:
            check_chunk(client, start=0)
            check_chunk(client, start=10, expected_offset=-9)
            check_chunk(client, start=10)
            with connect(f"ws://127.0.0.1:{port}") as competitor:
                with pytest.raises(ConnectionClosedError) as error:
                    competitor.recv(timeout=5)
                assert error.value.rcvd.code == CloseCode.TRY_AGAIN_LATER
            assert client.reset({"episode": 2}) == "reset successful"
            check_chunk(client, start=20)
        finally:
            client._ws.close()

        reopened = WebsocketClientPolicy("127.0.0.1", port)
        try:
            check_chunk(reopened, start=30)
        finally:
            reopened._ws.close()

    run_on_loopback(QueuedProbe(), run_client)


@pytest.mark.parametrize(
    "main_camera", ["observation/exterior_image_0_left", "observation/wrist_image_left"]
)
def test_reject_invalid_camera_mapping(main_camera):
    with pytest.raises(ValueError, match="two distinct RoboArena camera keys"):
        build_server(Probe(), image_size=4, horizon=2, port=0, main_camera=main_camera)


@pytest.mark.parametrize(
    "key,value",
    [
        ("prompt", ""),
        ("observation/wrist_image_left", np.ones((4, 4, 3))),
        ("observation/gripper_position", [np.nan]),
        ("observation/joint_position", np.zeros(6)),
    ],
)
def test_reject_invalid_observation(key, value):
    with pytest.raises(ValueError):
        ArenaPolicy(Probe(), 4, 2).infer({**observation(), key: value})


@pytest.mark.parametrize(
    "output",
    [
        torch.zeros(1, 1, 8),
        torch.zeros(1, 2, 7),
        torch.zeros(2, 2, 8),
        torch.full((1, 2, 8), torch.inf),
    ],
)
def test_bad_chunk(output, monkeypatch):
    policy = Probe()
    monkeypatch.setattr(policy, "predict_action_batch", lambda **kwargs: (output, {}))
    with pytest.raises(ValueError):
        ArenaPolicy(policy, 4, 2).infer(observation())


def test_load_registered_policy(tmp_path, monkeypatch):
    import sys

    from roboarena_hub.serve import load_policy

    monkeypatch.syspath_prepend(str(tmp_path))
    module = "arena_policy_for_test"
    (tmp_path / f"{module}.py").write_text(
        "import torch\n"
        "from rlinf.models import register_model\n"
        "def register():\n"
        "    register_model('arena_policy_for_test', lambda cfg, dtype: torch.nn.Linear(8, 8, dtype=dtype))\n"
    )
    monkeypatch.setenv("RLINF_EXT_MODULE", module)
    config = tmp_path / "model.yaml"
    config.write_text(
        "model_type: arena_policy_for_test\nprecision: fp32\nis_lora: false\nload_to_device: false\n"
    )
    try:
        for _ in range(2):
            policy = load_policy(config)
            assert not policy.training and policy.weight.dtype == torch.float32
        config.write_text("model_type: unknown_roboarena_test_policy\n")
        with pytest.raises(ValueError, match="unknown_roboarena_test_policy"):
            load_policy(config)
    finally:
        sys.modules.pop(module, None)


@pytest.mark.parametrize("bad_dtype", [torch.int64, torch.bool, torch.complex64])
def test_reject_non_float_action_tensors(monkeypatch, bad_dtype):
    policy = Probe()
    output = torch.ones((1, 2, 8), dtype=bad_dtype)
    monkeypatch.setattr(policy, "predict_action_batch", lambda **kwargs: (output, {}))
    with pytest.raises(ValueError, match="floating"):
        ArenaPolicy(policy, 4, 2).infer(observation())


def test_preserve_chunk_order(monkeypatch):
    policy = Probe()
    actions = torch.arange(16, dtype=torch.bfloat16).reshape(1, 2, 8)
    monkeypatch.setattr(policy, "predict_action_batch", lambda **kwargs: (actions, {}))
    result = ArenaPolicy(policy, 4, 2).infer(observation())["actions"]
    assert result.flags.c_contiguous and result.dtype == np.float32
    np.testing.assert_array_equal(result, np.arange(16).reshape(2, 8))
