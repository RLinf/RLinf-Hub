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

"""The remote backend against a localhost fake server: request, roll-forward, retries."""

from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import requests
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_http_server import FakeHTTPServer, parse_multipart
from rlinf.envs.sim.world_model import registry
from wm_remote import backend as remote
from wm_remote.backend import RemoteWorldModelBackend, VideosSyncAdapter
from wm_remote.client import post_multipart

# mp4 is lossy, so uniform gray levels are compared within this tolerance.
_GRAY_ATOL = 4.0
_SERVED = [15 * t + 10 for t in range(13)]


class _ConstantRewardModel(torch.nn.Module):
    def predict_rew(self, frames):
        return torch.zeros(frames.shape[0], device=frames.device)


class _ConstantScorerBackend:
    """Stands in for a local backend whose scorer ``remote.reward_backend`` borrows."""

    @staticmethod
    def load_reward_model(cfg):
        return _ConstantRewardModel()

    def reward_instructions(self, env):
        return None


class _HalfActionBridge:
    def __init__(self, **kwargs):
        pass

    def __call__(self, joint14):
        return np.asarray(joint14, dtype=np.float32) * 0.5


def _remote_cfg(url, chunk=8, max_retries=1, adapter="videos_sync"):
    return OmegaConf.create(
        {
            "chunk": chunk,
            "condition_frame_length": 5,
            "num_frames": 5 + chunk,
            "image_size": [64, 64],
            "retain_action": True,
            "remote": {
                "adapter": adapter,
                "server_urls": [url],
                "model": "bwm",
                "prompt": "",
                "num_inference_steps": 4,
                "fps": 24,
                "request_timeout_s": 30,
                "warmup_timeout_s": 30,
                "max_retries": max_retries,
                "retry_backoff_s": 0.0,
            },
        }
    )


def _gray_mp4(levels):
    import imageio.v2 as imageio

    buf = io.BytesIO()
    writer = imageio.get_writer(buf, format="mp4", fps=24, quality=8)
    for level in levels:
        writer.append_data(np.full((64, 64, 3), level, dtype=np.uint8))
    writer.close()
    return buf.getvalue()


def _gray_levels(mp4: bytes) -> np.ndarray:
    import imageio.v3 as iio

    frames = iio.imread(io.BytesIO(mp4), extension=".mp4", plugin="FFMPEG")
    return np.asarray(frames, dtype=np.float32).mean(axis=(1, 2, 3))


def _open_sample_session(backend):
    window = [torch.full((3, 1, 64, 64), 40 * k / 255 * 2 - 1) for k in range(5)]
    history = torch.stack([torch.full((7,), 0.1 * i) for i in range(5)])
    backend.open_session([0], [window], history[None], seeds=[7])


def _chunk(length):
    return torch.stack([torch.full((7,), 1.0 + j) for j in range(length)])[None]


def _sent_actions(request) -> np.ndarray:
    fields, _ = parse_multipart(request["content_type"], request["body"])
    return np.array(json.loads(fields["extra_params"])["action"])


def test_multipart_retry_resends_the_same_parts():
    fields = {"model": "bwm", "num_frames": 13}
    files = {"input_reference": ("history.mp4", bytes(range(256)) * 4, "video/mp4")}
    responses = [(503, "text/plain", b"busy"), (200, "video/mp4", b"ok")]
    with FakeHTTPServer(responses) as server:
        out = post_multipart(
            server.url + "/v1/videos/sync", fields, files, timeout_s=30, max_retries=1
        )

    assert out == b"ok"
    first, second = (
        parse_multipart(r["content_type"], r["body"]) for r in server.requests
    )
    assert first == second
    assert first[0] == {"model": "bwm", "num_frames": "13"}
    assert first[1]["input_reference"] == files["input_reference"]


def test_remote_backend_sends_the_sample_request_and_rolls_forward():
    with FakeHTTPServer([(200, "video/mp4", _gray_mp4(_SERVED))]) as server:
        backend = RemoteWorldModelBackend(_remote_cfg(server.url), torch.device("cpu"))
        _open_sample_session(backend)
        frames = backend.generate([0], _chunk(8))

    (request,) = server.requests
    assert request["path"] == "/v1/videos/sync"
    fields, files = parse_multipart(request["content_type"], request["body"])
    assert {k: fields[k] for k in ("num_frames", "seed", "size", "fps", "model")} == {
        "num_frames": "13",
        "seed": "7",
        "size": "64x64",
        "fps": "24",
        "model": "bwm",
    }
    assert fields["guidance_scale"] == "1.0"
    action = np.array(json.loads(fields["extra_params"])["action"])
    assert action.shape == (13, 7)
    np.testing.assert_allclose(action[:5, 0], [0.0, 0.1, 0.2, 0.3, 0.4], atol=1e-6)
    np.testing.assert_allclose(action[5:, 0], np.arange(1, 9))
    filename, content, content_type = files["input_reference"]
    assert (filename, content_type) == ("history.mp4", "video/mp4")
    np.testing.assert_allclose(
        _gray_levels(content), [0, 40, 80, 120, 160], atol=_GRAY_ATOL
    )

    assert frames.shape == (1, 3, 8, 64, 64)
    got = ((frames[0].mean(dim=(0, 2, 3)) + 1) / 2 * 255).numpy()
    np.testing.assert_allclose(got, _SERVED[5:], atol=_GRAY_ATOL)
    session = backend._sessions[0]
    window = [frame.astype(np.float32).mean() for frame in session["frames"]]
    np.testing.assert_allclose(window, [0, *_SERVED[9:]], atol=_GRAY_ATOL)
    assert session["actions"][0].eq(0.0).all()
    np.testing.assert_allclose(session["actions"][1:, 0], [5, 6, 7, 8])
    assert session["step_id"] == 1


def test_remote_backend_pads_actions_to_the_latent_grid():
    with FakeHTTPServer([(200, "video/mp4", _gray_mp4(_SERVED))]) as server:
        backend = RemoteWorldModelBackend(
            _remote_cfg(server.url, chunk=6), torch.device("cpu")
        )
        _open_sample_session(backend)
        frames = backend.generate([0], _chunk(6))

    (request,) = server.requests
    fields, _ = parse_multipart(request["content_type"], request["body"])
    assert fields["num_frames"] == "13"
    action = _sent_actions(request)
    assert action.shape == (13, 7)
    np.testing.assert_allclose(action[11:], np.full((2, 7), 6.0))
    # The frames of the two padded actions are not part of the chunk.
    got = ((frames[0].mean(dim=(0, 2, 3)) + 1) / 2 * 255).numpy()
    np.testing.assert_allclose(got, _SERVED[5:11], atol=_GRAY_ATOL)


def test_a_chunk_shorter_than_the_window_keeps_the_real_history_frames():
    served = _gray_mp4([15 * t + 10 for t in range(9)])
    with FakeHTTPServer([(200, "video/mp4", served)]) as server:
        backend = RemoteWorldModelBackend(
            _remote_cfg(server.url, chunk=2), torch.device("cpu")
        )
        _open_sample_session(backend)
        backend.generate([0], _chunk(2))

    window = [
        frame.astype(np.float32).mean() for frame in backend._sessions[0]["frames"]
    ]
    np.testing.assert_allclose(window, [0, 120, 160, 85, 100], atol=_GRAY_ATOL)


def test_remote_backend_retry_resends_the_same_step_once():
    responses = [(503, "text/plain", b"busy"), (200, "video/mp4", _gray_mp4(_SERVED))]
    with FakeHTTPServer(responses) as server:
        backend = RemoteWorldModelBackend(_remote_cfg(server.url), torch.device("cpu"))
        _open_sample_session(backend)
        backend.generate([0], _chunk(8))

    first, second = (
        parse_multipart(r["content_type"], r["body"]) for r in server.requests
    )
    assert first == second
    assert backend._sessions[0]["step_id"] == 1


def test_remote_backend_exhausted_retries_leave_the_session_unchanged():
    with FakeHTTPServer([(503, "text/plain", b"busy")]) as server:
        backend = RemoteWorldModelBackend(_remote_cfg(server.url), torch.device("cpu"))
        _open_sample_session(backend)
        before = backend._sessions[0]
        frames = [f.copy() for f in before["frames"]]
        actions = before["actions"].clone()
        with pytest.raises(RuntimeError, match="503"):
            backend.generate([0], _chunk(8))

    assert len(server.requests) == 2
    after = backend._sessions[0]
    assert all(
        np.array_equal(a, b) for a, b in zip(after["frames"], frames, strict=True)
    )
    assert torch.equal(after["actions"], actions)
    assert after["step_id"] == 0


def test_a_failed_slot_leaves_every_session_of_the_batch_unchanged():
    responses = [(200, "video/mp4", _gray_mp4(_SERVED)), (503, "text/plain", b"busy")]
    with FakeHTTPServer(responses) as server:
        backend = RemoteWorldModelBackend(_remote_cfg(server.url), torch.device("cpu"))
        window = [torch.zeros(3, 1, 64, 64)] * 5
        history = torch.zeros(2, 5, 7)
        backend.open_session([0, 1], [window, window], history, seeds=[7, 7])
        with pytest.raises(RuntimeError, match="503"):
            backend.generate([0, 1], torch.cat([_chunk(8), _chunk(8)]))

    assert [backend._sessions[i]["step_id"] for i in (0, 1)] == [0, 0]


@pytest.mark.parametrize(
    "num_frames, history_rows, match",
    [(4, 5, "5 initial frames"), (5, 4, "action history of 5 rows")],
)
def test_open_session_rejects_a_window_off_condition_frame_length(
    num_frames, history_rows, match
):
    backend = RemoteWorldModelBackend(
        _remote_cfg("http://127.0.0.1:1"), torch.device("cpu")
    )
    window = [torch.zeros(3, 1, 64, 64)] * num_frames
    with pytest.raises(ValueError, match=match):
        backend.open_session([0], [window], torch.zeros(1, history_rows, 7), seeds=[7])


def test_remote_backend_rejects_an_unregistered_adapter():
    cfg = _remote_cfg("http://127.0.0.1:1", adapter="nope")
    with pytest.raises(ValueError, match=r"available: \['videos_sync'\]"):
        RemoteWorldModelBackend(cfg, torch.device("cpu"))


@pytest.mark.parametrize("rank, expected", [(None, "http://a"), ("3", "http://b")])
def test_each_worker_picks_the_server_at_its_rank(monkeypatch, rank, expected):
    if rank is None:
        monkeypatch.delenv("RANK", raising=False)
    else:
        monkeypatch.setenv("RANK", rank)
    cfg = _remote_cfg("unused")
    cfg.remote.server_urls = ["http://a", "http://b"]

    assert RemoteWorldModelBackend(cfg, torch.device("cpu")).server_url == expected


@pytest.mark.parametrize(
    "urls",
    [
        None,
        5,
        [],
        ["http://wm-0:8091", ""],
        ["http://wm-0:8091", "/"],
        ["http://"],
        ["wm-0:8091"],
        "http://wm-0",
        {"0": "http://wm-0"},
    ],
)
def test_server_urls_must_be_a_non_empty_list_of_urls(urls):
    cfg = _remote_cfg("unused")
    cfg.remote.server_urls = urls

    with pytest.raises(ValueError, match=r"remote\.server_urls"):
        RemoteWorldModelBackend(cfg, torch.device("cpu"))


def test_server_url_is_stripped(monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    cfg = _remote_cfg(" http://wm-0:8091/ ")

    backend = RemoteWorldModelBackend(cfg, torch.device("cpu"))
    assert backend.server_url == "http://wm-0:8091"


@pytest.mark.parametrize("model", [None, "", "  "])
def test_remote_model_must_be_set(model):
    cfg = _remote_cfg("http://127.0.0.1:1")
    cfg.remote.model = model

    with pytest.raises(ValueError, match=r"remote\.model"):
        RemoteWorldModelBackend(cfg, torch.device("cpu"))


@pytest.mark.parametrize(
    "key, value, error, match",
    [
        ("retain_action", False, NotImplementedError, "retain_action=False"),
        ("condition_frame_length", 1, ValueError, "condition_frame_length >= 2"),
        ("chunk", 0, ValueError, "chunk >= 1"),
    ],
)
def test_window_settings_a_served_step_cannot_follow_are_rejected(
    key, value, error, match
):
    cfg = _remote_cfg("http://127.0.0.1:1")
    cfg[key] = value
    cfg.num_frames = cfg.condition_frame_length + cfg.chunk

    with pytest.raises(error, match=match):
        RemoteWorldModelBackend(cfg, torch.device("cpu"))


def test_num_frames_and_inference_steps_default_to_the_env_config():
    cfg = _remote_cfg("http://127.0.0.1:1")
    cfg.pop("num_frames")
    cfg.remote.pop("num_inference_steps")
    cfg.num_inference_steps = 7
    with FakeHTTPServer([(200, "video/mp4", _gray_mp4(_SERVED))]) as server:
        cfg.remote.server_urls = [server.url]
        backend = RemoteWorldModelBackend(cfg, torch.device("cpu"))
        _open_sample_session(backend)
        backend.generate([0], _chunk(8))

    assert backend.num_frames == 13
    fields, _ = parse_multipart(
        server.requests[0]["content_type"], server.requests[0]["body"]
    )
    assert fields["num_inference_steps"] == "7"


def test_a_truncated_served_video_is_rejected():
    with FakeHTTPServer([(200, "video/mp4", _gray_mp4(_SERVED[:9]))]) as server:
        backend = RemoteWorldModelBackend(_remote_cfg(server.url), torch.device("cpu"))
        _open_sample_session(backend)
        with pytest.raises(RuntimeError, match=r"Expected served mp4 shaped \[>=13"):
            backend.generate([0], _chunk(8))

    assert backend._sessions[0]["step_id"] == 0


@pytest.mark.parametrize("actions", [_chunk(9), _chunk(8)[0]])
def test_actions_must_be_one_chunk_per_env(actions):
    backend = RemoteWorldModelBackend(
        _remote_cfg("http://127.0.0.1:1"), torch.device("cpu")
    )
    _open_sample_session(backend)

    with pytest.raises(
        ValueError, match=r"Expected actions shaped \[1, 8, action_dim\]"
    ):
        backend.generate([0], actions)


def test_exhausted_connection_retries_keep_the_cause():
    with pytest.raises(RuntimeError, match="after 1 attempt") as info:
        post_multipart("http://127.0.0.1:1/v1/videos/sync", {}, {}, timeout_s=5)

    assert isinstance(info.value.__cause__, requests.ConnectionError)


def test_the_builtin_adapter_resolves_without_an_import_time_registration():
    assert "videos_sync" not in remote._WM_ADAPTER_REGISTRY
    assert remote.get_wm_adapter_cls("videos_sync") is VideosSyncAdapter
    with pytest.raises(ValueError, match="already registered"):
        remote.register_wm_adapter("videos_sync", lambda: VideosSyncAdapter)


def _bridged_remote_backend(monkeypatch, url):
    monkeypatch.setattr(remote, "RobotwinActionBridge", _HalfActionBridge)
    cfg = _remote_cfg(url)
    cfg.rest_action = [2.0] * 7
    cfg.action_bridge = {
        "urdf_path": "",
        "srdf_path": "",
        "stat_path": "",
        "robot_pose": [0.0] * 7,
    }
    return RemoteWorldModelBackend(cfg, torch.device("cpu"))


def test_remote_backend_bridges_actions_and_fills_history_with_the_rest_pose(
    monkeypatch,
):
    with FakeHTTPServer([(200, "video/mp4", _gray_mp4(_SERVED))]) as server:
        backend = _bridged_remote_backend(monkeypatch, server.url)
        _open_sample_session(backend)
        backend.generate([0], _chunk(8))

    action = _sent_actions(server.requests[0])
    assert action.shape == (13, 7)
    # The joint-space init_actions are ignored; the history is the bridged rest pose.
    np.testing.assert_allclose(action[:5], np.full((5, 7), 1.0))
    np.testing.assert_allclose(action[5:, 0], 0.5 * np.arange(1, 9))


def test_remote_backend_keeps_the_bridged_history_across_steps(monkeypatch):
    responses = [(200, "video/mp4", _gray_mp4(_SERVED))] * 2
    with FakeHTTPServer(responses) as server:
        backend = _bridged_remote_backend(monkeypatch, server.url)
        _open_sample_session(backend)
        backend.generate([0], _chunk(8))
        backend.generate([0], _chunk(8) + 10)

    second = _sent_actions(server.requests[1])
    np.testing.assert_allclose(second[0], np.full(7, 1.0))
    np.testing.assert_allclose(second[1:5, 0], 0.5 * np.array([5, 6, 7, 8]))
    np.testing.assert_allclose(second[5:, 0], 0.5 * np.arange(11, 19))


def test_remote_backend_borrows_the_scorer_of_the_named_backend(monkeypatch):
    monkeypatch.setitem(registry._REGISTRY, "unit_test_scorer", _ConstantScorerBackend)
    cfg = _remote_cfg("http://127.0.0.1:1")
    cfg.remote.reward_backend = "unit_test_scorer"

    assert isinstance(
        RemoteWorldModelBackend.load_reward_model(cfg), _ConstantRewardModel
    )
    backend = RemoteWorldModelBackend(cfg, torch.device("cpu"))
    assert backend.reward_instructions(object()) is None


def test_remote_backend_rejects_an_unregistered_reward_backend():
    cfg = _remote_cfg("http://127.0.0.1:1")
    cfg.remote.reward_backend = "nope"
    with pytest.raises(KeyError, match="'nope' is not registered"):
        RemoteWorldModelBackend.load_reward_model(cfg)


def test_remote_backend_rejects_itself_as_the_reward_backend(monkeypatch):
    monkeypatch.setitem(registry._REGISTRY, "remote", RemoteWorldModelBackend)
    cfg = _remote_cfg("http://127.0.0.1:1")
    cfg.remote.reward_backend = "remote"
    with pytest.raises(ValueError, match=r"remote\.reward_backend"):
        RemoteWorldModelBackend.load_reward_model(cfg)


def _served_env_cfg(data_dir, url) -> dict:
    """A world-model env on the remote backend: chunk 2 after a 5-frame window."""
    frame = {
        "image": np.zeros((64, 64, 3), dtype=np.uint8),
        "task": "adjust the bottle",
        "delta_action": np.zeros(14, dtype=np.float32),
    }
    for episode in range(2):
        np.save(Path(data_dir) / f"episode_{episode}.npy", np.array([frame, frame]))
    return {
        "env_type": "world_model",
        "backend": "remote",
        "wm_env_type": "robotwin",
        "seed": 0,
        "auto_reset": True,
        "ignore_terminations": True,
        "max_episode_steps": 4,
        "chunk": 2,
        "action_dim": 14,
        "reward_coef": 1.0,
        "initial_image_path": str(data_dir),
        "enable_kir": False,
        "use_fixed_reset_state_ids": True,
        "group_size": 1,
        "video_cfg": {"save_video": False},
        "condition_frame_length": 5,
        "num_frames": 7,
        "image_size": [64, 64],
        "remote": {
            "adapter": "videos_sync",
            "server_urls": [url],
            "model": "bwm",
            "request_timeout_s": 30,
            "warmup_timeout_s": 30,
            "max_retries": 0,
            "reward_backend": "unit_test_scorer",
        },
    }


def test_ext_module_registers_the_backend_and_the_env_steps_against_the_server(
    tmp_path, monkeypatch
):
    from rlinf.envs.sim.world_model.env import WorldModelEnv
    from rlinf.scheduler.cluster.utils import load_user_extension_module

    monkeypatch.delitem(registry._REGISTRY, "remote", raising=False)
    monkeypatch.setitem(registry._REGISTRY, "unit_test_scorer", _ConstantScorerBackend)
    monkeypatch.setenv("RLINF_EXT_MODULE", "wm_remote")
    load_user_extension_module()
    assert registry.get_backend("remote") is RemoteWorldModelBackend

    # 7 frames lie off the 4n+1 grid, so the adapter asks for 9.
    served = _gray_mp4([15 * t + 10 for t in range(9)])
    with FakeHTTPServer([(200, "video/mp4", served)]) as server:
        cfg = OmegaConf.create(_served_env_cfg(tmp_path, server.url))
        env = WorldModelEnv(cfg, num_envs=1, seed_offset=0, total_num_processes=1)
        env.reset()
        env.chunk_step(torch.zeros(1, 2, 14))

    assert [r["path"] for r in server.requests] == ["/v1/videos/sync"]


def _readme_launch_overrides(readme: Path) -> list[str]:
    """The Hydra overrides of the README's launch command, placeholders filled in."""
    text = readme.read_text(encoding="utf-8")
    block = re.search(
        r'python "\$EMBODIED_PATH/train_embodied_agent\.py" \\\n(.*?)\n```',
        text,
        re.DOTALL,
    ).group(1)
    overrides = []
    for line in block.splitlines():
        arg = line.strip().rstrip("\\").strip().strip('"')
        if arg.startswith(("--config-path", "--config-name")):
            continue
        arg = arg.replace("$PWD/envs/world_model_remote", str(readme.parent))
        overrides.append(arg.replace("<served_model_id>", "bwm"))
    return overrides


@pytest.mark.parametrize("readme", ["README.md", "README.zh-CN.md"])
def test_the_readme_launch_command_composes_on_the_rlinf_bwm_recipe(
    readme, monkeypatch
):
    import rlinf
    from hydra import compose, initialize_config_dir

    embodied = Path(rlinf.__file__).resolve().parents[1] / "examples" / "embodiment"
    monkeypatch.setenv("EMBODIED_PATH", str(embodied))
    monkeypatch.setattr(remote, "RobotwinActionBridge", _HalfActionBridge)
    overrides = _readme_launch_overrides(Path(__file__).resolve().parents[1] / readme)
    assert len(overrides) == 13
    with initialize_config_dir(config_dir=str(embodied / "config"), version_base="1.1"):
        cfg = compose(
            config_name="bwm_robotwin_adjust_bottle_ppo_openpi_pi05",
            overrides=overrides,
        )

    for key, value in (o.split("=", 1) for o in overrides):
        if not key.startswith(("hydra.", "+")) and not value.startswith("["):
            assert OmegaConf.select(cfg, key, throw_on_missing=True) == value, key
    train = cfg.env.train
    assert list(train.remote.server_urls) == ["http://127.0.0.1:8010"]
    assert (train.backend, train.remote.reward_backend) == ("remote", "bwm")
    backend = RemoteWorldModelBackend(train, torch.device("cpu"))
    assert (backend.chunk, backend.condition_frame_length, backend.num_frames) == (
        50,
        9,
        59,
    )
    assert backend.image_size == (480, 640)
    assert backend._adapter.num_inference_steps == 50
    assert backend._adapter.prompt == "adjust the bottle"
    assert backend._rest_history.shape == (9, 14)
