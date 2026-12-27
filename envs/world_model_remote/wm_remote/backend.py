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

"""World-model backend that advances frames on a model served over HTTP.

The env-facing verbs are fixed (``open_session`` / ``generate`` / ``close_session``). The
request body is owned by an adapter looked up by ``remote.adapter`` (see
:func:`register_wm_adapter`). Each env worker talks to
``remote.server_urls[RANK % len(server_urls)]``, the rule RLinf's SGLang embodied worker
uses; ``RANK`` is the worker's rank in its group, which RLinf sets in every worker.

A full-sequence diffusion world model keeps no history across calls, so the condition window
stays on this side and rides along with every request. That also makes a retry free: the
window only advances after a response arrives, so re-sending a step cannot double-advance the
trajectory.
"""

from __future__ import annotations

import io
import json
import os
from collections.abc import Callable, Sequence
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import torch
from rlinf.envs.sim.world_model.backend import FrameQueue
from rlinf.envs.sim.world_model.backend.robotwin_action_bridge import (
    RobotwinActionBridge,
)
from rlinf.envs.sim.world_model.registry import get_backend

from .client import post_multipart

BACKEND_NAME = "remote"

_WM_ADAPTER_REGISTRY: dict[str, Callable[[], type]] = {}
_BUILTIN_ADAPTERS: dict[str, Callable[[], type]] = {
    "videos_sync": lambda: VideosSyncAdapter,
}


def register_wm_adapter(name: str, builder: Callable[[], type], force: bool = False):
    """Register a lazy world-model adapter builder for ``remote.adapter``.

    ``builder`` is a zero-arg callable returning the adapter class; keep heavy imports
    inside it. An adapter is built as ``cls(cfg, remote_cfg)`` and provides ``path``,
    ``build_request(cond_frames, actions, seed) -> (fields, files, state)`` and
    ``parse_response(resp_bytes, state) -> [T, H, W, 3] uint8``, one frame per action row.
    """
    if not name:
        raise ValueError(f"Expected a non-empty adapter name, got {name!r}.")
    key = name.lower()
    if not force and (key in _WM_ADAPTER_REGISTRY or key in _BUILTIN_ADAPTERS):
        raise ValueError(
            f"world model adapter `{key}` is already registered. "
            "Set force=True to override it."
        )
    _WM_ADAPTER_REGISTRY[key] = builder


def get_wm_adapter_cls(name: str) -> type:
    """Return the world-model adapter class registered for ``name``."""
    key = str(name).lower()
    builder = _WM_ADAPTER_REGISTRY.get(key) or _BUILTIN_ADAPTERS.get(key)
    if builder is None:
        raise ValueError(
            f"unknown world model adapter {name!r}; "
            f"available: {sorted(set(_WM_ADAPTER_REGISTRY) | set(_BUILTIN_ADAPTERS))}"
        )
    return builder()


def _is_http_url(url: object) -> bool:
    if not isinstance(url, str):
        return False
    parts = urlsplit(url.strip())
    return parts.scheme in ("http", "https") and bool(parts.netloc)


def select_server_url(urls: Sequence[str]) -> str:
    """Pick this worker's server: ``urls[RANK % len(urls)]``, rank 0 outside RLinf."""
    if (
        not isinstance(urls, Sequence)
        or isinstance(urls, (str, bytes))
        or not urls
        or not all(_is_http_url(url) for url in urls)
    ):
        raise ValueError(
            "Expected remote.server_urls to be a non-empty list of http(s) URLs, "
            f"got {urls!r}."
        )
    url = urls[int(os.environ.get("RANK", "0")) % len(urls)]
    return url.strip().rstrip("/")


class RemoteWorldModelBackend:
    """Advances frames on a served world model.

    The benchmark's conventions stay on this side, as they do for the local backends: with
    ``action_bridge`` set, actions and the rest-pose history are converted the way RLinf's
    ``BwmBackend`` converts them, and ``remote.reward_backend`` names the local backend
    whose scorer to use.

    Args:
        cfg: The env config. Generation geometry comes from the usual keys; everything about
            the served model lives under ``remote``.
        device: Where returned frames land.
    """

    # The served model conditions on the frames it is sent, not on KIR keyframes.
    supports_kir = False

    def __init__(self, cfg, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.chunk = cfg.chunk
        self.condition_frame_length = cfg.condition_frame_length
        self.num_frames = cfg.get(
            "num_frames", self.condition_frame_length + self.chunk
        )
        self.image_size = tuple(cfg.image_size)
        if self.chunk < 1:
            raise ValueError(f"Expected chunk >= 1, got {self.chunk}")
        # Frame 0 of the window stays fixed and the rest roll forward with each step.
        if self.condition_frame_length < 2:
            raise ValueError(
                "Expected condition_frame_length >= 2, got "
                f"{self.condition_frame_length}"
            )
        if not cfg.get("retain_action", True):
            raise NotImplementedError(
                "retain_action=False is not supported by the remote backend: each "
                "request sends one action per frame of the condition window and chunk."
            )
        if self.num_frames != self.condition_frame_length + self.chunk:
            raise ValueError(
                f"num_frames must be condition_frame_length + chunk; got {self.num_frames} != "
                f"{self.condition_frame_length} + {self.chunk}"
            )

        self.remote_cfg = cfg.remote
        self.server_url = select_server_url(self.remote_cfg.get("server_urls"))
        self.request_timeout_s = self.remote_cfg.get("request_timeout_s", 300)
        self.warmup_timeout_s = self.remote_cfg.get("warmup_timeout_s", 1800)
        self.max_retries = self.remote_cfg.get("max_retries", 2)
        self.retry_backoff_s = self.remote_cfg.get("retry_backoff_s", 1.0)
        adapter_cls = get_wm_adapter_cls(self.remote_cfg.get("adapter", "videos_sync"))
        self._adapter = adapter_cls(self.cfg, self.remote_cfg)
        self._warm = False
        self._sessions: dict[int, dict[str, Any]] = {}

        self._bridge = None
        self._rest_history = None
        bridge = cfg.get("action_bridge", None)
        if bridge is not None:
            self._bridge = RobotwinActionBridge(
                urdf_path=bridge.urdf_path,
                srdf_path=bridge.srdf_path,
                stat_path=bridge.stat_path,
                robot_pose=bridge.robot_pose,
            )
            rest = self._bridge(np.asarray(cfg.rest_action, dtype=np.float32))
            self._rest_history = torch.from_numpy(rest)[None].repeat(
                self.condition_frame_length, 1
            )

    @staticmethod
    def _scorer_backend(cfg) -> type:
        name = cfg.remote.reward_backend
        backend = get_backend(name)
        if backend is RemoteWorldModelBackend:
            raise ValueError(
                "Expected remote.reward_backend to name a local backend with a scorer, "
                f"e.g. 'bwm', got {name!r}"
            )
        return backend

    @staticmethod
    def load_reward_model(cfg):
        """The scorer runs here, not on the server: the one of ``remote.reward_backend``."""
        return RemoteWorldModelBackend._scorer_backend(cfg).load_reward_model(cfg)

    def reward_instructions(self, env) -> list[str] | None:
        return self._scorer_backend(self.cfg).reward_instructions(self, env)

    @staticmethod
    def _to_uint8(frame: torch.Tensor) -> np.ndarray:
        """``[C, 1, H, W]`` in ``[-1, 1]`` to ``[H, W, C]`` uint8."""
        img = np.transpose(frame[:, 0].detach().cpu().numpy(), (1, 2, 0))
        return ((img + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    def open_session(
        self,
        env_ids: Sequence[int],
        init_frames: FrameQueue,
        init_actions: torch.Tensor,
        seeds: Sequence[int],
    ) -> None:
        cfl = self.condition_frame_length
        for row, (env_id, seed) in enumerate(zip(env_ids, seeds, strict=True)):
            if len(init_frames[row]) != cfl:
                raise ValueError(
                    f"Expected {cfl} initial frames for env {int(env_id)}, "
                    f"got {len(init_frames[row])}"
                )
            if self._rest_history is not None:
                # init_actions are joint-space; a zero pose is mid-workspace after the bridge.
                history = self._rest_history.clone()
            else:
                history = init_actions[row].detach().cpu().clone()
                if history.ndim != 2 or history.shape[0] != cfl:
                    raise ValueError(
                        f"Expected an initial action history of {cfl} rows for env "
                        f"{int(env_id)}, got shape {list(history.shape)}"
                    )
            self._sessions[int(env_id)] = {
                "seed": int(seed),
                "frames": [self._to_uint8(f) for f in init_frames[row]],
                "actions": history,
                "step_id": 0,
            }

    def close_session(self, env_ids: Sequence[int]) -> None:
        for env_id in env_ids:
            self._sessions.pop(int(env_id), None)

    def _window_actions(
        self, env_ids: Sequence[int], actions: torch.Tensor
    ) -> torch.Tensor:
        """Prepend each session's action history to its chunk. Does not mutate the history."""
        history = torch.stack(
            [self._sessions[int(i)]["actions"] for i in env_ids], dim=0
        ).to(dtype=actions.dtype)
        return torch.cat([history, actions], dim=1)

    def _roll_forward(
        self, env_id: int, windowed: torch.Tensor, frames: np.ndarray
    ) -> None:
        """Advance a session's window and action history. Only called after a success."""
        session = self._sessions[int(env_id)]
        keep = self.condition_frame_length - 1
        # With chunk < keep, window positions the chunk did not reach keep their real frames,
        # not the server's re-decoding of them.
        window = session["frames"][1:] + list(frames[-self.chunk :])
        session["frames"][1:] = window[-keep:]
        tail = windowed[-keep:, :]
        session["actions"][1 : self.condition_frame_length] = tail.to(
            dtype=session["actions"].dtype
        )
        session["step_id"] += 1

    def _step(self, session: dict[str, Any], actions: np.ndarray) -> np.ndarray:
        fields, files, state = self._adapter.build_request(
            np.stack(session["frames"]), actions, session["seed"]
        )
        # The first request may be building kernels server-side, so it gets the long timeout.
        resp = post_multipart(
            self.server_url + self._adapter.path,
            fields,
            files,
            timeout_s=self.request_timeout_s if self._warm else self.warmup_timeout_s,
            max_retries=self.max_retries,
            retry_backoff_s=self.retry_backoff_s,
        )
        self._warm = True
        return self._adapter.parse_response(resp, state)

    def generate(
        self,
        env_ids: Sequence[int],
        actions: torch.Tensor,
    ) -> torch.Tensor:
        missing = [int(i) for i in env_ids if int(i) not in self._sessions]
        if missing:
            raise RuntimeError(
                f"generate called for env slots without a session: {missing}"
            )
        if isinstance(actions, np.ndarray):
            actions = torch.from_numpy(actions)
        actions = actions.detach().cpu().float()
        if actions.ndim != 3 or tuple(actions.shape[:2]) != (len(env_ids), self.chunk):
            raise ValueError(
                f"Expected actions shaped [{len(env_ids)}, {self.chunk}, action_dim], "
                f"got {list(actions.shape)}"
            )
        if self._bridge is not None:
            actions = torch.from_numpy(self._bridge(actions.numpy())).float()

        windowed = self._window_actions(env_ids, actions)

        # One request per slot: a generation endpoint carries one trajectory's step, and the
        # engine serialises them anyway (max_num_seqs=1). Batching across slots is a server
        # concern, not something the client can fake.
        served = []
        for row, env_id in enumerate(env_ids):
            session = self._sessions[int(env_id)]
            frames = self._step(session, windowed[row].numpy())
            expected = (windowed.shape[1], *self.image_size, 3)
            if frames.shape != expected:
                raise RuntimeError(
                    f"Expected served frames shaped {list(expected)} for env "
                    f"{int(env_id)}, got {list(frames.shape)}"
                )
            served.append(frames)

        # No session advances until every slot has its frames, so a failed batch is re-sent whole.
        videos = []
        for row, (env_id, frames) in enumerate(zip(env_ids, served, strict=True)):
            self._roll_forward(env_id, windowed[row], frames)
            video = frames[-self.chunk :].astype(np.float32) / 255.0 * 2.0 - 1.0
            video = torch.from_numpy(video).permute(0, 3, 1, 2)  # [T, 3, H, W]
            videos.append(video.transpose(0, 1))  # [3, T, H, W]

        return torch.stack(videos, dim=0).to(self.device)

    def offload(self) -> None:
        """No-op: the weights live in the serving process, not this one."""

    def onload(self) -> None:
        """No-op: see :meth:`offload`."""


class VideosSyncAdapter:
    """A step as ``POST /v1/videos/sync``, vLLM-Omni's one-shot generation endpoint.

    The condition window rides as an mp4 in ``input_reference`` and the actions in
    ``extra_params``, which the server merges into the sampling params.
    """

    path = "/v1/videos/sync"

    def __init__(self, cfg, remote_cfg):
        model = remote_cfg.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(
                f"Expected remote.model to be the served model id, got {model!r}"
            )
        self.model = model.strip()
        self.num_inference_steps = remote_cfg.get(
            "num_inference_steps", cfg.get("num_inference_steps", 50)
        )
        self.fps = remote_cfg.get("fps", 24)
        self.prompt = remote_cfg.get("prompt", "")
        self.image_size = tuple(cfg.image_size)

    def build_request(
        self, cond_frames: np.ndarray, actions: np.ndarray, seed: int
    ) -> tuple[dict[str, Any], dict[str, tuple[str, bytes, str]], int]:
        import imageio.v2 as imageio

        # The latent grid is 4n+1 pixel frames. A window off that grid is truncated server-side
        # without an error, so round up and carry the last action across the padding.
        length = actions.shape[0]
        num_frames = 1 + ((length - 1 + 3) // 4) * 4
        if length < num_frames:
            pad = np.repeat(actions[-1:], num_frames - length, axis=0)
            actions = np.concatenate([actions, pad], axis=0)

        history = io.BytesIO()
        with imageio.get_writer(
            history, format="mp4", fps=self.fps, quality=8
        ) as writer:
            for frame in cond_frames:
                writer.append_data(frame)

        h, w = self.image_size
        fields = {
            "model": self.model,
            "prompt": self.prompt,
            "size": f"{w}x{h}",
            "num_frames": num_frames,
            "fps": self.fps,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": 1.0,
            "extra_params": json.dumps(
                {"action": [[float(x) for x in row] for row in actions]}
            ),
            "seed": seed,
        }
        files = {"input_reference": ("history.mp4", history.getvalue(), "video/mp4")}
        return fields, files, length

    def parse_response(self, resp: bytes, state: int) -> np.ndarray:
        """mp4 bytes to ``[T, H, W, 3]`` uint8, dropping the frames of padded actions."""
        import imageio.v3 as iio

        frames = np.asarray(
            iio.imread(io.BytesIO(resp), extension=".mp4", plugin="FFMPEG")
        )
        if frames.ndim != 4 or frames.shape[0] < state or frames.shape[3] != 3:
            raise RuntimeError(
                f"Expected served mp4 shaped [>={state}, H, W, 3], got {list(frames.shape)}"
            )
        return frames[:state]
