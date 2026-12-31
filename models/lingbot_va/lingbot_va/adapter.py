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

"""LingBot-VA evaluation adapter for RLinf.

The adapter keeps the per-episode protocol state that the native LingBot-VA
LIBERO client uses: reset once per episode, generate an action chunk, execute
it, record the key-frame observations of every executed chunk, and replay
those frames into the native KV cache before the next chunk.

The first chunk of an episode skips its leading video frame because the
native model conditions that frame on the initial observation. Later chunks
execute all frames. LIBERO uses seven action channels, four frames per chunk
and four controls per frame, so the first chunk yields 12 controls and every
later chunk yields 16.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from torch import nn

from .backend import NativeLingbotVABackend
from .observation import format_env_observation, format_raw_step_observation
from .state import LingbotVAEpisodeState


def select_executable_actions(
    raw_action: np.ndarray, *, first_chunk: bool
) -> np.ndarray:
    """Convert a native action chunk into LIBERO controls in execution order.

    Args:
        raw_action: Native chunk with shape (action_dim, frames, controls_per_frame).
        first_chunk: When True the leading frame is skipped; the native model
            predicts it from the initial observation and it is never executed.

    Returns:
        Float32 controls with shape (num_controls, action_dim).
    """
    action = np.asarray(raw_action)
    if action.ndim != 3:
        raise ValueError(
            f"Expected a native action chunk with 3 dims, got shape {action.shape}."
        )
    selected = action[:, 1:, :] if first_chunk else action
    return np.ascontiguousarray(
        np.transpose(selected, (1, 2, 0)).reshape(-1, action.shape[0]),
        dtype=np.float32,
    )


class LingbotVAActionModel(nn.Module, BasePolicy):
    """Evaluation-only RLinf policy that drives the native LingBot-VA runtime."""

    # The evaluation driver records every executed chunk's observations so the
    # native KV cache can be advanced before the next inference call.
    enable_kv_cache_replay = True

    def __init__(self, cfg: Any, torch_dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.config = cfg
        self.torch_dtype = torch_dtype
        self.action_dim = int(cfg.get("action_dim", 7))
        self.action_per_frame = int(cfg.get("action_per_frame", 4))
        self.frame_chunk_size = int(cfg.get("frame_chunk_size", 4))
        num_action_chunks = cfg.get("num_action_chunks", None)
        self.num_action_chunks = (
            None if num_action_chunks is None else int(num_action_chunks)
        )
        lingbotva = cfg.get("lingbotva", None)
        reset_seed = None if lingbotva is None else lingbotva.get("reset_seed", None)
        self.reset_seed = None if reset_seed is None else int(reset_seed)
        if self.action_dim <= 0 or self.action_per_frame <= 0:
            raise ValueError(
                "LingBot-VA requires positive action_dim and action_per_frame, got "
                f"{self.action_dim} and {self.action_per_frame}."
            )
        if self.frame_chunk_size <= 0:
            raise ValueError(
                f"LingBot-VA requires a positive frame_chunk_size, got "
                f"{self.frame_chunk_size}."
            )
        self._backend: NativeLingbotVABackend | None = None
        self._episode_states: dict[int, LingbotVAEpisodeState] = {}

    # ------------------------------------------------------------------
    # RLinf policy interface
    # ------------------------------------------------------------------

    def forward(
        self, forward_type: ForwardType = ForwardType.DEFAULT, **kwargs: Any
    ) -> Any:
        del forward_type, kwargs
        raise NotImplementedError(
            "The LingBot-VA Hub adapter supports evaluation through "
            "predict_action_batch only; SFT and RL replay are not implemented."
        )

    def default_forward(self, **kwargs: Any) -> Any:
        del kwargs
        raise NotImplementedError(
            "The LingBot-VA Hub adapter has no default_forward; call "
            "predict_action_batch in evaluation mode."
        )

    def _ensure_backend(self) -> NativeLingbotVABackend:
        if self._backend is None:
            self._backend = NativeLingbotVABackend.from_config(self.config)
        return self._backend

    def _episode_state(self, env_idx: int) -> LingbotVAEpisodeState:
        if env_idx not in self._episode_states:
            self._episode_states[env_idx] = LingbotVAEpisodeState()
        return self._episode_states[env_idx]

    @staticmethod
    def _get_prompt(env_obs: dict[str, Any], env_idx: int) -> str:
        prompts = env_obs.get("task_descriptions")
        if prompts is None:
            raise ValueError(
                "LingBot-VA requires task_descriptions in the environment observation."
            )
        if isinstance(prompts, str):
            return prompts
        return str(prompts[env_idx])

    def reset_episode(self, env_idx: int, prompt: str | None = None) -> None:
        """Forget cached episode state so the next call is a first chunk."""
        self._episode_state(env_idx).reset(prompt or "")

    def record_chunk_observations(
        self,
        env_idx: int,
        chunk_obs_list: list[dict[str, Any]],
        prev_model_action: np.ndarray,
    ) -> None:
        """Queue the executed chunk's key frames for the native KV cache.

        Args:
            env_idx: Environment index of the finished chunk.
            chunk_obs_list: Raw robosuite observation dict per executed control
                step, taken after each environment step.
            prev_model_action: Full native action chunk that produced those
                controls, shape (action_dim, frames, controls_per_frame).
        """
        state = self._episode_state(env_idx)
        if state.prompt is None:
            raise RuntimeError(
                "record_chunk_observations was called before the episode was "
                "started by predict_action_batch."
            )
        if state.pending_kv is not None:
            raise RuntimeError(
                "The previous chunk's observations were not consumed by "
                "predict_action_batch."
            )
        if not chunk_obs_list:
            raise ValueError(
                "record_chunk_observations requires at least one executed step "
                "observation."
            )
        # Key-frame period: one frame per action_per_frame // 4 controls, which
        # is every control for LIBERO (action_per_frame == 4) and matches the
        # native LIBERO client.
        period = max(1, self.action_per_frame // 4)
        key_frames = [
            format_raw_step_observation(raw_obs)
            for step_idx, raw_obs in enumerate(chunk_obs_list)
            if (step_idx + 1) % period == 0
        ]
        action = np.ascontiguousarray(np.asarray(prev_model_action, dtype=np.float32))
        state.pending_kv = (key_frames, action)

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: str = "eval",
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Generate the next executable action chunk for one LIBERO environment.

        Args:
            env_obs: Batched observation from RLinf's LiberoEnv.
            mode: Only 'eval' is supported.

        Returns:
            Tuple of controls with shape (1, steps, action_dim) as CPU float32
            and a result dict carrying forward_inputs.
        """
        del kwargs
        if mode != "eval":
            raise NotImplementedError(
                f"LingBot-VA Hub adapter only supports mode='eval', got {mode!r}."
            )
        states = env_obs.get("states")
        if states is None:
            raise ValueError(
                "LingBot-VA requires batched states in the environment observation."
            )
        batch_size = int(states.shape[0])
        if batch_size != 1:
            raise ValueError(
                "The native LingBot-VA server holds one KV cache, so the adapter "
                f"serves one environment per process; got batch size {batch_size}."
            )

        prompt = self._get_prompt(env_obs, 0)
        state = self._episode_state(0)
        if state.prompt != prompt:
            state.reset(prompt)
        obs = format_env_observation(env_obs, 0, prompt)
        backend = self._ensure_backend()

        if state.first_chunk:
            backend.reset(prompt, seed=self.reset_seed)
            state.first_obs = obs
        else:
            if state.first_obs is None:
                raise RuntimeError(
                    "LingBot-VA episode state has no first observation; call "
                    "reset_episode before starting a new episode."
                )
            if state.pending_kv is None:
                raise RuntimeError(
                    "predict_action_batch needs the previous chunk's observations: "
                    "call record_chunk_observations after executing a chunk and "
                    "reset_episode when the episode ends."
                )
            frames, prev_action = state.pending_kv
            backend.kv_update(frames, prev_action)
            state.pending_kv = None

        raw_action = backend.action_generation(state.first_obs, prompt)
        expected_shape = (
            self.action_dim,
            self.frame_chunk_size,
            self.action_per_frame,
        )
        if tuple(raw_action.shape) != expected_shape:
            raise RuntimeError(
                f"Native LingBot-VA returned an action chunk with shape "
                f"{tuple(raw_action.shape)}; expected {expected_shape}."
            )
        first_chunk = state.first_chunk
        executable = select_executable_actions(raw_action, first_chunk=first_chunk)
        if self.num_action_chunks is not None:
            executable = executable[: self.num_action_chunks]

        state.first_chunk = False
        state.prev_model_action = np.ascontiguousarray(
            np.asarray(raw_action, dtype=np.float32)
        )
        action_tensor = torch.from_numpy(executable).unsqueeze(0)
        return action_tensor, {
            "prev_logprobs": None,
            "prev_values": None,
            "forward_inputs": {"action": action_tensor},
        }

    def close(self) -> None:
        """Stop the native worker process."""
        if self._backend is not None:
            self._backend.close()
            self._backend = None


def build_lingbotva(
    cfg: Any, torch_dtype: torch.dtype | None = None
) -> LingbotVAActionModel:
    """Build the RLinf-Hub LingBot-VA evaluation policy."""
    return LingbotVAActionModel(cfg, torch_dtype)
