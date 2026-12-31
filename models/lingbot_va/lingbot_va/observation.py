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

"""LIBERO observation conversion for LingBot-VA.

RLinf's ``LiberoEnv`` rotates both camera images by 180 degrees. The
LingBot-VA LIBERO client only flips them vertically, so the adapter restores
the horizontal axis before the images reach the native runtime. Per-step
observations used for KV-cache replay come from the raw robosuite dicts and
are only flipped vertically, matching the LingBot-VA client loop.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

AGENT_VIEW_KEY = "observation.images.agentview_rgb"
WRIST_VIEW_KEY = "observation.images.eye_in_hand_rgb"


def _to_numpy(value: Any, source: str, env_idx: int) -> np.ndarray:
    if value is None:
        raise ValueError(
            f"LingBot-VA requires {source!r} in the observation, but it is None."
        )
    if isinstance(value, torch.Tensor):
        value = value[env_idx].detach().cpu().numpy()
    else:
        value = np.asarray(value[env_idx])
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError(
            f"Expected {source}[{env_idx}] to be an HWC RGB image, got shape "
            f"{tuple(value.shape)}."
        )
    if value.dtype != np.uint8:
        raise ValueError(
            f"Expected {source}[{env_idx}] to be uint8, got {value.dtype}."
        )
    return value


def format_env_observation(
    env_obs: dict[str, Any], env_idx: int, prompt: str
) -> dict[str, np.ndarray]:
    """Convert one batched RLinf LiberoEnv observation to native camera inputs.

    Args:
        env_obs: Batched observation returned by RLinf's ``LiberoEnv``. It
            carries ``main_images`` and ``wrist_images`` rotated by 180 degrees.
        env_idx: Batch element to convert.
        prompt: Task instruction used to reset the native server.

    Returns:
        Camera dict keyed by the LingBot-VA LIBERO observation names.
    """
    if not prompt:
        raise ValueError("LingBot-VA requires a non-empty task prompt.")
    agentview = _to_numpy(env_obs.get("main_images"), "main_images", env_idx)
    eye_in_hand = _to_numpy(env_obs.get("wrist_images"), "wrist_images", env_idx)
    return {
        AGENT_VIEW_KEY: np.ascontiguousarray(agentview[:, ::-1, :]),
        WRIST_VIEW_KEY: np.ascontiguousarray(eye_in_hand[:, ::-1, :]),
    }


def format_raw_step_observation(raw_obs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Convert one raw robosuite step observation to native camera inputs.

    ``raw_obs`` is the dict exposed by RLinf's ``LiberoEnv.current_raw_obs``.
    Robosuite renders the images upside down, so only the vertical axis is
    flipped, exactly like the LingBot-VA LIBERO client.

    Args:
        raw_obs: Raw robosuite observation with the two LIBERO camera keys.

    Returns:
        Camera dict keyed by the LingBot-VA LIBERO observation names.
    """
    agentview = raw_obs.get("agentview_image")
    eye_in_hand = raw_obs.get("robot0_eye_in_hand_image")
    if agentview is None or eye_in_hand is None:
        raise ValueError(
            "LingBot-VA raw LIBERO observations require 'agentview_image' and "
            "'robot0_eye_in_hand_image', got keys "
            f"{sorted(str(key) for key in raw_obs)}."
        )
    return {
        AGENT_VIEW_KEY: np.ascontiguousarray(np.asarray(agentview)[::-1]),
        WRIST_VIEW_KEY: np.ascontiguousarray(np.asarray(eye_in_hand)[::-1]),
    }
