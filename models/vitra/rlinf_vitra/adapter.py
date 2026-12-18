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

"""Inference for the VITRA-VLA-3B human pretraining checkpoint."""

import json
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image
from rlinf.config import torch_dtype_from_precision
from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from torch import nn
from torch.nn.functional import pad

__all__ = ["VitraPolicy", "build_vitra"]

STEPS = 16
HAND_STATE = 61
HAND_ACTION = 51
STATE_DIM = 2 * HAND_STATE
ACTION_DIM = 2 * HAND_ACTION
PADDED_STATE = 212
PADDED_ACTION = 192
DDIM_STEPS = 10
GUIDANCE_SCALE = 5.0


def _validate_stats(normalizer):
    for name, size in (("state", STATE_DIM), ("action", ACTION_DIM)):
        for suffix in ("mean", "std"):
            field = f"{name}_{suffix}"
            shape = getattr(normalizer, field).shape
            if shape != (size,):
                raise ValueError(f"Expected {field} shape ({size},), got {shape}")


def build_vitra(cfg: DictConfig, dtype: torch.dtype | None = None) -> "VitraPolicy":
    """Load a full FP32 VITRA checkpoint for human hand inference."""
    if (cfg.num_action_chunks, cfg.action_dim) != (STEPS, ACTION_DIM):
        raise ValueError(
            f"VITRA requires num_action_chunks={STEPS} and action_dim={ACTION_DIM}, got {cfg.num_action_chunks}, {cfg.action_dim}"
        )
    precision = cfg.get("precision")
    if dtype not in (None, torch.float32) or (
        precision is not None and torch_dtype_from_precision(precision) != torch.float32
    ):
        raise ValueError(
            f"VITRA requires precision=fp32, got precision={precision}, dtype={dtype}"
        )
    config = json.loads(Path(cfg.config_file).read_text())
    dims = (
        config["state_encoder"]["state_dim"],
        config["action_model"]["action_dim"],
        config["fwd_pred_next_n"],
    )
    if (
        config["vla_name"] != "VITRA_Paligemma"
        or dims != (PADDED_STATE, PADDED_ACTION, STEPS)
        or config["loss_type"] != "human"
    ):
        raise ValueError(
            f"Expected VITRA_Paligemma human configuration, got {config['vla_name']}, {config['loss_type']}, dimensions {dims}"
        )
    action_type = config["train_dataset"].get("action_type", "angle")
    if action_type != "angle":
        raise ValueError(f"Expected action_type=angle, got {action_type}")

    from transformers import (
        PaliGemmaConfig,
        PaliGemmaForConditionalGeneration,
        PaliGemmaProcessor,
    )
    from vitra.models.vla import VITRA_Paligemma
    from vitra.utils.data_utils import load_normalizer, resize_short_side_to_target

    normalizer = load_normalizer({"statistics_path": cfg.statistics})

    _validate_stats(normalizer)

    class FullCheckpointPolicy(VITRA_Paligemma):
        def _init_backbone(self):
            # Strict loading below restores the backbone too. Only fetch its metadata.
            self.processor = PaliGemmaProcessor.from_pretrained(cfg.backbone)
            backbone = PaliGemmaForConditionalGeneration(
                PaliGemmaConfig.from_pretrained(cfg.backbone)
            )
            return self.processor.tokenizer, backbone

    policy = FullCheckpointPolicy(
        configs=config,
        train_setup_configs=config["train_setup"],
        act_model_configs=config["action_model"],
        fwd_pred_next_n=config["fwd_pred_next_n"],
        repeated_diffusion_steps=config.get("repeated_diffusion_steps", 8),
        use_state=config["use_state"],
        use_fov=config.get("use_fov", True),
    )
    weights = torch.load(
        cfg.checkpoint, map_location="cpu", mmap=True, weights_only=True
    )
    policy.load_state_dict(weights, strict=True)
    return VitraPolicy(policy, normalizer, resize_short_side_to_target).eval()


class VitraPolicy(nn.Module, BasePolicy):
    """Expose the upstream hand predictor through the RLinf evaluation interface."""

    def __init__(self, policy, normalizer, resize):
        super().__init__()
        self.policy = policy
        self.normalizer = normalizer
        self.resize = resize

    def forward(
        self, forward_type: ForwardType = ForwardType.DEFAULT, **kwargs: Any
    ) -> NoReturn:
        """Reject unsupported forward modes, including positional requests."""
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        raise NotImplementedError(f"VITRA does not support {forward_type}")

    def default_forward(self, **kwargs: Any) -> NoReturn:
        """Reject training through the default forward path."""
        raise NotImplementedError("VITRA only supports predict_action_batch")

    @torch.inference_mode()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: str | None = "eval",
        calculate_logprobs: bool = False,
        calculate_values: bool = False,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run one sample per observation, ignoring RLinf text sampling options."""
        if (
            mode not in (None, "eval")
            or calculate_logprobs
            or calculate_values
            or kwargs.get("noise") is not None
        ):
            raise NotImplementedError(
                "Only evaluation without log probabilities or values is supported"
            )
        images = torch.as_tensor(env_obs["main_images"]).cpu()
        states = torch.as_tensor(env_obs["states"]).cpu()
        hands = torch.as_tensor(env_obs["hand_mask"]).cpu()
        fov = torch.as_tensor(env_obs["fov"]).cpu()
        for key, tensor in (("states", states), ("fov", fov)):
            if tensor.dtype == torch.bool or tensor.is_complex():
                raise ValueError(f"Expected real numeric {key}, got {tensor.dtype}")
        # Preserve the upstream examples' float64 values through normalization.
        if states.dtype != torch.float64:
            states = states.float()
        fov = fov.float()
        prompts = env_obs["task_descriptions"]
        if (
            images.ndim != 4
            or images.shape[-1] != 3
            or images.dtype != torch.uint8
            or 0 in images.shape
        ):
            raise ValueError(
                f"Expected nonempty uint8 RGB main_images [B,H,W,3], got {images.shape}, {images.dtype}"
            )
        batch = len(images)
        if (
            states.shape != (batch, STATE_DIM)
            or hands.shape != (batch, 2)
            or fov.shape != (batch, 2)
        ):
            raise ValueError(
                f"Expected states [B,{STATE_DIM}], hand_mask [B,2], fov [B,2], got {states.shape}, {hands.shape}, {fov.shape}"
            )
        if hands.dtype != torch.bool or not hands.any(dim=1).all():
            raise ValueError(
                f"Expected boolean hand_mask with at least one hand per row, got {hands.dtype}, empty rows={(~hands.bool().any(dim=1)).sum().item()}"
            )
        if not states.isfinite().all() or not ((fov > 0) & (fov < torch.pi)).all():
            raise ValueError(
                f"Expected finite states and FOV in (0, pi), nonfinite states={(~states.isfinite()).sum().item()}, FOV range={fov.amin().item()}..{fov.amax().item()}"
            )
        if (
            isinstance(prompts, str)
            or not hasattr(prompts, "__len__")
            or len(prompts) != batch
            or not all(isinstance(p, str) for p in prompts)
        ):
            raise ValueError(
                f"Expected {batch} task descriptions, got {type(prompts).__name__} with {len(prompts) if hasattr(prompts, '__len__') else 'unknown'} entries"
            )

        actions = []
        for i, prompt in enumerate(prompts):
            # Normalize both 61-D MANO states before dropping each hand's ten shape coefficients.
            normalized = self.normalizer.normalize_state(states[i].numpy())
            pose = (
                torch.as_tensor(normalized, dtype=torch.float32)
                .reshape(2, HAND_STATE)[:, :HAND_ACTION]
                .reshape(1, ACTION_DIM)
            )
            active = hands[i : i + 1].repeat_interleave(HAND_ACTION, dim=1)
            image = self.resize(Image.fromarray(images[i].numpy()), target=224)
            prediction = self.policy.predict_action(
                image=np.asarray(image),
                instruction=prompt,
                current_state=pad(pose * active, (0, PADDED_STATE - ACTION_DIM)),
                current_state_mask=pad(active, (0, PADDED_STATE - ACTION_DIM)),
                action_mask_torch=pad(active, (0, PADDED_ACTION - ACTION_DIM))
                .unsqueeze(1)
                .expand(-1, STEPS, -1),
                fov=fov[i : i + 1],
                sample_times=1,
                num_ddim_steps=DDIM_STEPS,
                cfg_scale=GUIDANCE_SCALE,
            )
            if (
                prediction.shape != (1, STEPS, PADDED_ACTION)
                or not np.isfinite(prediction).all()
            ):
                raise ValueError(
                    f"Invalid VITRA prediction, shape={prediction.shape}, finite={np.isfinite(prediction).all()}"
                )
            raw = self.normalizer.unnormalize_action(prediction[0, :, :ACTION_DIM])
            # Undo the statistics offset for inactive hands.
            actions.append(
                torch.as_tensor(raw, dtype=torch.float32).masked_fill(~active, 0)
            )
        result = torch.stack(actions)
        return result, {
            "prev_logprobs": None,
            "prev_values": None,
            "forward_inputs": {"action": result.flatten(1)},
        }
