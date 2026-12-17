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

import numpy as np
import torch
from PIL import Image
from rlinf.models.embodiment.base_policy import BasePolicy
from torch import nn
from torch.nn.functional import pad


def build_vitra(cfg, dtype=None):
    if (cfg.num_action_chunks, cfg.action_dim) != (16, 102):
        raise ValueError("VITRA requires num_action_chunks=16 and action_dim=102")
    from transformers import (
        PaliGemmaConfig,
        PaliGemmaForConditionalGeneration,
        PaliGemmaProcessor,
    )
    from vitra.models.vla import VITRA_Paligemma
    from vitra.utils.data_utils import load_normalizer, resize_short_side_to_target

    if dtype not in (None, torch.float32):
        raise ValueError("Use precision=fp32 for VITRA with upstream autocast")
    config = json.loads(Path(cfg.config_file).read_text())
    dims = (
        config["state_encoder"]["state_dim"],
        config["action_model"]["action_dim"],
        config["fwd_pred_next_n"],
    )
    if (
        config["vla_name"] != "VITRA_Paligemma"
        or dims != (212, 192, 16)
        or config["loss_type"] != "human"
    ):
        raise ValueError("Expected the VITRA-VLA-3B human pretraining configuration")
    normalizer = load_normalizer({"statistics_path": cfg.statistics})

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
    def __init__(self, policy, normalizer, resize):
        super().__init__()
        self.policy = policy
        self.normalizer = normalizer
        self.resize = resize

    def default_forward(self, **kwargs):
        raise NotImplementedError("VITRA only supports predict_action_batch")

    forward = default_forward

    @torch.inference_mode()
    def predict_action_batch(
        self,
        env_obs,
        mode="eval",
        calculate_logprobs=False,
        calculate_values=False,
        **kwargs,
    ):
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
        fov = torch.as_tensor(env_obs["fov"], dtype=torch.float32).cpu()
        prompts = env_obs["task_descriptions"]
        if (
            images.ndim != 4
            or images.shape[-1] != 3
            or images.dtype != torch.uint8
            or not len(images)
        ):
            raise ValueError("Expected nonempty uint8 RGB main_images [B,H,W,3]")
        batch = len(images)
        if (
            states.shape != (batch, 122)
            or hands.shape != (batch, 2)
            or fov.shape != (batch, 2)
        ):
            raise ValueError("Expected states [B,122], hand_mask [B,2], fov [B,2]")
        if hands.dtype != torch.bool or not hands.any(dim=1).all():
            raise ValueError("Each boolean hand_mask must select at least one hand")
        if not states.isfinite().all() or not ((fov > 0) & (fov < torch.pi)).all():
            raise ValueError(
                "Expected finite states and FOV angles in radians between zero and pi"
            )
        if (
            isinstance(prompts, str)
            or len(prompts) != batch
            or not all(isinstance(p, str) for p in prompts)
        ):
            raise ValueError("Expected one task description per image")

        actions = []
        for i, prompt in enumerate(prompts):
            # Normalize both 61-D MANO states before dropping each hand's ten shape coefficients.
            normalized = self.normalizer.normalize_state(states[i].numpy())
            pose = (
                torch.as_tensor(normalized, dtype=torch.float32)
                .reshape(2, 61)[:, :51]
                .reshape(1, 102)
            )
            active = hands[i : i + 1].repeat_interleave(51, dim=1)
            image = self.resize(Image.fromarray(images[i].numpy()), target=224)
            prediction = self.policy.predict_action(
                image=np.asarray(image),
                instruction=prompt,
                current_state=pad(pose * active, (0, 110)),
                current_state_mask=pad(active, (0, 110)),
                action_mask_torch=pad(active, (0, 90)).unsqueeze(1).expand(-1, 16, -1),
                fov=fov[i : i + 1],
                sample_times=1,
                num_ddim_steps=10,
                cfg_scale=5.0,
            )
            if prediction.shape != (1, 16, 192) or not np.isfinite(prediction).all():
                raise ValueError("Invalid VITRA prediction")
            raw = self.normalizer.unnormalize_action(prediction[0, :, :102])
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
