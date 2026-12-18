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

"""Run the two pinned Microsoft VITRA examples on one CUDA device."""

import hashlib
import io
import os
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageOps
from rlinf.config import SupportedModel
from rlinf.models import get_model
from rlinf.scheduler import Worker
from rlinf.scheduler.cluster import load_user_extension_module
from scipy.spatial.transform import Rotation

EXAMPLES = [
    (
        "0001",
        "left",
        "Left: Put the trash into the garbage. Right: None.",
        "a9f0baa6bfb26cd11387dce88722742eb730b42cc4472b6609a0cfc5ba4dc427",
    ),
    (
        "0002",
        "right",
        "Left hand: None. Right hand: Pick up the picture of Michael Jackson.",
        "6f9253382116ceb070d5aea37492d418f1ee1757d986cd0d24a86307f1cb30b1",
    ),
]


def observation(name, side, prompt, digest):
    data = Path(f"examples/{name}.npy").read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected example file. Refusing to load pickled data")
    sample = np.load(io.BytesIO(data), allow_pickle=True).item()
    hand = sample[side][0]
    mask = np.array([side == "left", side == "right"])
    state = np.zeros((2, 61))
    state[mask] = np.concatenate(
        [
            hand["transl"],
            Rotation.from_matrix(hand["global_orient"]).as_euler("xyz"),
            Rotation.from_matrix(hand["hand_pose"]).as_euler("xyz").flatten(),
            hand["beta"],
        ]
    )
    with Image.open(f"examples/{name}.jpg") as source:
        # Upstream computes camera angles from the dimensions before EXIF rotation.
        width, height = source.size
        image = ImageOps.exif_transpose(source).convert("RGB")
    fx = np.deg2rad(float(sample["fov_x"]))
    fy = 2 * np.arctan(height / width * np.tan(fx / 2))
    return {
        "main_images": np.array(image)[None],
        "states": state.reshape(1, 122),
        "hand_mask": mask[None],
        "fov": [[fx, fy]],
        "task_descriptions": [prompt],
    }


def validate_actions(actions, active):
    """Reject malformed predictions even under python -O."""
    if not isinstance(actions, torch.Tensor):
        raise TypeError(f"Expected a tensor, got {type(actions).__name__}")
    if (
        actions.shape != (1, 16, 102)
        or actions.dtype != torch.float32
        or actions.device.type != "cpu"
    ):
        raise RuntimeError(
            f"Expected CPU float32 [1,16,102], got {actions.shape}, {actions.dtype}, {actions.device}"
        )
    y = actions.numpy()
    if not np.isfinite(y).all():
        raise RuntimeError("Non-finite VITRA actions")
    if y[..., ~active].any() or not y[..., active].any():
        raise RuntimeError("Unexpected active or inactive hand output")
    return y


def main() -> None:
    """Run the pinned examples from the directory containing the assets."""
    if "rlinf_vitra" not in [
        m.strip() for m in os.getenv("RLINF_EXT_MODULE", "").split(",")
    ]:
        raise RuntimeError("Set RLINF_EXT_MODULE=rlinf_vitra")
    load_user_extension_module()
    try:
        SupportedModel.get("vitra")
    except NotImplementedError as exc:
        raise RuntimeError(
            "VITRA registration failed. Check PYTHONPATH and RLINF_EXT_MODULE"
        ) from exc
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/vitra.yaml")
    if Worker.torch_device_type != "cuda" or not Worker.torch_platform.is_available():
        raise RuntimeError("The upstream VITRA implementation requires CUDA")
    platform = Worker.torch_platform
    print(torch.__version__, platform.get_device_name())
    model = get_model(cfg)
    if model is None:
        raise RuntimeError(
            "get_model returned None for vitra. Check extension registration"
        )
    model.eval()
    if next(model.parameters()).device.type != Worker.torch_device_type:
        raise RuntimeError("RLinf did not place the policy on the worker device")
    print("Loaded", type(model).__name__)
    for example in EXAMPLES:
        obs = observation(*example)
        torch.manual_seed(42)
        platform.synchronize()
        start = time.perf_counter()
        actions, _ = model.predict_action_batch(obs)
        elapsed = time.perf_counter() - start
        active = np.repeat(obs["hand_mask"][0], 51)
        y = validate_actions(actions, active)
        np.save(f"{example[0]}_actions.npy", y)
        print(
            example[:2],
            y.shape,
            "active RMS",
            np.sqrt(np.mean(y[..., active] ** 2)),
            "seconds",
            elapsed,
        )
    print("Peak CUDA allocated bytes", platform.max_memory_allocated())


if __name__ == "__main__":
    main()
