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


"""Serve a joint-position RLinf policy over RoboArena's protocol."""

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from omegaconf import OmegaConf

if TYPE_CHECKING:
    from rlinf.models.embodiment.base_policy import BasePolicy
    from roboarena.policy_server import WebsocketPolicyServer
    from websockets.asyncio.server import ServerConnection


EXTERIOR_CAMERAS = (
    ("observation/exterior_image_1_left", "observation/exterior_image_1_right"),
    ("observation/exterior_image_2_left", "observation/exterior_image_2_right"),
)
WRIST_CAMERAS = ("observation/wrist_image_left", "observation/wrist_image_right")
CAMERA_KEYS = (*EXTERIOR_CAMERAS[0], *EXTERIOR_CAMERAS[1], *WRIST_CAMERAS)


class ArenaPolicy:
    """Map two RGB cameras, seven joint positions and one gripper position."""

    def __init__(
        self,
        policy: "BasePolicy",
        image_size: int,
        horizon: int,
        *,
        main_camera: str = EXTERIOR_CAMERAS[0][0],
        wrist_camera: str = WRIST_CAMERAS[0],
    ) -> None:
        if (
            type(image_size) is not int
            or type(horizon) is not int
            or min(image_size, horizon) < 1
        ):
            raise ValueError(
                f"Expected positive integer size and horizon, got {image_size}, {horizon}"
            )
        if (
            main_camera not in CAMERA_KEYS
            or wrist_camera not in CAMERA_KEYS
            or main_camera == wrist_camera
        ):
            raise ValueError(
                "Expected two distinct RoboArena camera keys for main_camera and "
                f"wrist_camera, got {main_camera!r} and {wrist_camera!r}. "
                f"Valid keys: {', '.join(CAMERA_KEYS)}"
            )
        self.policy = policy
        self.image_size = image_size
        self.horizon = horizon
        self.main_camera = main_camera
        self.wrist_camera = wrist_camera
        # RLinf BasePolicy has no reset method. Some policies expose this hook.
        reset = getattr(policy, "reset", None)
        self.reset_policy = reset if callable(reset) else None

    def reset(self, reset_info: dict) -> None:
        """Clear the policy's episode state before acknowledging reset."""
        if self.reset_policy is not None:
            self.reset_policy()

    def infer(self, obs: dict) -> dict[str, np.ndarray]:
        """Run one evaluation step and return one contiguous float32 chunk."""

        def camera(key: str) -> torch.Tensor:
            rgb = np.asarray(obs.get(key))
            if (
                rgb.shape != (self.image_size, self.image_size, 3)
                or rgb.dtype != np.uint8
            ):
                raise ValueError(
                    f"Expected {self.image_size}x{self.image_size} RGB uint8 at {key}, got {rgb.shape}, {rgb.dtype}"
                )
            return torch.tensor(rgb).unsqueeze(0)

        def state(key: str, width: int) -> np.ndarray:
            value = np.asarray(obs.get(key))
            if value.shape != (width,) or value.dtype.kind not in "iuf":
                raise ValueError(
                    f"Expected numeric {key} with shape ({width},), got {value.shape} {value.dtype}"
                )
            return value.astype(np.float32)

        prompt = obs.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a non-empty task prompt")
        joint = state("observation/joint_position", 7)
        grip = state("observation/gripper_position", 1)
        proprio = np.concatenate([joint, grip])
        if not np.isfinite(proprio).all():
            raise ValueError("Expected finite joint and gripper positions")
        env_obs = {
            "main_images": camera(self.main_camera),
            "wrist_images": camera(self.wrist_camera),
            "states": torch.from_numpy(proprio[None]),
            "task_descriptions": [prompt],
        }
        with torch.inference_mode():
            actions, _ = self.policy.predict_action_batch(env_obs=env_obs, mode="eval")
        if isinstance(actions, torch.Tensor):
            if not actions.is_floating_point():
                raise ValueError(f"Expected floating actions, got {actions.dtype}")
            actions = actions.detach().float().cpu().numpy()
        actions = np.asarray(actions)
        if actions.shape != (1, self.horizon, 8) or actions.dtype.kind != "f":
            raise ValueError(
                f"Expected floating actions [1, {self.horizon}, 8], got {actions.shape}, {actions.dtype}"
            )
        chunk = np.ascontiguousarray(actions[0], dtype=np.float32)
        if not np.isfinite(chunk).all():
            raise ValueError("Expected finite joint-position actions")
        return {"actions": chunk}


def build_server(
    policy: "BasePolicy",
    *,
    image_size: int,
    horizon: int,
    port: int,
    main_camera: str = EXTERIOR_CAMERAS[0][0],
    wrist_camera: str = WRIST_CAMERAS[0],
) -> "WebsocketPolicyServer":
    """Build a loopback server with camera metadata matching the selected inputs."""
    from roboarena.policy_server import PolicyServerConfig, WebsocketPolicyServer
    from websockets.frames import CloseCode

    adapter = ArenaPolicy(
        policy,
        image_size,
        horizon,
        main_camera=main_camera,
        wrist_camera=wrist_camera,
    )
    selected = {main_camera, wrist_camera}
    config = PolicyServerConfig(
        image_resolution=(image_size, image_size),
        needs_wrist_camera=bool(selected.intersection(WRIST_CAMERAS)),
        n_external_cameras=max(
            (
                count
                for count, pair in enumerate(EXTERIOR_CAMERAS, start=1)
                if selected.intersection(pair)
            ),
            default=0,
        ),
        needs_stereo_camera=any(key.endswith("_right") for key in selected),
        needs_session_id=False,
        action_space="joint_position",
    )
    if adapter.reset_policy is None:
        return WebsocketPolicyServer(adapter, config, host="127.0.0.1", port=port)

    class SingleClientPolicyServer(WebsocketPolicyServer):
        _client_active = False

        async def _handler(self, websocket: "ServerConnection") -> None:
            if self._client_active:
                await websocket.close(
                    CloseCode.TRY_AGAIN_LATER, "Stateful policy already has a client"
                )
                return
            self._client_active = True
            try:
                adapter.reset({})
                await super()._handler(websocket)
            finally:
                self._client_active = False

    return SingleClientPolicyServer(adapter, config, host="127.0.0.1", port=port)


def load_policy(path: Path) -> "BasePolicy":
    """Register user extensions before resolving the standalone model config."""
    from rlinf.models import get_model
    from rlinf.utils.ext_module import load_user_extension_module

    load_user_extension_module()
    cfg = OmegaConf.load(path)
    model = get_model(cfg)
    if model is None:
        raise ValueError(f"Unknown RLinf model type {cfg.model_type!r}")
    model.eval()
    return model


def main() -> None:
    """Load a compatible RLinf model fragment and start the local evaluation server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model",
        type=Path,
        help="Standalone RLinf model YAML for a joint-position policy",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/server.yaml",
    )
    args = parser.parse_args()
    model = load_policy(args.model)
    server = build_server(
        model, **OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
