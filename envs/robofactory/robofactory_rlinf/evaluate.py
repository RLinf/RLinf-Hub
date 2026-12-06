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

import json
import logging
from collections.abc import Callable
from pathlib import Path

import hydra
import numpy as np
from gymnasium.spaces import Box
from gymnasium.spaces.utils import flatten_space, unflatten
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


def evaluate(
    cfg: DictConfig,
    policy: Callable[[np.ndarray, Box], np.ndarray],
) -> list[dict]:
    """Evaluate a joint-action policy with RLinf's ManiSkill environment."""
    import gymnasium as gym
    from rlinf.envs import get_env_cls
    from robofactory import ASSET_DIR

    if cfg.episodes < 1 or cfg.max_episode_steps < 1:
        raise ValueError("episodes and max_episode_steps must be positive.")

    env_id = cfg.env.init_params.id
    if env_id not in gym.registry:
        raise RuntimeError(f"RoboFactory did not register the task {env_id!r}.")
    table_asset = Path(ASSET_DIR) / "scenes" / "table" / "table.glb"
    if not table_asset.is_file():
        raise FileNotFoundError(
            f"Download the RoboFactory table asset to {table_asset}."
        )
    env_cls = get_env_cls(cfg.env.env_type, cfg.env)
    env = env_cls(
        cfg=cfg.env,
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
    )
    try:
        # ManiSkill exposes one action space per Panda. The policy sees their
        # concatenation in the order defined by that Gymnasium Dict.
        action_space = env.env.action_space
        policy_space = flatten_space(action_space)
        episodes = []
        for seed in range(cfg.seed, cfg.seed + cfg.episodes):
            policy_space.seed(seed)
            # RoboFactory's scene builder samples from the global NumPy RNG.
            numpy_state = np.random.get_state()
            try:
                np.random.seed(seed)
                observations, _ = env.reset(seed=seed)
            finally:
                np.random.set_state(numpy_state)
            for _ in range(cfg.max_episode_steps):
                action = np.asarray(
                    policy(observations["states"][0].cpu().numpy(), policy_space),
                    dtype=policy_space.dtype,
                )
                if not policy_space.contains(action):
                    raise ValueError(
                        f"Policy action must have shape {policy_space.shape} and "
                        f"stay within the joint bounds; got {action.shape}."
                    )
                observations, _, terminated, truncated, info = env.step(
                    unflatten(action_space, action)
                )
                if terminated.item() or truncated.item():
                    break
            metrics = info["episode"]
            result = {
                "seed": seed,
                "steps": int(metrics["episode_len"].item()),
                "success": bool(metrics["success_once"].item()),
                "return": float(metrics["return"].item()),
            }
            episodes.append(result)
            logger.info("episode %s", json.dumps(result))
        return episodes
    finally:
        env.env.close()


def random_policy(_states: np.ndarray, action_space: Box) -> np.ndarray:
    """Sample a joint action from the seeded environment action space."""
    return action_space.sample()


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="two_robots_stack_cube"
)
def main(cfg: DictConfig) -> None:
    """Run the random-action baseline and log RLinf episode metrics."""
    results = evaluate(cfg, random_policy)
    logger.info(
        "summary %s",
        json.dumps(
            {
                "episodes": len(results),
                "success_rate": sum(row["success"] for row in results) / len(results),
                "mean_return": sum(row["return"] for row in results) / len(results),
            }
        ),
    )


if __name__ == "__main__":
    main()
