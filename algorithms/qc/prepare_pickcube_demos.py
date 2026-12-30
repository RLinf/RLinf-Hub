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

"""Replay PickCube demonstrations once and write matched h=1 and h=4 buffers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch
from hydra import compose, initialize_config_dir
from rlinf.data.schema.embodied_types import (
    EnvPart,
    EnvTransition,
    PolicyOutput,
    PolicyPart,
    Trajectory,
    TrajectoryStep,
)
from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer

if TYPE_CHECKING:
    import h5py
    from qc.env import QCManiskillEnv


def _pack_episode(
    actions: torch.Tensor,
    states: list[torch.Tensor],
    rewards: torch.Tensor,
    terminated: bool,
    truncated: bool,
    horizon: int,
    max_steps: int,
) -> Trajectory:
    steps = []
    for start in range(0, len(rewards), horizon):
        end = min(start + horizon, len(rewards))
        count = end - start
        chunk = actions.new_zeros((1, horizon, actions.shape[1]))
        proposal = actions[start : start + horizon]
        chunk[0, : len(proposal)] = proposal
        rewards_chunk = rewards.new_zeros((1, horizon))
        rewards_chunk[0, :count] = rewards[start:end]
        terminations = torch.zeros((1, horizon), dtype=torch.bool)
        truncations = torch.zeros_like(terminations)
        if end == len(rewards):
            terminations[0, -1] = terminated
            truncations[0, -1] = truncated
        mask = (torch.arange(horizon) < count).unsqueeze(0)
        steps.append(
            TrajectoryStep.from_parts(
                PolicyPart(
                    sources=[],
                    obs={"states": states[start]},
                    output=PolicyOutput(
                        forward_inputs={
                            "action": chunk.flatten(1),
                            "states": states[start],
                        }
                    ),
                ),
                EnvPart(
                    sources=[],
                    next_obs={"states": states[end]},
                    transition=EnvTransition(
                        rewards=rewards_chunk,
                        dones=terminations | truncations,
                        terminations=terminations,
                        truncations=truncations,
                        executed_mask=mask,
                    ),
                ),
                rewards=rewards_chunk,
                collect_prev_infos=False,
                collect_transitions=True,
                enable_prefix=False,
                include_final_value=False,
            )
        )
    return Trajectory.from_steps(steps, max_episode_length=max_steps)


def restore_pickcube_start(env: QCManiskillEnv, source: h5py.Group, episode: dict):
    """Restore the source episode's reset observation before the first action."""
    env.reset(seed=episode["episode_seed"], options=episode["reset_kwargs"])
    base = env.env.unwrapped
    base.set_state_dict(
        {
            name: {key: torch.from_numpy(values[:1]) for key, values in group.items()}
            for name, group in source["env_states"].items()
        }
    )
    info = base.get_info()
    # Restoring poses does not restore contact forces. PickCube resets start ungrasped.
    info["is_grasped"] = torch.zeros_like(info["is_grasped"])
    return env._wrap_obs(base.get_obs(info), infos=info)


def _replay_episode(
    env: QCManiskillEnv, source: h5py.Group, episode: dict
) -> tuple[dict[int, Trajectory], int] | None:
    actions = torch.from_numpy(source["actions"][:])
    action_space = env.env.action_space
    action_dim = action_space.shape[-1]
    if actions.ndim != 2 or actions.shape[1] != action_dim:
        raise ValueError(
            f"{source.name} must have actions of shape [steps, {action_dim}], "
            f"got {tuple(actions.shape)}"
        )
    obs = restore_pickcube_start(env, source, episode)
    states = [obs["states"].clone()]
    rewards = []
    for action in actions:
        obs, reward, terminated, truncated, info = env.step(
            action.unsqueeze(0), auto_reset=False
        )
        states.append(obs["states"].clone())
        rewards.append(reward.reshape(()).clone())
        if terminated.item() or truncated.item():
            if not (terminated.item() and info["success"].item()):
                return None
            reward_tensor = torch.stack(rewards)
            # ManiSkill clips at the normalized control boundary. Store the same
            # bounded commands that the policy can represent.
            replay_actions = actions.clamp(
                min=actions.new_tensor(action_space.low),
                max=actions.new_tensor(action_space.high),
            )
            return {
                horizon: _pack_episode(
                    replay_actions,
                    states,
                    reward_tensor,
                    terminated.item(),
                    truncated.item(),
                    horizon,
                    env.cfg.max_episode_steps,
                )
                for horizon in (1, 4)
            }, len(rewards)
    return None


def main() -> None:
    """Convert successful CPU replays into two RLinf demonstration checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="ManiSkill HDF5 with sibling JSON metadata"
    )
    parser.add_argument("output", type=Path, help="directory to create with h1 and h4")
    parser.add_argument(
        "--episodes", type=int, default=64, help="source successes to try"
    )
    args = parser.parse_args()
    if args.episodes < 1 or args.output.exists():
        parser.error("--episodes must be positive and output must be a new directory")

    import h5py
    from qc.env import QCManiskillEnv

    metadata = json.loads(args.source.with_suffix(".json").read_text(encoding="utf-8"))
    env_info = metadata["env_info"]
    if env_info["env_id"] != "PickCube-v1" or (
        env_info["env_kwargs"]["control_mode"] != "pd_ee_delta_pos"
    ):
        parser.error(
            "source must contain PickCube-v1 demonstrations with pd_ee_delta_pos"
        )
    selected = [episode for episode in metadata["episodes"] if episode["success"]][
        : args.episodes
    ]
    if not selected:
        parser.error("source metadata contains no successful episodes")
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parent / "configs"), version_base="1.1"
    ):
        cfg = compose(
            config_name="qc_maniskill",
            overrides=[
                "env.train.total_num_envs=1",
                "env.train.auto_reset=false",
                "env.train.init_params.sim_backend=cpu",
                "env.train.init_params.render_mode=null",
                "+env.train.init_params.render_backend=sapien_cpu",
            ],
        )
    env = QCManiskillEnv(cfg.env.train, 1, 0, 1, None)
    buffers = {
        h: TrajectoryReplayBuffer(sample_window_size=len(selected)) for h in (1, 4)
    }
    kept_ids = []
    primitive_steps = 0
    try:
        with h5py.File(args.source) as source:
            for episode in selected:
                episode_id = episode["episode_id"]
                replay = _replay_episode(env, source[f"traj_{episode_id}"], episode)
                if replay is None:
                    continue
                chunks, steps = replay
                for horizon, buffer in buffers.items():
                    buffer.add_trajectories([chunks[horizon]])
                kept_ids.append(episode_id)
                primitive_steps += steps
        if not kept_ids:
            raise RuntimeError(
                "None of the selected demonstrations succeeded on CPU replay"
            )

        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary) / "buffers"
            for horizon, buffer in buffers.items():
                buffer.save_checkpoint(str(staging / f"h{horizon}"))
            (staging / "manifest.json").write_text(
                json.dumps(
                    {
                        "source": args.source.name,
                        "reward_mode": cfg.env.train.init_params.reward_mode,
                        "attempted_episodes": len(selected),
                        "source_episode_ids": kept_ids,
                        "primitive_steps": primitive_steps,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            staging.rename(output)
        print(
            f"Wrote {len(kept_ids)} of {len(selected)} episodes "
            f"({primitive_steps} steps) to {output}/h1 and {output}/h4"
        )
    finally:
        env.env.close()
        for buffer in buffers.values():
            buffer.close()


if __name__ == "__main__":
    main()
