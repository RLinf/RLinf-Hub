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

"""Compare FPO and Gaussian PPO on four CPU HalfCheetah worlds in one process."""

import argparse
import json
from collections import defaultdict
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from rlinf.algorithms.registry import calculate_adv_and_returns, policy_loss
from rlinf.models import get_model

from rlinf_fpo import register

NUM_ENVS = 4
ROLLOUT_STEPS = 32
NUM_ROLLOUTS = 3
EVAL_STEPS = 1000
EVAL_RESET_IDS = np.arange(10000, 10000 + NUM_ENVS)
MODEL_SEED = 1234
ENV_SEED = 42
UPDATE_EPOCHS = 2
MINIBATCH_SIZE = 64


@torch.no_grad()
def _evaluate(model, env, algorithm, updates):
    model.eval()
    obs, _ = env.reset(reset_state_ids=EVAL_RESET_IDS)
    returns = torch.zeros(NUM_ENVS, dtype=torch.float64)
    for step in range(1, EVAL_STEPS + 1):
        actions, _ = model.predict_action_batch(
            obs, mode="eval", do_sample=False, temperature=0.0
        )
        observations, rewards, terminated, truncated, _ = env.chunk_step(actions)
        if terminated.any() or (truncated != (step == EVAL_STEPS)).any():
            raise RuntimeError(
                f"Expected all evaluation episodes to end at {EVAL_STEPS}, got a different boundary at step {step}."
            )
        returns += rewards[:, 0].double()
        obs = observations[-1]
    mean_return = returns.mean().item()
    print(
        f"{algorithm.upper()}  updates={updates:2d}  mean_return={mean_return:.6f}",
        flush=True,
    )
    return {
        "updates": updates,
        "mean_return": mean_return,
        "episode_returns": returns.tolist(),
    }


@torch.no_grad()
def _collect_rollout(model, env, rollout):
    model.eval()
    torch.manual_seed(MODEL_SEED + rollout)
    start = rollout * NUM_ENVS
    obs, _ = env.reset(reset_state_ids=np.arange(start, start + NUM_ENVS))
    forward_inputs = defaultdict(list)
    old_scores, values, rewards = [], [], []
    dones = [torch.zeros(NUM_ENVS, 1, dtype=torch.bool)]
    for _ in range(ROLLOUT_STEPS):
        actions, info = model.predict_action_batch(
            obs, mode="train", do_sample=True, temperature=1.0
        )
        for key, tensor in info["forward_inputs"].items():
            forward_inputs[key].append(tensor)
        old_scores.append(info["prev_logprobs"])
        values.append(info["prev_values"])
        observations, reward, terminated, truncated, _ = env.chunk_step(actions)
        rewards.append(reward)
        dones.append(terminated | truncated)
        obs = observations[-1]
    values.append(model.value_head(obs["states"]).float())
    trajectory_values = torch.stack(values)
    trajectory_dones = torch.stack(dones)
    if trajectory_dones.any():
        raise RuntimeError(
            "Expected the 32-step training rollout to finish before the episode limit."
        )
    targets = calculate_adv_and_returns(
        task_type="embodied",
        adv_type="gae",
        reward_type="chunk_level",
        rewards=torch.stack(rewards),
        dones=trajectory_dones,
        values=trajectory_values,
        normalize_advantages=True,
        gamma=0.99,
        gae_lambda=0.95,
    )
    batch = {
        "old_logprobs": torch.cat(old_scores),
        "prev_values": trajectory_values[:-1].reshape(-1, 1),
        "advantages": targets["advantages"].reshape(-1, 1),
        "returns": targets["returns"].reshape(-1, 1),
    }
    return {key: torch.cat(tensors) for key, tensors in forward_inputs.items()}, batch


def _update(model, optimizer, algorithm, rollout, forward_inputs, batch):
    model.train()
    updates = []
    for epoch in range(UPDATE_EPOCHS):
        generator = torch.Generator().manual_seed(
            MODEL_SEED + rollout * UPDATE_EPOCHS + epoch
        )
        order = torch.randperm(NUM_ENVS * ROLLOUT_STEPS, generator=generator)
        for indices in order.split(MINIBATCH_SIZE):
            prediction = model(
                forward_inputs={
                    key: value[indices] for key, value in forward_inputs.items()
                },
                compute_logprobs=True,
                compute_entropy=False,
                compute_values=True,
            )
            loss, _ = policy_loss(
                task_type="embodied",
                loss_type="fpo" if algorithm == "fpo" else "actor_critic",
                reward_type="chunk_level",
                logprob_type=None if algorithm == "fpo" else "chunk_level",
                single_action_dim=6,
                logprobs=prediction["logprobs"],
                values=prediction["values"],
                **{key: value[indices] for key, value in batch.items()},
                clip_ratio_low=0.2,
                clip_ratio_high=0.2,
                value_clip=1.0,
                huber_delta=10.0,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 0.5, error_if_nonfinite=True
            )
            optimizer.step()
            updates.append({"loss": loss.item(), "gradient_norm": norm.item()})
    return updates


def _run(algorithm):
    from rlinf.envs.sim.mujoco_warp.mujoco_warp_env import MujocoWarpEnv

    torch.manual_seed(MODEL_SEED)
    cfg = OmegaConf.create(
        {
            "model_type": "fpo_flow" if algorithm == "fpo" else "mlp_policy",
            "obs_dim": 17,
            "action_dim": 6,
            "num_action_chunks": 1,
            "add_value_head": True,
            "add_q_head": False,
            "precision": "fp32",
            "is_lora": False,
            "load_to_device": False,
            "hidden_dim": 64,
            "num_flow_steps": 8,
            "num_cfm_samples": 8,
        }
    )
    model = get_model(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    env_cfg = {
        "task_name": "half_cheetah",
        "device": "cpu",
        "seed": ENV_SEED,
        "auto_reset": False,
        "max_episode_steps": EVAL_STEPS,
    }
    with closing(MujocoWarpEnv(env_cfg, num_envs=NUM_ENVS)) as env:
        updates = []
        evaluations = [_evaluate(model, env, algorithm, 0)]
        for rollout in range(NUM_ROLLOUTS):
            inputs, batch = _collect_rollout(model, env, rollout)
            updates.extend(_update(model, optimizer, algorithm, rollout, inputs, batch))
            evaluations.append(_evaluate(model, env, algorithm, len(updates)))
    return {"evaluations": evaluations, "optimizer_updates": updates}


def main() -> None:
    """Run both policies with fixed seeds and save the learning curves and updates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/cpu-comparison.json"),
        help="JSON file for both policies (default: %(default)s)",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    register()
    results = {
        "task": "half_cheetah",
        "device": "cpu",
        "versions": {
            name: version(name)
            for name in ("torch", "numpy", "mujoco", "mujoco-warp", "warp-lang")
        },
        "model_seed": MODEL_SEED,
        "env_seed": ENV_SEED,
        "evaluation_reset_ids": EVAL_RESET_IDS.tolist(),
        "episode_steps": EVAL_STEPS,
        "training_env_steps_per_policy": NUM_ENVS * ROLLOUT_STEPS * NUM_ROLLOUTS,
        "fpo": _run("fpo"),
        "ppo": _run("ppo"),
    }
    payload = json.dumps(results, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
