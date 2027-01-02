# Copyright 2027 The RLinf Authors.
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


"""Evaluate RLinf PickCube checkpoints independently of the training workers."""

import argparse
import csv
import hashlib
from pathlib import Path

import torch
from flashsac.benchmark import method_name, steps_per_round
from omegaconf import OmegaConf, open_dict

EPISODES = 256
HORIZON = 50
RESET_SEED = 2027


def checkpoints(run: Path) -> list[tuple[int, Path]]:
    """Return each saved round in numerical order. Fail on an incomplete save."""
    found = []
    for folder in (run / "checkpoints").glob("global_step_*"):
        suffix = folder.name.removeprefix("global_step_")
        if not suffix.isdecimal():
            continue
        path = folder / "actor/model_state_dict/full_weights.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing full actor weights at {path}")
        found.append((int(suffix), path))
    if not found:
        raise FileNotFoundError(
            f"No global_step_* checkpoints under {run / 'checkpoints'}"
        )
    return sorted(found)


def load_policy(cfg, path: Path):
    model_cfg = cfg.actor.model
    if method_name(cfg) == "flashsac":
        from flashsac import build_model
    else:
        from rlinf.models.embodiment.mlp_policy import get_model as build_model

    model = build_model(model_cfg, torch.float32)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not all(value.isfinite().all() for value in state.values()):
        raise FloatingPointError(f"Non-finite weights in {path}")
    model.load_state_dict(state, strict=True)
    return model.eval()


def eval_config(cfg):
    from rlinf.envs.sim.maniskill import configure_maniskill_env

    expected = {
        "actor.model.policy_setup": "panda-ee-dpos",
        "actor.model.obs_dim": 42,
        "actor.model.action_dim": 4,
        "env.eval.init_params.id": "PickCube-v1",
        "env.eval.init_params.control_mode": "pd_ee_delta_pos",
        "env.eval.auto_reset": True,
        "env.eval.ignore_terminations": True,
        "env.eval.use_fixed_reset_state_ids": True,
        "env.eval.reward_mode": "raw",
        "env.eval.use_rel_reward": False,
        "env.eval.max_episode_steps": HORIZON,
        "env.eval.max_steps_per_rollout_epoch": HORIZON,
    }
    for key, value in expected.items():
        actual = OmegaConf.select(cfg, key)
        if actual != value:
            raise ValueError(f"Expected {key}={value!r}, got {actual!r}")
    ec = cfg.env.eval
    with open_dict(ec):
        ec.is_eval = True
        ec.early_stop_on_done = False
        ec.total_num_envs = EPISODES
        ec.seed = RESET_SEED
        ec.video_cfg.save_video = False
    configure_maniskill_env(
        ec, env_path="env.eval", mode="eval", policy_setup="panda-ee-dpos", strict=True
    )
    if not ec._reconfigure_on_full_reset:
        raise ValueError(
            "Evaluation requires a full simulator reset between checkpoints"
        )
    return ec


@torch.no_grad()
def evaluate_policy(env, model, expected_reset: str | None) -> dict:
    obs, _ = env.reset(seed=RESET_SEED)
    state = obs["states"]
    if state.shape != (EPISODES, 42):
        raise ValueError(f"Expected states [{EPISODES}, 42], got {state.shape}")
    reset = hashlib.sha256(state.contiguous().cpu().numpy().tobytes()).hexdigest()
    if expected_reset is not None and reset != expected_reset:
        raise RuntimeError(
            f"Reset states changed: expected {expected_reset}, got {reset}"
        )

    rewards, successes = [], []
    for step in range(HORIZON):
        action = model.predict_action_batch(obs, mode="eval")[0]
        if action.shape != (EPISODES, 1, 4) or not action.isfinite().all():
            raise ValueError(
                f"Expected finite actions [{EPISODES}, 1, 4], got {action.shape} at step {step}"
            )
        if step == 0:
            again = model.predict_action_batch(obs, mode="eval")[0]
            torch.testing.assert_close(again, action, rtol=0, atol=0)
        states, reward, terminated, truncated, infos = env.chunk_step(
            action.cpu().numpy()
        )
        final = step == HORIZON - 1
        if terminated.any() or not (truncated == final).all():
            raise RuntimeError(
                f"Unexpected episode boundary at step {step + 1} of {HORIZON}"
            )
        obs = states[0]
        # Auto-reset replaces the last observation and moves terminal metrics here.
        info = infos[0]["final_info"] if final else infos[0]
        rewards.append(reward[:, 0].clone())
        successes.append(info["success"].bool().clone())

    returns = torch.stack(rewards).sum(0)
    once = torch.stack(successes).any(0)
    end = successes[-1]
    episode = info["episode"]
    if not returns.isfinite().all() or not (episode["episode_len"] == HORIZON).all():
        raise RuntimeError(f"Expected finite returns over {HORIZON} steps")
    torch.testing.assert_close(returns, episode["return"])
    torch.testing.assert_close(once, episode["success_once"])
    torch.testing.assert_close(end, episode["success_at_end"])
    return {
        "episodes": EPISODES,
        "reset_sha256": reset,
        "success_once": int(once.sum()),
        "success_at_end": int(end.sum()),
        "success_once_rate": int(once.sum()) / EPISODES,
        "success_at_end_rate": int(end.sum()) / EPISODES,
        "mean_return": float(returns.mean()),
        "return_std": float(returns.std()),
    }


def evaluate(runs: list[Path]) -> list[dict]:
    from rlinf.envs.sim.maniskill.maniskill_env import ManiskillEnv

    rows = []
    for run in runs:
        cfg = OmegaConf.load(run / "tensorboard/config.yaml")
        method = method_name(cfg)
        saved = checkpoints(run)
        env = ManiskillEnv(
            eval_config(cfg),
            num_envs=EPISODES,
            seed_offset=0,
            total_num_processes=1,
            worker_info=None,
        )
        try:
            sim = env.env.unwrapped
            if (
                sim.reward_mode != "normalized_dense"
                or sim.obs_mode != "state"
                or not sim.gpu_sim_enabled
                or sim.control_mode != "pd_ee_delta_pos"
                or (sim.sim_freq, sim.control_freq) != (100, 20)
            ):
                raise RuntimeError(
                    "Expected GPU PickCube state control at 100/20 Hz with normalized dense rewards"
                )
            for step, path in saved:
                model = load_policy(cfg, path).to(sim.device)
                metrics = evaluate_policy(
                    env, model, rows[0]["reset_sha256"] if rows else None
                )
                row = {
                    "method": method,
                    "step": step,
                    "env_steps": step * steps_per_round(cfg),
                    "weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    **metrics,
                }
                rows.append(row)
                print(method, row["env_steps"], metrics, flush=True)
        finally:
            env.env.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        nargs="+",
        type=Path,
        help="Run directories with tensorboard/ and checkpoints/",
    )
    parser.add_argument("--output", required=True, type=Path, help="New CSV file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new CSV path.")
    rows = evaluate(args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
