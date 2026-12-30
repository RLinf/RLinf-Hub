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

"""Train offline BC weights and evaluate a paired PickCube pilot."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch
from hydra import compose, initialize_config_dir
from qc.model import QCFlowActorCritic
from qc.policy import build_qc_policy

HORIZONS = (1, 4)
RESET_SEEDS = range(1000, 1016)
CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def saved_trajectories(path: Path, count: int):
    """Read the pinned RLinf replay format in insertion order."""
    index = json.loads((path / "trajectory_index.json").read_text(encoding="utf-8"))
    if index["trajectory_id_list"] != list(range(count)):
        raise ValueError(f"Expected {count} consecutive trajectories in {path}")
    for i in range(count):
        version = index["trajectory_index"][str(i)]["model_weights_id"]
        yield torch.load(
            path / f"trajectory_{i}_{version}.pt", map_location="cpu", weights_only=True
        )


def pretrain(cfg, demos: Path, run: Path, seed: int, updates: int) -> None:
    """Fit the flow network on the same demonstration split for both horizons."""
    ids = json.loads((demos / "manifest.json").read_text(encoding="utf-8"))[
        "source_episode_ids"
    ]
    if len(ids) < 8 or len(set(ids)) != len(ids):
        raise ValueError("Expected at least eight distinct demonstration episode IDs")
    output = run / "bc"
    output.mkdir(parents=True)
    for h in HORIZONS:
        cfg.actor.model.num_action_chunks = h
        torch.manual_seed(seed)
        model = QCFlowActorCritic(cfg.actor.model)
        episodes = []
        for i, data in enumerate(saved_trajectories(demos / f"h{h}", len(ids))):
            if i % 4 == 0:
                continue
            states = data["curr_obs"]["states"].reshape(-1, model.obs_dim)
            actions = data["actions"].reshape(-1, h, model.action_dim)
            mask = data["forward_inputs"]["executed_mask"].reshape(-1, h)
            if not (len(states) == len(actions) == len(mask)) or not mask.any(1).all():
                raise ValueError(f"Invalid demonstration {ids[i]} for h={h}")
            episodes.append((states, actions, mask))
        batch = tuple(torch.cat(items) for items in zip(*episodes, strict=True))
        optimizer = torch.optim.Adam(
            model.flow_velocity.parameters(), lr=cfg.actor.optim.lr
        )
        for _ in range(updates):
            indices = torch.randint(len(batch[0]), (32,))
            loss = model.flow_matching_loss(*(tensor[indices] for tensor in batch))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.flow_velocity.parameters(), 10.0)
            optimizer.step()
        path = output / f"flow_h{h}.pt"
        torch.save(model.flow_velocity.state_dict(), path)
        print(f"h={h}: saved {path} after {updates} BC updates", flush=True)


@torch.no_grad()
def episode(env, policy, seed: int) -> tuple[list[float], float, bool]:
    """Evaluate one fixed start with seeded Best-of-N sampling."""
    obs, _ = env.reset(seed=seed)
    start = obs["states"].flatten().tolist()
    torch.manual_seed(seed)
    total = 0.0
    steps = 0
    limit = int(env.cfg.max_episode_steps)
    while steps < limit:
        actions, _ = policy.predict_action_batch(obs, temperature=1.0)
        for primitive in actions.unbind(dim=1):
            obs, reward, terminated, truncated, info = env.step(
                primitive, auto_reset=False
            )
            total += reward.item()
            steps += 1
            if (terminated | truncated).item():
                return start, total, bool(info["success"].item())
            if steps == limit:
                break
    raise RuntimeError("PickCube did not report an episode boundary at its time limit")


def evaluate(
    cfg, run: Path, seed: int, updates: list[int], reset_seeds: range, output: Path
) -> None:
    """Evaluate BC initialization and online checkpoints on matched starts."""
    from qc.env import QCManiskillEnv

    if output.exists():
        raise FileExistsError(output)
    rows = []
    reference = {}
    for update in (0, *updates):
        env = QCManiskillEnv(cfg.env.eval, 1, 0, 1, None)
        try:
            for h in HORIZONS:
                cfg.actor.model.num_action_chunks = h
                torch.manual_seed(seed)
                policy = build_qc_policy(cfg.actor.model).eval()
                executed = 0
                if update == 0:
                    weights = run / "bc" / f"flow_h{h}.pt"
                    state = torch.load(weights, map_location="cpu", weights_only=True)
                    policy.core.flow_velocity.load_state_dict(state, strict=True)
                else:
                    actor = (
                        run
                        / f"h{h}"
                        / "checkpoints"
                        / f"global_step_{update}"
                        / "actor"
                    )
                    state = torch.load(
                        actor / "model_state_dict/full_weights.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    policy.load_state_dict(state, strict=True)
                    replay = actor / "sac_components/replay_buffer/rank_0"
                    for shard in saved_trajectories(replay, update):
                        mask = shard["forward_inputs"]["executed_mask"]
                        if mask.dtype != torch.bool or mask.shape[-1] != h:
                            raise ValueError(
                                f"Expected a Boolean h={h} mask in {replay}"
                            )
                        executed += int(mask.sum())
                returns = []
                successes = 0
                for reset_seed in reset_seeds:
                    start, total, success = episode(env, policy, reset_seed)
                    if reference.setdefault(reset_seed, start) != start:
                        raise ValueError(
                            f"Starting observation differs for seed {reset_seed}"
                        )
                    returns.append(total)
                    successes += success
                rows.append(
                    {
                        "training_seed": seed,
                        "horizon": h,
                        "updates": update,
                        "executed_env_steps": executed,
                        "successes": successes,
                        "eval_episodes": len(reset_seeds),
                        "mean_return": mean(returns),
                    }
                )
        finally:
            env.close()

    with output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {output}")


def main() -> None:
    """Configure the pilot using the same QC model and simulation as RLinf."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    bc = subparsers.add_parser("pretrain")
    bc.add_argument("demos", type=Path)
    bc.add_argument("--updates", type=int, default=8000)
    evaluator = subparsers.add_parser("evaluate")
    evaluator.add_argument("--updates", type=int, nargs="+", default=[10, 20, 30])
    evaluator.add_argument("--reset-seed-start", type=int, default=RESET_SEEDS.start)
    evaluator.add_argument("--eval-episodes", type=int, default=len(RESET_SEEDS))
    evaluator.add_argument(
        "--output", type=Path, help="CSV path (default: RUN/metrics.csv)"
    )
    args = parser.parse_args()
    updates = [args.updates] if args.command == "pretrain" else args.updates
    if args.seed < 0 or min(updates) < 1 or len(updates) != len(set(updates)):
        parser.error("use a nonnegative seed and distinct positive update counts")
    if args.command == "evaluate" and (
        args.reset_seed_start < 0 or args.eval_episodes < 1
    ):
        parser.error("use a nonnegative reset seed and at least one evaluation episode")

    torch.set_num_threads(1)
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.1"):
        cfg = compose(
            config_name="qc_maniskill_pilot",
            overrides=[
                "env.eval.auto_reset=false",
                "env.eval.use_fixed_reset_state_ids=false",
            ],
        )
    if args.command == "pretrain":
        pretrain(cfg, args.demos, args.run, args.seed, updates[0])
    else:
        reset_seeds = range(
            args.reset_seed_start, args.reset_seed_start + args.eval_episodes
        )
        output = args.output if args.output is not None else args.run / "metrics.csv"
        evaluate(cfg, args.run, args.seed, sorted(updates), reset_seeds, output)


if __name__ == "__main__":
    main()
