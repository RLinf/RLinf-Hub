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
"""Optional matched Hopper benchmark from the Hub root."""

import argparse
import json
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

# isort: split
import rlinf_fastsac
from rlinf_fastsac.learning import Recipe
from rlinf_fastsac.session import Session
from rlinf_fastsac.train import environment, execution

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (917, 918, 919)
COMMON = {
    "worlds": 32,
    "horizon": 1000,
    "capacity": 3125,
    "batch": 256,
    "warmup": 1024,
    "width": 128,
    "atoms": 51,
    "lower": -20.0,
    "upper": 120.0,
    "lr": 0.0003,
    "gamma": 0.99,
}


@torch.no_grad()
def evaluate(agent, env, sac: bool) -> tuple[torch.Tensor, list[float], list[int]]:
    """Count only the first episode in each of 16 fixed reset states."""
    x = env.reset(reset_state_ids=np.arange(10000, 10016))[0]["states"]
    initial = x.clone()
    total = x.new_zeros(16)
    lengths = torch.zeros_like(total, dtype=torch.long)
    alive = lengths == 0
    for _ in range(COMMON["horizon"]):
        action = agent.actor(x).chunk(2, -1)[0].tanh() if sac else agent.action(x)
        obs, r, term, timeout, _ = env.step(action)
        total += torch.where(alive, r, 0.0)
        lengths += alive
        alive &= ~(term | timeout)
        x = obs["states"]
        if not alive.any():
            break
    if alive.any() or not total.isfinite().all():
        raise RuntimeError("Incomplete or nonfinite evaluation")
    return initial.cpu(), total.tolist(), lengths.tolist()


def benchmark(
    name: str, seed: int, out: Path, initial: torch.Tensor | None
) -> torch.Tensor:
    sac = name == "fastsac"
    config = OmegaConf.load(ROOT / name / "configs/train.yaml").training
    config.update(COMMON)
    config.seed = seed
    if sac:
        cfg, context, session_cls = Recipe(**config), execution, Session
    else:
        import rlinf_fasttd3
        from rlinf_fasttd3.device import execution as td3_execution
        from rlinf_fasttd3.learning import Settings
        from rlinf_fasttd3.session import Session as TD3Session

        rlinf_fasttd3.register()
        cfg, context, session_cls = Settings(**config), td3_execution, TD3Session
    with (
        context("cuda") as device,
        closing(environment(device, seed, cfg.worlds, cfg.horizon)) as env,
        closing(environment(device, 4242, 16, cfg.horizon)) as evaluation,
    ):
        session = session_cls(cfg, env, device=device)
        sync = torch.get_device_module("cuda").synchronize
        path = out / f"{name}-{seed}.jsonl"
        elapsed = 0.0
        with path.open("x") as handle:
            for index in range(6):
                if index:
                    sync(device)
                    t = time.perf_counter()
                    for _ in range(625):
                        session.step()
                    sync(device)
                    elapsed += time.perf_counter() - t
                x, returns, lengths = evaluate(session.agent, evaluation, sac)
                if initial is None:
                    initial = x
                torch.testing.assert_close(x, initial, atol=1e-6, rtol=0)
                data = {
                    "algorithm": name,
                    "seed": seed,
                    "transitions": session.steps * cfg.worlds,
                    "updates": session.agent.updates,
                    "train_seconds": elapsed,
                    "returns": returns,
                    "lengths": lengths,
                }
                print(json.dumps(data, allow_nan=False), file=handle, flush=True)
                print(
                    name,
                    seed,
                    session.steps * cfg.worlds,
                    round(np.mean(returns), 3),
                    round(elapsed, 2),
                    flush=True,
                )
        session.save(out / f"{name}-{seed}.pt")
    return initial


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    rlinf_fastsac.register()
    initial = None
    for i, seed in enumerate(SEEDS):
        for name in ("fasttd3", "fastsac") if i % 2 else ("fastsac", "fasttd3"):
            initial = benchmark(name, seed, out, initial)


if __name__ == "__main__":
    main()
