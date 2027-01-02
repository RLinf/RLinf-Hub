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


"""Map the PickCube comparison from environment steps to RLinf runner rounds."""


def method_name(cfg) -> str:
    pair = (cfg.actor.model.model_type, cfg.algorithm.loss_type)
    methods = {
        ("flashsac_policy", "embodied_sac"): "flashsac",
        ("mlp_policy", "actor_critic"): "ppo4",
        ("mlp_policy", "embodied_sac"): "sac",
    }
    if pair not in methods:
        raise ValueError(f"Unsupported PickCube model and loss: {pair!r}")
    return methods[pair]


def steps_per_round(cfg) -> int:
    train = cfg.env.train
    stride = 1
    for key in ("total_num_envs", "max_steps_per_rollout_epoch", "rollout_epoch"):
        value = train[key]
        if type(value) is not int or value <= 0:
            raise ValueError(
                f"env.train.{key} must be a positive integer, got {value!r}"
            )
        stride *= value
    return stride


def checkpoint_rounds(cfg) -> frozenset[int]:
    """Verify that every requested point can be saved by the parent runner."""
    method = method_name(cfg)
    if cfg.benchmark.get("method") != method:
        raise ValueError(
            f"Expected +experiment={method} for {cfg.actor.model.model_type}"
        )
    runner = cfg.runner
    if runner.max_epochs != runner.max_steps:
        raise ValueError(
            f"Expected runner.max_epochs={runner.max_steps} for this benchmark, got {runner.max_epochs}"
        )
    stride = steps_per_round(cfg)
    points = list(cfg.benchmark.env_steps)
    if not points or any(type(s) is not int or s <= 0 or s % stride for s in points):
        raise ValueError(
            f"benchmark.env_steps must be positive multiples of {stride}, got {points}"
        )
    rounds = [s // stride for s in points]
    if rounds != sorted(set(rounds)) or rounds[-1] != runner.max_steps:
        raise ValueError(
            f"Expected increasing checkpoints ending at {runner.max_steps * stride} environment steps, got {points}"
        )
    for key in ("save_interval", "val_check_interval"):
        interval = runner[key]
        if (
            type(interval) is not int
            or interval <= 0
            or any(r % interval for r in rounds)
        ):
            raise ValueError(
                f"runner.{key}={interval!r} cannot cover all checkpoint rounds {rounds}"
            )
    if runner.max_ckpt_to_keep < len(rounds):
        raise ValueError(
            f"runner.max_ckpt_to_keep must be at least {len(rounds)}, got {runner.max_ckpt_to_keep}"
        )
    return frozenset(rounds)
