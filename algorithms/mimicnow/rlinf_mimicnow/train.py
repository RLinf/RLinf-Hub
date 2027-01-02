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

"""Launch the single-worker MimicNow learner and verify its EMA export."""

import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import hydra
from hydra.utils import to_absolute_path

from . import load_loss

REVISION = "65c65b76ae11dc5a28e3cc659590c08c7c6b797e"
CLIPS = 129514


def validate(cfg):
    for name in ("seed", "iterations", "max_wall_seconds"):
        if type(cfg[name]) is not int or cfg[name] < (0 if name == "seed" else 1):
            raise ValueError(f"Invalid {name}")
    if type(cfg.evaluate) is not bool:
        raise ValueError("evaluate must be boolean")
    if type(cfg.gpu_rank) is not int or cfg.gpu_rank < 0:
        raise ValueError("Invalid gpu_rank")
    if type(cfg.save_at) is not int or cfg.save_at < 0:
        raise ValueError("Invalid save_at")
    if cfg.resume is not None and not Path(cfg.resume).is_file():
        raise FileNotFoundError(cfg.resume)
    root = Path(cfg.source)
    if Path(cfg.output).exists():
        raise FileExistsError("Use a new output directory")
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        != REVISION
    ):
        raise ValueError(f"Expected MimicNow at {REVISION}")
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "mimicnow",
            "scripts",
            "configs/mimicnow.yaml",
        ],
        cwd=root,
        check=True,
    )
    data = root / "data/bones_seed/g1_50hz"
    info = json.loads((data / "library.json").read_text())
    if (
        info["motion_count"] != CLIPS
        or info["control_fps"] != 50
        or info["num_frames"] != 47333530
    ):
        raise ValueError("Prepare the paper subset at 50 Hz")
    for path in (
        data / "states.npy",
        root / "configs/curricula/bones_seed_categories.json",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)


def verify(output, cfg):
    timing = json.loads((output / "timing.json").read_text())
    if timing["iteration"] != cfg.iterations or timing["seed"] != cfg.seed:
        raise RuntimeError(
            "The training run did not reach the requested iteration and seed"
        )
    with (output / "final.pt").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    result = {
        k: timing[k]
        for k in ("iteration", "seed", "sim_steps", "process_to_checkpoint_s")
    }
    result["checkpoint_sha256"] = digest
    if cfg.evaluate:
        scores = json.loads((output / "final_evaluation.json").read_text())
        rows = scores["per_clip_precise"]
        if (
            scores["checkpoint_sha256"] != digest
            or len(rows) != CLIPS
            or scores["evaluated_clips"] != CLIPS
        ):
            raise RuntimeError("Mismatched policy or incomplete evaluation")
        failed = {name for name, row in rows.items() if row["failed"]}
        if len(failed) != scores["n_failed"] or failed != set(scores["failed"]):
            raise RuntimeError("Inconsistent failure count")
        for column, metric in (
            ("norm_return", "norm_return"),
            ("body_position_rmse_m", "mean_body_position_rmse_m"),
        ):
            mean = math.fsum(row[column] for row in rows.values()) / CLIPS
            if not math.isfinite(mean) or not math.isclose(
                mean, scores[metric], abs_tol=1e-10
            ):
                raise RuntimeError(f"Inconsistent {metric}")
        result.update(
            {
                k: scores[k]
                for k in (
                    "n_failed",
                    "evaluated_clips",
                    "norm_return",
                    "mean_body_position_rmse_m",
                )
            }
        )
    return result


@hydra.main(config_path="../configs", config_name="g1")
def main(cfg):
    """Run one synchronous learner and score its EMA policy after shutdown."""
    from rlinf.scheduler import Cluster, PackedPlacementStrategy

    from .worker import MimicNowWorker

    for key in ("source", "output", "cache", "resume"):
        if cfg[key] is not None:
            cfg[key] = to_absolute_path(cfg[key])
    validate(cfg)
    load_loss()
    out = Path(cfg.output)
    out.mkdir(parents=True)
    started = time.monotonic()
    group = MimicNowWorker.create_group().launch(
        cluster=Cluster(num_nodes=1),
        placement_strategy=PackedPlacementStrategy(cfg.gpu_rank, cfg.gpu_rank),
        name="MimicNow",
    )
    try:
        report = group.fit(cfg).wait()[0]
    finally:
        group.shutdown()
    report["driver_seconds"] = time.monotonic() - started
    print(report, flush=True)
    if cfg.evaluate:
        root = Path(cfg.source)
        with (out / "final_evaluation.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/evaluate.py",
                    "--motion-dir",
                    "data/bones_seed/g1_50hz",
                    "--checkpoint",
                    str(out / "final.pt"),
                    "--output",
                    str(out / "final_evaluation.json"),
                ],
                cwd=root,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    summary = json.dumps({**report, **verify(out, cfg)}, allow_nan=False, indent=2)
    (out / "summary.json").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
