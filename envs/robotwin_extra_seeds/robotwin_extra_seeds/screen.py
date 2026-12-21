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

"""Screen RoboTwin ``adjust_bottle`` seeds with RoboTwin's own acceptance rule.

The rule is the one RoboTwin's ``script/collect_data.py`` applies in its seed search:
build the scene with ``setup_demo(seed=...)`` and accept only when ``play_once()`` leaves
``plan_success and check_success()`` true. One JSONL record is appended per seed, so a
killed run resumes where it stopped. Run from a RoboTwin checkout::

    python -m robotwin_extra_seeds.screen --config task_config/demo_clean.yml \\
        --out screen.jsonl --seeds 1263-1902
    python -m robotwin_extra_seeds.screen --config task_config/demo_clean.yml \\
        --out screen.jsonl --write-seeds adjust_bottle_extra_seeds.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

TASK_NAME = "adjust_bottle"

logger = logging.getLogger(__name__)


def seed_range(text: str) -> range:
    """The inclusive seed range of ``LO-HI``, with ``LO <= HI``."""
    lo, _, hi = text.partition("-")
    try:
        lo, hi = int(lo), int(hi)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected LO-HI such as 1263-1902, got {text!r}"
        ) from None
    if lo > hi:
        raise argparse.ArgumentTypeError(f"start {lo} is greater than end {hi}")
    return range(lo, hi + 1)


def load_args(config_path: str, out_dir: str) -> dict:
    """RoboTwin's task args for ``adjust_bottle`` under ``config_path``, planner on."""
    import yaml

    sys.path.append(os.getcwd())
    import envs._GLOBAL_CONFIGS as CONFIGS

    with open(config_path, encoding="utf-8") as f:
        args = yaml.safe_load(f)
    args["task_name"] = TASK_NAME
    embodiment_type = args["embodiment"]
    with open(
        os.path.join(CONFIGS.CONFIGS_PATH, "_embodiment_config.yml"), encoding="utf-8"
    ) as f:
        types = yaml.safe_load(f)

    def emb_cfg(path):
        with open(os.path.join(path, "config.yml"), encoding="utf-8") as f:
            return yaml.safe_load(f)

    if len(embodiment_type) == 1:
        args["left_robot_file"] = args["right_robot_file"] = types[embodiment_type[0]][
            "file_path"
        ]
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = types[embodiment_type[0]]["file_path"]
        args["right_robot_file"] = types[embodiment_type[1]]["file_path"]
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError(f"embodiment must have 1 or 3 entries, got {embodiment_type}")
    args["left_embodiment_config"] = emb_cfg(args["left_robot_file"])
    args["right_embodiment_config"] = emb_cfg(args["right_robot_file"])
    args["embodiment_name"] = "+".join(str(e) for e in embodiment_type)
    args["task_config"] = os.path.splitext(os.path.basename(config_path))[0]
    args["save_path"] = os.path.join(out_dir, "scratch", TASK_NAME, args["task_config"])
    args.update(
        collect_data=False,
        render_freq=0,
        eval_video_log=False,
        need_plan=True,
        save_data=False,
    )
    return args


def judge(task, args: dict, seed: int, ep_num: int) -> dict:
    """Run the expert on one seed; any exception (e.g. ``UnStableError``) rejects it."""
    rec = {"seed": seed}
    start = time.time()
    try:
        task.setup_demo(now_ep_num=ep_num, seed=seed, **args)
        task.play_once()
        rec["accepted"] = bool(task.plan_success) and bool(task.check_success())
        rec["status"] = "accepted" if rec["accepted"] else "expert_fail"
    # RoboTwin's collect_data.py also rejects a seed on any exception.
    except Exception as exc:  # noqa: BLE001
        rec["accepted"] = False
        rec["status"] = type(exc).__name__
        rec["error"] = str(exc)
    finally:
        try:
            task.close_env()
        except Exception:
            logger.exception("close_env failed after seed %d", seed)
        rec["seconds"] = round(time.time() - start, 2)
    return rec


def read_records(path: str) -> dict[int, dict]:
    """Seed to record; a line cut off by a killed run is skipped and redone."""
    records = {}
    if not os.path.exists(path):
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            records[rec["seed"]] = rec
    return records


def write_seeds(records: dict[int, dict], path: str) -> int:
    """Write the accepted seeds in the format RLinf's ``seeds_path`` reads."""
    accepted = sorted(seed for seed, rec in records.items() if rec["accepted"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {TASK_NAME: {"task_name": TASK_NAME, "success_seeds": accepted}},
            f,
            indent=2,
        )
        f.write("\n")
    return len(accepted)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="JSONL of per-seed records")
    parser.add_argument(
        "--config", help="RoboTwin task config, e.g. task_config/demo_clean.yml"
    )
    parser.add_argument(
        "--seeds",
        type=seed_range,
        help="inclusive seed range to screen, e.g. 1263-1902",
    )
    parser.add_argument("--write-seeds", help="write the accepted seeds of --out here")
    cli = parser.parse_args()

    if cli.write_seeds:
        if not os.path.isfile(cli.out):
            parser.error(f"--out {cli.out} does not exist")
        if os.path.abspath(cli.write_seeds) == os.path.abspath(cli.out):
            parser.error("--write-seeds must differ from --out, or the log is lost")
        records = read_records(cli.out)
        if not records:
            parser.error(f"--out {cli.out} holds no complete record")
        print(
            f"wrote {write_seeds(records, cli.write_seeds)} seeds to {cli.write_seeds}"
        )
        return
    if not (cli.config and cli.seeds):
        parser.error("--config and --seeds are required to screen")

    records = read_records(cli.out)
    args = load_args(cli.config, os.path.dirname(os.path.abspath(cli.out)))
    module = __import__(f"envs.{TASK_NAME}", fromlist=["*"])
    task = getattr(module, TASK_NAME)()
    if os.path.exists(cli.out):
        # A run killed mid-write leaves a last line without "\n": end it if read_records
        # kept it, drop it otherwise so its seed is redone on a line of its own.
        with open(cli.out, "r+b") as f:
            data = f.read()
            tail = data[data.rfind(b"\n") + 1 :]
            if tail:
                try:
                    json.loads(tail)
                except json.JSONDecodeError:
                    f.truncate(len(data) - len(tail))
                else:
                    f.write(b"\n")
    with open(cli.out, "a", encoding="utf-8") as f:
        for seed in cli.seeds:
            if seed in records:
                continue
            rec = judge(task, args, seed, len(records))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            records[seed] = rec
            print(f"seed={seed} {rec['status']} {rec['seconds']}s", flush=True)
    accepted = sum(rec["accepted"] for rec in records.values())
    print(f"{accepted} of {len(records)} seeds accepted")


if __name__ == "__main__":
    main()
