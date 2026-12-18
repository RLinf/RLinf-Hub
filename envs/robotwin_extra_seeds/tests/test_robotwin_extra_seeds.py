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

"""The seed file's format, and RLinf's RoboTwin env reading it from outside the repo."""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from robotwin_extra_seeds import SEEDS_PATH
from robotwin_extra_seeds.screen import read_records, write_seeds


def _seeds() -> list[int]:
    data = json.loads(SEEDS_PATH.read_text(encoding="utf-8"))
    assert data["adjust_bottle"]["task_name"] == "adjust_bottle"
    return data["adjust_bottle"]["success_seeds"]


def test_the_file_lists_513_sorted_unique_seeds_in_1263_to_1902():
    seeds = _seeds()

    assert len(seeds) == 513
    assert seeds == sorted(set(seeds))
    assert seeds[0] >= 1263 and seeds[-1] <= 1902


def test_no_seed_overlaps_rlinf_train_seeds():
    rlinf = pytest.importorskip("rlinf")
    train = Path(rlinf.__file__).parent / "envs/sim/robotwin/seeds/train_seeds.json"
    existing = json.loads(train.read_text(encoding="utf-8"))["adjust_bottle"]

    assert not set(existing["success_seeds"]) & set(_seeds())


def test_write_seeds_reproduces_the_file_from_screen_records(tmp_path):
    accepted = set(_seeds())
    out = tmp_path / "screen.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for seed in range(1263, 1903):
            f.write(json.dumps({"seed": seed, "accepted": seed in accepted}) + "\n")
        f.write('{"seed": 19')  # a line cut off by a killed run

    seeds_path = tmp_path / "seeds.json"
    assert write_seeds(read_records(str(out)), str(seeds_path)) == 513
    assert json.loads(seeds_path.read_text()) == json.loads(SEEDS_PATH.read_text())


def test_rlinf_robotwin_env_reads_the_seeds_from_its_seeds_path():
    robotwin_env = pytest.importorskip("rlinf.envs.sim.robotwin.robotwin_env")

    class _Env:
        update_reset_state_ids = staticmethod(lambda env_idx=None: None)

    env = _Env()
    env.cfg = OmegaConf.create({"seeds_path": str(SEEDS_PATH)})
    env.task_name = "adjust_bottle"
    env.seed = env.base_seed = 0
    env.seed_offset = 0
    env.total_num_processes = 1
    env.num_group = 1

    robotwin_env.RoboTwinEnv._init_reset_state_ids(env)

    assert sorted(env.success_seeds.tolist()) == _seeds()
