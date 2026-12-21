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

"""The seed file, the screening script's CLI, and RLinf reading the file from outside."""

import json
import sys
import types
from pathlib import Path

import pytest
from robotwin_extra_seeds import SEEDS_PATH, screen
from robotwin_extra_seeds.screen import read_records, write_seeds

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _seeds() -> list[int]:
    data = json.loads(SEEDS_PATH.read_text(encoding="utf-8"))
    assert data["adjust_bottle"]["task_name"] == "adjust_bottle"
    return data["adjust_bottle"]["success_seeds"]


def test_the_file_lists_513_sorted_unique_seeds_in_1263_to_1902():
    seeds = _seeds()

    assert len(seeds) == 513
    assert seeds == sorted(set(seeds))
    assert seeds[0] >= 1263 and seeds[-1] <= 1902


@pytest.mark.parametrize("name", ["train_seeds.json", "eval_seeds.json"])
def test_no_seed_overlaps_rlinf_seeds(name):
    rlinf = pytest.importorskip("rlinf")
    path = Path(rlinf.__file__).parent / "envs/sim/robotwin/seeds" / name
    existing = json.loads(path.read_text(encoding="utf-8"))["adjust_bottle"]

    assert not set(existing["success_seeds"]) & set(_seeds())


def test_write_seeds_reproduces_the_file_from_screen_records(tmp_path):
    accepted = set(_seeds())
    out = tmp_path / "screen.jsonl"
    lines = [
        json.dumps({"seed": seed, "accepted": seed in accepted}) + "\n"
        for seed in range(1263, 1903)
    ]
    out.write_text("".join(lines) + '{"seed": 19', encoding="utf-8")

    seeds_path = tmp_path / "seeds.json"
    assert write_seeds(read_records(str(out)), str(seeds_path)) == 513
    assert json.loads(seeds_path.read_text()) == json.loads(SEEDS_PATH.read_text())


def _run_screen(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["screen", *argv])
    screen.main()


def test_screen_resumes_after_a_line_cut_off_by_a_killed_run(monkeypatch, tmp_path):
    out = tmp_path / "screen.jsonl"
    out.write_text('{"seed": 1263, "accepted": true}\n{"seed": 12', encoding="utf-8")
    envs = types.ModuleType("envs")
    envs.adjust_bottle = types.ModuleType("envs.adjust_bottle")
    envs.adjust_bottle.adjust_bottle = object
    monkeypatch.setitem(sys.modules, "envs", envs)
    monkeypatch.setitem(sys.modules, "envs.adjust_bottle", envs.adjust_bottle)
    monkeypatch.setattr(screen, "load_args", lambda config, out_dir: {})
    monkeypatch.setattr(
        screen,
        "judge",
        lambda task, args, seed, ep_num: {
            "seed": seed,
            "accepted": True,
            "status": "accepted",
            "seconds": 0.0,
        },
    )

    _run_screen(
        monkeypatch, "--config", "c.yml", "--out", str(out), "--seeds", "1263-1265"
    )

    assert sorted(read_records(str(out))) == [1263, 1264, 1265]


@pytest.mark.parametrize("seeds", ["1902-1263", "1263", "a-b"])
def test_screen_rejects_a_bad_seed_range(monkeypatch, tmp_path, seeds):
    out = tmp_path / "screen.jsonl"
    with pytest.raises(SystemExit) as exc:
        _run_screen(
            monkeypatch, "--config", "c.yml", "--out", str(out), "--seeds", seeds
        )

    assert exc.value.code == 2
    assert not out.exists()


def test_write_seeds_rejects_a_missing_out_file(monkeypatch, tmp_path):
    seeds_path = tmp_path / "seeds.json"
    with pytest.raises(SystemExit) as exc:
        _run_screen(
            monkeypatch,
            "--out",
            str(tmp_path / "missing.jsonl"),
            "--write-seeds",
            str(seeds_path),
        )

    assert exc.value.code == 2
    assert not seeds_path.exists()


def test_example_config_composes_with_the_readme_env_vars(monkeypatch):
    rlinf = pytest.importorskip("rlinf")
    hydra = pytest.importorskip("hydra")
    from omegaconf import OmegaConf

    repo = Path(rlinf.__file__).resolve().parents[1]
    hub = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("REPO_PATH", str(repo))
    monkeypatch.setenv("RLINF_HUB_PATH", str(hub))
    monkeypatch.setenv("EMBODIED_PATH", str(repo / "examples/embodiment"))

    with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.1"):
        cfg = hydra.compose(
            config_name="robotwin_adjust_bottle_ppo_openpi_pi05_extra_seeds"
        )
    env = OmegaConf.to_container(cfg, resolve=True)["env"]

    assert Path(env["train"]["seeds_path"]).resolve() == SEEDS_PATH
    assert Path(env["eval"]["seeds_path"]).is_file()


def test_rlinf_robotwin_env_reads_the_seeds_from_its_seeds_path():
    robotwin_env = pytest.importorskip("rlinf.envs.sim.robotwin.robotwin_env")
    from omegaconf import OmegaConf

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
