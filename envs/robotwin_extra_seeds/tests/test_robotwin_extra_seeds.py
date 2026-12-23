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


@pytest.mark.parametrize(
    "tail",
    ['{"seed": 12', '{"seed": 1264, "accepted": true}'],
    ids=["cut-off-record", "whole-record"],
)
def test_screen_resumes_after_a_line_left_without_newline(monkeypatch, tmp_path, tail):
    out = tmp_path / "screen.jsonl"
    out.write_text('{"seed": 1263, "accepted": true}\n' + tail, encoding="utf-8")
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

    lines = out.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["seed"] for line in lines] == [1263, 1264, 1265]


class _Task:
    """RoboTwin's task surface that ``judge`` drives."""

    def __init__(self, plan_success=True, check_success=True, fail=None):
        self.plan_success = plan_success
        self._check_success = check_success
        self._fail = fail
        self.closed = 0

    def setup_demo(self, now_ep_num, seed, **args):
        pass

    def play_once(self):
        if self._fail:
            raise self._fail

    def check_success(self):
        return self._check_success

    def close_env(self):
        self.closed += 1


@pytest.mark.parametrize(
    ("task", "accepted", "status"),
    [
        (_Task(), True, "accepted"),
        (_Task(plan_success=False), False, "expert_fail"),
        (_Task(check_success=False), False, "expert_fail"),
        (_Task(fail=RuntimeError("unstable")), False, "RuntimeError"),
    ],
)
def test_judge_applies_robotwin_acceptance_rule(task, accepted, status):
    rec = screen.judge(task, {}, seed=1263, ep_num=0)

    assert (rec["accepted"], rec["status"]) == (accepted, status)
    assert rec.get("error") == ("unstable" if status == "RuntimeError" else None)
    assert task.closed == 1


def test_judge_logs_a_teardown_failure_and_keeps_the_decision(caplog):
    task = _Task()
    task.close_env = lambda: 1 / 0

    rec = screen.judge(task, {}, seed=1263, ep_num=0)

    assert rec["accepted"] is True
    assert "close_env failed after seed 1263" in caplog.text


@pytest.mark.parametrize("seeds", ["1902-1263", "1263", "a-b"])
def test_screen_rejects_a_bad_seed_range(monkeypatch, tmp_path, seeds):
    out = tmp_path / "screen.jsonl"
    with pytest.raises(SystemExit) as exc:
        _run_screen(
            monkeypatch, "--config", "c.yml", "--out", str(out), "--seeds", seeds
        )

    assert exc.value.code == 2
    assert not out.exists()


@pytest.mark.parametrize(
    ("log", "same_path"),
    [
        (None, False),
        ('{"seed": 12', False),
        ('{"seed": 1263, "accepted": true}\n', True),
    ],
    ids=["missing", "no-complete-record", "same-path"],
)
def test_write_seeds_refuses_a_log_it_cannot_export(
    monkeypatch, tmp_path, log, same_path
):
    out = tmp_path / "screen.jsonl"
    if log is not None:
        out.write_text(log, encoding="utf-8")
    seeds_path = out if same_path else tmp_path / "seeds.json"

    with pytest.raises(SystemExit) as exc:
        _run_screen(monkeypatch, "--out", str(out), "--write-seeds", str(seeds_path))

    assert exc.value.code == 2
    if log is not None:
        assert out.read_text(encoding="utf-8") == log
    if not same_path:
        assert not seeds_path.exists()


def test_rlinf_recipe_composes_with_the_readme_override(monkeypatch):
    rlinf = pytest.importorskip("rlinf")
    hydra = pytest.importorskip("hydra")
    from omegaconf import OmegaConf

    repo = Path(rlinf.__file__).resolve().parents[1]
    monkeypatch.setenv("REPO_PATH", str(repo))
    monkeypatch.setenv("EMBODIED_PATH", str(repo / "examples/embodiment"))

    config_dir = repo / "examples/embodiment/config"
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
        cfg = hydra.compose(
            config_name="robotwin_adjust_bottle_ppo_openpi_pi05",
            overrides=[f"env.train.seeds_path={SEEDS_PATH}"],
        )
    env = OmegaConf.to_container(cfg, resolve=True)["env"]

    assert Path(env["train"]["seeds_path"]) == SEEDS_PATH
    assert Path(env["eval"]["seeds_path"]).is_file()


def test_the_config_fragment_points_at_the_seed_file(monkeypatch):
    omegaconf = pytest.importorskip("omegaconf")
    monkeypatch.setenv("RLINF_HUB_PATH", str(Path(__file__).resolve().parents[3]))

    fragment = omegaconf.OmegaConf.load(CONFIG_DIR / "extra_seeds.yaml")

    assert Path(fragment.seeds_path).resolve() == SEEDS_PATH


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
