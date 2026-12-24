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

"""Check scheduling independently of emulator and model availability."""

import json
import sys

import pytest
from run_groups import run_groups

_LAUNCH = """
import sys
import time
from pathlib import Path

worker, goal, folder = sys.argv[1:]
root = Path(folder).parent
lock = root / (worker + '.busy')
lock.mkdir()
try:
    print(worker, goal)
    Path(folder, 'ready').touch()
    if goal == 'first':
        deadline = time.monotonic() + 10
        while not (root / '0002' / 'ready').exists():
            if time.monotonic() > deadline:
                raise TimeoutError('Second worker did not start concurrently')
            time.sleep(0.01)
    if goal == 'failure':
        raise SystemExit(9)
finally:
    lock.rmdir()
"""


def test_parallel_queues_preserve_order_and_failures(tmp_path):
    output = tmp_path / "groups"
    jobs = ["first", "failure", "repeat", "repeat"]
    code = run_groups(["left", "right"], jobs, output, [sys.executable, "-c", _LAUNCH])
    assert code == 1
    plan = json.loads((output / "plan.json").read_text())
    assert [job["goal"] for job in plan] == jobs
    assert [job["worker"] for job in plan] == ["left", "right"] * 2
    assert len({job["directory"] for job in plan}) == len(jobs)
    for job, expected in zip(plan, [0, 9, 0, 0], strict=True):
        folder = output / job["directory"]
        assert int((folder / "exit-code").read_text()) == expected
        assert (folder / "launcher.log").read_text().strip() == (
            job["worker"] + " " + job["goal"]
        )
    with pytest.raises(FileExistsError):
        run_groups(["left"], jobs, output, [sys.executable])


def test_one_worker_and_duplicate_worker(tmp_path):
    out = tmp_path / "batch"
    command = [sys.executable, "-c", _LAUNCH]
    with pytest.raises(ValueError):
        run_groups(["left", "left"], ["one"], out, command)
    assert run_groups(["left"], ["one", "two"], out, command) == 0
