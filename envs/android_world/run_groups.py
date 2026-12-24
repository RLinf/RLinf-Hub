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


"""Run whole AndroidWorld groups on independent, preassigned workers."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run_groups(workers, groups, output, command):
    """Give each worker one serial queue. Keep failed jobs in the original plan."""
    if not groups or not workers or not command or len(set(workers)) != len(workers):
        raise ValueError("Provide groups, distinct workers and a launcher")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    queues = {worker: [] for worker in workers}
    plan = []
    for i, goal in enumerate(groups):
        worker = workers[i % len(workers)]
        directory = output / f"{i + 1:04d}"
        directory.mkdir()
        queues[worker].append((goal, directory))
        plan.append({"worker": worker, "goal": goal, "directory": directory.name})
    (output / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))

    def collect(worker):
        failed = False
        for goal, directory in queues[worker]:
            with (directory / "launcher.log").open("xb") as log:
                result = subprocess.run(
                    [*command, worker, goal, str(directory)],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            (directory / "exit-code").write_text(f"{result.returncode}\n")
            failed |= result.returncode != 0
        return failed

    with ThreadPoolExecutor(max_workers=min(len(workers), len(groups))) as pool:
        failures = list(pool.map(collect, workers))
    return int(any(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="append", required=True)
    parser.add_argument("--group", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("command", nargs="+", help="Launcher and fixed arguments")
    args = parser.parse_args()
    raise SystemExit(run_groups(args.worker, args.group, args.output, args.command))
