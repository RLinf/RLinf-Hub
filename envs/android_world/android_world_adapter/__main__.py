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

"""Replay AndroidWorld actions on an existing or new emulator."""

import argparse
import json
from pathlib import Path

import yaml

from .launcher import emulator
from .session import AndroidWorldSession


def main() -> None:
    """Replay JSON actions on an existing or newly launched Android emulator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("actions", nargs="+", type=json.loads)
    parser.add_argument("--console-port", type=int, default=5554)
    parser.add_argument("--grpc-port", type=int, default=8554)
    parser.add_argument(
        "--avd", help="Start this prepared AVD headlessly instead of attaching"
    )
    parser.add_argument(
        "--software",
        action="store_true",
        help="Boot --avd without CPU or GPU acceleration",
    )
    parser.add_argument(
        "--boot-timeout", type=int, default=120, help="ADB boot timeout in seconds"
    )
    parser.add_argument(
        "--emulator-setup",
        action="store_true",
        help="Run first-time AndroidWorld app setup",
    )
    args = parser.parse_args()
    from android_world import registry
    from android_world.env import env_launcher, json_action

    tasks = registry.TaskRegistry()
    available = tasks.get_registry(tasks.ANDROID_WORLD_FAMILY)
    if args.task not in available:
        parser.error(f"Unknown AndroidWorld task: {args.task}")
    task_cls = available[args.task]
    task = task_cls(task_cls.generate_random_params())
    try:
        actions = [json_action.JSONAction(**item) for item in args.actions]
    except (TypeError, ValueError) as error:
        parser.error(f"Invalid AndroidWorld action: {error}")
    config = Path(__file__).parents[1] / "configs/session.yaml"
    options = yaml.safe_load(config.read_text())
    ports = {"console_port": args.console_port, "grpc_port": args.grpc_port}
    with emulator(
        avd=args.avd, timeout=args.boot_timeout, software=args.software, **ports
    ) as adb:
        env = env_launcher.load_and_setup_env(
            **ports,
            adb_path=adb,
            emulator_setup=args.emulator_setup,
        )
        with AndroidWorldSession(env, task, **options) as session:
            state = session.reset()
            print(task.goal, state.pixels.shape)
            for action in actions:
                transition = session.step(action)
                state = transition.next_observation
                if transition.action_error:
                    print(transition.action_error)
                print(action.action_type, state.pixels.shape, len(state.ui_elements))
                if action.action_type == "status":
                    break
            score = session.evaluate()
    print("score", score)


if __name__ == "__main__":
    main()
