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

import socket
import time

from h2r_io import client

FINGER = "left_index_PIP"
FINGER_TARGET = 0.5
METHOD = "rlinf-cuboid-probe"
CONTROL_DT_S = 1 / 30


def probe_targets(hello: dict, task_id: str) -> tuple[dict, list[str], int]:
    """Derive commands and the tracked coordinates from the benchmark layout."""
    if hello.get("protocol") != client.PROTOCOL or hello.get("task_id") != task_id:
        raise ValueError("Unexpected evaluation protocol or task ID")
    names = hello["joint_names"]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate joint names in the evaluation layout")
    poses = []
    targets = {}
    for name, control, limited, bounds in zip(
        names,
        hello["joint_controls"],
        hello["ctrl_limited"],
        hello["ctrl_range"],
        strict=True,
    ):
        if control == "pose":
            poses.append(name)
        elif control == "position":
            if name == FINGER and (
                not limited or not (bounds[0] <= 0 and FINGER_TARGET <= bounds[1])
            ):
                raise ValueError(f"{FINGER} cannot follow the probe targets")
            targets[name] = min(max(0.0, bounds[0]), bounds[1]) if limited else 0.0
        else:
            raise ValueError(f"Unsupported control mode: {control}")
    if poses != ["left_wrist_joint", "right_wrist_joint"] or FINGER not in targets:
        raise ValueError("Expected the floating-wrist Sharpa Wave cuboid task")
    x, y, z = hello["environment"]["table"]["pos_m"]
    for name, dy in zip(poses, (-0.15, 0.15), strict=True):
        targets[name] = [x, y + dy, z + 0.35, 1.0, 0.0, 0.0, 0.0]
    bodies = list(hello["object"]["parts"].values())
    finger_column = names.index(FINGER) + 6 * sum(
        names.index(name) < names.index(FINGER) for name in poses
    )
    return targets, bodies, finger_column


def _connect(stream: socket.socket, path: str) -> None:
    deadline = time.monotonic() + 10
    while True:
        try:
            stream.connect(path)
            return
        except (FileNotFoundError, ConnectionRefusedError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def validate_frame(frame: dict, index: int, stride: int, end_tick: int) -> None:
    """Check that the fixed cuboid probe reaches the planned endpoint."""
    tick = frame["tick"]
    expected_tick = min(index * stride, end_tick)
    if type(tick) is not int or tick != expected_tick:
        raise ValueError("Missing or repeated state tick")
    if tick == end_tick:
        if frame["done"] is not True or frame.get("reason") != "target_end":
            raise ValueError("Expected target_end at the terminal tick")
    elif frame["done"] is not False:
        raise ValueError("Unexpected terminal frame before target_end")


def validate_identity(message: dict, episode_id: str) -> None:
    """Reject frames or handshakes for a different seed or episode."""
    if type(message.get("seed")) is not int or message["seed"] != 0:
        raise ValueError("Expected integer seed 0")
    if message.get("episode_id", episode_id) != episode_id:
        raise ValueError("Unexpected episode ID")


def run_probe(socket_path: str, task_id: str) -> dict:
    """Run a single episode using the benchmark's socket protocol."""
    with socket.socket(socket.AF_UNIX) as stream:
        stream.settimeout(120)
        _connect(stream, socket_path)
        hello = client.receive(stream)
        initial, bodies, finger_column = probe_targets(hello, task_id)
        stride = round(CONTROL_DT_S / hello["dt_s"])
        end_tick = hello["end_tick"]
        if stride < 1 or type(end_tick) is not int or end_tick < 1:
            raise ValueError("Invalid benchmark tick limits")
        [episode] = hello["episodes"]
        episode_id = episode["episode_id"]
        validate_identity(episode, episode_id)
        client.send(
            stream,
            client.start_request(
                hello,
                method=METHOD,
                controller={"name": "fixed-finger-probe"},
                initial_robot={episode_id: initial},
                control_dt_s=CONTROL_DT_S,
                bodies=bodies,
            ),
        )
        command = {**initial, FINGER: FINGER_TARGET}
        trace = []
        while True:
            frames = client.receive(stream)
            if frames.get("type") != "frames":
                raise ValueError(f"Evaluation server did not return frames: {frames}")
            [frame] = frames["episodes"]
            validate_frame(frame, len(trace), stride, end_tick)
            validate_identity(frame, episode_id)
            if frames["done"] is not frame["done"]:
                raise ValueError("Inconsistent terminal state")
            trace.append(frame)
            if frames["done"]:
                break
            client.send(
                stream,
                {
                    "type": "step",
                    "commands": {
                        episode_id: {"tick": frame["tick"], "joint_targets": command}
                    },
                },
            )
    return {
        "seed": episode["seed"],
        "episode_id": episode_id,
        "initial_targets": initial,
        "step_targets": command,
        "finger_column": finger_column,
        "body_names": bodies,
        "tick_stride": stride,
        "end_tick": end_tick,
        "joint_layout": list(
            zip(hello["joint_names"], hello["joint_controls"], strict=True)
        ),
        "frames": trace,
    }
