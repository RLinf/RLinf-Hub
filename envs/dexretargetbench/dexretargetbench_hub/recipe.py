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

import json
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import h2r_io
import hydra
import numpy as np
import ray
from omegaconf import DictConfig
from rlinf.scheduler import Cluster, NodePlacementStrategy, Worker

from .controller import run_probe

CUBOID_TASK_ID = "2167df9ed04eba35382594537e42c6611a98fcc7ff404c9451284cfb43b00b33"


class CuboidWorker(Worker):
    def evaluate(self, socket_path: str, task_id: str) -> dict:
        return run_probe(socket_path, task_id)


def _bench(*args: str) -> None:
    subprocess.run(["h2r-bench", *args], check=True, timeout=120)


def evaluate(
    task: Path, spec: Path, output: Path, controller: Callable[[str], dict]
) -> tuple[dict, dict]:
    rollout = output / "rollout"
    with tempfile.TemporaryDirectory(prefix="h2r-") as directory:
        socket_path = Path(directory) / "eval.sock"
        with subprocess.Popen(
            [
                "h2r-bench",
                "evaluate-server",
                f"task={task}",
                f"spec={spec}",
                f"output={rollout}",
                f"socket={socket_path}",
                "backend=mujoco",
                "mode=sim",
                "seeds=[0]",
                "workers=1",
                "video.enabled=false",
            ]
        ) as server:
            try:
                deadline = time.monotonic() + 60
                while not socket_path.exists():
                    if server.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("DexRetargetBench server did not start")
                    time.sleep(0.05)
                trace = controller(str(socket_path))
                if server.wait(timeout=60):
                    raise RuntimeError("DexRetargetBench evaluation failed")
            finally:
                if server.poll() is None:
                    server.kill()
    scores = output / "scores"
    _bench(
        "score-evaluation",
        "--run",
        str(rollout),
        "--spec",
        str(spec),
        "--output",
        str(scores),
    )
    report = json.loads(
        (scores / "seed-0" / "metrics.json").read_text(encoding="utf-8")
    )
    return trace, report


def compare(
    native: dict, worker: dict, native_report: dict, worker_report: dict
) -> dict:
    for key in (
        "seed",
        "finger_column",
        "joint_layout",
        "body_names",
        "tick_stride",
        "end_tick",
    ):
        if native[key] != worker[key]:
            raise ValueError(f"Different evaluation {key}")
    if native["seed"] != 0:
        raise ValueError("Expected evaluation seed 0")
    stride, end_tick = native["tick_stride"], native["end_tick"]
    if stride < 1 or end_tick < 1:
        raise ValueError("Invalid benchmark tick limits")
    for trace in (native, worker):
        frames = trace["frames"]
        if (
            len(frames) < 3
            or frames[-1]["done"] is not True
            or not frames[-1].get("reason")
            or any(frame["done"] is not False for frame in frames[:-1])
        ):
            raise ValueError("Expected one terminal frame at the end of each trace")
        for index, frame in enumerate(frames[:-1]):
            if frame["tick"] != index * stride:
                raise ValueError("Missing or repeated state tick")
        terminal = frames[-1]
        previous = frames[-2]["tick"]
        if not (
            previous < terminal["tick"] <= min(previous + stride, end_tick)
            and (terminal["reason"] != "target_end" or terminal["tick"] == end_tick)
        ):
            raise ValueError("Unexpected terminal tick")
    state_max_abs = 0.0
    expected_bodies = set(native["body_names"])
    if not expected_bodies:
        raise ValueError("Expected at least one tracked body")
    # Free robot joints have seven positions and six velocities. The rigid
    # cuboid has no articulated coordinates; its body observation has 13 values.
    controls = [mode for _, mode in native["joint_layout"]]
    widths = {
        "robot_q": len(controls) + 6 * controls.count("pose"),
        "robot_dq": len(controls) + 5 * controls.count("pose"),
        "object_q": 0,
        "object_dq": 0,
        **{("body", name): 13 for name in expected_bodies},
    }
    native_finger = []
    worker_finger = []
    for left, right in zip(native["frames"], worker["frames"], strict=True):
        for key in ("seed", "done", "tick", "reason"):
            if left.get(key) != right.get(key):
                raise ValueError(f"Different evaluation {key}: {left} vs {right}")
        if left["seed"] != native["seed"]:
            raise ValueError("Frame seed does not match the episode")
        if left["done"]:
            continue
        if any(frame["bodies"].keys() != expected_bodies for frame in (left, right)):
            raise ValueError("Different tracked body sets")
        for key, a, b in [
            *(
                (key, left[key], right[key])
                for key in ("robot_q", "robot_dq", "object_q", "object_dq")
            ),
            *(
                (("body", name), values, right["bodies"][name])
                for name, values in left["bodies"].items()
            ),
        ]:
            a, b = np.asarray(a), np.asarray(b)
            shape = (widths[key],)
            if a.shape != shape or b.shape != shape:
                raise ValueError(f"Unexpected state array shape: {key}")
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("Expected finite state arrays")
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=0, equal_nan=False)
            state_max_abs = max(
                state_max_abs, float(np.max(np.abs(np.subtract(a, b)), initial=0))
            )
        native_finger.append(left["robot_q"][native["finger_column"]])
        worker_finger.append(right["robot_q"][worker["finger_column"]])
    response = min(
        max(abs(q - values[0]) for q in values)
        for values in (native_finger, worker_finger)
    )
    if response < 0.01:
        raise ValueError("The live cuboid simulation did not move the commanded finger")
    metrics = native_report["metrics"]
    if not metrics or metrics != worker_report["metrics"]:
        raise ValueError("Official scores differ or are missing")
    return {
        "case": "dexterhand_cuboid",
        "seed": native["seed"],
        "ticks": len(native["frames"]),
        "state_frames": len(native_finger),
        "terminal_match": True,
        "terminal_reason": native["frames"][-1]["reason"],
        "state_max_abs": state_max_abs,
        "finger_response_rad": response,
        "official_metrics": metrics,
        "official_metrics_match": True,
    }


@hydra.main(version_base="1.3", config_path="../configs", config_name="cuboid")
def main(cfg: DictConfig) -> None:
    task = Path(cfg.task).resolve()
    task_id = h2r_io.load_task(task).task_id
    if task_id != CUBOID_TASK_ID:
        raise ValueError("Expected the pinned LeanRetarget cuboid task ID")
    output = Path(cfg.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    spec = output / "spec"
    _bench("prepare-metrics", f"task={task}", f"output={spec}")
    native, native_report = evaluate(
        task, spec, output / "native", lambda path: run_probe(path, task_id)
    )
    try:
        group = CuboidWorker.create_group().launch(
            Cluster(num_nodes=1),
            name="cuboid_eval",
            placement_strategy=NodePlacementStrategy([0]),
        )
        worker, worker_report = evaluate(
            task,
            spec,
            output / "worker",
            lambda path: group.evaluate(path, task_id).wait()[0],
        )
    finally:
        ray.shutdown()
    result = compare(native, worker, native_report, worker_report)
    (output / "parity.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
