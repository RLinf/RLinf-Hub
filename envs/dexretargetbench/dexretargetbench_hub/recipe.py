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
import math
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

from .controller import run_probe, validate_frame, validate_identity

CUBOID_TASK_ID = "2167df9ed04eba35382594537e42c6611a98fcc7ff404c9451284cfb43b00b33"
STATE_ATOL = 1e-10


class CuboidWorker(Worker):
    """Run the same cuboid probe through RLinf worker placement."""

    def evaluate(self, socket_path: str, task_id: str) -> dict:
        """Return the benchmark protocol trace."""
        return run_probe(socket_path, task_id)


def _bench(*args: str) -> None:
    subprocess.run(["h2r-bench", *args], check=True, timeout=120)


def evaluate(
    task: Path, spec: Path, output: Path, controller: Callable[[str], dict]
) -> tuple[dict, dict]:
    """Run and score one fresh seeded rollout."""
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


def _official_metrics(report: dict, frame_count: int, episode_id: str) -> dict:
    metrics = report.get("metrics")
    required = {
        "object_position_error_cm",
        "object_orientation_error_deg",
        "success_rate_pct",
    }
    if (
        report.get("task_id") != CUBOID_TASK_ID
        or type(report.get("seed")) is not int
        or report["seed"] != 0
        or report.get("episode_id", episode_id) != episode_id
        or report.get("complete_valid_rollout") is not True
        or report.get("termination_reason") != "target_end"
        or report.get("n_frames") != frame_count
        or not isinstance(metrics, dict)
        or not required <= metrics.keys()
    ):
        raise ValueError("Invalid official score report")
    for name, metric in metrics.items():
        if not isinstance(metric, dict) or "value" not in metric:
            raise ValueError("Invalid official score metric")
        status, value, count = (
            metric.get("status"),
            metric["value"],
            metric.get("n_valid"),
        )
        if (
            status == "valid"
            and type(value) in (float, int)
            and math.isfinite(value)
            and value >= 0
            and (not name.endswith("_pct") or value <= 100)
            and type(count) is int
            and count > 0
        ):
            continue
        if (
            name not in required
            and status in ("deferred", "not_applicable", "no_contact")
            and value is None
            and type(count) is int
            and count == 0
        ):
            continue
        raise ValueError("Invalid official score metric")
    return metrics


def compare(
    native: dict, worker: dict, native_report: dict, worker_report: dict
) -> dict:
    """Require complete probe traces and matching valid cuboid scores."""
    for key in (
        "seed",
        "episode_id",
        "initial_targets",
        "step_targets",
        "finger_column",
        "joint_layout",
        "body_names",
        "tick_stride",
        "end_tick",
    ):
        if native[key] != worker[key]:
            raise ValueError(f"Different evaluation {key}")
    stride, end_tick = native["tick_stride"], native["end_tick"]
    if (
        type(stride) is not int
        or type(end_tick) is not int
        or stride < 1
        or end_tick < 1
    ):
        raise ValueError("Invalid benchmark tick limits")
    for trace in (native, worker):
        validate_identity(trace, trace["episode_id"])
        frames = trace["frames"]
        if (
            len(frames) < 3
            or frames[-1]["done"] is not True
            or not frames[-1].get("reason")
            or any(frame["done"] is not False for frame in frames[:-1])
        ):
            raise ValueError("Expected one terminal frame at the end of each trace")
        for index, frame in enumerate(frames):
            validate_frame(frame, index, stride, end_tick)
            validate_identity(frame, trace["episode_id"])
    state_max_abs = 0.0
    expected_bodies = set(native["body_names"])
    if not expected_bodies:
        raise ValueError("Expected at least one tracked body")
    # Free robot joints have seven positions and six velocities. The rigid
    # cuboid has no articulated coordinates; its body observation has 13 values.
    controls = [mode for _, mode in native["joint_layout"]]
    if len({name for name, _ in native["joint_layout"]}) != len(controls):
        raise ValueError("Duplicate joint names in the evaluation layout")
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
            if any(
                not isinstance(values, list) or len(values) != widths[key]
                for values in (a, b)
            ):
                raise ValueError(f"Unexpected state array shape: {key}")
            if any(
                type(value) not in (int, float)
                or (type(value) is int and abs(value) > 2**53)
                for values in (a, b)
                for value in values
            ):
                raise ValueError(
                    f"Expected numeric state coordinates safe in float64: {key}"
                )
            a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("Expected finite state arrays")
            state_max_abs = max(
                state_max_abs, float(np.max(np.abs(np.subtract(a, b)), initial=0))
            )
            if state_max_abs > STATE_ATOL:
                raise ValueError(f"State parity exceeded tolerance: {key}")
        native_finger.append(left["robot_q"][native["finger_column"]])
        worker_finger.append(right["robot_q"][worker["finger_column"]])
    response = min(
        max(abs(q - values[0]) for q in values)
        for values in (native_finger, worker_finger)
    )
    if response < 0.01:
        raise ValueError("The live cuboid simulation did not move the commanded finger")
    frame_count = end_tick // stride + 1
    metrics = _official_metrics(native_report, frame_count, native["episode_id"])
    if metrics != _official_metrics(worker_report, frame_count, worker["episode_id"]):
        raise ValueError("Official scores differ")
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
