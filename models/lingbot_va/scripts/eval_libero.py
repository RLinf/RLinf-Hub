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

"""LIBERO evaluation entry for the LingBot-VA RLinf-Hub adapter.

The generic RLinf evaluation worker keeps only the last wrapped observation
of a chunk. LingBot-VA advances its native KV cache with every executed
chunk's per-step observations, so this entry drives RLinf's LiberoEnv itself
and hands each chunk's raw observations to the adapter. Use it for fixed
sample replay (max_chunks=2) or full episodes until success or truncation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from lingbot_va.observation import format_env_observation, format_raw_step_observation
from omegaconf import DictConfig
from rlinf.envs.sim.libero.libero_env import LiberoEnv
from rlinf.models import get_model
from rlinf.utils.ext_module import load_user_extension_module

logger = logging.getLogger("lingbot_va.eval")


def _sha256(array: Any) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _resolve_reset_state_id(
    suite_name: str, task_id: int, init_state_index: int
) -> tuple[int, str]:
    """Map (task_id, init_state_index) to LIBERO's global reset state id."""
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[suite_name]()
    num_tasks = suite.get_num_tasks()
    if not 0 <= task_id < num_tasks:
        raise ValueError(
            f"task_id {task_id} is outside {suite_name}'s {num_tasks} tasks."
        )
    init_states = suite.get_task_init_states(task_id)
    if not 0 <= init_state_index < len(init_states):
        raise ValueError(
            f"init_state_index {init_state_index} is outside task {task_id}'s "
            f"{len(init_states)} initial states."
        )
    offset = sum(len(suite.get_task_init_states(i)) for i in range(task_id))
    return offset + init_state_index, str(suite.get_task(task_id).language)


def _build_env(cfg: DictConfig, reset_state_id: int) -> LiberoEnv:
    env_cfg = cfg.env
    env_cfg.specific_reset_id = reset_state_id
    return LiberoEnv(
        cfg=env_cfg,
        num_envs=int(env_cfg.total_num_envs),
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
    )


def _run_episode(
    model: Any,
    env: LiberoEnv,
    cfg: DictConfig,
    output_dir: Path,
    episode_index: int,
) -> dict[str, Any]:
    """Run one episode, capped by max_chunks when it is set."""
    obs, _ = env.reset()
    prompt = str(obs["task_descriptions"][0])
    episode: dict[str, Any] = {"index": episode_index, "prompt": prompt}
    initial = format_env_observation(obs, 0, prompt)
    raw_initial = format_raw_step_observation(env.current_raw_obs[0])
    episode["initial_observation"] = {
        "matches_raw_observation": all(
            np.array_equal(initial[key], raw_initial[key]) for key in initial
        ),
        "cameras": {
            key: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": _sha256(value),
            }
            for key, value in initial.items()
        },
    }
    logger.info(
        "episode %d reset: prompt=%r elapsed=%s initial_match=%s",
        episode_index,
        prompt,
        int(env.elapsed_steps[0]),
        episode["initial_observation"]["matches_raw_observation"],
    )

    max_chunks = cfg.eval.max_chunks
    max_chunks = None if max_chunks is None else int(max_chunks)
    max_steps = int(cfg.env.max_episode_steps)
    model.reset_episode(0, prompt)
    chunks: list[dict[str, Any]] = []
    executed: list[np.ndarray] = []
    done = False
    success: bool | None = None
    termination_reason: str | None = None
    episode_steps = 0
    chunk_index = 0
    while not done and episode_steps < max_steps:
        if max_chunks is not None and chunk_index >= max_chunks:
            termination_reason = "max_chunks"
            break
        started = time.perf_counter()
        actions, _ = model.predict_action_batch(obs, mode="eval")
        infer_seconds = time.perf_counter() - started
        controls = actions[0].detach().cpu().numpy().astype(np.float32, copy=False)
        state = model._episode_states[0]
        native_action = np.asarray(state.prev_model_action, dtype=np.float32)
        raw_obs_list: list[dict[str, Any]] = []
        for step_index in range(controls.shape[0]):
            obs, _reward, terminations, truncations, _infos = env.step(
                controls[step_index : step_index + 1], auto_reset=False
            )
            raw_obs_list.append(env.current_raw_obs[0])
            episode_steps += 1
            if bool(terminations[0]) or episode_steps >= max_steps:
                done = True
                success = bool(terminations[0])
                termination_reason = "success" if success else "max_steps"
                break
            if bool(truncations[0]):
                done = True
                success = False
                termination_reason = "truncation"
                break
        executed.append(controls[: len(raw_obs_list)])
        chunk_report: dict[str, Any] = {
            "index": chunk_index,
            "infer_seconds": infer_seconds,
            "native_action_shape": list(native_action.shape),
            "native_action_sha256": _sha256(native_action),
            "native_action_min": float(native_action.min()),
            "native_action_max": float(native_action.max()),
            "controls_shape": list(controls.shape),
            "controls_sha256": _sha256(controls),
            "executed_steps": len(raw_obs_list),
            "env_elapsed_steps": int(env.elapsed_steps[0]),
            "episode_done": done,
        }
        if raw_obs_list:
            first_frame = format_raw_step_observation(raw_obs_list[0])
            chunk_report["first_key_frame_sha256"] = {
                key: _sha256(value) for key, value in first_frame.items()
            }
        chunks.append(chunk_report)
        logger.info(
            "episode %d chunk %d: controls=%s infer=%.2fs executed=%d "
            "elapsed=%d done=%s",
            episode_index,
            chunk_index,
            tuple(controls.shape),
            infer_seconds,
            len(raw_obs_list),
            int(env.elapsed_steps[0]),
            done,
        )
        if done:
            break
        prepared = time.perf_counter()
        model.record_chunk_observations(0, raw_obs_list, native_action)
        chunk_report["kv_update"] = {
            "frames": len(state.pending_kv[0]),
            "state_sha256": _sha256(state.pending_kv[1]),
            "prepare_seconds": time.perf_counter() - prepared,
        }
        chunk_index += 1

    episode["chunks"] = chunks
    if executed:
        joined = np.concatenate(executed, axis=0)
        episode["executed_controls"] = {
            "shape": list(joined.shape),
            "dtype": str(joined.dtype),
            "sha256": _sha256(joined),
        }
        if bool(cfg.eval.save_arrays):
            np.save(output_dir / f"executed_controls_ep{episode_index}.npy", joined)
    episode["episode"] = {
        "done": done,
        "success": success,
        "termination_reason": termination_reason,
        "steps": episode_steps,
        "chunks_executed": len(chunks),
    }
    if chunks:
        infer_times = [float(chunk["infer_seconds"]) for chunk in chunks]
        episode["timing"] = {
            "first_chunk_infer_seconds": infer_times[0],
            "mean_chunk_infer_seconds": float(np.mean(infer_times)),
            "total_infer_seconds": float(np.sum(infer_times)),
        }
    logger.info(
        "episode %d finished: done=%s success=%s reason=%s steps=%d chunks=%d",
        episode_index,
        done,
        success,
        termination_reason,
        episode_steps,
        len(chunks),
    )
    return episode


@hydra.main(
    version_base="1.1",
    config_path="../configs",
    config_name="libero_10_eval",
)
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )
    load_user_extension_module()
    if str(cfg.model.model_type) != "lingbotva":
        raise ValueError(
            f"This entry evaluates model_type=lingbotva, got {cfg.model.model_type!r}."
        )
    suite_name = str(cfg.env.task_suite_name)
    task_id = int(cfg.eval.task_id)
    init_state_index = int(cfg.eval.init_state_index)
    reset_state_id, language = _resolve_reset_state_id(
        suite_name, task_id, init_state_index
    )
    output_dir = Path(cfg.eval.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes = int(cfg.eval.episodes)
    if episodes < 1:
        raise ValueError(f"eval.episodes must be >= 1, got {episodes}.")
    report: dict[str, Any] = {
        "format_version": 2,
        "kind": "rlinf_lingbot_va_libero_eval",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "identifiers": {
            "suite": suite_name,
            "task_id": task_id,
            "init_state_index": init_state_index,
            "reset_state_id": reset_state_id,
            "seed": int(cfg.env.seed),
            "task_language": language,
        },
        "env": {
            "num_envs": int(cfg.env.total_num_envs),
            "num_steps_wait": int(cfg.env.num_steps_wait),
            "camera_heights": int(cfg.env.init_params.camera_heights),
            "camera_widths": int(cfg.env.init_params.camera_widths),
            "max_episode_steps": int(cfg.env.max_episode_steps),
            "max_chunks": cfg.eval.max_chunks,
            "episodes": episodes,
        },
        "model": {"model_type": str(cfg.model.model_type)},
    }
    env = _build_env(cfg, reset_state_id)
    model = get_model(cfg.model)
    if model is None:
        raise RuntimeError(
            "model_type 'lingbotva' is not registered; export "
            "RLINF_EXT_MODULE=lingbot_va and put models/lingbot_va on PYTHONPATH."
        )
    started = time.perf_counter()
    episode_reports: list[dict[str, Any]] = []
    try:
        for episode_index in range(episodes):
            episode_reports.append(
                _run_episode(model, env, cfg, output_dir, episode_index)
            )
        backend = getattr(model, "_backend", None)
        if backend is not None:
            report["worker"] = dict(backend.info)
            report["worker_memory"] = backend.stats()
    finally:
        close = getattr(model, "close", None)
        if callable(close):
            close()
        env.close()
    report["elapsed_seconds"] = time.perf_counter() - started
    report["episodes"] = episode_reports
    completed = [ep for ep in episode_reports if ep["episode"]["done"]]
    successes = [ep for ep in completed if ep["episode"]["success"]]
    report["summary"] = {
        "episodes": len(episode_reports),
        "completed": len(completed),
        "successes": len(successes),
        "success_rate": (len(successes) / len(completed)) if completed else None,
        "total_steps": sum(ep["episode"]["steps"] for ep in episode_reports),
        "total_chunks": sum(ep["episode"]["chunks_executed"] for ep in episode_reports),
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("wrote %s", report_path)


if __name__ == "__main__":
    main()
