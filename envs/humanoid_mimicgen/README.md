# HumanoidMimicGen G1 Push Button

[English](README.md) | [简体中文](README.zh-CN.md)

Replay one recorded G1 `LMPushButton` episode in the native [HumanoidMimicGen](https://github.com/NVlabs/humanoidmimicgen) simulator and compare it with one CPU worker managed by RLinf 0.3.0.

## Install

Install Python 3.12, Git, and uv. From the Hub root, create a virtual environment and install the CPU dependencies. The install provides the `hf` command, which downloads the episode and metadata from the [public replay dataset](https://huggingface.co/datasets/linkenv/humanoidmimicgen-g1-nine-task-action-replay).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
uv pip install --torch-backend cpu rlinf==0.3.0 -r envs/humanoid_mimicgen/requirements.txt
hf download linkenv/humanoidmimicgen-g1-nine-task-action-replay \
  --repo-type dataset --revision 64f43f1b72901dabec2c504fd608357529a7d631 \
  --include 'datasets/02_push_button/meta/*' --include 'datasets/02_push_button/data/*/*' \
  --local-dir "$PWD/hmg-replay"
```

## Run

From the Hub root on Linux, keep the same virtual environment active and use MuJoCo 3.2.6. The launcher defaults to EGL and runs both simulators without rendering. It replays the same recorded low-level actions from `episode_000000` in both environments and prints a JSON summary.

```bash
export RAY_ADDRESS=local RAY_TMPDIR=/tmp
export MUJOCO_GL="${MUJOCO_GL:-egl}" OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/envs/humanoid_mimicgen${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES="" python -m humanoid_mimicgen_hub.replay dataset="$PWD/hmg-replay/datasets/02_push_button"
```

## Verification

From the Hub root, run the offline tests for Hydra config loading, recorded actions and task validation. They need no simulator assets or running Ray cluster.

```bash
uv pip install pytest
PYTHONPATH="$PWD/envs/humanoid_mimicgen${PYTHONPATH:+:$PYTHONPATH}" \
  python -m pytest -q envs/humanoid_mimicgen/tests
```

The offline tests should pass. In the 1,249-step replay, the native simulator and worker matched rewards, termination, truncation, and task success. The JSON summary reported `native_worker_max_abs: 0.0`. Success first occurred at step 360 (zero-based), held for 20 steps in total, and was false at the final step.

The same run reports the maximum absolute difference between state components in the native replay and the saved trajectory. It first exceeded the upstream player's absolute tolerance of `1e-5` at step 338. Training, GPU simulation, and exact reproduction of the saved trajectory are outside the verified scope.
