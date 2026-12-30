# DexMimicGen two-arm threading

[English](README.md) | [简体中文](README.zh-CN.md)

Replay a recorded [DexMimicGen](https://github.com/NVlabs/dexmimicgen) `TwoArmThreading` episode with two Panda arms. The replay script sends each 14-dimensional action to native robosuite 1.5.1 and to an RLinf 0.3.0 worker and compares their simulator states, rewards, done flags and task success. This example covers CPU replay on Linux only. Rendering, policy inference, RL training, GPU simulation, other tasks and other platforms are untested.

## Install

Install Git, curl, uv and EGL libraries (`libegl1` on Debian or Ubuntu). Run the commands from the RLinf-Hub root in the same shell. Rendering is disabled, but MuJoCo still loads a graphics backend at import time. Use `MUJOCO_GL=egl` on a headless host. OSMesa is untested.

Keep the virtual environment outside directories named `dexmimicgen` or `dexmimicgen_environments`. The upstream replay code rewrites these path components and can break robosuite mesh paths.

Create the virtual environment and install the dependencies. The temporary directory may use a small `/tmp` filesystem and may disappear after a reboot. To keep the environment, source and dataset, set `DEXMIMICGEN_HOME` on the first line to the absolute path of a persistent directory with at least 5 GB free. Stop if directory creation fails.

```bash
DEXMIMICGEN_HOME="$(mktemp -d)" && export DEXMIMICGEN_HOME
uv venv --seed --python 3.12 "$DEXMIMICGEN_HOME/venv"
source "$DEXMIMICGEN_HOME/venv/bin/activate"
uv pip install --torch-backend cpu rlinf==0.3.0 -r envs/dexmimicgen/requirements.txt pytest
```

For replay, fetch the upstream simulator source and the 3.91 GB [TwoArmThreading dataset](https://huggingface.co/datasets/MimicGen/dexmimicgen_datasets). The checkout supplies the registered task, its meshes and the upstream state restoration helper.

```bash
git clone https://github.com/NVlabs/dexmimicgen.git "$DEXMIMICGEN_HOME/source"
git -C "$DEXMIMICGEN_HOME/source" checkout 940e8a1b3ad70eb1925ada6b364b197de6bb2af9
export DEXMIMICGEN_DATASET="$DEXMIMICGEN_HOME/threading.hdf5"
curl -fL --retry 2 https://huggingface.co/datasets/MimicGen/dexmimicgen_datasets/resolve/181967e10c6277a653e7c9761f3978312af3646a/generated/two_arm_threading.hdf5 -o "$DEXMIMICGEN_DATASET"
```

## Run

The [Hydra config](configs/threading.yaml) defaults to `demo_0` and `check_recording=false`. Set `demo=demo_1` to replay another episode in the same file.

```bash
export PYTHONPATH="$PWD/envs/dexmimicgen:$DEXMIMICGEN_HOME/source"
export RAY_ADDRESS=local MUJOCO_GL=egl OMP_NUM_THREADS=1
python -m dexmimicgen_hub.replay dataset="$DEXMIMICGEN_DATASET"
```

The default run printed this JSON summary for `demo_0`. Action numbers start at one. Expect `native_worker_max_abs=0.0`. The OpenBLAS kernel can affect `native_recorded_max_abs`.

```json
{
  "steps": 196,
  "first_success_action": 192,
  "final_success": true,
  "final_reward": 1.0,
  "native_recorded_max_abs": 0.1414321039228179,
  "native_recorded_peak": {
    "actions_completed": 98,
    "state_index": 61
  },
  "native_worker_max_abs": 0.0
}
```

### Check the recording exactly (optional)

`native_recorded_max_abs` reports the largest absolute difference between native and recorded pre-action state components. The result depends on the OpenBLAS kernel. With the default OpenBLAS kernel, `native_recorded_peak` for `demo_0` occurred before action 99 (after 98 actions) at index 61, the tripod’s angular velocity about the Y axis (0.141432 rad/s difference).

Replay always checks worker and native states for exact equality. With `check_recording=true`, replay also exits with an error at the first difference between the native state and the recording. Run this check if your CPU and OpenBLAS build support the `Haswell` kernel.

```bash
OPENBLAS_CORETYPE=Haswell python -m dexmimicgen_hub.replay dataset="$DEXMIMICGEN_DATASET" check_recording=true
```

Add `demo=demo_1` to repeat the check on the second episode. With `OPENBLAS_CORETYPE=Haswell`, all 377 pre-action states across `demo_0` and `demo_1` matched the recordings exactly.

## Verification and results

Keep the virtual environment from Install active. The offline suite checks input validation, replay comparisons and worker cleanup. The command uses `env -u DEXMIMICGEN_DATASET` to skip the public episode even if the dataset is already available.

```bash
PYTHONPATH="$PWD/envs/dexmimicgen" env -u DEXMIMICGEN_DATASET python -m pytest -q envs/dexmimicgen/tests
```

After installation and the dataset download, run the live CPU worker test directly.

```bash
export DEXMIMICGEN_DATASET="$DEXMIMICGEN_HOME/threading.hdf5"
export PYTHONPATH="$PWD/envs/dexmimicgen:$DEXMIMICGEN_HOME/source"
export RAY_ADDRESS=local MUJOCO_GL=egl OMP_NUM_THREADS=1
python -m pytest -q envs/dexmimicgen/tests
```

The offline suite passed 29 tests and skipped the public episode. With the dataset, all 30 tests passed.
