# MimicGen Panda Stack

[English](README.md) | [简体中文](README.zh-CN.md)

Replay the recorded Panda actions from [MimicGen](https://github.com/NVlabs/mimicgen/tree/c0fbff22ba40060f05a917a80817f3f5c20731e7) `Stack_D0` in native MuJoCo and one RLinf 0.3.0 CPU worker. This example covers the single-arm source episode `demo_0`. Training, data generation and DexMimicGen are outside its scope.

## Install

Use Python 3.11, Git, curl and uv 0.7 or later. Run all commands from the RLinf-Hub root in the same shell. Create and activate the CPU environment.

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install --torch-backend cpu rlinf==0.3.0 -r envs/mimicgen/requirements.txt
```

For offline tests, skip to [Verification and results](#verification-and-results). For replay, download the [public source file](https://huggingface.co/datasets/amandlek/mimicgen_datasets/blob/33016f8a62c02334f929f2913af8fdd2a8a129e1/source/stack.hdf5) to a temporary directory. The file includes the model XML. Robosuite supplies the meshes.

```bash
export MIMICGEN_STACK_DATASET="$(mktemp -d)/stack.hdf5"
curl -fL https://huggingface.co/datasets/amandlek/mimicgen_datasets/resolve/33016f8a62c02334f929f2913af8fdd2a8a129e1/source/stack.hdf5 -o "$MIMICGEN_STACK_DATASET"
```

## Run

Keep `.venv` active and `MIMICGEN_STACK_DATASET` exported. The replay command loads [configs/stack.yaml](configs/stack.yaml) by default. Use Hydra overrides to set `dataset` and select `mode=worker` (default) or `mode=native` (simulator only).

```bash
export PYTHONPATH="$PWD/envs/mimicgen${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ADDRESS=local RAY_TMPDIR=/tmp OMP_NUM_THREADS=1 MUJOCO_GL=disable
python -m mimicgen_hub.replay dataset="$MIMICGEN_STACK_DATASET"
```

In worker mode, check the JSON summary for `"reward_done_success": "exact"` and `native_worker_max_abs` at or below `1e-10`. A warning about the optional task zoo does not affect Stack.

In worker mode the driver starts a local Ray cluster. The native simulator and the worker both restore the recorded XML and the initial 45-element state. The driver sends one 7-dimensional delta `OSC_POSE` action per worker call and closes the simulator after replay. The simulation runs at 20 Hz with rendering disabled.

## Verification and results

With `.venv` active at the Hub root, install pytest and run the offline tests on synthetic data.

```bash
uv pip install pytest
PYTHONPATH="$PWD/envs/mimicgen${PYTHONPATH:+:$PYTHONPATH}" env -u MIMICGEN_STACK_DATASET python -m pytest -q envs/mimicgen/tests
```

All offline tests passed. The public episode test was skipped.

To include the public episode, download the file and export `MIMICGEN_STACK_DATASET` as shown above. Run the full suite with a local CPU worker.

```bash
uv pip install pytest
export PYTHONPATH="$PWD/envs/mimicgen${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ADDRESS=local RAY_TMPDIR=/tmp OMP_NUM_THREADS=1 MUJOCO_GL=disable
python -m pytest -q envs/mimicgen/tests
```

All tests passed on macOS arm64 with robosuite 1.4.1 and MuJoCo 2.3.7. Linux CPU replay remains unverified.

The native simulator and worker produced identical states, rewards, done flags and success flags across all 87 actions. The first success came at action 82 counting from zero. All five final actions succeeded.

The simulator's success flags matched the recorded sparse rewards at every step. The maximum absolute difference from the recorded state components was about 0.003724. The source file stores pre-action states, so this comparison excludes the final simulated state. The worker comparison includes it.
