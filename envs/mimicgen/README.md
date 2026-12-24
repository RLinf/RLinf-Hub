# MimicGen Panda Stack

[English](README.md) | [简体中文](README.zh-CN.md)

Replay the recorded actions from [MimicGen](https://github.com/NVlabs/mimicgen/tree/c0fbff22ba40060f05a917a80817f3f5c20731e7) `Stack_D0` in native MuJoCo and one RLinf 0.3.0 CPU worker. This example covers the single-arm Panda source episode `demo_0`. Training, data generation and DexMimicGen are outside its scope.

## Install

Use Python 3.11 with Git and uv. At the Hub root, install the CPU environment and fetch the [public source file](https://huggingface.co/datasets/amandlek/mimicgen_datasets/blob/33016f8a62c02334f929f2913af8fdd2a8a129e1/source/stack.hdf5) into a temporary directory. The episode includes its model XML. Robosuite supplies the meshes.

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install --torch-backend cpu rlinf==0.3.0 -r envs/mimicgen/requirements.txt
export MIMICGEN_STACK_DATASET="$(mktemp -d)/stack.hdf5"
curl -fL https://huggingface.co/datasets/amandlek/mimicgen_datasets/resolve/33016f8a62c02334f929f2913af8fdd2a8a129e1/source/stack.hdf5 -o "$MIMICGEN_STACK_DATASET"
```

## Run

From the Hub root, launch the [replay config](configs/stack.yaml) in a fresh process. It starts a local Ray cluster and loads the simulator separately in the driver and worker. Both restore the XML and first 45-element state, then apply all seven-dimensional delta `OSC_POSE` actions at 20 Hz with rendering disabled.

```bash
export PYTHONPATH="$PWD/envs/mimicgen${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ADDRESS=local RAY_TMPDIR=/tmp OMP_NUM_THREADS=1 MUJOCO_GL=disable
python -m mimicgen_hub.replay dataset="$MIMICGEN_STACK_DATASET"
```

Check the JSON summary for `reward_done_success="exact"` and `native_worker_max_abs` at or below `1e-10`. Append `mode=native` to inspect the simulator alone. The optional task zoo warning does not affect Stack.

## Verification and results

The CPU run on macOS arm64 with robosuite 1.4.1 and MuJoCo 2.3.7 replayed all 87 actions. The native simulator and worker produced identical states, rewards, done flags and success flags. The first success came at action 82 counting from zero. All five final actions succeeded.

The simulator's success flags matched the recorded sparse rewards at every step. The maximum absolute difference from the stored state components was about 0.003724. The source file stores pre-action states, so this comparison excludes the final simulated state. The worker comparison includes it.

For offline tests, install pytest and run the first command below after installation. The second command also exercises the public episode on a local worker. Keep the exports from the previous steps.

```bash
env -u MIMICGEN_STACK_DATASET python -m pytest -q envs/mimicgen/tests
python -m pytest -q envs/mimicgen/tests
```

Expect 13 passes and one skip offline, and 14 passes with the dataset.
