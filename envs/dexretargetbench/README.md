# DexRetargetBench cuboid evaluation

[English](README.md) | [简体中文](README.zh-CN.md)

Run the [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench) cuboid task from [LeanRetarget](https://github.com/lean-retarget/lean-retarget) with an RLinf worker. The worker sends joint targets to the benchmark over a Unix socket. The benchmark owns the physics and scoring.

The recipe compares a fixed 30 Hz finger-motion probe in-process and in one local RLinf worker, using the same CPU MuJoCo task and seed. It verifies the free-wrist target layout, observes finger motion, and compares state, termination and official per-episode metrics. The probe does not attempt to manipulate the object; a task failure is expected. No LeanRetarget policy, FlashSAC training, or GPU backend is included.

## Setup

Use Linux, Python 3.11 and `uv`. Tested with RLinf `f75a329e` and MuJoCo 4.0.1. Run from the RLinf-Hub root:

```bash
git clone https://github.com/DexRetargetBench/h2r-bench.git ../h2r-bench
git -C ../h2r-bench checkout --detach 3793625abe3feb899710dcf5956d4fd34e878660
git clone --branch v1.1.0 --depth 1 https://github.com/lean-retarget/lean-retarget.git ../lean-retarget
uv venv --python 3.11
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
uv pip install 'rlinf @ git+https://github.com/RLinf/RLinf.git@f75a329e13c585dfe6669ee4bd4fef38480cf0df'
uv pip install -e ../h2r-bench/packages/h2r-io -e ../h2r-bench -r envs/dexretargetbench/requirements.txt
```

Only the cuboid task directory is used from LeanRetarget. Keep it intact so `h2r_io` can verify its IDs and file hashes; its data and robot assets retain their [upstream licenses](https://github.com/lean-retarget/lean-retarget/blob/96126a8/examples/README.md#sources-and-licenses).

## Run

Run the offline tests first, then start the live CPU evaluation with a new output directory:

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/envs/dexretargetbench${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ADDRESS=local OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=disable
python -m pytest -q envs/dexretargetbench/tests &&
  python -m dexretargetbench_hub.recipe \
  task="$(realpath ../lean-retarget/examples/dexterhand_cuboid)" \
  output="$PWD/outputs/dexretargetbench-cuboid"
```

## Verification

Expect 40 offline tests to pass before the evaluation starts.

Use a new output directory for each run. `parity.json` reports the maximum absolute state error (required `≤ 1e-10`), finger movement (required `≥ 0.01 rad`), termination reason and official metrics. Both runs' raw evidence is under `native/` and `worker/`.

With seed 0, each controller received 599 state messages and one terminal message. The state difference was zero, the finger moved 0.5 rad, and both episodes reached `target_end`. The scorer reported identical official metrics over 600 recorded frames, with 0% object tracking success as expected for this probe.
