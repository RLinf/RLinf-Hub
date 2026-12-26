# FastTD3

[English](README.md) | [简体中文](README.zh-CN.md)

Train [FastTD3](https://arxiv.org/abs/2505.22642) on MuJoCo Warp Hopper or Humanoid with [RLinf ce1128578](https://github.com/RLinf/RLinf/commit/ce1128578c8beaeb17f46dff9e77c2ddeeceab52). The default uses one synchronous CPU worker. Linux also supports an experimental single-process run on one dedicated GPU.

## Install

Start Bash in the Hub root with write access to its parent. Both `../RLinf-fasttd3` and `.venv` must be unused paths. Run the whole block and stop on any failure. Keep this shell open after activation. Keep the editable RLinf checkout so Warp can read its XML assets. No rendering or pretrained weights are required.

```bash
[[ ! -e .venv && ! -L .venv ]] &&
mkdir ../RLinf-fasttd3 &&
git clone https://github.com/RLinf/RLinf.git ../RLinf-fasttd3 &&
git -C ../RLinf-fasttd3 checkout --detach ce1128578c8beaeb17f46dff9e77c2ddeeceab52 &&
mkdir .venv &&
python3.12 -m venv .venv &&
source .venv/bin/activate &&
python -m pip install -e ../RLinf-fasttd3 torch==2.8.0 numpy==2.2.6 ray==2.61.0 hydra-core==1.3.8 &&
python -m pip install -r algorithms/fasttd3/requirements.txt
```

## Run on CPU

Use a dedicated host with no other jobs or Ray services. The [Hydra recipe](configs/train.yaml) defaults to one CPU worker. The driver and worker register the `fasttd3` policy loss through `RLINF_EXT_MODULE`. The commands below start Ray locally and print a fresh path for the Hopper checkpoint.

```bash
export PYTHONPATH="$PWD/algorithms/fasttd3${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=rlinf_fasttd3 OMP_NUM_THREADS=1 RAY_ADDRESS=local
(
  set -e
  mkdir -p outputs
  out=$(mktemp -d "$PWD/outputs/fasttd3.XXXXXXXX")
  printf 'Hopper checkpoint %s\n' "$out/hopper.pt"
  python -m rlinf_fasttd3.train checkpoint="$out/hopper.pt"
  python -m rlinf_fasttd3.train training.task=humanoid
  python -m rlinf_fasttd3.train resume="$out/hopper.pt" steps=3
)
```

Each vector step collects one transition from each of four worlds. After six steps on either task, the summary fields `transitions`, `critic` and `actor` are 24, 5 and 2. The last command reads the first Hopper checkpoint and adds three steps without writing a checkpoint. The totals reach 36, 8 and 4. The reward sum covers only the current run. Set `worker=false` to train in the driver.

Keep all `training` fields unchanged on resume. Checkpoints store networks, Adam state, counters, completed replay and random generator states. Warp resets every world on restart and discards unfinished multi-step returns. The `discarded` counter counts starting transitions lost when Warp resets. Solver history and partial episodes do not carry over.

## Recipe

Hopper maps 11 state values to 3 controls in ±1. Humanoid maps 45 to 17 in ±0.4. Each action chunk contains one step. A time limit bootstraps from the final state. Termination always disables bootstrapping. Set `training.n` for multi-step returns and `training.capacity` for rows per world. Updates start after both `training.batch` and `training.warmup` complete rows are available across worlds.

This independent implementation follows the [clipped double Q variant](https://github.com/younggyoseo/FastTD3/tree/229ed59bbf43ea2f7a2d5d90d1076314839944d7). It smooths the online actor’s next action, projects both target distributions and keeps the one with lower expected return. Target critics track every critic update. The actor updates every `training.delay` critic steps.

The smoke recipe uses four worlds, 64-unit layers, 33 atoms, fixed exploration noise and Adam. It omits the reference’s large parallel batches, 101-atom default, observation normalization, AdamW schedule and GPU optimizations.

## Verification

Run the offline CPU tests from the Hub root after the exports above. Expect 35 passing tests, including partial resets and checkpoint restart.

```bash
pytest -q algorithms/fasttd3/tests
```

On an Apple M5 CPU with seed 917, one RLinf worker ran six vector steps per task with a four-step time limit. The logged `run_reward_sum` over 24 transitions was about 23.9095 for Hopper and 29.0347 for Humanoid. Use these numbers only to check the smoke run.

The policy loss accepts only `twin_q_values`. Standard policy inputs and masks are unsupported. Use only the fields in the recipe. Training defaults to CPU with reward scale 1.

## Experimental single GPU training

Both tasks ran on a dedicated Tesla T4 under Linux with Python 3.12.3, PyTorch 2.8.0+cu128, NumPy 2.2.6, MuJoCo and mujoco-warp 3.17.0, and warp-lang 1.16.0. After installation, check that your PyTorch build supports CUDA 12.8 and that the driver is compatible.

Obtain exclusive access to one physically isolated full GPU. A visibility mask alone cannot guarantee exclusivity. CUDA workers are disabled because this RLinf revision does not reserve a Ray GPU for the worker. Run in one direct process. CUDA supports only one-step returns (`training.n=1`).

Before launch, have the allocator export `FASTTD3_GPU_UUID` as the full GPU UUID including the `GPU-` prefix. Set `FASTTD3_PCI_BUS_ID` through the allocator using Warp’s hexadecimal format with an eight-digit domain, a two-digit bus and a two-digit device separated by colons. Omit the function suffix.

Run from the Hub root. Each task gets a fresh temporary directory. A successful restart replaces the checkpoint in that directory.

```bash
export PYTHONPATH="$PWD/algorithms/fasttd3"
export RLINF_EXT_MODULE=rlinf_fasttd3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0
export LOCAL_RANK=0 WORLD_SIZE=1 FASTTD3_EXCLUSIVE=1
(
  set -e
  for task in hopper humanoid; do
    out=$(mktemp -d)
    python -u -m rlinf_fasttd3.train backend=cuda worker=false training.n=1 \
      training.task="$task" steps=6 checkpoint="$out/state" hydra.run.dir="$out/6"
    python -u -m rlinf_fasttd3.train backend=cuda worker=false training.n=1 \
      training.task="$task" steps=3 checkpoint="$out/state" hydra.run.dir="$out/3" resume="$out/state"
  done
)
```

Both tasks used seed 917 and four worlds. After six vector steps, the summary fields `transitions`, `critic` and `actor` were 24, 5 and 2. After three more steps, they were 36, 8 and 4. Resume on the same GPU with the same runtime. Warp creates a fresh physical world.

The driver checks the devices and shared stream. Exit immediately on CUDA failure. After any run, have the allocator confirm process exit and release the GPU. Fault checks used simulation or host exceptions. They did not induce driver failures. The four-step time limit makes these checks useful for training and restart verification only. They establish no learning or throughput gains.

When calling `train` inside an outer `execution("cuda")` scope, choose a new checkpoint name on a filesystem that supports hard links. Publication raises `FileExistsError` if the name already exists, including symbolic links. You can read the new file immediately for diagnostics. Treat it as provisional until the outer scope exits successfully and discard it on failure. The standalone driver can still replace an existing checkpoint after successful teardown.
