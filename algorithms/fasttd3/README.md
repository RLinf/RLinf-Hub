# FastTD3

[English](README.md) | [简体中文](README.zh-CN.md)

Train [FastTD3](https://arxiv.org/abs/2505.22642) on MuJoCo Warp Hopper or Humanoid with [RLinf ce1128578](https://github.com/RLinf/RLinf/commit/ce1128578c8beaeb17f46dff9e77c2ddeeceab52). The default runs one synchronous CPU worker through Ray; Linux also supports single-process training on one CUDA GPU (`backend=cuda worker=false`).

This compact smoke configuration (4 parallel worlds, 64-unit MLPs, 33 atoms, 4-step horizon, fixed exploration noise, and Adam) verifies training and checkpoint resume. Full-scale benchmark settings (large parallel batches, 101 atoms, observation normalization, and AdamW schedules) are outside this scope.

## Install

Run all commands in this guide from the **RLinf-Hub repository root** in Bash, with write access to its parent directory. Keep the editable RLinf checkout at `../RLinf-fasttd3` so MuJoCo Warp can read its XML assets. No rendering backend or pretrained weights are needed.

The setup below is safe to re-run if interrupted and installs `pytest` for verification:

```bash
if [[ ! -d ../RLinf-fasttd3/.git ]]; then
  git clone https://github.com/RLinf/RLinf.git ../RLinf-fasttd3
fi
git -C ../RLinf-fasttd3 checkout --detach ce1128578c8beaeb17f46dff9e77c2ddeeceab52
if [[ ! -x .venv/bin/python ]]; then
  python3.12 -m venv .venv
fi
source .venv/bin/activate
python -m pip install -e ../RLinf-fasttd3 torch==2.8.0 numpy==2.2.6 ray==2.61.0 hydra-core==1.3.8 pytest
python -m pip install -r algorithms/fasttd3/requirements.txt
```

## Run on CPU

From the RLinf-Hub repository root with `.venv` active, export `PYTHONPATH` and `RLINF_EXT_MODULE` so both the driver and the Ray worker register the `fasttd3` policy loss. The block below starts a local Ray session, trains Hopper for 6 vector steps, runs Humanoid for 6 steps, and resumes Hopper for 3 more steps:

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/algorithms/fasttd3${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=rlinf_fasttd3 OMP_NUM_THREADS=1 RAY_ADDRESS=local
(
  set -e
  mkdir -p outputs
  out=$(mktemp -d "$PWD/outputs/fasttd3.XXXXXXXX")
  printf 'Hopper checkpoint: %s\n' "$out/hopper.pt"
  python -m rlinf_fasttd3.train checkpoint="$out/hopper.pt"
  python -m rlinf_fasttd3.train training.task=humanoid
  python -m rlinf_fasttd3.train resume="$out/hopper.pt" steps=3
)
```

Each run logs a summary line on completion, for example:

```text
[2026-12-28 12:48:03,592][__main__][INFO] - FastTD3 {'transitions': 24, 'critic': 5, 'actor': 2, 'discarded': 0, 'run_reward_sum': 23.909489154815674}
```

Each vector step collects one transition from each of 4 worlds. After 6 steps on either task, `transitions`, `critic`, and `actor` reach `24`, `5`, and `2`. The third command loads the Hopper checkpoint and runs 3 additional steps without overwriting the checkpoint file, bringing the totals to `36`, `8`, and `4`. Set `worker=false` to run directly in the driver process.

Keep all `training.*` fields unchanged when resuming. Checkpoints store network weights, Adam state, step counters, completed replay transitions, and RNG states. On restart, MuJoCo Warp resets every world and drops unfinished multi-step returns, counting lost starting transitions in `discarded`.

## Recipe

This independent implementation follows the [clipped double-Q variant](https://github.com/younggyoseo/FastTD3/tree/229ed59bbf43ea2f7a2d5d90d1076314839944d7). Hopper maps 11 state values to 3 actions in `[-1, 1]`, and Humanoid maps 45 state values to 17 actions in `[-0.4, 0.4]`. Each action chunk contains one step. Timeouts bootstrap from the pre-reset observation, while terminations disable bootstrapping.

During each critic update, the online actor proposes smoothed next actions, both target critics project their return distributions, and the update selects the full distribution with lower expected return. Target critics track every critic update via Polyak averaging (`training.tau`), and the actor updates every `training.delay` critic steps.

Key Hydra overrides in [configs/train.yaml](configs/train.yaml):

| Key | Default | Description |
|---|---|---|
| `backend` | `cpu` | Execution device (`cpu` or `cuda`) |
| `worker` | `true` | Run inside a Ray `FastTD3Worker` (`false` runs in the driver; required for `cuda`) |
| `steps` | `6` | Vector steps to run in this invocation |
| `checkpoint` | `null` | Output path for atomic checkpoint save |
| `resume` | `null` | Checkpoint path to resume from |
| `training.task` | `hopper` | MuJoCo Warp task (`hopper` or `humanoid`) |
| `training.seed` | `917` | Environment and learner RNG seed |
| `training.worlds` | `4` | Number of parallel simulator worlds |
| `training.horizon` | `4` | Maximum episode length before timeout reset |
| `training.n` | `1` | Multi-step return horizon (`1` required on `cuda`) |
| `training.capacity` | `256` | Replay rows stored per world |
| `training.batch` / `training.warmup` | `8` / `8` | Minibatch size and completed rows required before updates start |
| `training.delay` | `2` | Critic updates per actor update |

The registered `fasttd3` policy loss accepts only `twin_q_values`; standard policy inputs and masks raise `NotImplementedError`.

## Verification

From the RLinf-Hub repository root with `.venv` active, run the offline CPU test suite:

```bash
source .venv/bin/activate
PYTHONPATH="$PWD/algorithms/fasttd3" RLINF_EXT_MODULE=rlinf_fasttd3 python -m pytest -q algorithms/fasttd3/tests
```

Expect 27 passing tests covering policy-loss registration, distributional projection, multi-step replay, partial resets, Hydra integer override normalization, RLinf commit-drift detection, CUDA device validation, atomic checkpoint saves, and checkpoint resume.

### CPU smoke results

On an Apple Silicon CPU with seed `917`, 4 worlds, and a 4-step horizon, one `FastTD3Worker` ran 6 vector steps per task (`transitions=24`, `critic=5`, `actor=2`). Logged `run_reward_sum` values were about `23.9095` for Hopper and `29.0347` for Humanoid. Use these values only to confirm smoke-run behavior.

## Single-GPU CUDA training

On Linux with a CUDA-enabled PyTorch install, expose one GPU with standard `CUDA_VISIBLE_DEVICES`. Run in a single direct process (`worker=false`) with single-step returns (`training.n=1`), because this RLinf revision does not reserve a Ray GPU for `FastTD3Worker` and CUDA replay supports `n=1` only.

From the RLinf-Hub repository root, activate `.venv`, preserve any existing `PYTHONPATH`, and run 6 training steps plus a 3-step checkpoint resume for both tasks:

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/algorithms/fasttd3${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=rlinf_fasttd3
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(
  set -e
  for task in hopper humanoid; do
    out=$(mktemp -d)
    python -u -m rlinf_fasttd3.train backend=cuda worker=false training.n=1 \
      training.task="$task" steps=6 checkpoint="$out/state.pt" hydra.run.dir="$out/6"
    python -u -m rlinf_fasttd3.train backend=cuda worker=false training.n=1 \
      training.task="$task" steps=3 checkpoint="$out/state.pt" hydra.run.dir="$out/3" resume="$out/state.pt"
  done
)
```

### GPU smoke results

Both tasks ran on one NVIDIA Tesla T4 on Linux with Python 3.12.3, PyTorch 2.8.0+cu128, NumPy 2.2.6, MuJoCo and `mujoco-warp` 3.17.0, and `warp-lang` 1.16.0 using seed `917` and 4 worlds. After 6 vector steps, `transitions`, `critic`, and `actor` were `24`, `5`, and `2`; after 3 resumed steps, they reached `36`, `8`, and `4`. Resume on the same GPU and runtime environment; MuJoCo Warp resets the worlds on restart.
