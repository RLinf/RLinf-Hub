# MimicNow
[English](README.md) | [简体中文](README.zh-CN.md)

Train and evaluate a Unitree G1 motion tracking policy on one GPU with [MimicNow](https://github.com/wangyenjen/MimicNow) and RLinf `6cd9c1fae`. The [paper](https://arxiv.org/abs/2612.39768) uses 129,514 BONES-SEED clips at 50 Hz.

One RLinf worker runs collection, world model fitting, imagined actor and critic updates, curriculum scheduling and checkpoint export. Both the driver and worker load `loss_type=mimicnow` via `RLINF_EXT_MODULE`. The actor resolves the loss directly from the registry during CUDA graph capture. It backpropagates through survival-weighted returns with a terminal value bootstrap. PPO inputs are unsupported.

The adapter imports the pinned [MimicNow modules](https://github.com/wangyenjen/MimicNow/tree/65c65b76ae11dc5a28e3cc659590c08c7c6b797e/mimicnow) for the simulator, networks, replay, optimizer and failure sampler. The original evaluator runs after worker shutdown.

## Installation

Start at the Hub root in a fresh shell with Git, uv, a C compiler, Python 3.12 headers and a CUDA 13 compatible driver. Use a new work directory and keep the same shell for all steps. The overlay keeps RLinf dependencies separate from the Isaac Lab environment.

```bash
export HUB_ROOT="$PWD"
export WORK="$HOME/mimicnow-work"
mkdir -p "$WORK"
export MIMICNOW_SOURCE="$WORK/MimicNow"
git clone https://github.com/wangyenjen/MimicNow.git "$MIMICNOW_SOURCE"
git -C "$MIMICNOW_SOURCE" checkout 65c65b76ae11dc5a28e3cc659590c08c7c6b797e
git clone https://github.com/RLinf/RLinf.git "$WORK/RLinf"
git -C "$WORK/RLinf" checkout 6cd9c1fae9b71e9063e107a6a1ceb54efe918d8c
bash "$MIMICNOW_SOURCE/tools/setup_env.sh"
export PY="$MIMICNOW_SOURCE/.venv/bin/python"
uv pip install --python "$PY" --target "$WORK/overlay" ray -r algorithms/mimicnow/requirements.txt
export PYTHONPATH="$HUB_ROOT/algorithms/mimicnow:$WORK/RLinf:$WORK/overlay"
export RAY_ADDRESS=local RAY_USAGE_STATS_ENABLED=0
export RLINF_EXT_MODULE=rlinf_mimicnow OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## Offline tests

Check registration, gradients and configuration on CPU before downloading the dataset.

```bash
env -u MIMICNOW_SOURCE -u MIMICNOW_RUN CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q algorithms/mimicnow/tests
```

Expect 24 passes. Two checks require the prepared dataset and finished run and are skipped here.

## Data preparation

Request [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) access and set `HF_TOKEN` before downloading. Set `CUDA_VISIBLE_DEVICES` to one assigned GPU UUID before running these commands. The last command warms the compilation cache by running a short training job. The archive and prepared data used about 36 GiB combined, excluding the environment and checkpoints.

```bash
(
  cd "$MIMICNOW_SOURCE" || exit 1
  unset PYTHONPATH RLINF_EXT_MODULE
  "$PY" tools/download_bones_seed.py
  "$PY" tools/prepare_bones_seed.py --workers 8 --clip-indices configs/bones_seed_paper_129514_indices.txt
  "$PY" tools/prepare_curricula.py
  "$PY" scripts/warm_cache.py --cache-dir runs/code_cache
)
```

Check that `data/bones_seed/g1_50hz/library.json` in MimicNow lists 47,333,530 frames.

## Usage

Use a new output directory. [g1.yaml](configs/g1.yaml) sets seed 0, 5,027 iterations and a 3,600 s training limit. Stopping early fails verification.

The commands below convert the assigned UUID to a physical GPU index in this shell. RLinf uses the physical host rank even when PyTorch sees the device as `cuda:0`. Use a host where the assigned GPU is visible to both Ray and the evaluator.

```bash
rank=$(nvidia-smi --id="${CUDA_VISIBLE_DEVICES:?Set one GPU UUID}" --query-gpu=index --format=csv,noheader)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$rank"
export MIMICNOW_RUN="$WORK/hub-run"
"$PY" -m rlinf_mimicnow.train source="$MIMICNOW_SOURCE" output="$MIMICNOW_RUN" gpu_rank="$rank" cache="$MIMICNOW_SOURCE/runs/code_cache"
"$PY" -m pytest -q algorithms/mimicnow/tests
```

Expect 26 passes. Check `metrics.jsonl` for scalar training logs and `summary.json` for the evaluation. The launcher checks the SHA-256 of the EMA policy in `final.pt`, the clip count, failure list, mean return and body position error.

## Resume training

Use `intermediate.pt` at iteration 300 or `learner.pt` at the end of training. Set `save_at=0` to disable the intermediate save. Set `iterations` to a higher cumulative target and keep the seed unchanged. The example runs five more updates.

```bash
"$PY" -m rlinf_mimicnow.train source="$MIMICNOW_SOURCE" output="$WORK/resumed" gpu_rank="$rank" cache="$MIMICNOW_SOURCE/runs/code_cache" resume="$MIMICNOW_RUN/intermediate.pt" iterations=305 evaluate=false
```

Expect `start_iteration=300` and `iteration=305` in the new summary. A warm restart restores the networks, target critic, three optimizers, EMA, gradient history and schedule counters. It starts fresh simulation episodes and rebuilds replay, search and sampler state. This changes the trajectory and adds warmup steps.

## Results

We used one NVIDIA B200, Python 3.12, PyTorch 2.11.0+cu130 and Ray 2.61.0. All four policies used seed 0. We evaluated their EMA checkpoints locally on the same 129,514 clips. We evaluated the official checkpoint and trained and evaluated the native baseline with MimicNow `850c56aad`. Both Hub runs used `65c65b76a` for training and evaluation with identical settings.

| Policy | Failed clips | Normalized return | Mean body position RMSE (mm) |
| --- | ---: | ---: | ---: |
| Official checkpoint | 0 | 0.954637 | 28.257 |
| Native training, 5,027 iterations | 0 | 0.954718 | 28.602 |
| RLinf worker, 5,027 iterations, run 1 | 1 | 0.953877 | 28.431 |
| RLinf worker, 5,027 iterations, run 2 | 0 | 0.954555 | 28.423 |

Run 1 failed on `crawl_ff_start_180_R_001__A218_M` after 509 of 597 steps (10.18 s). The other three policies completed the clip. The curriculum uses elapsed time, so training can vary even with a fixed seed.

| Hub run | Worker start to checkpoint (s) | Training including startup and shutdown (s) | Evaluation (s) |
| --- | ---: | ---: | ---: |
| 1 | 973.44 | 998.50 | 418.96 |
| 2 | 1,301.52 | 1,327.69 | 409.36 |

Both runs used a warm cache and exceeded the paper’s 900 s training budget. Results cover a single seed and do not establish a speedup or generalization to unseen motions.
