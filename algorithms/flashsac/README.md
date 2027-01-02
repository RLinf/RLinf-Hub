# FlashSAC for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

Train and evaluate a [FlashSAC](https://arxiv.org/abs/2604.04539) policy on ManiSkill `PickCube-v1` with one GPU. The policy takes a 42-dimensional state and outputs a 4-dimensional `pd_ee_delta_pos` action (3D end-effector position delta and 1D gripper).

Tested with [RLinf `58eb11e7`](https://github.com/RLinf/RLinf/tree/58eb11e70a1132489ece9d76d98bc9723249bb75) and [FlashSAC `87edc906`](https://github.com/Holiday-Robot/FlashSAC/tree/87edc9061150ae9e962dd84e6544e27a1554b3ab). The adapter supports synchronous FP32 training, deterministic evaluation and checkpoint recovery. It does not support image observations, asynchronous updates or multi-GPU sharding.

## Install

Run all commands from the RLinf-Hub root on Linux x86-64. GPU simulation needs an NVIDIA driver and Vulkan/EGL (`libvulkan1`, `vulkan-tools`, `libegl1`). We tested Python `3.10.12`, PyTorch `2.11.0+cu128`, Ray `2.60.1`, ManiSkill `3.0.0b22`, SAPIEN `3.0.1` and Gymnasium `0.29.1`.

Clone the pinned RLinf commit into a sibling directory, install the ManiSkill embodied environment, and install this project's extra dependencies:

```bash
export RLINF_PATH="$(dirname "$PWD")/RLinf-58eb11e7"
git clone https://github.com/RLinf/RLinf.git "$RLINF_PATH"
git -C "$RLINF_PATH" checkout --detach 58eb11e70a1132489ece9d76d98bc9723249bb75
(cd "$RLINF_PATH" && bash requirements/install.sh embodied --env maniskill_libero)
source "$RLINF_PATH/.venv/bin/activate"
python -m pip install -r algorithms/flashsac/requirements.txt
```

Run this block in each new shell. `RLINF_EXT_MODULE` registers `flashsac_policy` in the driver and Ray workers. The registration command exits silently on success.

```bash
export RLINF_PATH="$(dirname "$PWD")/RLinf-58eb11e7"
source "$RLINF_PATH/.venv/bin/activate"
export REPO_PATH="$RLINF_PATH"
source "$RLINF_PATH/examples/embodiment/sim_env.sh" && setup_sim_env
export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
export PYTHONPATH="$PWD/algorithms/flashsac:$RLINF_PATH:$EMBODIED_PATH${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=flashsac
python -c 'import flashsac; flashsac.register()'
```

## Usage

### Train FlashSAC

The [default configuration](configs/maniskill_flashsac.yaml) collects `8` steps across `1,024` parallel environments (`8,192` transitions) per round. The default `125`-round run (`1.024M` transitions, `1,804` critic updates) verifies the training pipeline and writes to `results/flashsac_1m`:

```bash
python algorithms/flashsac/train_flashsac.py
```

For the reported benchmark, start a fresh run with the [full configuration](configs/experiment/flashsac.yaml). It enables diagnostics and extends the cosine learning-rate decay to `99,804` critic updates over `6,250` rounds. The `30` checkpoints in `results/flashsac/checkpoints` used about `45 GiB` including replay buffers; leave extra space for logs and temporary files:

```bash
python algorithms/flashsac/train_flashsac.py +experiment=flashsac
```

Keep `adv_type` and `loss_type` set to `embodied_sac`. FlashSAC samples uniform actions for the first `100,000` transitions, then repeats sampled Gaussian exploration noise for up to `16` environment steps. For every `1,024` transitions after warmup, it updates the critics twice and the actor once. Each update samples `2,048` transitions.

Both critics predict categorical return distributions over `101` atoms on `[-5, 5]`. Critic BatchNorm layers compute shared batch statistics across current and next states, so keep `actor.micro_batch_size` equal to `actor.global_batch_size`. The learner rescales raw rewards at sampling time and normalizes weights after each optimizer step.

### Resume training

To resume the full run at `5.12M` transitions (`global_step_625`), keep the same experiment configuration. RLinf restores the learner, optimizer, schedules, replay buffer, reward statistics and counters, while the simulator starts fresh episodes:

```bash
python algorithms/flashsac/train_flashsac.py +experiment=flashsac \
  runner.resume_dir="$PWD/results/flashsac/checkpoints/global_step_625" \
  runner.logger.log_path="$PWD/results/flashsac_resumed"
```

### Train the baselines

Run these commands separately on one GPU. The [PPO](configs/experiment/ppo4.yaml) and [SAC](configs/experiment/sac.yaml) overrides keep RLinf's native learners, use the same 4-dimensional controller as FlashSAC, and write to `results/ppo4` and `results/sac`:

```bash
python algorithms/flashsac/train_flashsac.py \
  --config-path "$EMBODIED_PATH/config" --config-dir "$PWD/algorithms/flashsac/configs" \
  --config-name maniskill_ppo_mlp +experiment=ppo4

python algorithms/flashsac/train_flashsac.py \
  --config-path "$EMBODIED_PATH/config" --config-dir "$PWD/algorithms/flashsac/configs" \
  --config-name maniskill_sac_mlp +experiment=sac
```

### Evaluate saved checkpoints

Training validates on `16` environments. For the table below, [evaluate.py](evaluate.py) runs each checkpoint on `256` fixed initial states for `50` steps per episode. Pass one or more run directories containing `tensorboard/config.yaml` and `checkpoints/`, and choose a fresh CSV output path each time:

```bash
python algorithms/flashsac/evaluate.py results/flashsac results/ppo4 results/sac \
  --output results/pickcube.csv
```

The [checkpoint schedule](configs/experiment/pickcube.yaml) saves all three methods every `204,800` transitions through `1.024M`. FlashSAC and PPO keep this interval through `5.12M`, then save at `10.24M`, `20.48M`, `30.72M`, `40.96M` and `51.20M`. A complete comparison yields `65` CSV rows (`30 + 30 + 5`). The evaluator checks that initial states match across rows.

`env_steps` counts training transitions. `success_once_rate` is the fraction of episodes that succeeded at least once. `success_at_end_rate` is the fraction of episodes still succeeding on the final step. Multiply both rates by `100` for the `success_once` and `success_at_end` percentages below. `mean_return` is the mean sum of rewards per episode.

## Verification and results

### CPU tests and upstream parity

The default CPU suite passed `45` tests and skipped `8` optional upstream checks:

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider algorithms/flashsac/tests
```

For the optional checks, install CPU JAX and clone the pinned FlashSAC checkout. The CPU suite passed all `53` tests, and the last command checks the CUDA update separately on one GPU:

```bash
export FLASHSAC_REF_DIR="$(dirname "$PWD")/FlashSAC-87edc906"
git clone https://github.com/Holiday-Robot/FlashSAC.git "$FLASHSAC_REF_DIR"
git -C "$FLASHSAC_REF_DIR" checkout --detach 87edc9061150ae9e962dd84e6544e27a1554b3ab
python -m pip install jax==0.4.30 jaxlib==0.4.30
CUDA_VISIBLE_DEVICES="" TORCH_COMPILE_DISABLE=1 JAX_PLATFORMS=cpu \
  python -m pytest -q -p no:cacheprovider algorithms/flashsac/tests

CUBLAS_WORKSPACE_CONFIG=:4096:8 FLASHSAC_TEST_DEVICE=cuda \
  TORCH_COMPILE_DISABLE=1 JAX_PLATFORMS=cpu \
  python -m pytest -q -p no:cacheprovider algorithms/flashsac/tests/test_parity.py -k policy_updates_reference
```

### Single-GPU smoke test

On one A100 80 GB, the first command completed `28` critic updates after `114,688` transitions. The second (`tests/smoke.py`) resumed at round `14`, reached critic update `140`, and reloaded that checkpoint offline to reproduce update `141` bit-exactly on a fixed batch:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python algorithms/flashsac/train_flashsac.py \
  --config-path "$PWD/algorithms/flashsac/configs" --config-name maniskill_flashsac \
  algorithm.replay_buffer.cache_size=6 \
  runner.max_epochs=14 runner.max_steps=14 runner.save_interval=14 runner.val_check_interval=14 \
  runner.logger.experiment_name=. runner.logger.log_path="$PWD/results/smoke_14r"

CUBLAS_WORKSPACE_CONFIG=:4096:8 python algorithms/flashsac/tests/smoke.py \
  --config-path "$PWD/algorithms/flashsac/configs" --config-name maniskill_flashsac \
  algorithm.replay_buffer.cache_size=6 \
  runner.resume_dir="$PWD/results/smoke_14r/checkpoints/global_step_14" \
  runner.max_epochs=21 runner.max_steps=21 runner.save_interval=21 runner.val_check_interval=21 \
  runner.logger.experiment_name=. runner.logger.log_path="$PWD/results/smoke_21r"
```

### PickCube-v1 results

FlashSAC first reached `100%` on both `success_once` and `success_at_end` at `3,276,800` transitions and kept `success_once` at or above `99.61%` across the last five checkpoints (`10.24M` to `51.20M`). PPO reached `100%` `success_once` earlier (`3.07M`), then dropped to `14.84%` `success_once` (`14.06%` `success_at_end`) by `51.20M`. Compare SAC with the other two methods at the first five shared checkpoints; its hardware and training budget differ.

| Method | GPU | Budget (Updates) | First `100%` `success_once` | Final `success_once` | Final `success_at_end` | Final `mean_return` | Total Elapsed (Throughput) |
|---|---|---:|---|---:|---:|---:|---:|
| **RLinf FlashSAC** | `1 x A800 80GB` | `51.20M` (`99,804`) | **`3.28M` (`20.5 min`)** | **`100.00%`** (`256/256`) | **`100.00%`** (`256/256`) | **`42.24`** | `3.01 h` (`4,799.1 steps/s`) |
| **RLinf PPO** | `1 x A800 80GB` | `51.20M` (`64,000`) | `3.07M` (`15.2 min`) | `14.84%` (`38/256`) | `14.06%` (`36/256`) | `10.63` | `1.80 h` (`8,062.2 steps/s`) |
| **RLinf SAC** | `1 x A100 80GB` | `1.024M` (`~512,000`) | `614.4k` (`7.66 h`) | `100.00%` (`256/256`) | `100.00%` (`256/256`) | `43.78` | `12.36 h` (`23.3 steps/s`) |

The A800 elapsed times include pauses for checkpoint evaluation (`12.5` minutes for FlashSAC, `12.8` for PPO). Running `evaluate.py` after training excludes those pauses from the training clock.

![PickCube-v1 deterministic evaluation curves across 256 episodes](assets/pickcube-curves.png)

![PickCube-v1 deterministic evaluation vs elapsed training time](assets/pickcube-wallclock.png)

<details>
<summary>65 checkpoint evaluations at 30 distinct environment step counts (success_once / success_at_end / mean_return / elapsed time)</summary>

| Env Steps | RLinf FlashSAC | RLinf PPO | RLinf SAC |
|---:|---|---|---|
| `204.8k` (`204,800`) | `0.00%` / `0.00%` / `0.75` (`2.9m`) | `0.00%` / `0.00%` / `7.47` (`2.6m`) | `96.48%` / `95.70%` / `41.90` (`157.7m`) |
| `409.6k` (`409,600`) | `0.39%` / `0.39%` / `5.05` (`4.1m`) | `0.00%` / `0.00%` / `8.38` (`3.5m`) | `99.61%` / `99.22%` / `43.78` (`316.9m`) |
| `614.4k` (`614,400`) | `0.00%` / `0.00%` / `6.51` (`5.3m`) | `0.00%` / `0.00%` / `12.97` (`4.5m`) | `100.00%` / `99.61%` / `43.97` (`459.4m`) |
| `819.2k` (`819,200`) | `0.00%` / `0.00%` / `7.62` (`6.4m`) | `1.56%` / `0.00%` / `16.94` (`5.4m`) | `100.00%` / `99.61%` / `43.63` (`601.2m`) |
| `1.024M` (`1,024,000`) | `0.00%` / `0.00%` / `8.08` (`7.7m`) | `0.78%` / `0.00%` / `20.13` (`6.3m`) | `100.00%` / `100.00%` / `43.78` (`741.9m`) |
| `1.229M` (`1,228,800`) | `0.00%` / `0.00%` / `8.06` (`8.9m`) | `1.56%` / `1.56%` / `22.18` (`7.2m`) | — |
| `1.434M` (`1,433,600`) | `0.00%` / `0.00%` / `9.98` (`10.1m`) | `2.73%` / `1.17%` / `23.11` (`8.1m`) | — |
| `1.638M` (`1,638,400`) | `1.95%` / `0.39%` / `21.10` (`11.2m`) | `3.91%` / `2.73%` / `23.87` (`8.9m`) | — |
| `1.843M` (`1,843,200`) | `1.95%` / `1.17%` / `21.23` (`12.5m`) | `5.47%` / `5.08%` / `24.58` (`9.8m`) | — |
| `2.048M` (`2,048,000`) | `3.52%` / `2.73%` / `24.44` (`13.7m`) | `7.03%` / `6.64%` / `25.27` (`10.7m`) | — |
| `2.253M` (`2,252,800`) | `35.55%` / `28.52%` / `30.50` (`14.8m`) | `12.89%` / `10.55%` / `26.40` (`11.6m`) | — |
| `2.458M` (`2,457,600`) | `84.38%` / `78.91%` / `39.32` (`16.0m`) | `27.34%` / `20.70%` / `28.55` (`12.5m`) | — |
| `2.662M` (`2,662,400`) | `88.67%` / `85.94%` / `40.14` (`17.1m`) | `53.91%` / `48.44%` / `33.68` (`13.4m`) | — |
| `2.867M` (`2,867,200`) | `99.22%` / `98.83%` / `42.58` (`18.3m`) | `95.31%` / `94.14%` / `41.65` (`14.3m`) | — |
| `3.072M` (`3,072,000`) | `91.41%` / `83.20%` / `40.30` (`19.4m`) | `100.00%` / `100.00%` / `42.91` (`15.2m`) | — |
| `3.277M` (`3,276,800`) | `100.00%` / `100.00%` / `42.69` (`20.5m`) | `100.00%` / `100.00%` / `43.08` (`16.1m`) | — |
| `3.482M` (`3,481,600`) | `99.61%` / `99.22%` / `43.05` (`21.7m`) | `100.00%` / `100.00%` / `43.29` (`16.9m`) | — |
| `3.686M` (`3,686,400`) | `98.83%` / `78.91%` / `40.33` (`22.8m`) | `100.00%` / `100.00%` / `43.51` (`17.8m`) | — |
| `3.891M` (`3,891,200`) | `100.00%` / `100.00%` / `43.57` (`24.0m`) | `100.00%` / `100.00%` / `43.55` (`18.6m`) | — |
| `4.096M` (`4,096,000`) | `100.00%` / `100.00%` / `43.89` (`25.1m`) | `100.00%` / `100.00%` / `43.55` (`19.4m`) | — |
| `4.301M` (`4,300,800`) | `100.00%` / `98.44%` / `43.64` (`26.2m`) | `100.00%` / `100.00%` / `43.63` (`20.3m`) | — |
| `4.506M` (`4,505,600`) | `100.00%` / `89.84%` / `42.75` (`27.3m`) | `100.00%` / `100.00%` / `43.66` (`21.1m`) | — |
| `4.710M` (`4,710,400`) | `100.00%` / `100.00%` / `43.80` (`28.4m`) | `100.00%` / `100.00%` / `43.68` (`21.9m`) | — |
| `4.915M` (`4,915,200`) | `100.00%` / `100.00%` / `43.96` (`29.5m`) | `100.00%` / `100.00%` / `43.65` (`22.7m`) | — |
| `5.120M` (`5,120,000`) | `100.00%` / `100.00%` / `43.91` (`30.6m`) | `100.00%` / `100.00%` / `43.63` (`23.5m`) | — |
| `10.240M` (`10,240,000`) | `100.00%` / `100.00%` / `43.29` (`46.7m`) | `9.38%` / `9.38%` / `7.41` (`32.8m`) | — |
| `20.480M` (`20,480,000`) | `100.00%` / `100.00%` / `43.12` (`80.2m`) | `28.52%` / `26.17%` / `15.80` (`51.1m`) | — |
| `30.720M` (`30,720,000`) | `99.61%` / `98.83%` / `42.23` (`114.6m`) | `53.52%` / `52.34%` / `24.03` (`70.0m`) | — |
| `40.960M` (`40,960,000`) | `99.61%` / `98.83%` / `42.63` (`147.9m`) | `48.44%` / `46.48%` / `21.27` (`88.8m`) | — |
| `51.200M` (`51,200,000`) | `100.00%` / `100.00%` / `42.24` (`180.6m`) | `14.84%` / `14.06%` / `10.63` (`107.7m`) | — |

</details>

### Training diagnostics

At `51.20M` transitions, policy entropy was `-1.95` (target `-1.9127`) and `reward_scale` was `3.02`. Across the full run, peak actor and critic gradient norms were `3.32` and `0.29` with gradient clipping disabled.

![RLinf FlashSAC 51.2M training diagnostics](assets/flashsac-diagnostics.png)
