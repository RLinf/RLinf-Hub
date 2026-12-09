# Flow Policy Optimization for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

Train a flow policy from scratch on RLinf's MuJoCo-Warp HalfCheetah. The policy reads 17 state values and sends six bounded actuator commands per step. The recipe uses the FSDP actor, Hugging Face rollout worker and GAE at [RLinf commit 28dea4ba](https://github.com/RLinf/RLinf/commit/28dea4ba95a40111eb9e2c227d86fb63d329d083).

The actor estimates the FPO ratio by scoring the sampled action with the old and new policies at the same noise and flow times. For each noise and time pair, the loss subtracts the new flow-matching error from the old one, clips the difference to `[-3, 3]`, averages over probes, then exponentiates and applies PPO-style ratio clipping. This follows the authors' [Gridworld estimator](https://github.com/akanazawa/fpo/tree/main/gridworld). The evaluation policy starts its flow at zero for reproducible actions. [Paper and demonstrations](https://flowreinforce.github.io/)

## Install

From the RLinf-Hub root, create the pinned RLinf checkout once. If you already have it at `../RLinf-fpo-core`, skip this command.

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf-fpo-core &&
  git -C ../RLinf-fpo-core checkout --detach 28dea4ba95a40111eb9e2c227d86fb63d329d083
```

Start each Bash session in the Hub root. The following checks the RLinf revision, enters the checkout and configures the extension that registers `algorithm.loss_type=fpo`. Continue after the check succeeds.

```bash
fpo_project="$PWD/algorithms/fpo"
fpo_core="$PWD/../RLinf-fpo-core"
fpo_revision=28dea4ba95a40111eb9e2c227d86fb63d329d083
if [[ $(git -C "$fpo_core" rev-parse HEAD) == "$fpo_revision" ]]; then
  cd "$fpo_core" &&
    export FPO_PROJECT="$fpo_project" EMBODIED_PATH="$PWD/examples/embodiment" \
      PYTHONPATH="$fpo_project:$PWD${PYTHONPATH:+:$PYTHONPATH}" RLINF_EXT_MODULE=rlinf_fpo
else
  printf 'Expected RLinf %s in %s. Check the checkout path and retry from the Hub root.\n' "$fpo_revision" "$fpo_core" >&2
  false
fi
```

For GPU training, install the MuJoCo-Warp environment on a CUDA host. In later sessions, activate it with `source .venv/bin/activate`.

```bash
bash requirements/install.sh embodied --env mujoco_warp &&
  source .venv/bin/activate
```

For CPU-only verification on Linux, create a separate Python 3.10 environment in the same RLinf checkout. In later sessions, activate it with `source .venv-fpo-cpu/bin/activate`.

```bash
python3.10 -m venv .venv-fpo-cpu &&
  source .venv-fpo-cpu/bin/activate &&
  python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 &&
  python -m pip install numpy==1.26.4 scipy==1.15.3 gymnasium==1.4.0 \
    mujoco==3.17.0 mujoco-warp==3.17.0 warp-lang==1.16.0 hydra-core==1.3.2 \
    ray==2.60.1 sortedcontainers huggingface-hub==0.36.2 regex pytest
```

## Usage

Launch the single-GPU recipe in the same shell. It collects 64 steps from each of 32 environments per rollout. The policy generates an action in eight Euler steps and estimates the ratio with eight independent noise and time pairs. Set `actor.model.num_flow_steps` or `actor.model.num_cfm_samples` to change those counts.

```bash
python -m rlinf_fpo.train --config-path "$FPO_PROJECT/configs" \
  --config-name mujoco_warp_fpo runner.logger.log_path="$PWD/results"
```

Each completed rollout adds 2,048 training environment steps. TensorBoard records a finite `train/actor/policy_loss` and `train/actor/fpo_ratio` after the first update.

Run both policies with the same short-training budget of 256 environment steps per rollout. After three rollouts, each policy runs two 1,000-step evaluation episodes. Open the URL printed by TensorBoard to see separate FPO and Gaussian PPO runs.

```bash
short_run=(
  runner.max_epochs=3 runner.max_steps=3 runner.val_check_interval=3 runner.save_interval=3
  env.train.total_num_envs=8 env.train.max_steps_per_rollout_epoch=32
  env.eval.total_num_envs=2 env.eval.max_steps_per_rollout_epoch=1000
  actor.global_batch_size=64 actor.micro_batch_size=64 actor.model.hidden_dim=64
  algorithm.update_epoch=2 rollout.enable_torch_compile=false
)
mkdir -p "$PWD/results" &&
  comparison_dir=$(mktemp -d "$PWD/results/short-comparison.XXXXXX") &&
  python -m rlinf_fpo.train --config-path "$FPO_PROJECT/configs" \
    --config-name mujoco_warp_fpo "${short_run[@]}" "runner.logger.log_path=$comparison_dir/fpo" &&
  python "$EMBODIED_PATH/train_embodied_agent.py" --config-name mujoco_warp_ppo_mlp \
    "${short_run[@]}" "runner.logger.log_path=$comparison_dir/ppo" &&
  tensorboard --logdir "$comparison_dir"
```

## Verification

With the same checkout and exports, run the CPU tests.

```bash
python -m pytest -q "$FPO_PROJECT/tests"
```

The test run on CPU with PyTorch 2.8.0 reported `8 passed`. The tests cover the paired score and its gradient, masking, action bounds, train and eval rollout, GAE and an optimizer update through RLinf's loss registry.

### Single-GPU training

We ran the comparison twice on one NVIDIA A40 with PyTorch 2.6.0+cu124, MuJoCo-Warp 3.17.0 and Warp 1.16.0. Running both policies took 5 min 52 s on December 4 and 5 min 31 s on December 8. The second run used the revised deterministic evaluation path. Each return is the mean of two 1,000-step episodes. All logged scalars and checkpoint weights were finite.

| Policy | Training steps per run | Adam updates per run | Dec 4 mean return | Dec 8 mean return |
|---|---:|---:|---:|---:|
| FPO | 768 | 24 | −338.59 | 99.55 |
| Gaussian PPO | 768 | 24 | −0.88 | −0.68 |

Both policies used environment seed 42 and `actor.seed=1234` for minibatch shuffling. At the pinned RLinf revision, weight initialization and rollout sampling use the workers’ random number generators. The ordering changed across the two short runs. FPO had 11,526 parameters and Gaussian PPO had 274,188.

### CPU simulation

In the CPU environment, run the single-process HalfCheetah comparison. The model seed is 1234 and the environment seed is 42. Each policy collects 384 training steps and takes 12 AdamW updates.

```bash
mkdir -p results &&
  (cd results && python -m rlinf_fpo.cpu_benchmark --output cpu-comparison.json)
```

The JSON records the mean and individual returns for four full 1,000-step episodes at each evaluation. Every evaluation uses the same four reset IDs (10000–10003). The observed mean returns were as follows.

| Policy | Before training | 4 updates | 8 updates | 12 updates |
|---|---:|---:|---:|---:|
| FPO | −3.100 | −0.441 | −6.823 | 2.636 |
| Gaussian PPO | −0.460 | −0.497 | −0.563 | −3.509 |
