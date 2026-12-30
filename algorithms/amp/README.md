# AMP for UnitreeH1

[English](README.md) | [简体中文](README.zh-CN.md)

Train a motion discriminator and a PPO policy with [Adversarial Motion Priors](https://arxiv.org/abs/2104.02180) on the [Hub UnitreeH1 walk worker](../../envs/loco_mujoco/README.md). This CPU recipe uses one RLinf 0.3.0 worker and RSL-RL 5.4.2.

Training reports parameter changes. The live test also checks checkpoint reload. Walking quality, convergence, GPU performance and deterministic continuation after restart are untested.

## Install

Install uv and EGL libraries on Linux (`libegl1` on Debian or Ubuntu). Run these commands from the Hub root. The AMP requirements include the dependencies for `envs/loco_mujoco` and pin `torch==2.15.0`.

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install --torch-backend cpu rlinf==0.3.0 -r algorithms/amp/requirements.txt pytest
```

PyTorch 2.15 provides the TorchScript API used by RLinf 0.3.0. The RLinf 0.3.0 reward registry imports its math verifier even for motion rewards. The pinned Hydra and OmegaConf versions share the verifier’s ANTLR runtime.

## Run

From the Hub root, activate the environment with `source .venv/bin/activate`. The first run needs access to [Hugging Face](https://huggingface.co/datasets/robfiras/loco-mujoco-datasets/tree/75479db3e07a86a4477982ca8a706b8a45828974) and GitHub for the walk trajectory and robot meshes. For local meshes, set `LOCOMUJOCO_ROBOT_MODELS_PATH` to the directory containing `unitree_h1/` and `common/`.

Run one training iteration on CPU.

```bash
export PYTHONPATH="$PWD/algorithms/amp:$PWD/envs/loco_mujoco"
export RLINF_EXT_MODULE=rlinf_amp JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
export MUJOCO_GL=egl OMP_NUM_THREADS=1 RAY_ADDRESS=local
python -m rlinf_amp.train
```

Check `outputs/amp-h1/result.json` after training. Here is an excerpt from one run.

```json
{
  "ppo_steps": 24,
  "style_reward_mean": 0.6523702964186668,
  "task_reward_mean": 0.0,
  "parameter_l2_change": {
    "actor": 0.2066493183374405,
    "critic": 0.23300716280937195,
    "discriminator": 0.02400181256234646
  }
}
```

The default run writes `checkpoint.pt` and `result.json` under `outputs/amp-h1/`. Look for positive parameter changes for the actor, critic and discriminator in `parameter_l2_change`.

The reference uses the first 256 source frames. Each iteration collects 24 on-policy steps. The summary reports the last iteration’s rewards and total parameter changes.

Set `RLINF_EXT_MODULE=rlinf_amp` to register the style reward (`reward_type=amp_h1`) and discriminator (`discriminator.model_type=amp_h1`). The driver scores each pair of adjacent observations as a single 98-element vector with a reset mask. The reward does not accept text from the generic `RewardWorker`.

The [Hydra config](configs/h1.yaml) defaults to `iterations=1` and `style_weight=0.5`. Each PPO step combines half the task reward with half the style reward. A reset observation belongs to the next episode, so transitions across resets receive zero style reward and stay out of discriminator training.

With the same exports, override the Hydra defaults for a separate two-iteration run.

```bash
python -m rlinf_amp.train iterations=2 output_dir=outputs/amp-two
```

## Verification and results

From the Hub root, activate the environment with `source .venv/bin/activate`. Run the offline tests after installation.

```bash
export PYTHONPATH="$PWD/algorithms/amp:$PWD/envs/loco_mujoco"
export RLINF_EXT_MODULE=rlinf_amp JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
export MUJOCO_GL=egl OMP_NUM_THREADS=1 RAY_ADDRESS=local
env -u AMP_LIVE python -m pytest -q algorithms/amp/tests
```

To include one PPO iteration and checkpoint reload, run the full suite with the walk trajectory and meshes available.

```bash
export PYTHONPATH="$PWD/algorithms/amp:$PWD/envs/loco_mujoco"
export RLINF_EXT_MODULE=rlinf_amp JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
export MUJOCO_GL=egl OMP_NUM_THREADS=1 RAY_ADDRESS=local
AMP_LIVE=1 python -m pytest -q algorithms/amp/tests
```

The offline run passed 23 tests and skipped live training. With `AMP_LIVE=1`, all 24 tests passed.

Reload checks compare all three networks’ parameters, both optimizers’ states and the style scores on the reference motion.
