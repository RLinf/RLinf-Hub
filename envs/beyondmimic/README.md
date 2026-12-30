# BeyondMimic G1 tracking

[English](README.md) | [简体中文](README.zh-CN.md)

Train a Unitree G1 policy to follow a reference motion. One RLinf 0.3.0 worker runs [mjlab](https://github.com/mujocolab/mjlab)'s flat-ground tracking task and RSL-RL PPO. This covers the tracking stage of [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking). Diffusion training is outside this example.

## Install

Run these commands from the Hub root on Linux with Git and uv. The tested PyTorch wheel supports CUDA 13.0.

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match 'torch==2.14.0+cu130' rlinf==0.3.0 pytest -r envs/beyondmimic/requirements.txt
export PYTHONPATH="$PWD/envs/beyondmimic:${PYTHONPATH:-}"
export RAY_ADDRESS=local OMP_NUM_THREADS=2 WANDB_MODE=disabled
```

## Prepare a motion

The pinned mjlab converter writes to the temporary file `/tmp/motion.npz`. Run it in an isolated environment with that path free. The first 121 rows of the G1 dance clip yield 201 frames at 50 Hz. W&B stays disabled even if the converter prints an upload message.

```bash
(
  set -eu
  test ! -e /tmp/motion.npz
  mkdir -p outputs
  cd outputs
  test ! -e dance.npz
  curl -fL https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/ce1572906efe6157840e8474d5a0d7aa87481e74/g1/dance1_subject1.csv -o dance.csv
  echo 'e2a369e92e5ad076c5acffff7bce53157a0e6cd9e7e9f6a08dadfb1eb2928d8f  dance.csv' | sha256sum -c -
  CUDA_VISIBLE_DEVICES="" python -c 'from mjlab.scripts.csv_to_npz import main; main("dance.csv","dance.npz",device="cpu",line_range=(1,121))'
  mv -n /tmp/motion.npz dance.npz
)
```

## Run

[The Hydra config](configs/g1.yaml) defaults to two environments, seed 7 and one PPO iteration. Choose a fresh output directory for each run. Load only trusted checkpoints. Resume restores policy, critic and optimizer state and starts a new simulation.

```bash
export BEYONDMIMIC_MOTION="$PWD/outputs/dance.npz"
CUDA_VISIBLE_DEVICES="" python -m beyondmimic_hub.train motion="$BEYONDMIMIC_MOTION" output_dir=outputs/start
CUDA_VISIBLE_DEVICES="" python -m beyondmimic_hub.train motion="$BEYONDMIMIC_MOTION" resume=outputs/start/policy.pt output_dir=outputs/resumed
```

Set `CUDA_VISIBLE_DEVICES` to the UUID of the single GPU assigned to you. The command below looks up its host index for RLinf's `gpu_rank`.

```bash
rank=$(nvidia-smi --id="${CUDA_VISIBLE_DEVICES:?Set one GPU UUID}" --query-gpu=index --format=csv,noheader)
python -m beyondmimic_hub.train motion="$BEYONDMIMIC_MOTION" device=cuda gpu_rank="$rank" num_envs=16 output_dir=outputs/gpu
python -m beyondmimic_hub.train motion="$BEYONDMIMIC_MOTION" device=cuda gpu_rank="$rank" num_envs=16 resume=outputs/gpu/policy.pt output_dir=outputs/gpu-resumed
```

## Verification

The first command skips training. With `BEYONDMIMIC_MOTION` exported as above, the second also tests CPU training and resume.

```bash
env -u BEYONDMIMIC_MOTION python -m pytest -q envs/beyondmimic/tests
CUDA_VISIBLE_DEVICES="" python -m pytest -q envs/beyondmimic/tests
```

Each launch checks that the policy changed, writes `policy.pt` and compares the reloaded actor, critic and optimizer exactly.

On an Intel Xeon Platinum 8570, each CPU launch collected 48 transitions. The maximum absolute policy parameter change was 0.002948 on the first update and 0.001716 after resume. After one update the actor, critic and optimizer matched a direct mjlab run exactly. Both runs used 60 line-search iterations to avoid hitting the default limit of 20 on this clip. Tracking quality and convergence remain unmeasured.

One NVIDIA RTX PRO 6000 Blackwell Server Edition collected 384 transitions with 16 environments. The maximum absolute policy parameter change was 0.003023 on the first update and 0.002398 after resume. Both checkpoints passed the same reload check. GPU results can vary between runs.
