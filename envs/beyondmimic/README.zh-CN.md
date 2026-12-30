# BeyondMimic G1 动作跟踪

[English](README.md) | [简体中文](README.zh-CN.md)

用 PPO 训练 Unitree G1 在平地上跟踪参考动作。一个 RLinf 0.3.0 worker 负责运行 [mjlab](https://github.com/mujocolab/mjlab) 环境，并用 RSL-RL 的 PPO 更新策略。这个示例覆盖 [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking) 的动作跟踪阶段，不含 diffusion 训练。

## 安装

在装有 Git 和 uv 的 Linux 环境中，从 Hub 根目录运行以下命令。测试所用的 PyTorch 支持 CUDA 13.0。

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match 'torch==2.14.0+cu130' rlinf==0.3.0 pytest -r envs/beyondmimic/requirements.txt
export PYTHONPATH="$PWD/envs/beyondmimic:${PYTHONPATH:-}"
export RAY_ADDRESS=local OMP_NUM_THREADS=2 WANDB_MODE=disabled
```

## 准备参考动作

本示例指定的 mjlab 版本会将转换结果写入临时文件 `/tmp/motion.npz`，请在隔离环境中运行，确保该路径未被占用。下面的命令截取 G1 舞蹈数据的前 121 行，转换成 201 帧、采样率为 50 Hz 的参考动作。即使工具打印了上传提示，W&B 仍处于禁用状态。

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

## 运行

[Hydra 配置](configs/g1.yaml) 默认启动两个环境，随机种子为 7，只跑一轮 PPO。每次运行请指定新的输出目录，只加载可信来源的 checkpoint。续训会恢复策略、critic 和优化器状态，仿真从头开始。

```bash
export BEYONDMIMIC_MOTION="$PWD/outputs/dance.npz"
CUDA_VISIBLE_DEVICES="" python -m beyondmimic_hub.train motion="$BEYONDMIMIC_MOTION" output_dir=outputs/start
CUDA_VISIBLE_DEVICES="" python -m beyondmimic_hub.train motion="$BEYONDMIMIC_MOTION" resume=outputs/start/policy.pt output_dir=outputs/resumed
```

先把 `CUDA_VISIBLE_DEVICES` 设为分配到的单张 GPU 的 UUID。下面的命令会查询这张卡在宿主机上的编号，用作 RLinf 的 `gpu_rank`。

```bash
rank=$(nvidia-smi --id="${CUDA_VISIBLE_DEVICES:?Set one GPU UUID}" --query-gpu=index --format=csv,noheader)
python -m beyondmimic_hub.train motion="$BEYONDMIMIC_MOTION" device=cuda gpu_rank="$rank" num_envs=16 output_dir=outputs/gpu
python -m beyondmimic_hub.train motion="$BEYONDMIMIC_MOTION" device=cuda gpu_rank="$rank" num_envs=16 resume=outputs/gpu/policy.pt output_dir=outputs/gpu-resumed
```

## 验证

第一条命令跳过训练。第二条命令需要上面导出的 `BEYONDMIMIC_MOTION`，才能用参考动作测试 CPU 训练与续训。

```bash
env -u BEYONDMIMIC_MOTION python -m pytest -q envs/beyondmimic/tests
CUDA_VISIBLE_DEVICES="" python -m pytest -q envs/beyondmimic/tests
```

每次运行都会检查策略参数是否有变化，保存 `policy.pt`，再检查重新加载的 actor、critic 和优化器状态是否与保存前完全一致。

在 Intel Xeon Platinum 8570 上，两次 CPU 运行各采集了 48 条 transition。策略参数的最大绝对变化量在首次更新后为 0.002948，续训后为 0.001716。首次更新后，actor、critic 和优化器状态与直接运行 mjlab 的结果完全一致。为避免这段动作触发默认的 20 次线搜索迭代上限，两种运行方式都将上限设为 60 次。尚未评估跟踪质量和收敛性。

在一张 NVIDIA RTX PRO 6000 Blackwell Server Edition 上，16 个环境共采集了 384 条 transition。策略参数的最大绝对变化量在首次更新后为 0.003023，续训后为 0.002398。两次重新加载 checkpoint 后，actor、critic 和优化器状态均与保存前一致。GPU 测试结果可能略有波动。
