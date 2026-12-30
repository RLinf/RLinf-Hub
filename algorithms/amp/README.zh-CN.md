# AMP for UnitreeH1

[English](README.md) | [简体中文](README.zh-CN.md)

在 [Hub 的 UnitreeH1 行走环境](../../envs/loco_mujoco/README.zh-CN.md)中，用 [Adversarial Motion Priors](https://arxiv.org/abs/2104.02180) 训练动作判别器和 PPO 策略。训练在 CPU 上运行，使用单个 RLinf 0.3.0 worker 和 RSL-RL 5.4.2。

训练脚本报告参数变化，实测用例另行验证 checkpoint 重载。尚未评估行走质量、收敛性、GPU 性能或重启后训练轨迹的一致性。

## 安装

在 Linux 上安装 uv 和 EGL 库（Debian 或 Ubuntu 使用 `libegl1`）。从 Hub 根目录执行以下命令。`algorithms/amp/requirements.txt` 已包含 `envs/loco_mujoco` 的依赖并固定 `torch==2.15.0`。

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install --torch-backend cpu rlinf==0.3.0 -r algorithms/amp/requirements.txt pytest
```

PyTorch 2.15 提供 RLinf 0.3.0 依赖的 TorchScript 接口。RLinf 0.3.0 在导入奖励注册表时也会加载数学答案验证器。这里指定的 Hydra 和 OmegaConf 版本与数学答案验证器使用相同的 ANTLR 运行时。

## 运行

请在 Hub 根目录运行 `source .venv/bin/activate` 激活虚拟环境。首次运行需要从 [Hugging Face](https://huggingface.co/datasets/robfiras/loco-mujoco-datasets/tree/75479db3e07a86a4477982ca8a706b8a45828974) 和 GitHub 获取行走轨迹和机器人网格文件。如果本地已有网格文件，请将 `LOCOMUJOCO_ROBOT_MODELS_PATH` 指向包含 `unitree_h1/` 和 `common/` 的目录。

以下命令在 CPU 上运行一轮训练。

```bash
export PYTHONPATH="$PWD/algorithms/amp:$PWD/envs/loco_mujoco"
export RLINF_EXT_MODULE=rlinf_amp JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
export MUJOCO_GL=egl OMP_NUM_THREADS=1 RAY_ADDRESS=local
python -m rlinf_amp.train
```

训练结束后，打开 `outputs/amp-h1/result.json`。以下是一次运行的部分结果。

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

默认运行会在 `outputs/amp-h1/` 下生成 `checkpoint.pt` 和 `result.json`。确认 `parameter_l2_change` 中 actor、critic 和判别器的参数变化量都大于零。

参考动作取自行走轨迹的前 256 帧。每轮 PPO 采样 24 步，摘要记录最后一轮的奖励和整个训练过程的参数变化量。

设置 `RLINF_EXT_MODULE=rlinf_amp` 即可注册风格奖励（`reward_type=amp_h1`）和判别器（`discriminator.model_type=amp_h1`）。训练脚本将相邻两帧的观测拼成一个 98 维向量，结合重置掩码计算风格奖励。风格奖励不支持通用 `RewardWorker` 的文本输入。

[Hydra 配置](configs/h1.yaml)默认使用 `iterations=1` 和 `style_weight=0.5`，任务奖励和动作风格奖励各占一半。环境重置后的观测属于下一回合，因此跨回合的状态对不参与判别器训练，对应的风格奖励为零。

沿用上面的环境变量，可用 Hydra 覆盖默认配置，在新目录中从头训练两轮。

```bash
python -m rlinf_amp.train iterations=2 output_dir=outputs/amp-two
```

## 验证与结果

请在 Hub 根目录运行 `source .venv/bin/activate` 激活虚拟环境。安装后可直接运行离线测试。

```bash
export PYTHONPATH="$PWD/algorithms/amp:$PWD/envs/loco_mujoco"
export RLINF_EXT_MODULE=rlinf_amp JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
export MUJOCO_GL=egl OMP_NUM_THREADS=1 RAY_ADDRESS=local
env -u AMP_LIVE python -m pytest -q algorithms/amp/tests
```

准备好行走轨迹和机器人网格文件后，再运行完整测试。测试会执行一轮 PPO 更新并重新加载 checkpoint。

```bash
export PYTHONPATH="$PWD/algorithms/amp:$PWD/envs/loco_mujoco"
export RLINF_EXT_MODULE=rlinf_amp JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
export MUJOCO_GL=egl OMP_NUM_THREADS=1 RAY_ADDRESS=local
AMP_LIVE=1 python -m pytest -q algorithms/amp/tests
```

离线测试通过 23 项，跳过真实训练测试。设置 `AMP_LIVE=1` 后，24 项测试全部通过。

重载时会逐项核对三个网络的参数、两个优化器的状态和参考动作的风格评分。
