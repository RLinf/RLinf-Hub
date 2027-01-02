# FlashSAC（RLinf 接入）

[English](README.md) | [简体中文](README.zh-CN.md)

在单张 GPU 上用 [FlashSAC](https://arxiv.org/abs/2604.04539) 训练和评测 ManiSkill `PickCube-v1` 策略。模型根据 42 维状态输出 4 维 `pd_ee_delta_pos` 动作，控制机械臂末端三维位移和夹爪开合。

已在 [RLinf `58eb11e7`](https://github.com/RLinf/RLinf/tree/58eb11e70a1132489ece9d76d98bc9723249bb75) 上验证，并与 [FlashSAC `87edc906`](https://github.com/Holiday-Robot/FlashSAC/tree/87edc9061150ae9e962dd84e6544e27a1554b3ab) 做了数值对齐测试。支持 FP32 同步训练、确定性评测和断点恢复，不支持图像观测、异步更新或多卡分片。

## 安装

以下命令均在 Linux x86-64 上的 RLinf-Hub 根目录执行。GPU 仿真需要 NVIDIA 驱动和 Vulkan/EGL（`libvulkan1`、`vulkan-tools`、`libegl1`）。测试环境使用 Python `3.10.12`、PyTorch `2.11.0+cu128`、Ray `2.60.1`、ManiSkill `3.0.0b22`、SAPIEN `3.0.1` 和 Gymnasium `0.29.1`。

在同级目录检出指定版本的 RLinf，安装具身 ManiSkill 环境及本目录的额外依赖：

```bash
export RLINF_PATH="$(dirname "$PWD")/RLinf-58eb11e7"
git clone https://github.com/RLinf/RLinf.git "$RLINF_PATH"
git -C "$RLINF_PATH" checkout --detach 58eb11e70a1132489ece9d76d98bc9723249bb75
(cd "$RLINF_PATH" && bash requirements/install.sh embodied --env maniskill_libero)
source "$RLINF_PATH/.venv/bin/activate"
python -m pip install -r algorithms/flashsac/requirements.txt
```

每次打开终端后先执行下列命令。`RLINF_EXT_MODULE` 让主进程和 Ray worker 都能注册 `flashsac_policy`。最后一条命令注册成功时没有输出：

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

## 使用方式

### 训练 FlashSAC

[默认配置](configs/maniskill_flashsac.yaml)每轮从 `1,024` 个并行环境各采集 `8` 步，共 `8,192` 个环境步。默认运行 `125` 轮（`102.4` 万步、`1,804` 次 critic 更新）用于快速验证训练流程，结果写入 `results/flashsac_1m`：

```bash
python algorithms/flashsac/train_flashsac.py
```

复现实验表格时，直接用[完整配置](configs/experiment/flashsac.yaml)从头训练。它会开启诊断日志，将训练长度设为 `6,250` 轮，余弦学习率衰减周期设为 `99,804` 次 critic 更新。`results/flashsac/checkpoints` 下的 `30` 个检查点包含经验回放缓冲区，实测共占约 `45 GiB`，日志和临时文件还需额外空间：

```bash
python algorithms/flashsac/train_flashsac.py +experiment=flashsac
```

`adv_type` 和 `loss_type` 均保留为 `embodied_sac`。FlashSAC 在前 `100,000` 步均匀随机采样动作，之后每次采样的高斯探索噪声最多连续复用 `16` 个环境步。预热结束后，每采集 `1,024` 步更新两次 critic、一次 actor，每次更新从经验回放缓冲区采样 `2,048` 条数据。

两个 critic 都在 `[-5, 5]` 的 `101` 个等距离散支点（atoms）上预测分类回报分布。critic 的 BatchNorm 在拼接后的本步状态与下一步状态上联合计算批统计量，因此 `actor.micro_batch_size` 必须等于 `actor.global_batch_size`。训练时从经验回放缓冲区取出原始奖励再做缩放，每次参数更新后对权重做归一化。

### 断点恢复

从完整训练的 `512` 万步（`global_step_625`）处恢复时，保留原实验配置。RLinf 会恢复模型、优化器、学习率调度器、经验回放缓冲区、奖励统计量和步数计数器，仿真环境从新回合开始：

```bash
python algorithms/flashsac/train_flashsac.py +experiment=flashsac \
  runner.resume_dir="$PWD/results/flashsac/checkpoints/global_step_625" \
  runner.logger.log_path="$PWD/results/flashsac_resumed"
```

### 训练基线

在单卡上分别执行以下命令。[PPO](configs/experiment/ppo4.yaml) 和 [SAC](configs/experiment/sac.yaml) 均使用 RLinf 原生训练器，采用与 FlashSAC 相同的 4 维动作控制器，输出分别写入 `results/ppo4` 和 `results/sac`：

```bash
python algorithms/flashsac/train_flashsac.py \
  --config-path "$EMBODIED_PATH/config" --config-dir "$PWD/algorithms/flashsac/configs" \
  --config-name maniskill_ppo_mlp +experiment=ppo4

python algorithms/flashsac/train_flashsac.py \
  --config-path "$EMBODIED_PATH/config" --config-dir "$PWD/algorithms/flashsac/configs" \
  --config-name maniskill_sac_mlp +experiment=sac
```

### 评测保存的检查点

训练时用 `16` 个环境做在线验证。下表采用离线评测结果，[evaluate.py](evaluate.py) 让每个检查点从相同的 `256` 个初始状态出发，每个回合运行 `50` 步。可以传入一个或多个包含 `tensorboard/config.yaml` 和 `checkpoints/` 的训练目录，每次输出需指定新的 CSV 文件路径：

```bash
python algorithms/flashsac/evaluate.py results/flashsac results/ppo4 results/sac \
  --output results/pickcube.csv
```

按[检查点保存配置](configs/experiment/pickcube.yaml)，三种方法在前 `102.4` 万步每隔 `20.48` 万步保存一次检查点。FlashSAC 和 PPO 按此间隔保存至 `512` 万步，之后在 `1,024` 万、`2,048` 万、`3,072` 万、`4,096` 万和 `5,120` 万步保存。三种方法齐全时 CSV 共 `65` 行数据（`30 + 30 + 5`）。脚本会校验各检查点的初始状态是否一致。

`env_steps` 为训练环境步数。`success_once_rate` 是回合内至少成功一次的比例，`success_at_end_rate` 是回合最后一步仍处于成功状态的比例。两者乘以 `100` 即对应下表中的 `success_once` 和 `success_at_end` 百分比。`mean_return` 是各回合累计奖励的平均值。

## 验证与结果

### CPU 测试与上游数值对齐

默认 CPU 测试通过 `45` 项，跳过 `8` 项可选的上游对齐测试：

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider algorithms/flashsac/tests
```

如需验证数值对齐，先安装 CPU 版 JAX 并检出指定版本的上游 FlashSAC 仓库。CPU 测试共通过 `53` 项，最后一条命令单独在一张 GPU 上检查 CUDA 参数更新：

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

### 单卡冒烟测试

在一张 A100 80 GB 上，第一条命令采集 `114,688` 个环境步，完成 `28` 次 critic 更新。第二条命令（`tests/smoke.py`）从第 `14` 轮恢复并训练至第 `140` 次更新，随后离线重新加载该检查点，用同一固定批次执行第 `141` 次更新，结果逐位一致：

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

### PickCube-v1 实验结果

FlashSAC 在 `3,276,800` 步时 `success_once` 和 `success_at_end` 首次同时达到 `100%`，此后最后 5 个检查点（`1,024` 万至 `5,120` 万步）的 `success_once` 均不低于 `99.61%`。PPO 更早达到 `100%` `success_once`（`307.2` 万步），但到 `5,120` 万步时降至 `14.84%`（`success_at_end` 为 `14.06%`）。SAC 的硬件和训练预算不同，三种方法的横向对比限于前 5 个共同检查点。

| 方法 | GPU | 总环境步数（更新次数） | 首次达 `100%` `success_once` | 最终 `success_once` | 最终 `success_at_end` | 最终 `mean_return` | 总耗时（吞吐率） |
|---|---|---:|---|---:|---:|---:|---:|
| **RLinf FlashSAC** | `1 x A800 80GB` | `51.20M`（`99,804`） | **`3.28M`（`20.5 min`）** | **`100.00%`** (`256/256`) | **`100.00%`** (`256/256`) | **`42.24`** | `3.01 h`（`4,799.1 steps/s`） |
| **RLinf PPO** | `1 x A800 80GB` | `51.20M`（`64,000`） | `3.07M`（`15.2 min`） | `14.84%` (`38/256`) | `14.06%` (`36/256`) | `10.63` | `1.80 h`（`8,062.2 steps/s`） |
| **RLinf SAC** | `1 x A100 80GB` | `1.024M`（`~512,000`） | `614.4k`（`7.66 h`） | `100.00%` (`256/256`) | `100.00%` (`256/256`) | `43.78` | `12.36 h`（`23.3 steps/s`） |

A800 实验的总耗时包含检查点评测期间的训练暂停时间（FlashSAC 累计 `12.5` 分钟，PPO 累计 `12.8` 分钟）。训练结束后再运行 `evaluate.py` 统一评测，训练耗时就不含这部分暂停时间。

![PickCube-v1 确定性评测曲线（256 个评测回合）](assets/pickcube-curves.png)

![PickCube-v1 确定性评测指标随训练时间变化曲线](assets/pickcube-wallclock.png)

<details>
<summary>30 个环境步数下的 65 组检查点评测结果（success_once / success_at_end / mean_return / 累计耗时）</summary>

| 环境步数 | RLinf FlashSAC | RLinf PPO | RLinf SAC |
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

### 训练诊断

训练至 `5,120` 万步时，策略熵为 `-1.95`（目标值 `-1.9127`），`reward_scale` 为 `3.02`。全程未启用梯度裁剪，actor 和 critic 的梯度范数峰值分别为 `3.32` 和 `0.29`。

![RLinf FlashSAC 5,120 万步训练全程诊断指标](assets/flashsac-diagnostics.png)
