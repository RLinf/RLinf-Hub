# MimicNow
[English](README.md) | [简体中文](README.zh-CN.md)

本项目基于 [MimicNow](https://github.com/wangyenjen/MimicNow) 和 RLinf `6cd9c1fae`，在单张 GPU 上训练和评估 Unitree G1 动作跟踪策略。训练使用[论文](https://arxiv.org/abs/2612.39768)选取的 129,514 条 BONES-SEED 动作片段，采样频率为 50 Hz。

一个 RLinf worker 负责采集轨迹、拟合 world model、根据想象轨迹更新 actor 和 critic、调度课程并保存训练状态。driver 和 worker 都通过 `RLINF_EXT_MODULE` 加载 `loss_type=mimicnow`。捕获 CUDA Graph 时，actor 从注册表直接取得 loss，用末步价值估计补全回报，再根据按存活概率加权的回报做反向传播。该接口不接受 PPO 输入。

仿真、网络、经验回放、优化器和失败片段采样直接使用指定版本的 [MimicNow 模块](https://github.com/wangyenjen/MimicNow/tree/65c65b76ae11dc5a28e3cc659590c08c7c6b797e/mimicnow)。worker 退出后，启动程序调用官方评估脚本。

## 安装

在新终端中进入 Hub 根目录，准备 Git、uv、C 编译器、Python 3.12 头文件和支持 CUDA 13 的驱动。后续命令请在同一终端中运行。选择空的工作目录，RLinf 依赖单独安装在 overlay 目录，保留 Isaac Lab 的原有环境。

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

## 离线测试

下载数据前，先在 CPU 上检查注册、梯度和配置校验。

```bash
env -u MIMICNOW_SOURCE -u MIMICNOW_RUN CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q algorithms/mimicnow/tests
```

预计通过 24 项。另两项检查依赖已准备好的数据和完整训练产物，此处会跳过。

## 数据准备

先申请 [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) 访问权限，设置 `HF_TOKEN`。运行以下命令前，请将 `CUDA_VISIBLE_DEVICES` 设为分配到的单张 GPU 的 UUID。最后一条命令会启动短时训练以预热编译缓存。压缩包和处理后的数据合计约占 36 GiB，另需为运行环境和检查点预留空间。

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

确认 MimicNow 目录下的 `data/bones_seed/g1_50hz/library.json` 记录了 47,333,530 帧。

## 使用方法

请使用新的输出目录。[g1.yaml](configs/g1.yaml) 默认使用 seed 0，训练 5,027 次迭代，训练时限为 3,600 秒。提前停止会导致验收失败。

以下命令会将当前终端中的 `CUDA_VISIBLE_DEVICES` 从 UUID 改为物理编号。即使 PyTorch 将其识别为 `cuda:0`，RLinf 仍按宿主机物理编号分配设备。请确认 Ray 和评估进程均可使用该卡。

```bash
rank=$(nvidia-smi --id="${CUDA_VISIBLE_DEVICES:?Set one GPU UUID}" --query-gpu=index --format=csv,noheader)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$rank"
export MIMICNOW_RUN="$WORK/hub-run"
"$PY" -m rlinf_mimicnow.train source="$MIMICNOW_SOURCE" output="$MIMICNOW_RUN" gpu_rank="$rank" cache="$MIMICNOW_SOURCE/runs/code_cache"
"$PY" -m pytest -q algorithms/mimicnow/tests
```

预计通过 26 项检查。训练指标保存在 `metrics.jsonl`，评估摘要见 `summary.json`。启动程序会核对 `final.pt` 中 EMA 策略的 SHA-256、片段总数、失败列表、平均回报和身体位置误差。

## 恢复训练

默认在第 300 次迭代保存 `intermediate.pt`，训练结束时保存 `learner.pt`。设置 `save_at=0` 可关闭中间保存。恢复时保持 seed 不变，将 `iterations` 设为更大的累计目标。以下示例再训练 5 次。

```bash
"$PY" -m rlinf_mimicnow.train source="$MIMICNOW_SOURCE" output="$WORK/resumed" gpu_rank="$rank" cache="$MIMICNOW_SOURCE/runs/code_cache" resume="$MIMICNOW_RUN/intermediate.pt" iterations=305 evaluate=false
```

新摘要中应显示 `start_iteration=300` 和 `iteration=305`。恢复内容包括网络、目标 critic、三个优化器、EMA、梯度历史和调度计数。仿真从新回合开始，重新构建经验回放、局部搜索和采样器状态，因此轨迹会变化，并增加预热步数。

## 结果

测试使用单张 NVIDIA B200、Python 3.12、PyTorch 2.11.0+cu130 和 Ray 2.61.0。四组策略的训练 seed 均为 0。我们在本地用同一批 129,514 条动作片段评估了四个策略的 EMA 检查点。官方检查点的评估和原生基线的训练与评估均使用 MimicNow `850c56aad`。Hub 两次训练与评估均使用 `65c65b76a` 和相同的配置。

| 策略 | 失败片段数 | 归一化回报 | 平均身体位置 RMSE（mm） |
| --- | ---: | ---: | ---: |
| 官方检查点 | 0 | 0.954637 | 28.257 |
| 原生训练 5,027 次迭代 | 0 | 0.954718 | 28.602 |
| RLinf worker 第一次训练，5,027 次迭代 | 1 | 0.953877 | 28.431 |
| RLinf worker 第二次训练，5,027 次迭代 | 0 | 0.954555 | 28.423 |

第一次 Hub 训练得到的策略在 `crawl_ff_start_180_R_001__A218_M` 的第 509 步（10.18 秒）触发终止，其余三组策略均完成全部 597 步。课程调度取决于实际耗时，因此即使固定 seed，训练结果也可能不同。

| Hub 训练 | 从 worker 启动到保存检查点（秒） | 含启动和退出的训练总耗时（秒） | 评估耗时（秒） |
| --- | ---: | ---: | ---: |
| 第一次 | 973.44 | 998.50 | 418.96 |
| 第二次 | 1,301.52 | 1,327.69 | 409.36 |

两次训练均使用预热后的缓存，耗时均超过论文的 900 秒预算。以上结果仅覆盖一个 seed，无法据此判断加速效果或对未见动作的泛化能力。
