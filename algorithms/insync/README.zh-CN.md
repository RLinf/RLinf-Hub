# InSync 具身规划器 for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

本目录在 EB-ALFRED 上用单轮 GRPO 训练 [InSync](https://arxiv.org/abs/2612.04415) 的 Qwen3.5-4B 规划器，走 RLinf 的 VQA 路径，actor 用 FSDP2，rollout 用 SGLang。奖励来自 InSync 的环境池：环境池在 AI2-THOR 里执行生成的计划，返回 `R = S - λV`，即任务成功减去 λ 乘以世界状态校验器标出的不一致数。本目录从 [RLinf#2034](https://github.com/RLinf/RLinf/pull/2034) 迁来。

单轮模式下，规划器对一个渲染好的状态写出一份完整计划，得到一个奖励，形状与视觉问答相同。InSync 论文用多轮训练，执行反馈后会重新规划，并使用轮级优势，所以本配方的结果不能与论文对比。

## 支持范围

- **RLinf 版本：** `main`（`2596b45`），agentic 安装（SGLang 0.5.12.post1，transformers 5.6.1）。
- **上游：** [InSync](https://github.com/InSync-robotics/InSync) 环境池（`insync_eb.pool`），SFT 规划器 `insync-robotics/ebalfred-qwen35-sft`，RL 数据 `insync-robotics/ebalfred-insync-data`。
- **功能：** `insync` 奖励，把每条回复发到环境池的 `/score`；`insync` VLM 数据集，用 `data.apply_chat_template_kwargs` 渲染提示词（规划器微调时关闭了 thinking）；把 buffer 状态渲染成训练 parquet 的脚本；以及一份单节点配方。
- **限制：** 只支持单轮。序列打包关闭，因为 FSDP 打包会让 Qwen3.5 的 Gated DeltaNet 状态在序列之间串扰（[RLinf#2045](https://github.com/RLinf/RLinf/issues/2045)）。验证关闭，因为验证也会经同一个环境池打分。

## 目录结构

```text
algorithms/insync/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   └── qwen3.5-4b-grpo-fsdp-insync.yaml
├── insync/
│   ├── __init__.py        # register()：奖励与数据集
│   ├── reward.py          # InsyncReward
│   ├── dataset.py         # InsyncPlannerDataset
│   └── prepare_data.py    # 把 buffer 状态渲染成 parquet
└── tests/
    └── test_insync.py
```

## 安装

在 RLinf 仓库里安装 agentic 环境：

```bash
bash requirements/install.sh agentic --no-apex && source .venv/bin/activate
export RLINF_PATH=$PWD
```

在 RLinf-Hub 根目录导出扩展：

```bash
export INSYNC_DIR="$PWD/algorithms/insync"
export PYTHONPATH="$INSYNC_DIR:$RLINF_PATH${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=insync
```

## 使用

下载 InSync 的 SFT 规划器和 RL 数据：

```bash
export D=$RLINF_PATH/ebalfred-insync-data
hf download insync-robotics/ebalfred-qwen35-sft --local-dir $RLINF_PATH/ebalfred-qwen35-sft
hf download insync-robotics/ebalfred-insync-data --repo-type dataset --local-dir $D
```

环境池运行在 InSync 的 `embench` 环境里，只需要 CPU 和一个 X server。按 [InSync EmbodiedBench README](https://github.com/InSync-robotics/InSync/tree/main/embodiedbench) 的 Setup 一节和 TRAINING.md 的 Data 一节准备好，再在 InSync 的 `embodiedbench/` 目录下启动。`--lam` 是 `R = S - λV` 里的 λ，`--workers` 是 AI2-THOR 模拟器个数：

```bash
DISPLAY=:1 nohup python -m insync_eb.pool --buffer $D/buffer.jsonl --frames ./frames \
    --workers 16 --session-workers 0 --displays 1.0 --lam 0.5 --port 18765 > pool.log 2>&1 &
curl localhost:18765/health
```

在同一环境和目录下，把起始画面渲染成 RLinf VLM 数据集的 parquet 格式；`--start` 和 `--count` 选择 buffer 状态的范围。每行包含 `prompt`（`<image>` 加 EmbodiedBench 的规划提示词）、`images`（PNG 字节的起始画面）和 `answer`（奖励发给 `/score` 的 buffer 状态序号）：

```bash
python $INSYNC_DIR/insync/prepare_data.py --buffer $D/buffer.jsonl --out $RLINF_PATH/insync_train.parquet
```

回到导出了扩展的 RLinf 环境，启动单节点训练（rollout、actor 和奖励共置在所有 GPU 上）：

```bash
python "$RLINF_PATH/examples/reasoning/main_grpo.py" \
  --config-path "$INSYNC_DIR/configs" --config-name qwen3.5-4b-grpo-fsdp-insync \
  rollout.model.model_path=$RLINF_PATH/ebalfred-qwen35-sft \
  data.train_data_paths="[\"$RLINF_PATH/insync_train.parquet\"]" \
  data.val_data_paths="[\"$RLINF_PATH/insync_train.parquet\"]"
```

| 键 | 作用 |
|---|---|
| `reward.pool_url` / `reward.max_workers` | 环境池地址和并发 `/score` 请求数。请求失败会退避重试（`reward.retries`，默认 8）；全部失败时该步报错停止，因为 0 也是一个真实奖励。 |
| `data.dataset_name: insync` | RLinf 的基础 VLM 数据集，额外把 `data.apply_chat_template_kwargs` 传给 chat template。 |
| `data.apply_chat_template_kwargs.enable_thinking` | `False`：SFT 规划器训练时关闭了 thinking。 |
| `actor.fsdp_config.use_liger_kernel` | `False`：Liger kernel 不支持 Qwen3.5。 |

每步向环境池发送 `rollout_batch_size × group_size` 份计划，`--workers` 要随之调整。用 `uv pip install flash-linear-attention` 安装 Qwen3.5 线性注意力层的 kernel，训练会快很多。

## 多轮（草稿）

`insync/agent_loop.py`、`insync/advantage.py`、`insync/train_multiturn.py` 和 `configs/qwen3.5-4b-grpo-fsdp-insync-mt.yaml` 是 InSync 的多轮循环及其轮级优势 `insync_turn`，从 [RLinf#2050](https://github.com/RLinf/RLinf/pull/2050) 迁来。它们目前不能在 RLinf `main` 上运行：循环通过 `AgentLoopOutput.multi_modal_inputs` 和 `generate(image_data=...)` 给每轮规划单独一行图像，这是 [RLinf#1891](https://github.com/RLinf/RLinf/pull/1891) 合入前的接口，而 #1891 最终合入的是 Session Server 路径。多轮可用之前还差两件事：

- 把循环迁到 RLinf 的 Session Server 多模态路径上。
- 在 RLinf 核心合入补齐修复：批次带图像时，为对齐数据并行 rank 而补的行要复制一行图像输入、损失为零，否则某个 rank 会跳过视觉塔，FSDP 会死锁。

`insync_turn` 本身能在 `main` 上运行，测试通过。

## 验证与结果

在 RLinf-Hub 根目录运行离线 CPU 测试：

```bash
python -m pytest -q "$INSYNC_DIR/tests"
```

测试用假环境池检查奖励（直接打分、一次环境池报错后重试、全部重试失败或环境池不可达时报错），检查经 `RLINF_EXT_MODULE` 注册、数据集把 `apply_chat_template_kwargs` 传给 chat template，以及配方能在 RLinf 的配置树上组合。在 RLinf `2596b45` 上用 CPU 版 PyTorch 运行：`7 passed`。

训练结果来自 RLinf#2034，本次迁移没有重跑：在 4 × AMD Instinct MI325X（ROCm 7.0）上从 SFT 检查点训练 10 步，每步 8 个提示词 × 8 个样本，RLinf 为 `836948e4`。640 个样本全部打分、没有环境池错误，99.8% 能解析成计划，校验器惩罚了 218 个，80 组中有 54 组奖励不全相同。每步抽取新的 buffer 状态，所以每步均值随该批难度变化；10 步只检查流程，看不出学习趋势。

| 步 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 平均奖励 | 0.45 | 0.31 | −0.08 | −0.13 | −0.14 | 0.36 | 0.13 | 0.54 | 0.63 | 0.74 |

那次运行开着序列打包，会让每个微批次里非首条序列的重算 log-probability 产生偏差（[RLinf#2045](https://github.com/RLinf/RLinf/issues/2045)；奖励不受影响），而且把失败的环境池请求记为 0。这里的配方关闭了打包、改为让该步报错；这一配置还没在 GPU 上跑过。
