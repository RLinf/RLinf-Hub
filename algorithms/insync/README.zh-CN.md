# InSync 具身规划器

[English](README.md) | [简体中文](README.zh-CN.md)

本目录在 EB-ALFRED 上用单轮 GRPO 训练 [InSync](https://arxiv.org/abs/2612.04415) 的 Qwen3.5-4B 规划器。训练走 RLinf 的 VQA 流程，actor 用 FSDP2，rollout 用 SGLang。奖励由 InSync 的环境池给出：环境池在 AI2-THOR 中执行规划器生成的计划，返回 `R = S - λV`。其中 S 表示任务是否成功，V 是世界状态校验器查出的不一致次数。代码从 [RLinf#2034](https://github.com/RLinf/RLinf/pull/2034) 迁移而来。

单轮训练时，规划器看一帧渲染画面，一次写完整份计划，得到一个奖励，和视觉问答的训练方式一样。InSync 论文用多轮训练：规划器根据执行反馈重新规划，优势按轮计算。因此本训练配置的结果不能和论文直接比较。

## 支持范围

- **RLinf 版本：** `main`（`2596b45`），agentic 安装（SGLang 0.5.12.post1、transformers 5.6.1）。
- **上游依赖：** [InSync](https://github.com/InSync-robotics/InSync) 环境池（`insync_eb.pool`）、SFT 规划器 `insync-robotics/ebalfred-qwen35-sft`、RL 数据 `insync-robotics/ebalfred-insync-data`。
- **提供的功能：** `insync` 奖励，把每条回复发给环境池的 `/score` 打分；`insync` VLM 数据集，用 `data.apply_chat_template_kwargs` 渲染提示词（规划器微调时关闭了 thinking）；把 buffer 状态渲染成训练 parquet 的脚本；一份在 RLinf `vqa/qwen3-vl-2b-grpo-fsdp-geo3k` 配置上组合的单节点训练配置。
- **限制：** 只支持单轮。FSDP 序列打包会让 Qwen3.5 的 Gated DeltaNet 状态在序列之间串扰（[RLinf#2045](https://github.com/RLinf/RLinf/issues/2045)），所以关闭了打包。验证也要经同一个环境池打分，所以关闭了验证。

## 目录结构

```text
algorithms/insync/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   └── qwen3.5-4b-grpo-fsdp-insync.yaml
├── insync/
│   ├── __init__.py        # register()：注册奖励和数据集
│   ├── reward.py          # InsyncReward
│   └── dataset.py         # InsyncPlannerDataset
├── scripts/
│   └── prepare_data.py    # 把 buffer 状态渲染成 parquet（在 InSync 的 embench 环境中运行）
└── tests/
    └── test_insync.py
```

## 安装

在 RLinf 仓库中安装 agentic 环境。扩展用到的包都已包含在内，`requirements.txt` 只记录测试过的 RLinf commit，不需要再 `pip install`。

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

在 RLinf 环境中下载 InSync 的 SFT 规划器和 RL 数据：

```bash
hf download insync-robotics/ebalfred-qwen35-sft --local-dir $RLINF_PATH/ebalfred-qwen35-sft
hf download insync-robotics/ebalfred-insync-data --repo-type dataset --local-dir $RLINF_PATH/ebalfred-insync-data
```

环境池运行在 InSync 的 `embench` 环境中，只需要 CPU 和一个 X server。先按 [InSync EmbodiedBench README](https://github.com/InSync-robotics/InSync/tree/main/embodiedbench) 的 Setup 一节和 [TRAINING.md](https://github.com/InSync-robotics/InSync/blob/main/embodiedbench/TRAINING.md) 的 Data 一节准备好这个环境。然后在该环境中打开一个 shell，进入 InSync 的 `embodiedbench/` 目录，设置路径（把占位路径换成你的仓库位置）：

```bash
export PYTHONPATH=. EB_ROOT=/path/to/EmbodiedBench
export D=/path/to/RLinf/ebalfred-insync-data INSYNC_DIR=/path/to/RLinf-Hub/algorithms/insync
```

启动环境池并保持运行。它先渲染起始画面，训练时再给计划打分。`--lam` 即 `R = S - λV` 中的 λ，`--workers` 是 AI2-THOR 模拟器的数量：

```bash
DISPLAY=:1 python -m insync_eb.pool --buffer $D/buffer.jsonl --frames ./frames \
    --workers 16 --session-workers 0 --displays 1.0 --lam 0.5 --port 18765
```

模拟器启动需要一段时间。另开一个 shell，使用同一环境、同一目录和同样的导出变量，等环境池有响应：

```bash
curl -s localhost:18765/health
```

然后把起始画面渲染成 RLinf VLM 数据集的 parquet 格式，`--start` 和 `--count` 用来选取 buffer 状态的范围。每行包含三列：`prompt` 是 `<image>` 加 EmbodiedBench 的规划提示词，`images` 是环境池保存的起始画面 JPEG 字节，`answer` 是奖励发给 `/score` 的 buffer 状态序号。超过 5% 的状态拿不到画面时，脚本报错退出，不写文件：

```bash
python $INSYNC_DIR/scripts/prepare_data.py --buffer $D/buffer.jsonl --out /path/to/RLinf/insync_train.parquet
```

回到已导出扩展的 RLinf 环境，启动单节点训练（rollout、actor 和奖励同卡部署在所有 GPU 上）：

```bash
python "$RLINF_PATH/examples/reasoning/main_grpo.py" \
  --config-path "$INSYNC_DIR/configs" --config-name qwen3.5-4b-grpo-fsdp-insync \
  rollout.model.model_path=$RLINF_PATH/ebalfred-qwen35-sft \
  data.train_data_paths="[\"$RLINF_PATH/insync_train.parquet\"]"
```

训练配置继承 RLinf 的 `vqa/qwen3-vl-2b-grpo-fsdp-geo3k`，主要改动的配置项如下：

| 配置项 | 取值 | 说明 |
|---|---|---|
| `reward.reward_type` | `insync` | `register()` 注册的奖励。 |
| `reward.pool_url` / `reward.max_workers` | `http://localhost:18765` / `64` | 环境池地址和 `/score` 并发请求数。请求失败后退避重试（`reward.retries` 默认 8 次，`reward.timeout` 默认 1800 s）。0 也是有效奖励，所以只要有一个请求用完重试仍失败，该步就报错停止。 |
| `data.dataset_name` | `insync` | 在 RLinf 基础 VLM 数据集上，把 `data.apply_chat_template_kwargs` 传给 chat template。 |
| `data.apply_chat_template_kwargs.enable_thinking` | `False` | SFT 规划器训练时关闭了 thinking。 |
| `data.rollout_batch_size` | `8` | 每步的提示词数。基础配置的 `algorithm.group_size` 为 8，所以每步向环境池发送 64 份计划。 |
| `data.max_prompt_length` / `runner.seq_length` | `6144` / `7424` | 画面加规划提示词约 5.4k token，InSync 的回复最长 1280 token。 |
| `data.val_data_paths` / `runner.val_check_interval` | `null` / `-1` | 不设验证集。 |
| `runner.enable_dynamic_batch_size` / `actor.model.variable_seq_lengths` | `False` / `False` | 关闭序列打包（[RLinf#2045](https://github.com/RLinf/RLinf/issues/2045)）。 |
| `actor.fsdp_config.use_liger_kernel` | `False` | Liger kernel 不支持 Qwen3.5。 |

每步向环境池发送 `rollout_batch_size × group_size` 份计划，`--workers` 要随之调整。安装 `uv pip install flash-linear-attention` 后，Qwen3.5 的线性注意力层有专用 kernel，训练会快很多。

## 多轮（草稿）

`insync/agent_loop.py`、`insync/advantage.py`、`insync/train_multiturn.py` 和 `configs/qwen3.5-4b-grpo-fsdp-insync-mt.yaml` 是 InSync 的多轮循环及其轮级优势 `insync_turn`，从 [RLinf#2050](https://github.com/RLinf/RLinf/pull/2050) 迁来。它们目前不能在 RLinf `main` 上运行：循环通过 `AgentLoopOutput.multi_modal_inputs` 和 `generate(image_data=...)` 给每轮规划单独一行图像，这是 [RLinf#1891](https://github.com/RLinf/RLinf/pull/1891) 合入前的接口，而 #1891 最终合入的是 Session Server 路径。多轮可用之前还差两件事：

- 把循环迁到 RLinf 的 Session Server 多模态路径上。
- 在 RLinf 核心合入补齐修复：批次带图像时，为对齐数据并行 rank 而补的行要复制一行图像输入、损失为零，否则某个 rank 会跳过视觉塔，FSDP 会死锁。

`insync_turn` 本身能在 `main` 上运行，测试通过。

## 验证与结果

按“安装”一节导出 `RLINF_PATH` 后，在 RLinf-Hub 根目录运行离线 CPU 测试：

```bash
PYTHONPATH="$PWD/algorithms/insync:$RLINF_PATH" python -m pytest -q algorithms/insync/tests
```

测试用本地 HTTP 服务模拟环境池，覆盖以下情况：直接打分；环境池报错或返回 503 后重试；重试用完、环境池不可达、返回非 2xx 状态、返回结果缺少数值奖励或奖励不是有限浮点数时报错。测试还检查：非法奖励配置项会被拒绝，`answers` 必须与回复一一对应且都是非负状态序号；经 `RLINF_EXT_MODULE` 注册以及重复调用 `register()`；数据集把 `apply_chat_template_kwargs` 传给 chat template，并拒绝无法传入的参数；`prepare_data.py` 把失败的请求和不是图片的画面计入 5% 上限；训练配置能在 RLinf 的配置树上组合。在 RLinf `2596b45` 上用 CPU 版 PyTorch 运行：`38 passed`。

下面的训练结果来自 RLinf#2034，迁移时没有重跑。在 4 × AMD Instinct MI325X（ROCm 7.0）上从 SFT checkpoint 训练 10 步，每步 8 个提示词、每个采样 8 条，RLinf 版本为 `836948e4`。640 个样本全部打分成功，没有环境池错误；99.8% 能解析成计划，校验器对其中 218 个扣了分；80 组中有 54 组奖励不全相同。每步抽取新的 buffer 状态，所以每步平均奖励随这批状态的难度起伏。10 步只用来检查流程，看不出学习趋势。

| 训练步 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 平均奖励 | 0.45 | 0.31 | −0.08 | −0.13 | −0.14 | 0.36 | 0.13 | 0.54 | 0.63 | 0.74 |

那次运行开启了序列打包，每个 micro-batch 中除第一条外，其余序列重算的 log-probability 都有偏差（[RLinf#2045](https://github.com/RLinf/RLinf/issues/2045)；奖励不受影响）。当时环境池请求失败也按 0 计分。本目录的训练配置关闭了打包，有请求用完重试仍失败时让该步报错；这套配置还没有在 GPU 上运行过。
