# TOPReward 免训练 VLM 奖励

[English](README.md) | [简体中文](README.zh-CN.md)

本目录提供一个不需要训练的世界模型奖励：把 Wan 生成的画面和一句“任务已完成”的陈述一起交给冻结的 Qwen3-VL，`exp(log P(" True"))` 达到阈值即判成功，做法来自 [TOPReward](https://github.com/huggingface/lerobot/tree/main/src/lerobot/rewards/topreward)。它取代 RLinf 的 LIBERO Wan + OpenVLA-OFT + GRPO 训练配置里每个套件单独训练的 `ResnetRewModel`，换套件只需换指令文本。本目录从 [RLinf#1554](https://github.com/RLinf/RLinf/pull/1554) 迁来。

## 支持范围

- **RLinf 版本**：离线测试用 `main`（`2596b45`）；下文的训练结果来自 RLinf#1554，当时基于更早的 commit。
- **上游**：[Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)，Wan 权重 [RLinf-Wan-LIBERO-Spatial](https://huggingface.co/RLinf/RLinf-Wan-LIBERO-Spatial) 与 [RLinf-Wan-LIBERO-Object](https://huggingface.co/RLinf/RLinf-Wan-LIBERO-Object)。
- **功能**：名为 `wan_topreward` 的世界模型后端（Wan 生成不变，奖励来自冻结的 VLM），以及供 RLinf 的 LIBERO-Spatial 和 LIBERO-Object GRPO 训练配置使用的奖励模型配置。
- **限制**：输出 0/1 标签，像 ResNet 的 `round()` 一样驱动 `terminations` 和 loss mask，不暴露概率本身。每个 env worker 各持一份 VLM 权重。

## 目录结构

```text
models/topreward/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   └── reward_model/
│       └── topreward.yaml # RLinf 训练配置的 env.train.reward_model
├── topreward/
│   ├── __init__.py        # register()：注册 wan_topreward 后端
│   ├── backend.py         # 换上冻结 VLM 奖励的 WanBackend
│   └── reward_model.py    # TOPRewardModel
└── tests/
    └── test_topreward.py
```

## 安装

在 RLinf 仓库里安装 Wan 世界模型和 OpenVLA-OFT，并激活脚本在仓库里创建的虚拟环境：

```bash
bash requirements/install.sh embodied --model openvla-oft --env wan
source .venv/bin/activate
```

再在同一个 shell 里切到 RLinf-Hub 根目录，为 Qwen3-VL 升级该环境里的 transformers：

```bash
python -m pip install -r models/topreward/requirements.txt
```

按 RLinf 的 [Wan 示例](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/wan.html)下载对应套件的 Wan 权重和 OpenVLA-OFT SFT 权重，再从 Hugging Face 下载 [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)：

```bash
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir /path/to/Qwen3-VL-8B-Instruct
```

## 使用

在 RLinf-Hub 根目录下把本模块和 RLinf 加进 `PYTHONPATH`，RLinf 会在 driver 和每个 Ray worker 中注册这个后端。RLinf 的 Docker 镜像没有安装 `rlinf` 包，所以 `$RLINF_PATH` 也要加进去：

```bash
export RLINF_PATH=/path/to/RLinf
export PYTHONPATH="$PWD/models/topreward:$RLINF_PATH${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=topreward
export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
```

启动命令直接运行 RLinf 的 `wan_libero_<suite>_grpo_openvlaoft` 训练配置，把训练环境的后端换成 `wan_topreward`，并用 [`configs/reward_model/topreward.yaml`](configs/reward_model/topreward.yaml) 替换 `env.train.reward_model`，其余配置都沿用 RLinf 的配置。填好 policy 和 Wan 的权重路径以及 `env.train.reward_model.from_pretrained` 后，在 RLinf-Hub 根目录下启动（LIBERO-Object 把命令里的 `spatial` 换成 `object`、`Spatial` 换成 `Object`）：

```bash
python "$EMBODIED_PATH/train_embodied_agent.py" \
    --config-path "$EMBODIED_PATH/config" \
    --config-name wan_libero_spatial_grpo_openvlaoft \
    "hydra.searchpath=[file://$PWD/models/topreward/configs]" \
    +reward_model@env.train.reward_model=topreward \
    env.train.backend=wan_topreward \
    runner.logger.experiment_name=wan_libero_spatial_topreward_grpo_openvlaoft \
    actor.model.model_path=/path/to/Openvla-oft-SFT-libero-spatial-traj1 \
    env.train.reward_model.from_pretrained=/path/to/Qwen3-VL-8B-Instruct \
    env.train.wan_wm_hf_ckpt_path=/path/to/RLinf-Wan-LIBERO-Spatial
```

`env.train.reward_model` 的配置项：

| 配置项 | 默认值 | 含义 |
|---|---|---|
| `from_pretrained` | — | Qwen3-VL 的本地目录或 Hugging Face 仓库 ID |
| `success_prob_threshold` | `0.46` | `exp(log P(" True"))` 达到该值即判成功 |
| `window_frames` | `16` | 每次调用输入的帧数，末端对齐 chunk 边界 |
| `fps` | `2.0` | 经 processor 的 `video_metadata` 进入时间编码 |
| `dtype` | `bfloat16` | 加载 VLM 用的 torch dtype 名 |
| `attn_implementation` | `eager` | 传给 `from_pretrained` 的注意力实现 |

调参前先了解两点：

- **先调打分窗口**：只看一个 action chunk 时，成功和失败 episode 的分数几乎分不开；窗口同时覆盖上一个 chunk 后，区分度就回来了，调阈值的作用很小。env 重启某个 slot 时，后端会丢掉该 slot 缓存的帧，所以窗口始终落在同一条 episode 内。
- **内置 prompt 是陈述句**：`TOPRewardModel` 告诉 VLM 视频完成了任务指令，再读取 `True` 的概率；prompt 写在代码里，没有对应的配置项。问句式 prompt 在同一批画面上给无关指令的分数反而更高。

## 验证与结果

按“使用”一节导出 `RLINF_PATH` 后，在 RLinf-Hub 根目录运行离线 CPU 测试（VLM 前向和 diffsynth 都已打桩）：

```bash
PYTHONPATH="$PWD/models/topreward:$RLINF_PATH" pytest -q models/topreward/tests
```

测试覆盖阈值语义、逐 slot 的帧窗口、传给 processor 的 prompt 和 `video_metadata`、拒绝非法配置项、batch 形状和奖励模型配置、从 env 配置构造奖励模型、经 `register()` 注册、slot 重启后后端丢弃缓存帧，以及用上面启动命令的覆盖项组合 RLinf 的两个训练配置。在 `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero-rocm7.2` 镜像中用 RLinf `2596b45` 运行（CPU，`openvla-oft` venv）：`22 passed`。

任务级结果来自 RLinf#1554，这次迁移没有重跑。实验用 `Wan + OpenVLA-OFT + GRPO`，8 × AMD Instinct MI300X，每组训练 20 步，并配一组只换奖励模型的 ResNet 对照组。评测在真实 LIBERO 仿真器上跑完全部 500 个 episode。下表是成功率，单个成功率的标准误为 2.2 个百分点，两组之差的标准误为 3.1 个百分点。

| 套件 | Base | ResNet 分类器（最佳） | 冻结 Qwen3-VL（最佳） |
|---|---|---|---|
| Spatial | `44.8%` | `57.4%` | `56.0%` |
| Object | `34.2%` | `36.8%` | `34.8%` |

两种奖励模型之间的差距都在 3.1 个百分点的标准误以内。Object 沿用在 Spatial 上调好的阈值和窗口。在 Object 上，两种奖励模型比 base 都只高一点，所以这一行只说明奖励模型能直接用到别的套件。代价是每个 env slot 每个 action chunk 做一次 VLM 前向。
