# TOPReward 免训练 VLM 奖励 for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

本目录提供一个不需要训练的世界模型奖励：把 Wan 生成的画面和一句“任务已完成”的陈述一起交给冻结的 Qwen3-VL，`exp(log P(" True"))` 达到阈值即判成功，做法来自 [TOPReward](https://github.com/huggingface/lerobot/tree/main/src/lerobot/rewards/topreward)。它取代 RLinf 的 LIBERO Wan + OpenVLA-OFT + GRPO 配方里每个套件单独训练的 `ResnetRewModel`，换套件只需换指令文本。本目录从 [RLinf#1554](https://github.com/RLinf/RLinf/pull/1554) 迁来。

## 支持范围

- **RLinf 版本：** 离线测试用 `main`（`2596b45`）；下文的训练读数来自 RLinf#1554，当时基于更早的 commit。
- **上游：** [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)，Wan 权重 [RLinf-Wan-LIBERO-Spatial](https://huggingface.co/RLinf/RLinf-Wan-LIBERO-Spatial) 与 [RLinf-Wan-LIBERO-Object](https://huggingface.co/RLinf/RLinf-Wan-LIBERO-Object)。
- **功能：** 名为 `wan_topreward` 的世界模型后端（Wan 生成不变，奖励来自冻结的 VLM），以及 LIBERO-Spatial 和 LIBERO-Object 的 GRPO 配方。
- **限制：** 输出 0/1 标签，像 ResNet 的 `round()` 一样驱动 `terminations` 和 loss mask，不暴露概率本身。每个 env worker 各持一份 VLM 权重。

## 目录结构

```text
models/topreward/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   ├── wan_libero_spatial_topreward_grpo_openvlaoft.yaml
│   └── wan_libero_object_topreward_grpo_openvlaoft.yaml
├── topreward/
│   ├── __init__.py        # register()：注册 wan_topreward 后端
│   ├── backend.py         # 换上冻结 VLM 奖励的 WanBackend
│   └── reward_model.py    # TOPRewardModel
└── tests/
    └── test_topreward.py
```

## 安装

在 RLinf 仓库里安装 Wan 世界模型和 OpenVLA-OFT：

```bash
bash requirements/install.sh embodied --model openvla-oft --env wan
```

再在 RLinf-Hub 根目录下，为 Qwen3-VL 升级该环境里的 transformers：

```bash
python -m pip install -r models/topreward/requirements.txt
```

按 RLinf 的 [Wan 示例](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/wan.html)下载 Qwen3-VL-8B-Instruct、对应套件的 Wan 权重和 OpenVLA-OFT SFT 权重。

## 使用

导出模块，RLinf 会在 driver 和每个 Ray worker 中注册这个后端：

```bash
export PYTHONPATH="$PWD/models/topreward${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=topreward
export RLINF_PATH=/path/to/RLinf
export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
```

配方继承 RLinf 的 `wan_libero_<suite>_grpo_openvlaoft`，只覆盖 `env.train.backend` 和 `env.train.reward_model`。填好基础配方的权重路径和 `env.train.reward_model.from_pretrained` 后启动：

```bash
python "$EMBODIED_PATH/train_embodied_agent.py" \
    --config-path "$PWD/models/topreward/configs" \
    --config-name wan_libero_spatial_topreward_grpo_openvlaoft \
    env.train.reward_model.from_pretrained=/path/to/Qwen3-VL-8B-Instruct \
    env.train.wan_wm_hf_ckpt_path=/path/to/RLinf-Wan-LIBERO-Spatial
```

`env.train.reward_model` 的配置项：

| 配置项 | 默认值 | 含义 |
|---|---|---|
| `from_pretrained` | — | Qwen3-VL 路径 |
| `success_prob_threshold` | `0.46` | `exp(log P(" True"))` 达到该值即判成功 |
| `window_frames` | `16` | 每次调用输入的帧数，末端对齐 chunk 边界 |
| `fps` | `2.0` | 经 processor 的 `video_metadata` 进入时间编码 |

调参前先了解两点：

- **敏感的是打分窗口，不是阈值。** 只看一个 action chunk 时，成功和失败的 episode 分不开；让每次调用同时看到上一个 chunk 就能恢复区分度。env 重启某个 slot 时，后端会丢掉该 slot 缓存的帧，所以窗口不会跨两条 episode。
- **prompt 用陈述句，不用问句。** 问句式 prompt 在同一批画面上给无关指令的分数反而更高。

## 验证与结果

在 RLinf-Hub 根目录运行离线 CPU 测试（VLM 前向和 diffsynth 都已打桩）：

```bash
PYTHONPATH="$PWD/models/topreward:$RLINF_PATH" pytest -q models/topreward/tests
```

测试覆盖阈值语义、逐 slot 的帧窗口、从 env 配置构造奖励模型、经 `register()` 注册，以及 slot 重启后后端丢弃缓存帧。在 `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero-rocm7.2` 镜像中用 RLinf `2596b45` 运行（CPU）：`9 passed`。

任务级结果来自 RLinf#1554，本次迁移没有重跑：`Wan + OpenVLA-OFT + GRPO`，8 × AMD Instinct MI300X，每条臂 20 步，每条臂都配一条只换奖励模型的 ResNet 臂，在真实 LIBERO 仿真器上全枚举 500 个 episode 评测（单个读数的标准误为 2.2 个百分点，两个读数之差为 3.1 个百分点）。

| 套件 | Base | ResNet 判分器（最好点） | 冻结 Qwen3-VL（最好点） |
|---|---|---|---|
| Spatial | `0.448` | `0.574` | `0.560` |
| Object | `0.342` | `0.368` | `0.348` |

两个差都在 3.1 个百分点的标准误之内。Object 一行沿用在 Spatial 上标定的阈值和窗口。Object 上两种判分器相对 base 都涨得很少，所以这一行说明判分器能跨套件迁移，不说明这套配方在 Object 上很强。代价是每个 env slot 每个 action chunk 一次 VLM 前向。
