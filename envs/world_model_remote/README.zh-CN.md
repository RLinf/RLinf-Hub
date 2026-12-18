# 服务化世界模型后端 for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

本目录为 RLinf 的世界模型环境提供 `remote` 后端：不再让每个训练 rank 各持一份冻结的世界模型，而是由每个 env worker 把条件窗口和动作发给 HTTP 服务端的模型，取回下一段画面。打分仍留在本地。目前唯一的请求适配器对接 [vLLM-Omni](https://github.com/vllm-project/vllm-omni) 的 `POST /v1/videos/sync`。本目录从 [RLinf#1567](https://github.com/RLinf/RLinf/pull/1567) 和 [RLinf#1877](https://github.com/RLinf/RLinf/pull/1877) 迁来，形态按 [RLinf#1595](https://github.com/RLinf/RLinf/issues/1595) 的讨论。

## 支持范围

- **RLinf 版本：** 离线测试用 `main`（`2596b45`）；下文的 GPU 读数来自 RLinf#1567，当时基于更早的 commit。
- **上游：** 为世界模型提供 `/v1/videos/sync` 的 vLLM-Omni 服务；服务端的 BWM pipeline 来自 vLLM-Omni PR #4904，尚未发版。
- **功能：** `env.train.backend: remote`，支持一个或多个服务端（`server_urls[RANK % len]`）、每步无状态请求与重试、RoboTwin 动作转换，以及用 `remote.reward_backend` 指定的本地后端的判分器打分。
- **限制：** 只用于训练环境，不支持 `env.eval`；每个 env slot 每步一个请求，不跨 slot 批处理；重试用尽时训练步直接失败。不包含：逐步变化的 seed、历史帧噪声、由 driver 拉起服务端、服务端模型的 offload / onload。不声称相对本地后端有速度或显存收益。

## 目录结构

```text
envs/world_model_remote/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   └── bwm_robotwin_adjust_bottle_ppo_openpi_pi05_remote.yaml
├── wm_remote/
│   ├── __init__.py        # register()：注册 remote 后端
│   ├── backend.py         # RemoteWorldModelBackend 与 videos_sync 适配器
│   └── client.py          # 带重试的 multipart POST
└── tests/
    ├── fake_http_server.py
    └── test_world_model_remote.py
```

## 安装

在 RLinf 仓库里安装判分器所属的世界模型（BWM RoboTwin 配方按 RLinf 的 BWM 示例安装）。`requests` 和 `imageio[ffmpeg]` 随 RLinf 的 embodied 安装一起装好，`requirements.txt` 不额外加包。为世界模型启动一个 vLLM-Omni 服务并记下 URL。

## 使用

导出模块，RLinf 会在 driver 和每个 Ray worker 中注册这个后端：

```bash
export PYTHONPATH="$PWD/envs/world_model_remote${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=wm_remote
export RLINF_PATH=/path/to/RLinf
export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
```

示例配置继承 RLinf 的 `bwm_robotwin_adjust_bottle_ppo_openpi_pi05`，把训练环境切到 `backend: remote`：

```bash
python "$EMBODIED_PATH/train_embodied_agent.py" \
    --config-path "$PWD/envs/world_model_remote/configs" \
    --config-name bwm_robotwin_adjust_bottle_ppo_openpi_pi05_remote \
    "env.train.remote.server_urls=[http://127.0.0.1:8010]" \
    env.train.remote.model=<served model id>
```

`env.train.remote` 的配置项：

| 配置项 | 默认值 | 含义 |
|---|---|---|
| `server_urls` | — | 非空列表；rank 为 `r` 的 env worker 使用 `server_urls[r % len]` |
| `adapter` | `videos_sync` | 请求格式，用 `register_wm_adapter` 注册 |
| `model` | — | 服务端模型 id，与 endpoint 的写法一致 |
| `prompt`、`num_inference_steps`、`fps` | `""`、`50`、`24` | 每个请求附带的生成参数 |
| `request_timeout_s` / `warmup_timeout_s` | `300` / `1800` | 第一个请求可能要编译 kernel，用长超时 |
| `max_retries`、`retry_backoff_s` | `2`、`1.0` | 5xx 和连接错误按线性退避重试 |
| `reward_backend` | — | 在返回画面上打分的本地后端，例如 `bwm` |

服务端不保存状态：每步重新发送该 slot 的条件窗口和动作历史，二者只在请求成功后才前移，所以重试的一步不会让轨迹前进两次。

## 验证与结果

在 RLinf-Hub 根目录运行离线 CPU 测试，用本地假服务端代替 vLLM-Omni：

```bash
PYTHONPATH="$PWD/envs/world_model_remote:$RLINF_PATH" pytest -q envs/world_model_remote/tests
```

测试覆盖一步发出的请求（表单字段、mp4 窗口、动作历史）、补齐到 4n+1 的 latent 网格、重试时重发同一步、重试用尽后 session 不变、按 rank 选服务端、动作转换，以及借用判分器。冒烟测试经 `RLINF_EXT_MODULE=wm_remote` 加载后端，让 RLinf 的 `WorldModelEnv` 对假服务端走一步。在 `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero-rocm7.2` 镜像中用 RLinf `2596b45` 运行（CPU）：`17 passed`。

GPU 检查来自 RLinf#1567，本次迁移没有重跑（AMD Instinct MI325X，ROCm 7.2，vLLM-Omni 服务 BWM）：

| 检查 | 结果 |
|---|---|
| 同一个固定 chunk，本地 `bwm` 对比 remote | 都是 `[1, 3, 50, 480, 640]` float32，取值在 [-1, 1]；发出的动作与本地输入一致（最大绝对差 0） |
| BWM RoboTwin `adjust_bottle` 配 pi0.5 跑一步 PPO，2 个 env | 退出码 0；8 个请求都返回 200；T5 判分器正常运行；loss 有限；policy 权重有变化 |

这些检查验证的是接入路径，不涉及生成质量、学习效果或速度。本地与 remote 的对比只看形状、dtype、取值范围和动作，不比像素。
