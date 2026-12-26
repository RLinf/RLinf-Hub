# RLinf 服务化世界模型后端

[English](README.md) | [简体中文](README.zh-CN.md)

本目录为 RLinf 的世界模型环境提供 `remote` 后端。每个训练 rank 不再各自加载一份冻结的世界模型，而是由 env worker 把条件窗口和动作发给 HTTP 服务端，再取回下一段画面。奖励仍在本地计算。目前只有一个请求适配器，对接 [vLLM-Omni](https://github.com/vllm-project/vllm-omni) 的 `POST /v1/videos/sync`。代码从 [RLinf#1567](https://github.com/RLinf/RLinf/pull/1567) 和 [RLinf#1877](https://github.com/RLinf/RLinf/pull/1877) 迁来，目录形态沿用 [RLinf#1595](https://github.com/RLinf/RLinf/issues/1595) 中商定的方案。

## 支持范围

- **RLinf 版本**：离线测试用 `main`（`2596b45`）；下文的 GPU 验证结果来自 RLinf#1567，当时基于更早的 commit。
- **上游依赖**：需要一个提供 `/v1/videos/sync` 的 vLLM-Omni 服务。BWM 的服务端 pipeline 来自 [vLLM-Omni#4904](https://github.com/vllm-project/vllm-omni/pull/4904)，尚未发版。
- **功能**：`env.train.backend: remote`，可以连一个或多个服务端（`server_urls[RANK % len]`）；每步请求不依赖服务端状态，失败可重试；支持 RoboTwin 动作转换；奖励由 `remote.reward_backend` 指定的本地后端的判分器计算。
- **限制**：只用于训练环境，不支持 `env.eval`。每个 env slot 每步发一个请求，不跨 slot 合批。重试用尽时训练步直接报错。后端会拒绝 `retain_action: False` 和小于 2 的 `condition_frame_length`。暂不支持逐步变化的 seed、历史帧噪声、由 driver 拉起服务端，以及服务端模型的 offload / onload。这里不比较与本地后端的速度或显存。

## 目录结构

```text
envs/world_model_remote/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   └── remote/
│       └── bwm_robotwin_adjust_bottle.yaml   # RLinf BWM 训练配置的 env.train.remote
├── wm_remote/
│   ├── __init__.py        # register()：注册 remote 后端
│   ├── backend.py         # RemoteWorldModelBackend 与 videos_sync 适配器
│   └── client.py          # 带重试的 multipart POST
└── tests/
    ├── fake_http_server.py
    └── test_world_model_remote.py
```

## 安装

训练端沿用 RLinf 的 BWM RoboTwin 环境。在 RLinf 仓库中先安装 openpi 模型和 RoboTwin 环境，再按 RLinf 的 [BWM 示例](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/bwm.html)安装 BWM 并下载所需文件：

```bash
pip install rlinf-cli
rlinf install embodied --model openpi --env robotwin && source .venv/bin/activate
```

`requests` 和 `imageio[ffmpeg]` 已包含在 RLinf 的 embodied 安装中，`requirements.txt` 不需要额外装包。离线测试只依赖 RLinf、`pytest`、`requests` 和 `imageio[ffmpeg]`，例如 `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero-rocm7.2` 镜像就能运行。

世界模型跑在 vLLM-Omni 服务里。用 [vLLM-Omni#4904](https://github.com/vllm-project/vllm-omni/pull/4904) 的代码在 `/v1/videos/sync` 上托管 BWM。服务端使用自己的环境，与 RLinf 的 `.venv` 分开。按该 PR 准备 BWM 服务端权重，然后在该环境中启动服务：

```bash
vllm serve <path-to-bwm-serving-weights> --omni --port 8010
```

记下 `GET /v1/models` 列出的模型 id，下文用 `<served_model_id>` 表示这个 id。

## 使用

在已激活 RLinf `.venv` 的终端中，于 RLinf-Hub 根目录下导出模块，RLinf 会在 driver 和每个 Ray worker 中注册这个后端：

```bash
export PYTHONPATH="$PWD/envs/world_model_remote${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=wm_remote
export RLINF_PATH=<path-to-rlinf>
export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
```

启动命令运行 RLinf 的 `bwm_robotwin_adjust_bottle_ppo_openpi_pi05` 训练配置，把训练环境切到 `backend: remote`，并把 `configs/remote/bwm_robotwin_adjust_bottle.yaml` 加为 `env.train.remote`。这个文件写的是 `reward_backend: bwm`，所以本地仍会读取训练配置中 pi0.5 权重、初始帧、动作转换和 T5 奖励模型的 `/path/to/...` 占位路径，BWM 权重路径则不会被读取。按 BWM 示例下载这些文件，然后在 RLinf-Hub 根目录下启动：

```bash
python "$EMBODIED_PATH/train_embodied_agent.py" \
    --config-path "$EMBODIED_PATH/config" \
    --config-name bwm_robotwin_adjust_bottle_ppo_openpi_pi05 \
    "hydra.searchpath=[file://$PWD/envs/world_model_remote/configs]" \
    +remote@env.train.remote=bwm_robotwin_adjust_bottle \
    env.train.backend=remote \
    "env.train.remote.server_urls=[http://127.0.0.1:8010]" \
    env.train.remote.model=<served_model_id> \
    actor.model.model_path=/path/to/robotwin_adjust_bottle_pi05_single_view_sft \
    actor.model.openpi_data.norm_stats_path=/path/to/robotwin_adjust_bottle_pi05_single_view_sft/assets/robotwin_clean \
    env.train.initial_image_path=/path/to/robotwin_adjust_bottle_init_frames/ \
    env.train.action_bridge.urdf_path=/path/to/RoboTwin/assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf \
    env.train.action_bridge.srdf_path=/path/to/RoboTwin/assets/embodiments/aloha-agilex/srdf/arx5_description_isaac.srdf \
    env.train.action_bridge.stat_path=/path/to/boundless-world-model/demo/stat.json \
    env.train.reward_model.from_pretrained=/path/to/robotwin_adjust_bottle_t5_reward/reward_model.pt \
    env.train.reward_model.t5_model_name=/path/to/t5-base
```

`env.train.remote` 的配置项：

| 配置项 | 默认值 | 含义 |
|---|---|---|
| `server_urls` | — | 非空列表；rank 为 `r` 的 env worker 使用 `server_urls[r % len]` |
| `adapter` | `videos_sync` | 请求格式，用 `wm_remote.backend.register_wm_adapter` 注册 |
| `model` | — | 必填；服务端模型 id，取 `GET /v1/models` 列出的值 |
| `prompt`、`fps` | `""`、`24` | 每个请求附带的生成参数 |
| `num_inference_steps` | `env.train.num_inference_steps` | 每个请求的去噪步数 |
| `request_timeout_s` / `warmup_timeout_s` | `300` / `1800` | 第一个请求可能要编译 kernel，用长超时 |
| `max_retries`、`retry_backoff_s` | `2`、`1.0` | HTTP 500、502、503、504 和连接错误按线性退避重试 |
| `reward_backend` | — | 在返回画面上打分的本地后端，例如 `bwm` |

服务端不保存状态。每一步都会重新发送该 slot 的条件窗口和动作历史，二者要等整批 slot 都拿到回复后才前移，因此重试不会让任何一条轨迹多走一步。

## 验证与结果

在 RLinf-Hub 根目录运行离线 CPU 测试，用本地模拟服务端代替 vLLM-Omni：

```bash
export RLINF_PATH=<path-to-rlinf>
PYTHONPATH="$PWD/envs/world_model_remote:$RLINF_PATH" pytest -q envs/world_model_remote/tests
```

测试覆盖以下内容：

- **请求**：一步发出的表单字段、mp4 窗口和动作历史，补齐到 4n+1 的 latent 网格，按 rank 选服务端，动作转换，以及复用本地判分器。
- **重试**：重试时重发同一步；重试用尽后 session 不变，一个 slot 失败时整批 session 都不前移。
- **校验**：非法配置、初始窗口不对、动作形状不对和服务端视频帧数不足时都会报错，并给出期望值与实际值。
- **集成**：启动命令里的覆盖项能在 RLinf 的 BWM 训练配置上组合出可用的后端；冒烟测试经 `RLINF_EXT_MODULE=wm_remote` 加载后端，让 RLinf 的 `WorldModelEnv` 对模拟服务端执行一步。

在 `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero-rocm7.2` 镜像中用 RLinf `2596b45` 运行（CPU）：`42 passed`。

GPU 验证结果来自 RLinf#1567，这次迁移没有重跑（AMD Instinct MI325X，ROCm 7.2，vLLM-Omni 托管 BWM）：

| 检查 | 结果 |
|---|---|
| 同一个固定 chunk，本地 `bwm` 对比 remote | 都是 `[1, 3, 50, 480, 640]` float32，取值在 `[-1, 1]`；发出的动作与本地输入一致（最大绝对差 0） |
| BWM RoboTwin `adjust_bottle` 配 pi0.5 跑一步 PPO，2 个 env | 退出码 0；8 个请求都返回 200；T5 判分器正常运行；loss 无 NaN/Inf；policy 权重有变化 |

这些 GPU 验证只覆盖接入路径，不涉及生成质量、学习效果或速度。本地与 remote 的对比只看形状、dtype、取值范围和动作，不比像素。
