# RoboArena 策略服务

[English](README.md) | [简体中文](README.zh-CN.md)

用 RoboArena 官方 WebSocket 客户端在本机评估 RLinf 关节位置策略。适配器使用 RLinf `8b01da9` 验证。[RoboArena 源码](https://github.com/robo-arena/roboarena/tree/a07f93db004e2357aee931069a7011d7e52774ed)

## 安装

激活 Python 3.12 的 RLinf 环境，确保已安装策略所需的依赖，再切换到 Hub 根目录。用 `uv` 把 WebSocket 依赖装到当前环境，并将指定版本的 RoboArena 源码加入导入路径。[RLinf 快速入门](https://github.com/RLinf/RLinf/tree/8b01da94bbc1c8acf59c978791d86716fc2b1f0f#quick-start)

```bash
uv pip install --python "$(command -v python)" -r envs/roboarena/requirements.txt
git clone https://github.com/robo-arena/roboarena.git .roboarena
git -C .roboarena checkout a07f93db004e2357aee931069a7011d7e52774ed
export PYTHONPATH="$PWD/envs/roboarena:$PWD/.roboarena${PYTHONPATH:+:$PYTHONPATH}"
```

## 运行

为模型准备一份独立的 RLinf YAML，填写 `model_type`、`precision`、`is_lora` 和模型所需的 checkpoint 配置。如果模型通过外部模块注册，导出 `RLINF_EXT_MODULE`。模型需提供用于评测的 `predict_action_batch` 接口。[RLinf 模型注册说明](https://github.com/RLinf/RLinf/blob/8b01da94bbc1c8acf59c978791d86716fc2b1f0f/docs/source-en/rst_source/extending/new_model_fsdp.rst)

将 `horizon` 设为策略每次返回的动作数，默认值为 1。启动前，把命令中的 `<model-yaml>` 换成模型配置路径。[服务端配置](configs/server.yaml)

```bash
python -m roboarena_hub.serve "<model-yaml>" --config envs/roboarena/configs/server.yaml
```

服务监听 `127.0.0.1:8000`。策略收到两张带批次维度的 RGB uint8 图像，按 HWC 排列，默认大小为 224 × 224。用 `main_camera` 和 `wrist_camera` 指定 RLinf 的 `main_images` 和 `wrist_images` 分别取哪路图像。默认键为 `observation/exterior_image_1_left` 和 `observation/wrist_image_left`。可选外部相机 1、外部相机 2 或腕部相机，各有 `_left` 和 `_right` 两个后缀。握手时，服务端会请求所选视角。

适配器把任务指令放入单元素列表 `task_descriptions`，并按 RoboArena 顺序组装形状为 `[1, 8]` 的 float32 状态 `states`。索引 0–6 对应关节位置，索引 7 对应夹爪位置。策略按同一顺序和 RoboArena 单位返回关节绝对位置与夹爪指令，浮点输出形状为 `[1, horizon, 8]`。客户端收到完整的 `[horizon, 8]` float32 动作块。

带动作队列的策略需要提供同步的 `reset()` 来清除上一轮的状态。服务端在新连接收到第一条观测前调用它，也会在收到 WebSocket 重置请求时调用。提供此接口的策略每次只服务一个客户端。无状态策略可以省略此接口，并接受多个客户端。

在另一个终端激活相同的环境，并在 Hub 根目录重新设置 `PYTHONPATH`。用官方客户端检查握手，连上服务后会输出 `joint_position`。

```bash
python -c 'from roboarena.policy_client import WebsocketClientPolicy; print(WebsocketClientPolicy("127.0.0.1", 8000).get_server_metadata()["action_space"])'
```

## 验证

在同一环境中安装 pytest。CPU 接口测试使用测试策略，并通过本机回环地址建立连接。

```bash
uv pip install --python "$(command -v python)" pytest
python -m pytest -q envs/roboarena/tests
```

19 项 CPU 测试在 macOS arm64 和 Python 3.12.16 上全部通过。官方客户端验证了相机映射、关节和夹爪的顺序以及返回的动作块。测试确认重置和重连都会清空动作队列。另一次 CLI 测试同时连接两个无状态客户端，覆盖重连并逐项核对了 6 个动作块。已训练的模型权重、线上平台和真机验证待完成。
