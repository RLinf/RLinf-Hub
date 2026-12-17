# AndroidWorld

[English](README.md)

在专用的 [AndroidWorld](https://github.com/google-research/android_world/tree/55ddaf5edc6f6c25673aed343907d5b9dca66f84) 模拟器上回放 JSON 动作。每个会话负责一个任务，由上游评估器判分。适配器可独立运行，尚未验证 RLinf 模型采样与训练。

## 安装

准备独立的 Python 3.11 环境，安装 Git、FFmpeg 和 Android SDK。在 Hub 仓库根目录安装设备依赖：

```bash
python -m pip install -r envs/android_world/requirements.txt
export PYTHONPATH="$PWD/envs/android_world"
```

创建名为 `AndroidWorldAvd` 的 Pixel 6 虚拟设备，选择 Android 13（API 33）的 Google APIs 镜像。AndroidWorld 需要模拟器内的 root 权限，请避开 Google Play 镜像。设置 `ANDROID_HOME`，或将 `adb` 和 `emulator` 加入 `PATH`。任务初始化会更改设备时间、应用数据和 Wi-Fi 状态，请使用专用设备，同一时间只运行一个会话。

## 运行

以下命令无窗口启动已创建的 AVD，回放一个动作，退出时关闭模拟器：

```bash
python -m android_world_adapter --avd AndroidWorldAvd SystemWifiTurnOn '{"action_type":"wait"}'
```

省略 `--avd` 即可连接已有模拟器，默认端口是 `--console-port 5554` 和 `--grpc-port 8554`，退出时保留设备。仅在首次配置全套 AndroidWorld 应用时添加 `--emulator-setup`。Wi-Fi 任务使用系统预装的设置应用。

Linux 主机若没有 KVM，可尝试 Emulator 37.3.10 的实验性 CPU 模式，使用 SwiftShader 渲染。冷启动可能需要十几分钟，可用以下命令启用该模式并延长默认的 120 秒启动超时：

```bash
ANDROID_I_WANT_MY_TCG=yes python -m android_world_adapter \
  --avd AndroidWorldAvd --software --boot-timeout 1800 \
  SystemWifiTurnOn '{"action_type":"wait"}'
```

命令行会输出任务目标、RGB 截图尺寸、界面元素数量和 `score 0.0`。任务开始时 Wi-Fi 处于关闭状态，等待不会得分。即使画面不变，每个动作也会返回一条状态转移记录。可在[会话配置](configs/session.yaml)中选择是否等待界面稳定。遇到 `SessionFailure`，调用方应丢弃本轮轨迹及其所在的采样组。

## 验证

离线测试只需 `pytest`、`numpy` 和 `PyYAML`。未安装 AndroidWorld 时，测试会跳过上游动作解析检查。

```bash
PYTHONPATH="$PWD/envs/android_world" python -m pytest -q -rs envs/android_world/tests
```

在已启动且开启 gRPC 的英文 API 33 模拟器上单独运行设备测试。测试先验证等待得零分，再通过设置界面打开 Wi-Fi，验证得一分，最后通过命令行启动新任务，确认等待得分回到零。

```bash
ANDROID_WORLD_DEVICE_TEST=1 python -m pytest -q -rs envs/android_world/tests/test_launcher.py::test_device_replay
```
