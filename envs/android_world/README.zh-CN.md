# AndroidWorld

[English](README.md)

在专用的 [AndroidWorld](https://github.com/google-research/android_world/tree/55ddaf5edc6f6c25673aed343907d5b9dca66f84) 模拟器上回放 JSON 动作。每个会话负责一个任务，由上游评估器判分。适配器可独立运行，尚未验证 RLinf 模型采样与训练。

## 安装

准备独立的 Python 3.11 环境，安装 Git、FFmpeg 和 Android SDK。在 Hub 仓库根目录安装设备依赖：

```bash
python -m pip install -r envs/android_world/requirements.txt
export PYTHONPATH="$PWD/envs/android_world"
```

推荐 Linux + KVM、Python 3.11 和 API 33 Google APIs 镜像。该组合尚待干净环境复验。Windows Python 3.11 下，android_env 1.2.3 安装 Forwarder 时仍持有临时 APK，ADB 可能无法打开文件。此前 Windows WHPX 回放使用 AOSP 镜像和本地修改过的依赖，不能证明原版安装可直接复现。

在 Windows WHPX 和 Android 13 AOSP 上，Python 3.12.16 与原版 `android_env==1.2.3` 通过了 `test_device_replay`。此回放环境通过 `PYTHONPATH` 加载 AndroidWorld 源码，安装其依赖时省略了 `matplotlib==3.6.1`，另装 `Pillow` 和 `PyYAML`。上述完整安装流程尚未在 Windows 上验证。

创建名为 `AndroidWorldAvd` 的 Pixel 6 虚拟设备，选择 Android 13（API 33）的 Google APIs 镜像。AndroidWorld 需要模拟器内的 root 权限，请避开 Google Play 镜像。设置 `ANDROID_HOME`，或将 `adb` 和 `emulator` 加入 `PATH`。任务初始化会更改设备时间、应用数据和 Wi-Fi 状态，请使用专用设备，同一时间只运行一个会话。

### 单步采样前关闭输入重发

普通安装不会应用补丁。原版 android-env 1.2.3 会在响应丢失后重发点击。在专用环境安装 `wheel==0.45.1` 后，从仓库根目录用 Bash 执行以下命令。补丁只让控制器对分词形式的 `shell input` 命令尝试一次，保留只读查询的恢复行为。

```bash
patch_file="$PWD/envs/android_world/patches/android-env-1.2.3.patch"
(
  set -e
  cd "$(mktemp -d)"
  python -m pip download --no-deps --only-binary=:all: android-env==1.2.3
  echo '10607529ec73edc9d66fe131b895a3040a4b684fd14486d74fa97f370b5c9110  android_env-1.2.3-py3-none-any.whl' | sha256sum -c -
  python -m wheel unpack android_env-1.2.3-py3-none-any.whl
  git -C android_env-1.2.3 -c core.autocrlf=false apply "$patch_file"
  mv android_env-1.2.3/android_env-1.2.3{,+rlinf.1}.dist-info
  python -m wheel pack android_env-1.2.3
  python -m pip install --no-deps --force-reinstall ./android_env-1.2.3+rlinf.1-py3-none-any.whl
)
```

重启采样进程，用 `python -m pip show android-env` 确认版本为 `1.2.3+rlinf.1`。此版本仅通过离线通信故障验证。要回滚，请运行 `python -m pip install --no-deps --force-reinstall android-env===1.2.3` 并重启进程。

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

## 临时单步 VLM 开发验证

按安装说明准备依赖后，从仓库根目录运行。使用已完成启动、ADB 路由正常且原生 Forwarder 就绪的专用模拟器。任务重置会关闭 Wi-Fi，退出后模拟器保持运行。截图会发给模型服务，请使用可信端点和不含私人数据的设备。如需 Bearer 认证，通过环境变量 `ANDROID_WORLD_VLM_KEY` 提供密钥。

```bash
cd envs/android_world
python -m pip install requests Pillow
python -m android_world_adapter.vlm_step \
  --adb "$(command -v adb)" --console-port 5554 --grpc-port 8554 \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model your-model --output outputs/wifi-001
```

`--adb` 指向 ADB 可执行文件，`--console-port` 和 `--grpc-port` 指定模拟器端口，`--endpoint` 是完整的聊天补全地址，`--model` 是服务提供的模型 ID。每次为 `--output` 指定不存在的目录。程序按阶段保存点击前截图 `before.png`、模型原文 `reply.txt` 和点击后截图 `after.png`。

服务需接受任务文本和 `image_url` 中的 PNG data URL。请求使用温度 0，最多生成 32 个 token，不设置换行停止符。响应需为 HTTP 2xx，`choices[0].message.content` 包含一个点击动作。首选裸数组 `[x,y]`，解码器也接受 `[[x,y]]`、`[{"x":x,"y":y}]` 和 `{"type":"click","x":x,"y":y}`。若响应包含 `finish_reason`，其值必须为 `stop`。默认坐标是原图左上角为原点的整数像素；传入 `--normalized` 后，提示和解码均使用每轴 0 到 999 的整数坐标。解码器会拒绝未完成的生成和多个动作。

CLI 会在会话成功关闭后输出原生分数。`execute_sample` 是独立的 rollout 接口，返回 `SampleResult`；默认只有经过独立证据确认的失败才会获得 0 奖励。外部驱动负责准备每条任务、确认截图对应当前任务状态，并在训练前筛除不完整或结果不确定的组。

单步训练可用 `execute_sample(..., accept_native_zero=True)` 保留正常执行并完成评估后的原生零分。零分表示评估时任务未完成。若传入 `confirm_miss`，仍须通过确认。android-env 1.2.3 可能在超时后静默重发点击。正式采集前须阻止重发或可靠识别并排除受影响的样本。若执行结果不确定或清理失败，即使得分为 1 也要丢弃。

执行点击不代表任务成功。此前 Windows Python 3.12 AOSP 与远端 Qwen3-Omni 联调执行了点击，奖励为 0。SSH 隧道连接远端推理仅用于临时开发验证。正式集成要求模型与 Android 环境同机部署，尚未完成验收。

## 验证

离线会话测试使用固定版本的 AndroidWorld 动作、任务和 protobuf。请先安装上述依赖，无需模拟器。

```bash
PYTHONPATH="$PWD/envs/android_world" python -m pytest -q -rs envs/android_world/tests
```

在已启动且开启 gRPC 的英文 API 33 模拟器上单独运行设备测试。测试先验证等待得零分，再通过设置界面打开 Wi-Fi，验证得一分，最后通过命令行启动新任务，确认等待得分回到零。

```bash
ANDROID_WORLD_DEVICE_TEST=1 python -m pytest -q -rs envs/android_world/tests/test_launcher.py::test_device_replay
```

也可以从仓库根目录用一条命令启动已准备好的专用 AVD、运行上述测试并在退出时关闭该模拟器。确保 5554、5555、8554 端口空闲。无 KVM 时在命令前加 `ANDROID_I_WANT_MY_TCG=yes ANDROID_WORLD_SOFTWARE=1`。

```bash
PYTHONPATH="$PWD/envs/android_world" ANDROID_WORLD_DEVICE_TEST=1 \
  ANDROID_WORLD_AVD=AndroidWorldAvd python -m pytest -q -rs \
  envs/android_world/tests/test_launcher.py::test_device_replay
```

连接前，启动器等待开机完成、无障碍系统服务可用、存在到 `10.0.2.2` 的路由且应用窗口获得焦点。连续两次检查的 `system_server` PID 必须相同。只读检查不会关闭弹窗或更改网络。以上是前置条件，不等于 Forwarder 已连通；设备测试另行验证 reset 和点击后返回的无障碍树非空。

非默认端口可通过 `ANDROID_WORLD_CONSOLE_PORT`（偶数）和 `ANDROID_WORLD_GRPC_PORT` 设置。设备测试为模拟器、AndroidWorld 及新 CLI 任务复用这对端口。共享 ADB 服务时请串行执行。

验收标准是 `1 passed` 且退出码为 0，不是 `skipped`。测试不会关闭云主机。软件模拟下的实测环境为 Python 3.11.16、Emulator 37.3.10、英文 Android 13 API 33 x86_64 AOSP（480×854，160 dpi）。这次验证仅覆盖系统设置任务，不代表完整应用套件。冷启动曾因无障碍服务尚未绑定而失败。若出现 `Could not get a11y tree`，在模拟器运行时检查以下三项：启动完成值为 `1`、到宿主机的路由可用、Forwarder 已进入 `Bound services`（不只是 `Enabled`）。不要通过直接开启 Wi-Fi 来修复任务。

```bash
adb -s emulator-5554 shell getprop sys.boot_completed
adb -s emulator-5554 shell ip route get 10.0.2.2
adb -s emulator-5554 shell dumpsys accessibility | grep 'Bound services'
```
