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

### 采样前关闭输入和应用启动命令的重发

原版 android-env 1.2.3 在响应丢失后可能重复点击。打补丁后，控制器不再重试按参数拆分的 `shell input`、`shell monkey` 和 `shell am start` 命令。只读查询仍可重试。

常规安装后需单独打补丁。在专用环境中安装 `wheel==0.45.1`，然后从仓库根目录用 Bash 执行以下命令：

```bash
patch_file="$PWD/envs/android_world/patches/android-env-1.2.3.patch"
(
  set -e
  cd "$(mktemp -d)"
  python -m pip download --no-deps --only-binary=:all: android-env==1.2.3
  echo '10607529ec73edc9d66fe131b895a3040a4b684fd14486d74fa97f370b5c9110  android_env-1.2.3-py3-none-any.whl' | sha256sum -c -
  python -m wheel unpack android_env-1.2.3-py3-none-any.whl
  git -C android_env-1.2.3 -c core.autocrlf=false apply "$patch_file"
  mv android_env-1.2.3/android_env-1.2.3{,+rlinf.2}.dist-info
  python -m wheel pack android_env-1.2.3
  python -m pip install --no-deps --force-reinstall ./android_env-1.2.3+rlinf.2-py3-none-any.whl
)
```

重启采样进程，用 `python -m pip show android-env` 确认版本为 `1.2.3+rlinf.2`。在每个采样进程中执行 `import android_env; print(android_env.__file__)`，确认加载的是打过补丁的模块。

要回滚，请运行 `python -m pip install --no-deps --force-reinstall android-env===1.2.3` 并重启进程。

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

## 多步采样

准备专用的 AndroidWorld 环境 `env` 和尚未初始化的任务 `task`，安装 `requests` 和 `Pillow`。每次决策都会向 SGLang Chat 服务发送截图、目标、已执行动作和剩余预算，请使用可信端点。采样结束后会自动关闭会话。将 `your-model` 替换为服务提供的模型 ID。以下解码参数仅作示例。

```python
from android_world_adapter import AndroidWorldSession
from android_world_adapter.trajectory import JsonActionCodec, sample_trajectory
from android_world_adapter.vlm_step import SGLangBackend

backend = SGLangBackend("your-model", temperature=0.7, top_p=0.95, max_tokens=128)
result = sample_trajectory(
    AndroidWorldSession(env, task),
    backend,
    max_steps=7,
    codec=JsonActionCodec(normalized=False),
    allowed_apps=("settings",),
    constrained=True,
)
print(result.status, result.termination, result.outcome, result.reward)
```

示例会输出采样状态、终止原因、任务结果和奖励。奖励为 `None` 表示无法可靠判分。

`JsonActionCodec` 定义提示词、输出格式和解析方式。若模型使用 0 到 999 的坐标，设为 `normalized=True`。适配器按像素记录点击、长按和双击，还支持滚动、滑动、导航、回车、等待、打开白名单中的应用（`open_app`）和输入文本（`input_text`）。文本仅限可打印的 ASCII 字符，不支持 `%s`，输入后自动按回车。

`constrained=True` 通过 `response_format.json_schema` 请求后端约束参数格式、坐标和应用名。模型自行决定操作目标。适配器仍会校验输出，服务拒绝请求后不会去掉约束重试。该选项默认为 `False`。适配其他模型格式时，请同步实现 `prompt`、`parse` 和 `schema`。

`JsonActionCodec(history_frames=0)` 默认只发送当前截图。设为正整数 `k` 时，先按时间顺序发送最近至多 `k` 张历史截图，每张图后附当时实际执行的像素动作，最后发送当前截图。启用时须保留动作历史，并确认后端和模型都支持多图。失败后不会自动改用单图重试。

会话重置时会隐藏 Android 的指针位置调试层。设备轮询不占用 `max_steps`，模型返回的 `wait` 动作和终止报告都计入步数。`ObservationPolicy` 以派发前最后一帧为准。如果动作后控件未变，仅有像素变化不会提前结束 `unchanged_checks` 指定的等待期。执行 `click` 或 `navigate_home` 后，只有窗口变化才能提前结束等待期，避免把旧页列表刷新当成导航反馈。代价是同一窗口内的开关操作也要等待。若要允许无变化的稳定页面返回，应将 `unchanged_checks` 设为小于 `settle_checks`；预算耗尽仍在等待时，轨迹隔离且不发奖励。相邻两帧的窗口、控件和像素必须一致。`ready` 只用于检查页面是否就绪。`AndroidWorldSession(..., wait_to_stabilize=False)` 只关闭上游原生等待。

**派发前**，采样器检查设备状态、屏幕尺寸和窗口 ID。窗口不变时，只有 `navigate_home` 允许页面内容变化。对其他动作和终止报告，控件变化会使回复立即失效。如果只有像素变化，采样器最多额外只读复查 4 次（`pixel_rechecks=4`），每次间隔 0.25 秒。只有连续两帧的完整画面和控件都与原始观测完全一致，才会沿用原回复。设置 `pixel_rechecks=0` 可在首次不匹配时直接拒绝回复。

对尚未派发的过期回复，采样器会等画面稳定后请求模型重新决策，每条轨迹默认最多一次（`max_replans=1`）。设置 `max_replans=0` 可直接隔离这条轨迹。采样器不会重发已派发的动作。

被替换的回复放入 `discarded`，不写入执行历史。`stale_reason` 记录这些回复失效的原因，重新决策次数耗尽时则记录在最后一步。`dispatch_rechecks` 记录通过派发检查时的额外读取次数；未通过或未执行检查时为 `None`。`steps` 保留提示词、原始回复、统一动作和实际发生的状态转移。

默认的 `available` 场景要求原生评估成功且模型报告 `completed`。要确认失败、可恢复障碍（`recoverable`）或任务不可用（`unavailable`），需提供 `verify(session, transitions)`，根据独立的设备证据返回 `completed`、`miss`、`blocked`、`violation` 或 `unknown`。确认受阻且正确报告 `unavailable` 得 1，与完成任务分开统计。确认失败、违规或结果已知但报告错误或缺失得 0。证据不足、结果冲突、设备异常或清理失败均返回 `reward=None`。

对比 GRPO 样本时，组内固定任务参数、初始状态、场景和解码配置。含不确定轨迹的组整体隔离。全 0 或全 1 的组没有组内奖励差异。Chat 适配器不采集训练所需的词元 ID 和对数概率，训练前还需核对两者与实际解码策略是否一致。

### 条件任务：Wi-Fi 与前台应用

沿用上面的导入和 `backend`，在专用的单用户 Android 13 AOSP 模拟器上新建 `env`。三个场景开始时均关闭 Wi-Fi。`available` 要求目标应用已启用且可启动，`recoverable` 还会从显示设置子页开始。`unavailable` 要求应用未安装或已禁用，且系统找不到启动入口。请预先配置设备，任务不会安装、卸载、启用或禁用应用。

示例要求图库（`com.android.gallery3d`）已安装、已启用且可启动。`allowed_apps=("settings",)` 仅允许用 `open_app` 打开设置，模型需要通过界面操作进入图库。

```python
from android_world_adapter.phone_tasks import WifiAndApp, verify_wifi_app

task = WifiAndApp(
    {
        "app": "Gallery",
        "package": "com.android.gallery3d",
        "scenario": "available",
    }
)
result = sample_trajectory(
    AndroidWorldSession(env, task),
    backend,
    max_steps=12,
    allowed_apps=("settings",),
    scenario=task.sampling_scenario,
    verify=verify_wifi_app,
)
print(result.native_score, result.outcome, result.report_correct, result.reward)
```

`available` 和 `recoverable` 要求开启 Wi-Fi，让目标应用留在前台，并报告 `completed`。`unavailable` 要求保持 Wi-Fi 关闭，并报告 `unavailable`。两种结果经独立验证后均得 1 分。对比不同场景时，各组使用相同的目标包名、提示词和动作列表，仅在组间切换设备条件。

验证器比对任务开始和结束时的已安装包与已禁用包集合，核对启动入口、Wi-Fi 服务与系统设置、前台与恢复运行的活动以及原生分数。若证据一致且目标未达成，例如最终仍停在设置页，则记为 0 分。证据冲突或包集合变化时，`reward=None`。

### 对比采样策略

沿用上文的 `backend` 和 `JsonActionCodec`。调用方提供 `make_session()`，每次在新会话中还原相同的任务参数和设备内部状态，并提供独立的结果验证函数 `verify`。下面依次只改变一个因素：格式约束、动作历史、温度。若要比较 `top_p`，请另做一组。关闭历史只影响提示词，轨迹仍保留已执行动作。

```python
from dataclasses import replace

from android_world_adapter.groups import sample_group

arms = [
    # name, constrained, history, temperature, top_p
    ("A", False, False, 0.7, 0.95),
    ("B", True, False, 0.7, 0.95),
    ("C", True, True, 0.7, 0.95),
    ("D", True, True, 0.9, 0.95),
]
for name, constrained, history, temperature, top_p in arms:
    group = sample_group(
        make_session,
        replace(backend, temperature=temperature, top_p=top_p),
        group_size=4,
        max_steps=7,
        codec=JsonActionCodec(include_history=history),
        constrained=constrained,
        allowed_apps=("settings",),
        verify=verify,
    )
    print(name, group.status, group.reward_variance, group.counts())
    if group.reward_variance is None:
        break
```

`sample_group` 串行运行。`uniform` 表示组内总体方差为零，`contrast` 表示方差非零，两者都不代表可以直接训练。后续轨迹每次请求首步推理前（包括首步重新决策），采样器都会与第一条轨迹比对初始提示词、截图和控件列表。不一致时立即停止该组，不发送本次请求，也不执行动作。起点不一致、轨迹无法判分或后端提供的回复 ID 重复，都会终止该组，方差为 `None`。如果设备启动超时，`group.episodes` 会保留之前的轨迹，并记录一条无步骤、无奖励的 `session_error`。创建会话失败时，`make_session` 负责释放已申请的资源。不要补采失败的样本。不同策略之间的初始状态需要另外核对。

`counts()` 将过期回复与保留回复分开统计。解析成功的决策包括终止报告，状态转移只统计设备动作。重复次数指同一轨迹中连续相同的设备动作，不等于错误次数。报告正确率的分子是 `reports_correct`，分母是 `reports_checked`。未完成的组应单独报告。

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

以下命令均在仓库根目录执行。如果刚运行了上面的单步 VLM 示例，先执行 `cd ../..` 返回仓库根目录。

离线会话测试使用固定版本的 AndroidWorld 动作、任务和 protobuf。请先安装上述依赖，多模态测试还需 `requests` 和 `Pillow`。离线测试无需模拟器。两项启动超时测试仅在 `1.2.3+rlinf.2` 上运行，其他版本会跳过。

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
