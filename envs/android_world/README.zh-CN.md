# AndroidWorld

[English](README.md)

在专用的 [AndroidWorld](https://github.com/google-research/android_world/tree/55ddaf5edc6f6c25673aed343907d5b9dca66f84) 模拟器上回放 JSON 动作。每个会话负责一个任务，由上游评估器判分。适配器可独立运行，[采样审阅说明](SAMPLING_REVIEW.zh-CN.md)记录了真实推理和脚本对照结果。尚未验证 RLinf 训练。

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

原版 android-env 1.2.3 在响应丢失后可能重复点击。打补丁后，控制器不再重试按参数拆分的 `shell input`、`shell monkey` 和 `shell am start` 命令。只读查询仍可重试，控制器不会重启多个模拟器共用的 ADB 服务。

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
  mv android_env-1.2.3/android_env-1.2.3{,+rlinf.3}.dist-info
  python -m wheel pack android_env-1.2.3
  python -m pip install --no-deps --force-reinstall ./android_env-1.2.3+rlinf.3-py3-none-any.whl
)
```

重启采样进程，用 `python -m pip show android-env` 确认版本为 `1.2.3+rlinf.3`。创建冷启动副本或快照母本前，采集器会检查安装版本，并确认已加载的 ADB 控制器来自该安装目录。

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

准备专用的 AndroidWorld 环境 `env` 和尚未初始化的任务 `task`，安装 `requests` 和 `Pillow`。每次决策都会向 SGLang Chat 服务发送截图、目标、已执行动作和剩余预算，请使用可信端点。采样结束后会自动关闭会话。将 `your-model` 替换为服务提供的模型 ID。此示例用于诊断，未传入任务验证器。下方的条件任务示例包含独立核验。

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

提示词中的历史动作与本次回复使用相同的坐标单位。多个归一化坐标可能对应同一个像素，历史记录会用其中一组坐标表示实际落点。轨迹同时保留模型原文和执行时的像素坐标。

`collect_group` 默认启用 `JsonActionCodec(touch_hints=True)`。提示词最多列出 24 个可见的候选触点，能读到开关状态时会一并标出。保留动作历史时，还会说明上一步之后的界面变化。候选列表可能为空。模型可以点击其他位置，也可以再次操作同一控件。

`JsonActionCodec(history_frames=0)` 默认只发送当前截图。设为正整数 `k` 时，先按时间顺序发送最近至多 `k` 张历史截图，每张图后附当时实际执行的像素动作，最后发送当前截图。启用时须保留动作历史，并确认后端和模型都支持多图。失败后不会自动改用单图重试。

会话重置时会隐藏 Android 的指针位置调试层。设备轮询不占用 `max_steps`，模型返回的 `wait` 动作和终止报告都计入步数。`ObservationPolicy` 以派发前最后一帧为准。如果动作后控件未变，仅有像素变化不会提前结束 `unchanged_checks` 指定的等待期。执行 `click` 或 `navigate_home` 后，只有窗口变化才能提前结束等待期，避免把旧页列表刷新当成导航反馈。代价是同一窗口内的开关操作也要等待。

若要允许无变化的稳定页面返回，应将 `unchanged_checks` 设为小于 `settle_checks`；预算耗尽仍在等待时，轨迹隔离且不发奖励。相邻两帧的窗口、控件和像素必须一致。`ready` 只用于检查页面是否就绪。`AndroidWorldSession(..., wait_to_stabilize=False)` 只关闭上游原生等待。

**派发前**，采样器检查设备状态、屏幕尺寸和窗口 ID。按默认规则，窗口不变时只有 `navigate_home` 允许页面内容变化。对其他动作和终止报告，控件变化会使回复立即失效。如果只有像素变化，采样器最多额外只读复查 4 次（`pixel_rechecks=4`），每次间隔 0.25 秒。只有连续两帧的完整画面和控件都与原始观测完全一致，才会沿用原回复。设置 `pixel_rechecks=0` 可在首次不匹配时直接拒绝回复。

对尚未派发的过期回复，采样器会等画面稳定后请求模型重新决策，每条轨迹默认最多一次（`max_replans=1`）。设置 `max_replans=0` 可直接隔离这条轨迹。采样器不会重发已派发的动作。

被替换的回复放入 `discarded`，不写入执行历史。`stale_reason` 记录这些回复失效的原因，重新决策次数耗尽时则记录在最后一步。`dispatch_rechecks` 记录通过派发检查时的额外读取次数；未通过或未执行检查时为 `None`。`steps` 保留提示词、原始回复、统一动作和实际发生的状态转移。

冷启动采样需要独立的任务验证器。模型如实报告完成或正确拒绝得 1。明确的失败、错误报告和违规得 0。证据不足、提示词缺少必要条件、设备异常，或任务已完成或应拒绝却缺少报告均返回 `reward=None`。详见[评分与证据](SAMPLING_REVIEW.zh-CN.md)。

GRPO 组内须固定任务、初始状态和解码策略。含未判定轨迹或奖励无差异的组不能导出。`SGLangBackend` 默认忽略服务端主动附带的训练记录。要核对模型生成的词元 ID 和对数概率，请使用 `SGLangBackend(trace_recipe=...)` 并部署配套的服务端追踪钩子。

### 同机 Transformers 推理

在 Linux 上用一张支持 BF16 的卡运行 Qwen3-Omni-30B-A3B-Instruct。S5000 实测使用 PyTorch 和 torch_musa 2.11.0.post1、Transformers 5.5.4、XGrammar 0.1.29 和 SDPA。镜像还需安装兼容的 Accelerate、Pillow 和前文的 AndroidWorld 依赖。将 `MODEL` 设为只读权重目录，`MANIFEST` 指向可信的 JSON 文件，键为目录中的每个文件名，值为对应的 SHA-256 摘要。`DEVICE` 指定分配到的 PyTorch 设备，`RECEIPTS` 指向尚未创建的本机私有目录。每个进程独占一个目录，在仓库根目录启动。

```bash
export PYTHONPATH="$PWD/envs/android_world:${PYTHONPATH:-}"
python -m android_world_adapter.thinker_worker "$MODEL" "$MANIFEST" "$RECEIPTS" --device "$DEVICE"
```

如需在采样前预热，在启动命令后加 `--warmup warmup.json`。用 `json.dumps({"size": size, "schema": codec.schema(size, allowed_apps)})` 生成配置文件，沿用采集器的逻辑屏幕尺寸（像素宽、高）、动作编码器和允许的应用列表。推理进程在合成画面上完成一轮约束解码后才会就绪。预热不写入正式请求或训练凭据。切换动作语法时会按需编译。

等待 `recipe.json` 和 `worker.sock` 出现。先核对推理配置与实验计划是否一致，再将该目录只读挂载给采集器，将下列后端传给 `collect_group`。

```python
import json
import os
from pathlib import Path
from android_world_adapter.local_inference import LocalBackend

root = Path(os.environ["RECEIPTS"])
backend = LocalBackend(root, json.loads((root / "recipe.json").read_bytes()))
```

生成端记录处理器输入 ID、含 EOS 的输出 ID，以及经过语法约束、温度和 top-p 筛选的逐词元行为对数概率。采集器在派发前将响应与生成端单独保存的记录交叉核对。保留对应轨迹和凭据，只用 `export_group` 导出合格组。验证范围为采集和导出，尚未测试 RLinf 优化器回放。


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

验证器比对任务开始和结束时的已安装包与已禁用包集合，核对启动入口、Wi-Fi 服务与系统设置、前台与恢复运行的活动以及原生分数。目标应用可用，模型仍停在设置页却报告完成，记为 0 分。证据冲突或包集合变化时，`reward=None`。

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

`sample_group` 串行运行。`uniform` 表示组内总体方差为零，`contrast` 表示方差非零，两者都不代表可以直接训练。后续轨迹每次请求首步推理前（包括首步重新决策），采样器都会与第一条轨迹比对初始提示词、截图和控件列表。起点不一致时，采样器不发送本次请求，也不执行动作。

在单 SIM 卡的 Android 13 模拟器副本上，`ColdVideoSession` 将信号强度设为 4 级，按任务指定的 UTC 时间对时。任务未指定时间时沿用 AndroidWorld 默认值。默认最多等待 20 秒，连续两次读到满格信号且没有活动通知才继续。等待期间不清除通知。

如果专用镜像始终有一条系统通知，先用 `adb -s emulator-5556 shell cmd notification list` 查看通知键，把 `emulator-5556` 换成实际设备序列号，并在设备上确认通知用途。例如，只有预期通知键恰好为 `-1|android|55|null|1000` 时，才执行 `export ANDROID_WORLD_SYSTEM_NOTIFICATION_ID=55`。每次起点核验都必须有且仅有这条通知，其 ID 会写入重置指纹。无通知的镜像请勿设置此变量。

在 `events.jsonl` 中查找 `start_conditions` 事件，可以看到实测信号等级、活动通知数和设备时间。采样器在任务初始化后、两次重置核验时和每次首步请求前复查。如果核验时信号或通知状态异常、时钟漂移，或设备时间已进入下一分钟，采样器会隔离这条轨迹，不计奖励。任务启动时若需要应用通知或其他信号状态，请另备测试环境。

Wi-Fi 和应用任务可在 Android 13 AOSP 镜像副本中隐藏状态栏时钟，避免画面每分钟变化。需要读取时间的任务沿用原镜像。创建母本快照前，先启动副本。请将以下命令中的 `emulator-5556` 换成副本的设备序列号。用 `adb -s emulator-5556 shell settings get secure icon_blacklist` 查看已隐藏的图标。如果结果为 `null`，用 `adb -s emulator-5556 shell cmd overlay lookup com.android.systemui com.android.systemui:array/config_statusBarIconsToExclude` 读取系统默认列表。

保留原有条目，列表中没有 `clock` 时再追加。例如，原列表只有 `rotate` 和 `headset` 时，执行 `adb -s emulator-5556 shell settings put secure icon_blacklist rotate,headset,clock`。关闭模拟器后，将 `source` 设为副本的 `.avd` 目录，重新创建母本。恢复快照后，确认画面和无障碍控件树中都没有状态栏时钟。采样器仍会核验起始时间，并比对全屏画面，包括信号图标和应用内时钟。

视频会话在比较起点前保存无损 PNG、提示词和有序控件列表，文件名以 `start-00` 开头，首步重新决策时编号递增。通过 `start-00-diff.json` 中的轨迹 ID 可找到两条轨迹的快照、所选帧的时间戳、两次读取的控件树文件及其哈希值。

报告分别列出提示词、控件字段和像素差异，像素差异的边界框不含右边界和下边界。匹配结果为 `null` 表示这条轨迹是比对基准。原始树的额外元数据仅供诊断。

被拦截的快照也可能含有隐私信息，请妥善保管。统计推理次数时只计 `request` 事件。

用 `matched` 查看起点是否通过严格检查。`start-00-diff.json` 中的 `semantic` 字段只用于诊断，不授权推理、执行动作或训练。基准没有语义判定结果。

`edge_rounding` 表示两次起点的初始化指纹、提示词和有序控件一致，每个起点连续两次读取的树也一致。核对并去掉窗口编号后，完整树必须相同，少量低幅度像素变化只能出现在远离交互控件和标签的高对比边缘。可点击行内的可见子控件重叠时，即使画面相同也会标为 `ambiguous_target`。

`identical` 表示通过这些核验且像素也完全相同。其他结果指明首个未通过的检查项。证据不足或 `matched=false` 的样本均不得用于训练。

将 `REFERENCE` 和 `CANDIDATE` 分别设为基准与待复核轨迹的私有目录，在 AndroidWorld 环境中从仓库根目录运行以下命令，离线比较起点。

```bash
PYTHONPATH=envs/android_world python -m android_world_adapter.replay_start "$REFERENCE" "$CANDIDATE"
```

命令核验文件哈希与控件列表后，输出 `matched`、`semantic` 和 `pixels`。可用 `--reference-index` 或 `--index` 指定首步重新决策的编号。输入缺失或文件被修改时，复核会停止。`identical` 和 `edge_rounding` 都不会改变 `matched`。

默认情况下，起点不一致、轨迹无法判分或后端提供的回复 ID 重复，都会终止该组，方差为 `None`。如果设备启动超时，`group.episodes` 会保留之前的轨迹，并记录一条无步骤、无奖励的 `session_error`。创建会话失败时，`make_session` 负责释放已申请的资源。默认不补采。不同策略之间的初始状态需要另外核对。

默认情况下，冷启动和快照恢复时，`collect_group` 都使用 `JsonActionCodec(verified_only=True)`。采集器从提示词和输出格式中移除 `double_tap`、`scroll`、`swipe`、`keyboard_enter` 和 `input_text`，并在派发前拒绝这些动作。`wait` 不发送设备输入。等待期间页面可以变化，连续两次新观测一致后才能继续决策。

单步和多步采样都会在决策时和发送前检查触点。两次检查都必须沿同一条控件路径定位到同一个可点击目标。即使画面静止，多个窗口或并列控件覆盖触点时也不发送输入。同一按钮和它的子标签可以共用一条路径。

冷启动和快照会话在点击或长按前复核已验证的画面和目标。若两次读数不一致，采集器立即结束该条轨迹，不发送输入，也不补采。双击的第一下可能改变第二下的目标，因此这两种会话都拒绝双击。

视频会话在派发前确定应用启动组件。审计保留完整的 ADB 日志，仅允许在动作前用已核验的命令查询一次屏幕逻辑尺寸。点击可切换的控件后，采集器默认间隔至少 8 秒复核窗口上下文。画面刷新会重新开始独立的 1.2 秒像素稳定检查。两项检查都必须通过。

对于 Wi-Fi 和应用组合任务，每轮独立核验通过一次只读 ADB 调用依次读取应用包清单、Wi-Fi 服务状态和系统设置。每轮都重新读取证据并单独核对前台应用。

按预定位置采集实验数据时，给 `android_world_adapter.collect.collect_group` 传入 `experiment=True`。它会给 `sample_group` 设置 `continue_after_failure=True`。单条轨迹隔离后继续采集剩余位置，默认不重试。如果启动失败，首次取得的初始观测作为后续比对基准。任一位置无法判分，整组仍不可导出，方差为 `None`。按位置查看 `experiment.json` 中的结果和启动错误，导出前检查 `group.trainable`。

在一次性模拟器上设置 `experiment=True, experimental_actions=True`，可以试用下列动作。模型仍需逐步观察画面，再决定是否点击确认。

| 动作 | 用途和限制 |
| --- | --- |
| `{"type":"scroll","direction":"down"}` | 方向指要查看的内容，可选 `up`、`down`、`left`、`right`。在唯一滚动路径的最内层滑动一次。有多个并列区域时停止。至少两个可辨认的标记须按预期方向移动。若有标记反向移动，本次滚动无法确认。若标题折叠导致所有标记随容器一起移动，新露出的区域还须出现新的标记。 |
| `{"type":"input_text","text":"Alex 42"}` | 在唯一聚焦的非密码框内插入文字或替换选区，不清空、不按回车。仅支持 1 至 80 个 ASCII 字母、数字、空格和 `._@+-`。按原文与选区推导输入后的完整字段值和光标位置。 |
| `{"type":"gesture","start":[500,760],"end":[500,425],"duration_ms":450,"hold":false}` | 坐标单位与点击一致。设置 `hold=false`，单指沿直线滑动 100 至 2000 毫秒。仅在任务能独立核验结果时，才可设置 `hold=true` 先长按再拖动。 |
| `{"type":"input_text","edit":"select_all"}` | 在同一输入框全选，下一步输入可替换选区。用 `backspace` 删除选区或光标前一个字符。`edit` 和 `text` 只选其一。 |
| `{"type":"answer","text":"星期五"}` | 用 1 至 512 个可打印字符回答问题，支持中文。将答案交给 AndroidWorld 终局评估器，结束本条轨迹，不向设备发送输入。 |

列表滚动与条目换位可能显示完全相同的文字和位置。通用采集器在派发前拒绝 `hold=true`。具备独立证据的任务可设置 `JsonActionCodec(verified_only=True, experimental_actions=True, allow_drag=True)`，并通过 `ObservationPolicy.effect` 核对结果。例如，文件任务核对源文件、目标路径和内容哈希。此模式只用于诊断。

实验模式下，长按可在同一窗口内选中带标签的条目。其他应用的浮窗出现或改变大小时，采集器无法确认动作效果。点击或输入时，软键盘在当前输入框外弹出不影响确认。

例如，查找条目可以组合滚动和点击，填写草稿可以组合点击和输入。输入内容会写入本地录像和轨迹，只使用测试数据。输入前核对 Android 原生视图的焦点和选区。输入后连续两次核对控件树中的完整字段值、光标位置及原生视图的选区。占位提示不充当正文。字段验证通过后仍须满足视频稳定性要求，光标闪烁也可能阻止选帧。开启扩展动作只表示模型可以请求这些操作。仅使用标准动作和标准证据的轨迹仍须通过全部训练审计。实际使用实验动作（含回答），或依赖实验探针确认焦点、选中状态的轨迹及其所在组不得入训，此时原生评分只用于诊断。

要比较原图和结构化输入，可在 `collect_group` 中另设 `structured_editor=True`。此开关默认关闭，依赖上述两个实验开关。采集器对唯一聚焦的非密码输入框核对原生选区，将框内画面置黑，在提示中附上像素边界、正文、选区、提示文字和描述组成的 JSON。框外画面逐像素核对。其他窗口遮挡输入框时阻止使用该表示。没有符合条件的字段时沿用全图。

`NN.png` 和 `NN.txt` 保存实际请求。每次使用结构化表示时，另存选中帧的原图 `NN-raw.png`。结构化实验使用 `libx264rgb` 录制无损 RGB 视频。录制器对编码前的时间戳和逐帧像素计算摘要。请将 `screen.rgb.sha256` 与 MP4 一起保存，并为无损录像预留额外磁盘空间。帧时间戳重复或倒退时，录制停止。

封存时，输入框审计从控件树重建字段，核对原生选区和编辑回执，逐帧比较从选帧到派发或终局评估的框外画面。离线复核时，将已封存轨迹目录的 `Path` 传给 `android_world_adapter.editor_audit.replay_editor(directory)`。返回空元组只表示输入框证据通过。旧有损录像无法证明这段时间内像素一致。框内视觉细节与设备两次读取之间的变化仍可能遗漏。只要选过结构化画面，整条轨迹就不得入训。全程使用原图的轨迹仍须通过全屏稳定性、推理凭据和评分审计。

实验模式下可另设 `regional_recheck=True`，复查尚未派发的单次点击。采集器核对活动窗口的控件树、点击历史和视频。独立系统窗口内的非交互标签可以变化，滚动容器边缘的窄条必须恢复原貌。设备连续两次新读数须与实时视频一致。只要采集器通过区域复查放行过一次点击，该轨迹和整组都不得用于训练。

单独开启区域复查也会录制无损 RGB 视频。请预留磁盘空间并保留 `screen.rgb.sha256`。如果只有系统窗口的非交互标签变化，审计会从控件树重建变化区域，将两次设备截图与录像核对。证据一致时可保留实验评分，`episode.json` 中对应步骤的 `regional_evidence` 为 `passive`。

实验复查允许新的模型回复再次点击同一控件。请求 ID 必须互不重复，先前的点击必须有回执和动作生效的证据。本次点击仍须核对原目标、区域录像和两次现场读数。

在 Wi-Fi 任务中，只有 AndroidWorld 能将应用名映射到目标包内的具体启动组件时，`collect_group` 才会把目标应用列入 `open_app` 的选项。各场景使用相同的选项，模型仍可点击屏幕上的应用图标。

在实验目录运行 `python -m android_world_adapter.replay_regional runs/*/1` 可回放使用归一化坐标的 JSON 点击。回放对压缩录像使用 32 的通道差阈值。`needs_live_pair` 表示仍需两次实时读数。

`counts()` 将过期回复与保留回复分开统计。解析成功的决策包括终止报告，状态转移只统计设备动作。重复次数指同一轨迹中连续相同的设备动作，不等于错误次数。报告正确率的分子是 `reports_correct`，分母是 `reports_checked`。未完成的组应单独报告。


执行 `navigate_home` 后，采集器会两次核对前台组件是否为 Android 给当前用户指定的桌面。若其他应用在活动窗口上方新增浮窗或改变浮窗范围，该次读数不能证明动作生效。原有系统栏保持不变时不受影响。旧录像缺少桌面组件读数时，回放无法验证这一步。

### 快照分叉与有限补采

```python
from android_world_adapter.collect import collect_group

group = collect_group(
    name,
    backend,
    source=source,
    folder=folder,
    console_port=5556,
    grpc_port=8556,
    size=8,
    snapshot=True,
    retry_environment=False,
)
```

每组先在私有冷启动副本里初始化一次任务，再从同一份快照串行创建可写副本，复用端口。每次恢复核对文件摘要、启动 ID、时钟、任务指纹及两次设备读数。首次恢复得到的起点用于后续严格比较。母本与副本使用临时目录，退出后销毁。仅适用于设备内状态可隔离的任务，外部服务不随快照回滚。

快照模式下，`collect_group` 和 `collect_training_batch` 都接受 `restore_budget_s`，取值为 0 到 59 的整数，默认 0。用同一工作进程近期记录中母本最后一次起点核验到副本首次请求核验之间的设备时间差，估算第 95 百分位。例如设为 22，要求起始分钟至少还剩 23 秒。若保存前时间不足，采集器会在首条采样前销毁副本，用相同种子从原镜像重建一次母本。重建原因见 `experiment.json` 的 `parent_retry` 字段，重建记录保存在 `parent-retry` 目录。再次超时、清理失败或母本发生其他错误时停止。

两个采集接口都接受 `post_search_timeout`（30 到 120 秒，默认 30 秒）。设备较慢时可试用 45 秒，让动作后的画面有更多时间稳定。通过原有核验后立即进入下一步，不延长模型回复的有效期，也不重复执行动作。点击后若录像缓存（90 秒，最多 1440 帧）已无法覆盖派发时刻，采集器会提前终止该条轨迹。

`snapshot` 和 `retry_environment` 默认关闭，保留冷启动对照。消融时使用相同任务、环境种子、策略和组大小，设 `experiment=True`，分别切换一个开关。快照或有限补采开启后，即使某个位置隔离，也会继续尝试剩余位置。

只有设置 `retry_environment=True` 才允许补采。每个位置至多重新采一条完整轨迹，整组请求 ID 始终去重。提示词相同但首个请求前的起点不一致，或新鲜度核验发现纯像素偏移时，可以补采。写入派发意图后，只有设备最终复核或实时录像在首次调用 ADB 前明确拦截了动作，才可能补采（`dispatch_aborted`）。仅凭缺少调用记录不能判定动作未发出。窗口变化、目标歧义、派发未确认、启动异常或缺失推理凭证都会阻止补采。终止报告和已判分轨迹均不替换。

正常信号波动也可能让待执行的点击失效。采集器丢弃该点击并隔离原轨迹。若点击前的首次或最终设备核验发现只有目标之外的非交互系统窗口标签变化，应用树完全相同，标签区域之外的 RGB 像素完全一致，则记录 `undispatched_passive_drift`。开启补采后可重新采一条完整轨迹。快照模式下从同一母本恢复并重新请求模型决策。采样期间不调节信号，也不遮挡信号图标。

实验模式下，区域复核失败时，`experiment.json` 的 `detail` 保留首次偏差，`regional_rejection` 记录最终拒绝原因。例如，`changed_on_probe` 表示复核时控件或像素发生变化，`stream_device_mismatch` 表示实时视频与设备读数不一致。若首次偏差属于可补采的类型，`environment_fault` 此时记为 `undispatched_recheck_rejected`。仅凭复核失败不能获得补采资格。

因派发前画面变化补采时，采集器会核对包括最后一轮在内的所有回复。首采与补采各轮的策略、分词器、模板、预处理器和解码设置必须一致。初始化指纹变化、清理失败或请求 ID 无效都会阻止整组导出。

`experiment.json` 的 `replaced` 保留被替换的首次尝试，`slots` 按位置指向最终目录（如 `2-retry`）。`selection` 分开报告首次、补采和最终样本的判分、零分和准入数量。未知轨迹没有反事实奖励，不能据此宣称无偏。用 `group.trainable` 和 `export_group` 检查最终整组，替换仍失败时禁止导出。

### 按预算采集 GRPO 训练组

使用上文带生成记录的后端 `backend`，将 `source` 设为已关机的专用 AVD 目录（`Path`）。批次输出目录须尚未创建。仅支持带独立验证器的 Wi-Fi 与应用组合任务。

```python
from pathlib import Path
from android_world_adapter.collect import collect_training_batch

exports = collect_training_batch(
    "clock-available", backend,
    source=source, folder=Path("clock-batch"),
    console_port=5556, grpc_port=8556,
    size=8, episode_budget=32, retry_environment=True,
)
```

每组新建一个快照母本，再逐个恢复分支。示例中每组固定 8 条，整个批次的首次尝试和补采合计最多 32 次。补采须为后续位置保留预算。若某个位置最终不合格，采集器立即结束该组。剩余预算够整组时才开新组。

采集器保留已确认的零分，批次内的请求 ID 不得重复。只导出奖励有差异且证据完整的整组，禁止跨组拼接轨迹。清理失败、响应 ID 重复、生成记录缺失或无效都会中止批次。

`batch.json` 记录各组目录、尝试数、排除原因、剩余预算和导出路径。查看各组的 `experiment.json` 区分首采与补采。只读取返回列表中的 `group.json`。若没有合格组，列表为空。预算限制尝试次数，无法保证有效组数。要比较采样方案，请用上面的固定位置实验模式。

对已完成的批次，用 `3600 * len(exports) / elapsed_s` 计算每小时导出的完整组数，用 `100 * exported_episodes / (episode_budget - remaining)` 计算每百次尝试导出的轨迹数。计时包含母本创建、补采、被排除的组和导出。这两个指标衡量产量。计算召回率还要独立复核拒收的轨迹。

复核 Wi-Fi 任务时，可对照初始证据和两次验证器读数中的 `inventory_sha256`，核对各时刻的应用包名和停用列表。`native_read` 记录暂定分数，`read_at` 是自录像开始至读到分数的秒数。出现 `terminal_drift` 时，即使画面已恢复（`matches=true`），轨迹仍须隔离。禁止从这些事件回填训练奖励。

### 组间并行采样

在仓库根目录运行以下命令，检查分组结果。请指定一个尚不存在的输出目录。此检查无需启动模拟器或模型。

```bash
python envs/android_world/run_groups.py --worker left --worker right \
  --group alpha --group beta --output group-check -- \
  python -c 'import sys; print(sys.argv[1:])'
cat group-check/0001/launcher.log group-check/0002/launcher.log
```

两行输出应分别列出 `left` 和 `alpha`、`right` 和 `beta`，每行末尾都是对应组目录的绝对路径。

实际采集时，把 `--` 后的命令换成采集启动脚本。调度器会在命令末尾依次追加工作进程标识、`--group` 的值和组目录的绝对路径。为每个工作进程分配独立的模拟器、端口和推理服务。每个工作进程一次采一整组，组内的快照分叉和补采仍按顺序执行。

调度器已创建组目录用于存放日志。启动脚本调用 `collect_group` 时，请指定尚未创建的子目录，例如 `folder=Path(sys.argv[-1]) / "rollouts"`。

调度器按轮转顺序分配任务，将结果写入 `plan.json`。各组目录保存 `launcher.log` 和 `exit-code`。启动脚本报错退出后，该工作进程继续执行下一组。任一组失败，整批返回非零退出码。导出前逐组检查 `group.trainable`。

每组默认限时 3600 秒，可在 `--` 前用 `--timeout` 指定秒数。超时后，调度器会尝试终止启动脚本及其子进程，将该组的退出码记为 124，并跳过该工作进程的剩余各组，退出码均记为 125。其他工作进程继续运行。请丢弃超时组，复用设备前检查模拟器和端口。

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

执行点击不代表任务成功。此前 Windows Python 3.12 AOSP 与远端 Qwen3-Omni 联调执行了点击，原生分数为 0。SSH 隧道连接远端推理仅用于临时开发验证。正式集成要求模型与 Android 环境同机部署，尚未完成验收。

## 验证

以下命令均在仓库根目录执行。如果刚运行了上面的单步 VLM 示例，先执行 `cd ../..` 返回仓库根目录。

离线会话测试使用固定版本的 AndroidWorld 动作、任务和 protobuf。请先安装上述依赖，多模态测试还需 `requests` 和 `Pillow`。离线测试无需模拟器。应用启动与 Wi-Fi 读取超时测试仅在 `1.2.3+rlinf.3` 上运行，其他版本会跳过。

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

## 视频采样与离线回放

安装本项目依赖后，在专用模拟器上创建新的环境和未初始化的任务。为每条轨迹指定新的录制目录和模拟器的 gRPC 端口。以下示例沿用条件任务的推理后端和验证器。此示例只用于诊断。冷启动采集和动作核验的用法见[采集入口](android_world_adapter/collect.py)。

```python
from android_world_adapter.video import VideoSession

session = VideoSession(env, task, directory=episode_dir, grpc_port=grpc_port)
result = sample_trajectory(
    session,
    backend,
    max_steps=12,
    allowed_apps=("settings",),
    scenario=task.sampling_scenario,
    verify=verify_wifi_app,
)
```

模型决定点击位置、下一步操作和最终报告。采集器按原坐标执行，每个决策只下发一次。模型在新观察上可以再次操作同一控件，例如输入重复数字、把开关切回原状态。审计日志记录前一次触碰。默认情况下，冷启动采集遇到重复回复 ID、回执丢失或观察过期时停止，不改点、不补点。

在线采样比较压缩前的 RGB 画面。默认要求整帧连续 1.2 秒不变。发现窗口列表切换后，还要间隔至少 8 秒再次确认新窗口上下文。这两个参数针对较慢的模拟器设置，可按设备调整。搜索预算为 30 秒，首个动作效果在预算内得到确认时，允许再用最多 3 秒完成第二次读取。两次截图、无障碍树、控件和动作效果均须通过核对。持续变化的页面可能超时。点击文字时，仅当文字和被动开关归属同一可点击行且没有歧义，才允许使用同级开关证据。开关中心只用于查询控件树，设备收到的仍是原坐标。

请将 `screen.frames.json` 和 MP4 一起保存。文件记录本地模拟器的帧序号、预计生成时间和宿主机接收时间。如果缺帧或迟到的画面变化可能发生在选帧到动作下发之间，或发生在最终观测到评分结束之间，审计会拒绝评分。能确认仅发生在动作间动画中的缺帧不会单独导致拒绝。静止画面可能没有新帧，视频流无法证明最后一帧送达之后的显示状态。

条件 Wi-Fi 任务从关闭状态开始，验证器检查已观察到的开关操作能否解释最终服务状态。当前标签匹配覆盖英文 AOSP 设置页。证据完整的错误完成报告可记零分，无法确认的轨迹不评分。已评分样本仍需初始指纹文件、匹配的生成记录和完整可比的组才可导出。诊断录像不能用于估计模型准确率。Windows 会同步写入动作意图文件，但缺少目录级 fsync，异常退出后应隔离中断的运行。

每条轨迹保存 `screen.mp4`、`events.jsonl`、按编号排列的 PNG 输入图和提示词文本。请勿公开录制目录。按 `collection/group/episode` 组织目录后，沿用测试时的 `PYTHONPATH` 运行以下命令。

```bash
python -m android_world_adapter.replay_video comparison.csv collection
```

CSV 对比候选帧和原始请求的时机。离线回放无法重现实时控件检查，也无法推断奖励。`GroupResult.refusal_counts()` 分别统计正确拒绝、错误拒绝、漏拒绝、违规和未判分回合。只有设备证据确认任务受阻且模型报告 `unavailable` 时，才计为正确拒绝。可恢复的障碍不算拒绝理由。
