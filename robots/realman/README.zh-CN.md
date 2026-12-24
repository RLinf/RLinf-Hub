# 在 RLinf 中使用睿尔曼 RM65

[English](README.md) | [简体中文](README.zh-CN.md)

## 概览

本项目为 RLinf 提供睿尔曼 RM65 六轴机械臂的关节位置控制驱动，支持单台 RM65 机械臂的 MoveJ 关节控制，不含夹爪和相机。Reach 示例在模拟 RM65 机械臂上用 SAC 训练 MLP 策略，再在真机上评估：RM65 机械臂从零位出发，在 100 步内将末端法兰移至目标点 5 mm 以内。

| 项目 | 配置 |
|---|---|
| RM65 机械臂 | RM65-BI，控制器固件 1.7.1，[RM_API2](https://github.com/RealManRobot/RM_API2) 1.1.7 |
| 主机 | Linux，通过网线或 WiFi 连接 RM65 机械臂；训练和评估需要 NVIDIA GPU |
| RLinf | [2596b45d](https://github.com/RLinf/RLinf/tree/2596b45d517a85230add0882ef70e70509d5e0a8) |

<details>
<summary>目录结构</summary>

```text
robots/realman/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── assets/                          # 结果图与真机视频
├── configs/
│   ├── rm65.yaml                    # 机器人配置
│   ├── rm65_mock_sac_mlp_reach.yaml # 模拟机械臂 SAC 训练
│   ├── rm65_mock_eval.yaml          # 模拟机械臂评估
│   ├── rm65_real_eval.yaml          # 真机评估
│   └── rm65_eval_base.yaml
├── realman/
│   ├── __init__.py
│   ├── robot.py                     # RM65 驱动
│   ├── task.py                      # Reach 任务
│   ├── reach.py                     # 目标采样与运动学
│   └── mock.py                      # 内存版 SDK
└── tests/
```

</details>

## 观测与动作

| 字段 | 说明 |
|---|---|
| 观测 | 19 维：6 个关节角、7 维法兰位姿、目标点 XYZ，以及末端到目标点的 XYZ 偏差（以 3 cm 为单位）。 |
| 动作 | 6 维，取值 `[-1, 1]`，表示各关节相对实测角度的增量，满量程为 0.34°。 |
| 奖励 | 按每步靠近目标的距离计分（1 cm 记 1 分），扣除动作幅度和时间开销；成功时为 1。 |
| 成功条件 | 末端法兰距目标点不超过 5 mm；每回合最多 100 步。 |

自定义任务可参考 [task.py](realman/task.py) 中的 `RM65ReachTask`：`_obs()` 组装观测，`step()` 计算奖励，任务类加入文件末尾的 `TASKS` 后即完成注册。机器人配置沿用 [configs/rm65.yaml](configs/rm65.yaml)。

## 硬件与安全

1. 按[睿尔曼手册](https://develop.realman-robotics.com/robot/quickUseManual/index.html)固定 RM65 机械臂，连接电源和急停，用网线连接控制器网口与 Linux 主机。
2. 将主机有线网卡配置到控制器网段。控制器网口出厂地址为 `192.168.1.18`，以下命令将第一块有线网卡设为 `192.168.1.100/24`，并检查路由和连通性（`ip route get` 输出中的 `dev` 应为 `$IFACE`）。此配置重启后失效，提示 `File exists` 表示已配置。SDK 使用 TCP 8080 端口。

   ```bash
   IFACE=$(ip -br link | awk '$1 ~ /^(en|eth)/ {print $1; exit}')
   sudo ip addr add 192.168.1.100/24 dev "$IFACE"
   ip route get 192.168.1.18
   ping -c 3 192.168.1.18
   ```

   控制器接入 WiFi 时，地址由路由器分配，可在示教器的网络设置中查看，后文命令中的 `192.168.1.18` 均需换成此地址。主机需接入同一网络。
3. 在浏览器中打开[示教器](https://develop.realman-robotics.com/robot/teachingPendant/armTeching/)（有线默认 `http://192.168.1.18`），在机械臂示教页面长按“零位姿态”，直至六个关节均停在 0°。Reach 示例从该姿态开始。

| 项目 | 行为 |
|---|---|
| 运动权限 | 真机评估默认禁止运动，需显式设置 `allow_motion=true`。 |
| 关节限位 | 每个目标角须在控制器关节限位内，且与实测角度相差不超过 1°。Reach 示例中各关节的活动范围为起始角 ±22°。 |
| 速度 | 每步执行一次阻塞式 MoveJ，速度为最大速度的 5%。 |
| 起始位姿 | Reach 示例不自动回位。各关节与 `center_deg` 的偏差均在 0.1° 以内时才开始运行。[训练配置](configs/rm65_mock_sac_mlp_reach.yaml)和[评估配置](configs/rm65_eval_base.yaml)中的起点应一致，默认为全零。 |
| 故障 | 运动失败、跟踪误差超过 0.1° 或关节漂移超过 0.02° 时，RM65 机械臂停止，回合结束。 |
| 停止 | 真机评估中按 Ctrl+C 可停止 RM65 机械臂：不再下发新动作，当前一步（最多 0.34°）执行完毕后断开连接。紧急情况使用物理急停。 |
| 工作空间 | 驱动不含障碍物模型，运行前需确认工作空间内无障碍物。 |

## 安装与运行

以下命令均在 RLinf-Hub 根目录下用 Bash 执行。

### 1. 安装

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf
git -C ../RLinf checkout 2596b45d517a85230add0882ef70e70509d5e0a8
conda create -n rm65 python=3.12 pip -y
conda activate rm65
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 \
    torch==2.11.0+cu130 torchvision==0.26.0+cu130
python -m pip install -e "../RLinf[embodied]" -r robots/realman/requirements.txt ../RLinf/cli
```

`cu130` 版 PyTorch 需要 580 及以上版本的 NVIDIA 驱动。驱动较旧时，按 [PyTorch 安装页](https://pytorch.org/get-started/locally/)换用与驱动匹配的 CUDA 版本。

若已安装此版本的 RLinf，请激活现有环境，将 `REPO_PATH` 设为 RLinf 源码根目录的绝对路径（包含 `cli/`）。若已安装 `rlinf` 命令行工具，可省略下方的 `"$REPO_PATH/cli"`。

```bash
python -m pip install -r robots/realman/requirements.txt "$REPO_PATH/cli"
```

<details>
<summary>仅有 CPU 的主机</summary>

仅有 CPU 时可以运行离线测试和只读检查；此 RLinf 版本的训练和推理需要 GPU。

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf
git -C ../RLinf checkout 2596b45d517a85230add0882ef70e70509d5e0a8
conda create -n rm65 python=3.12 pip -y
conda activate rm65
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
python -m pip install -r robots/realman/requirements.txt gymnasium scipy ray==2.61.0 'hydra-core<1.4.0.dev8' \
    einops icmplib lz4 zstandard aiohttp msgpack requests 'pydantic>=2' pybind11 \
    pytest opencv-python-headless nvidia-ml-py pillow
```

</details>

### 2. 注册扩展

每个新终端激活 Python 环境后执行：

```bash
export REPO_PATH="${REPO_PATH:-$(cd ../RLinf && pwd)}"
export PYTHONPATH="$REPO_PATH:$PWD/robots/realman:${PYTHONPATH:-}"
export RLINF_EXT_MODULE=realman
```

用模拟 RM65 机械臂检查驱动。输出列出形状 `(6,)` 和 `(7,)`，并以 `OK` 结束：

```bash
python -c 'import realman; realman.register(); from toolkits.realworld_check.check_robot_parts import main; raise SystemExit(main())' \
    RealManRM65 --mock --arg address=192.0.2.1
```

### 3. 在模拟 RM65 机械臂上训练

[训练配置](configs/rm65_mock_sac_mlp_reach.yaml)中每个回合从全零关节角出发并重新采样目标，共训练 50 轮，每 5 轮保存一次权重，在 RTX 5080 上约需 3 分钟。

```bash
export RM65_RUN_DIR="$PWD/outputs/rm65/reach"
RLINF_ROBOT_MOCKS=1 rlinf train robots/realman/configs/rm65_mock_sac_mlp_reach.yaml
```

### 4. 在模拟 RM65 机械臂上评估

以真机评估使用的固定目标（距起点 150 mm）运行一个回合。末端法兰到达目标时，日志输出 `eval/success_once=1`。

```bash
export RM65_WEIGHTS="$PWD/outputs/rm65/reach/rm65/checkpoints/global_step_50/actor/model_state_dict/full_weights.pt"
RM65_RUN_DIR="$PWD/outputs/rm65/eval" RLINF_ROBOT_MOCKS=1 rlinf eval robots/realman/configs/rm65_mock_eval.yaml
```

### 5. 在真机上评估

设置控制器地址，在禁止运动的状态下读取 RM65 机械臂状态。输出列出形状 `(6,)` 和 `(7,)`，断开连接后打印 `OK`。

```bash
export RM65_ADDRESS=192.168.1.18
python -c 'import realman; realman.register(); from toolkits.realworld_check.check_robot_parts import main; raise SystemExit(main())' \
    RealManRM65 --arg "address=$RM65_ADDRESS" --arg allow_motion=False
```

运行前将 RM65 机械臂移至零位（见“硬件与安全”第 3 步），关闭示教器页面，清空工作空间，并将急停置于触手可及处。`RM65_WEIGHTS` 指向第 3 步生成的权重，在其他主机上训练时需先复制权重。**以下命令会驱动 RM65 机械臂运动：**

```bash
export RM65_WEIGHTS="$PWD/outputs/rm65/reach/rm65/checkpoints/global_step_50/actor/model_state_dict/full_weights.pt"
export RM65_RUN_DIR="$PWD/outputs/rm65/real-$(date +%Y%m%d-%H%M%S)"
rlinf eval robots/realman/configs/rm65_real_eval.yaml \
    cluster.node_groups.0.hardware.configs.0.allow_motion=true
```

真机评估与第 4 步使用同一目标，每步到目标的距离写入 `$RM65_RUN_DIR/rm65_distance.csv`。

## 结果与排错

以下命令需在已执行第 2 步的终端中运行。离线测试无需 RM65 机械臂和 GPU：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q robots/realman/tests
```

基准测试在同一组 100 个采样目标（种子 300000–300099）上分别运行训练后的策略和随机动作。`RM65_WEIGHTS` 需指向第 3 步的权重（见第 4 步），未设置时基准测试会被跳过：

```bash
OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 RM65_BENCHMARK_WEIGHTS="$RM65_WEIGHTS" \
    python -m pytest -qs robots/realman/tests/test_task.py::test_seeded_benchmark
```

| 策略 | 成功次数 |
|---|---:|
| SAC（50 轮，一次参考训练） | 95/100 |
| 随机动作 | 7/100 |

所有回合均从全零关节角出发。每次训练得到的 SAC 成绩会有波动，表中为其中一次训练的结果。

使用第 3 步训练的权重，在 RM65-BI 真机上完成了两次评估，均从全零关节角出发，在 34 步内到达目标 5 mm 以内。

| 运行 | 步数 | 初始距离 | 最终距离 |
|---|---:|---:|---:|
| 1 | 34 | 149.99 mm | 4.84 mm |
| 2 | 34 | 150.00 mm | 4.88 mm |

![两次 RM65 机械臂真机运行中每步到目标的距离](assets/rm65-hardware.png)

下方视频为其中一次完整运行：RM65 机械臂从零位出发，34 步后停在目标 5 mm 以内。

![RM65 机械臂真机完成 Reach 示例](assets/rm65-real-run.gif)

第三次运行中，在第 6 步按下 Ctrl+C 后 RM65 机械臂停止运动，评估随即结束。随后的只读检查正常完成了连接、读取状态和断开。下方视频即为这次运行。

![真机评估中按 Ctrl+C 停止 RM65 机械臂](assets/rm65-real-ctrlc.gif)

两段视频的背景均已做隐私处理。

### 排错

| 现象 | 处理 |
|---|---|
| `Unknown robot type` 或 `No module named 'realman'` | 在当前终端执行第 2 步的命令。 |
| `RM65 connection failed` | 确认 `ping $RM65_ADDRESS` 可达，且主机与控制器位于同一网段。 |
| `Environment variable 'RM65_WEIGHTS' not found` | 在当前终端执行第 4 步中的 `export RM65_WEIGHTS=...`。 |
| `Measured start differs from center_deg` | 将各关节移至起始位姿 0.1° 以内。 |
| pytest 报 `No module named 'lark'` | 保留 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`；已 source 的 ROS 2 环境会注入 pytest 插件。 |
| `~/.local` 下的包覆盖 conda 环境 | 安装和运行前执行 `export PYTHONNOUSERSITE=1`。 |
| `rlinf` 连接到已有的 Ray 集群 | 执行 `unset RAY_ADDRESS`。 |
| 启动 RLinf 后 ROS 1 服务停止 | 此 RLinf 版本加载真机任务时会停止 `roscore`、`rosmaster` 和 `rosout`，使用模拟 RM65 机械臂时也一样。请在未运行 ROS 1 服务的主机上使用。 |
