# FastTD3

[English](README.md) | [简体中文](README.zh-CN.md)

使用 [RLinf ce1128578](https://github.com/RLinf/RLinf/commit/ce1128578c8beaeb17f46dff9e77c2ddeeceab52) 在 MuJoCo Warp 的 Hopper 和 Humanoid 上训练 [FastTD3](https://arxiv.org/abs/2505.22642)。默认通过 Ray 启动一个同步 CPU worker，Linux 上也支持单进程单卡 CUDA 训练（`backend=cuda worker=false`）。

本目录提供轻量短测配置（4 路并行环境、64 维隐藏层、33 个回报分布原子、4 步回合上限、固定探索噪声和 Adam），用于验证训练与 checkpoint 续训流程。大批量并行采样、101 原子默认配置、观测归一化和 AdamW 调度不在本示例范围内。

## 安装

本文所有命令均在 **RLinf-Hub** 仓库根目录的 Bash 中执行，且需对父目录有写权限。请保留可编辑安装的 `../RLinf-fasttd3` 源码目录，MuJoCo Warp 需要读取其中的 XML 资产文件。运行不依赖渲染后端或预训练权重。

以下命令支持中断后重复执行，并会一并安装验证所需的 `pytest`：

```bash
if [[ ! -d ../RLinf-fasttd3/.git ]]; then
  git clone https://github.com/RLinf/RLinf.git ../RLinf-fasttd3
fi
git -C ../RLinf-fasttd3 checkout --detach ce1128578c8beaeb17f46dff9e77c2ddeeceab52
if [[ ! -x .venv/bin/python ]]; then
  python3.12 -m venv .venv
fi
source .venv/bin/activate
python -m pip install -e ../RLinf-fasttd3 torch==2.8.0 numpy==2.2.6 ray==2.61.0 hydra-core==1.3.8 pytest
python -m pip install -r algorithms/fasttd3/requirements.txt
```

## 在 CPU 上训练

在 RLinf-Hub 仓库根目录激活 `.venv`，导出 `PYTHONPATH` 和 `RLINF_EXT_MODULE`，让主进程和 Ray worker 都注册策略损失 `fasttd3`。以下命令启动本地 Ray，先跑 6 步 Hopper 并保存 checkpoint，再跑 6 步 Humanoid，最后读取 Hopper 的 checkpoint 续训 3 步：

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/algorithms/fasttd3${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=rlinf_fasttd3 OMP_NUM_THREADS=1 RAY_ADDRESS=local
(
  set -e
  mkdir -p outputs
  out=$(mktemp -d "$PWD/outputs/fasttd3.XXXXXXXX")
  printf 'Hopper checkpoint: %s\n' "$out/hopper.pt"
  python -m rlinf_fasttd3.train checkpoint="$out/hopper.pt"
  python -m rlinf_fasttd3.train training.task=humanoid
  python -m rlinf_fasttd3.train resume="$out/hopper.pt" steps=3
)
```

训练结束时会输出一条汇总日志，例如：

```text
[2026-12-28 12:48:03,592][__main__][INFO] - FastTD3 {'transitions': 24, 'critic': 5, 'actor': 2, 'discarded': 0, 'run_reward_sum': 23.909489154815674}
```

每个向量步从 4 路环境各采集一次状态转移。前两次运行各跑 6 步，日志中的 `transitions`、`critic` 和 `actor` 分别为 `24`、`5` 和 `2`。最后一条命令加载 Hopper checkpoint 再跑 3 步，不覆盖原有 checkpoint，累计计数达到 `36`、`8` 和 `4`。设置 `worker=false` 可在主进程直接运行。

续训时需保持所有 `training.*` 参数不变。checkpoint 保存网络权重、Adam 状态、步数计数、已完成的回放数据和随机数生成器状态。重启后 MuJoCo Warp 会重置全部环境，丢弃尚未算完的多步回报，并将丢失的起点数量计入 `discarded`。

## 训练配置

本实现参照[官方仓库](https://github.com/younggyoseo/FastTD3/tree/229ed59bbf43ea2f7a2d5d90d1076314839944d7)中的截断双 Q 方案独立编写。Hopper 读取 11 维状态并输出 3 维动作（范围 `[-1, 1]`），Humanoid 读取 45 维状态并输出 17 维动作（范围 `[-0.4, 0.4]`）。每个动作块包含一步。超时用重置前的观测自举，回合终止则不自举。

每次更新 critic 时，在线 actor 为下一状态生成平滑动作，两个 target critic 分别投影回报分布，再取期望较低的完整分布作为目标。两个 target critic 在每次 critic 更新后按 `training.tau` 做软更新，actor 每隔 `training.delay` 次 critic 更新一次。

[configs/train.yaml](configs/train.yaml) 中的常用 Hydra 覆盖项如下：

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `backend` | `cpu` | 运行后端（`cpu` 或 `cuda`） |
| `worker` | `true` | 是否使用 Ray `FastTD3Worker`（`false` 为主进程直跑，`cuda` 下必须设为 `false`） |
| `steps` | `6` | 本次运行的向量步数 |
| `checkpoint` | `null` | checkpoint 原子保存路径 |
| `resume` | `null` | 续训读取的 checkpoint 路径 |
| `training.task` | `hopper` | MuJoCo Warp 任务名（`hopper` 或 `humanoid`） |
| `training.seed` | `917` | 环境与训练随机数种子 |
| `training.worlds` | `4` | 并行仿真环境数量 |
| `training.horizon` | `4` | 超时重置前的最大回合步数 |
| `training.n` | `1` | 多步回报步数（`cuda` 下仅支持 `1`） |
| `training.capacity` | `256` | 每路环境保存的回放行数 |
| `training.batch` / `training.warmup` | `8` / `8` | 采样批大小与开始更新前所需的已完成回放行数 |
| `training.delay` | `2` | 每更新一次 actor 对应的 critic 更新次数 |

注册的 `fasttd3` 策略损失仅接受 `twin_q_values`，传入常规策略输入或掩码会抛出 `NotImplementedError`。

## 验证

在 RLinf-Hub 仓库根目录激活 `.venv` 后，运行离线 CPU 测试：

```bash
source .venv/bin/activate
PYTHONPATH="$PWD/algorithms/fasttd3" RLINF_EXT_MODULE=rlinf_fasttd3 python -m pytest -q algorithms/fasttd3/tests
```

预期 27 项测试全部通过，覆盖策略损失注册、分布投影、多步回放、部分环境重置、Hydra 整数覆盖归一化、RLinf commit 变更检测、CUDA 设备校验、checkpoint 原子保存和续训。

### CPU 短测结果

在 Apple Silicon CPU 上使用种子 `917`、4 路环境和 4 步回合上限，单个 `FastTD3Worker` 在每个任务上运行 6 个向量步（`transitions=24`、`critic=5`、`actor=2`）。日志中的 `run_reward_sum` 在 Hopper 上约为 `23.9095`，在 Humanoid 上约为 `29.0347`。这些数值仅用于核对短测流程。

## 单卡 CUDA 训练

在 Linux 上安装支持 CUDA 的 PyTorch 后，用标准 `CUDA_VISIBLE_DEVICES` 指定单张 GPU。由于该 RLinf 版本不会为 `FastTD3Worker` 预留 Ray GPU 配额，且 CUDA 回放仅支持单步回报，因此需使用单进程模式（`worker=false`）和 `training.n=1`。

在 RLinf-Hub 仓库根目录激活 `.venv`，保留已有 `PYTHONPATH`，对两个任务分别运行 6 步训练和 3 步 checkpoint 续训：

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/algorithms/fasttd3${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=rlinf_fasttd3
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(
  set -e
  for task in hopper humanoid; do
    out=$(mktemp -d)
    python -u -m rlinf_fasttd3.train backend=cuda worker=false training.n=1 \
      training.task="$task" steps=6 checkpoint="$out/state.pt" hydra.run.dir="$out/6"
    python -u -m rlinf_fasttd3.train backend=cuda worker=false training.n=1 \
      training.task="$task" steps=3 checkpoint="$out/state.pt" hydra.run.dir="$out/3" resume="$out/state.pt"
  done
)
```

### GPU 短测结果

在 Linux 单张 NVIDIA Tesla T4 上，使用 Python 3.12.3、PyTorch 2.8.0+cu128、NumPy 2.2.6、MuJoCo 和 `mujoco-warp` 3.17.0、`warp-lang` 1.16.0，以种子 `917` 和 4 路环境验证了两个任务。运行 6 个向量步后 `transitions`、`critic` 和 `actor` 分别为 `24`、`5` 和 `2`；续训 3 步后累计达到 `36`、`8` 和 `4`。续训需在相同 GPU 和运行环境下执行，重启时 MuJoCo Warp 会重置环境。
