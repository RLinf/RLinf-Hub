# FastTD3

[English](README.md) | [简体中文](README.zh-CN.md)

用 [RLinf ce1128578](https://github.com/RLinf/RLinf/commit/ce1128578c8beaeb17f46dff9e77c2ddeeceab52) 在 MuJoCo Warp 的 Hopper 和 Humanoid 上训练 [FastTD3](https://arxiv.org/abs/2505.22642)。默认使用一个同步 CPU worker。Linux 上还提供实验性单卡模式，可在主进程中用独占显卡训练。

## 安装

在 Hub 根目录打开 Bash。请确认父目录可写，且 `../RLinf-fasttd3` 和 `.venv` 均不存在。整段执行以下命令，若有失败请停止。安装成功后继续使用当前终端。请保留可编辑安装的 RLinf 源码目录，Warp 需要读取其中的 XML 文件。无需渲染或下载权重。

```bash
[[ ! -e .venv && ! -L .venv ]] &&
mkdir ../RLinf-fasttd3 &&
git clone https://github.com/RLinf/RLinf.git ../RLinf-fasttd3 &&
git -C ../RLinf-fasttd3 checkout --detach ce1128578c8beaeb17f46dff9e77c2ddeeceab52 &&
mkdir .venv &&
python3.12 -m venv .venv &&
source .venv/bin/activate &&
python -m pip install -e ../RLinf-fasttd3 torch==2.8.0 numpy==2.2.6 ray==2.61.0 hydra-core==1.3.8 &&
python -m pip install -r algorithms/fasttd3/requirements.txt
```

## 在 CPU 上训练

请在没有其他用户作业或 Ray 服务的独立机器上运行。[Hydra 配置](configs/train.yaml) 默认启动一个 CPU worker。主进程和 worker 通过 `RLINF_EXT_MODULE` 注册策略损失 `fasttd3`。以下命令在本机启动 Ray，并打印新建的 Hopper 断点路径。

```bash
export PYTHONPATH="$PWD/algorithms/fasttd3${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=rlinf_fasttd3 OMP_NUM_THREADS=1 RAY_ADDRESS=local
(
  set -e
  mkdir -p outputs
  out=$(mktemp -d "$PWD/outputs/fasttd3.XXXXXXXX")
  printf 'Hopper checkpoint %s\n' "$out/hopper.pt"
  python -m rlinf_fasttd3.train checkpoint="$out/hopper.pt"
  python -m rlinf_fasttd3.train training.task=humanoid
  python -m rlinf_fasttd3.train resume="$out/hopper.pt" steps=3
)
```

每个向量步从 4 路环境各采集一条转移。前两次训练各跑 6 步，日志中的 `transitions`、`critic`、`actor` 分别为 24、5、2。最后一条命令读取首次训练的 Hopper 断点，再跑 3 步，累计为 36、8、4。它不写回断点。奖励总和只统计本次运行。设置 `worker=false` 可在主进程直接训练。

恢复时请保留所有 `training` 参数。断点保存网络、Adam 状态、计数器、已完成的回放记录和随机数生成器状态。重启会重置所有环境，丢弃尚未算完多步回报的起点，并计入 `discarded`。求解器历史和未结束的回合不会延续。

## 训练配置

Hopper 的状态为 11 维，3 维动作范围为 ±1。Humanoid 的状态为 45 维，17 维动作范围为 ±0.4。每个动作块只含一步。超时用重置前的末观测自举，真正终止则停止自举。`training.n` 控制回报步数，`training.capacity` 设置每个环境可保存的回放记录数。各路完成的回放记录总数同时达到 `training.batch` 和 `training.warmup` 后才开始更新。

实现参照[官方代码](https://github.com/younggyoseo/FastTD3/tree/229ed59bbf43ea2f7a2d5d90d1076314839944d7) 中的截断双 Q 方案独立编写。在线 actor 生成下一动作并加噪平滑。两个目标 critic 的回报分布投影后，取期望较小的完整分布。每次更新 critic 都会软更新目标网络，actor 每隔 `training.delay` 次 critic 更新才更新一次。

默认配方只开 4 路环境，隐藏层宽度为 64，回报分布有 33 个原子，使用固定探索噪声和 Adam。这里省去了原方案的大批量并行采样、默认的 101 个原子、观测归一化、AdamW 调度和 GPU 优化。

## 验证结果

保留上述环境变量，在 Hub 根目录运行离线 CPU 测试。预期 35 项通过，覆盖部分环境重置和断点重启。

```bash
pytest -q algorithms/fasttd3/tests
```

在 Apple M5 CPU 上用种子 917 实测，单个 RLinf worker 每项任务跑 6 个向量步，回合上限为 4 步。日志中 24 条转移的奖励总和 `run_reward_sum` 在 Hopper 上约为 23.9095，在 Humanoid 上约为 29.0347。这些数字仅用于核对短测流程。

策略损失只接受专用参数 `twin_q_values`，不支持普通策略输入或掩码。配置只接受配方列出的字段。默认使用 CPU，奖励倍率为 1。

## 实验性单卡训练

在 Linux 上用独占的 Tesla T4 实测了两个任务。测试环境为 Python 3.12.3、PyTorch 2.8.0+cu128、NumPy 2.2.6、MuJoCo 和 mujoco-warp 3.17.0、warp-lang 1.16.0。按上文安装后，请确认 PyTorch 支持 CUDA 12.8，驱动与之兼容。

请先由分配系统隔离一张完整显卡并授予独占使用权。仅限制设备可见性无法保证独占。此版本的 RLinf 无法为该 worker 预留 Ray GPU 配额，因此禁用 CUDA worker。请使用单进程直跑模式。CUDA 目前只支持单步回报（`training.n=1`）。

启动前，请让分配系统导出两个环境变量。`FASTTD3_GPU_UUID` 使用带 `GPU-` 前缀的完整 GPU UUID。`FASTTD3_PCI_BUS_ID` 使用 Warp 的十六进制格式，依次为 8 位域号、2 位总线号和 2 位设备号，用冒号分隔，不含功能号。

在 Hub 根目录执行以下命令。每个任务使用新的临时目录，续训成功后替换该目录中的断点。

```bash
export PYTHONPATH="$PWD/algorithms/fasttd3"
export RLINF_EXT_MODULE=rlinf_fasttd3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0
export LOCAL_RANK=0 WORLD_SIZE=1 FASTTD3_EXCLUSIVE=1
(
  set -e
  for task in hopper humanoid; do
    out=$(mktemp -d)
    python -u -m rlinf_fasttd3.train backend=cuda worker=false training.n=1 \
      training.task="$task" steps=6 checkpoint="$out/state" hydra.run.dir="$out/6"
    python -u -m rlinf_fasttd3.train backend=cuda worker=false training.n=1 \
      training.task="$task" steps=3 checkpoint="$out/state" hydra.run.dir="$out/3" resume="$out/state"
  done
)
```

两个任务均使用种子 917 和 4 路环境。首段 6 个向量步后，日志中的 `transitions`、`critic`、`actor` 分别为 24、5、2。再跑 3 步后累计为 36、8、4。恢复需要相同的运行环境和显卡。程序会重建物理世界。

程序会核对设备和共享流。若 CUDA 运行失败，请立即退出进程。无论成功或失败，都应由分配系统确认进程已退出并释放显卡。故障测试使用模拟或主机异常，未人为触发驱动故障。四步时限的短测只验证训练与恢复流程，无法衡量学习效果或吞吐优势。

在外层 `execution("cuda")` 作用域内调用 `train` 时，请在支持硬链接的文件系统上使用新的断点文件名。若发布时同名文件或符号链接已存在，程序会抛出 `FileExistsError`。新文件可立即读回用于诊断，只有外层作用域正常退出后才能确认有效。若外层失败，请丢弃新文件。独立启动时仍可在成功退出训练作用域后替换原断点。
