# FastSAC

[English](README.md) | [简体中文](README.zh-CN.md)

本示例在 [RLinf 2e2243d7e](https://github.com/RLinf/RLinf/commit/2e2243d7edeaab1fd55d559685841f31a991036d) 中用 CPU 或 CUDA 训练 MuJoCo Warp Hopper 的随机 policy。actor、熵温度和 categorical critic 的目标函数参考了 [Holosoma FastSAC](https://github.com/amazon-far/holosoma/tree/2d1b39bf761a8c4e9eac9b0594a34da493c41dfd/src/holosoma/holosoma/agents/fast_sac)。Ray worker 仅支持 CPU，CUDA 训练由主进程直接执行，要求 PyTorch 和 Warp 只看到同一块设备。

## 安装

在 Linux 上安装 uv 后，从 RLinf-Hub 根目录用 Bash 执行以下命令。请为 RLinf 预留一个新的同级目录。以可编辑模式安装后，模拟器可直接读取仓库里的 XML。训练从头开始，无需渲染。

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf-fastsac
git -C ../RLinf-fastsac checkout --detach 2e2243d7edeaab1fd55d559685841f31a991036d
uv venv --python 3.11 .venv-fastsac
source .venv-fastsac/bin/activate
uv pip install --torch-backend cpu -e ../RLinf-fastsac torch==2.11.0 numpy==2.4.6 ray==2.59.0 hydra-core==1.3.7 pytest==9.1.1 -r algorithms/fastsac/requirements.txt
```

## CPU 训练

保持虚拟环境激活。以下环境变量让主进程和 Ray worker 都能注册 `fastsac` policy loss。如需直接在主进程中训练，给两条训练命令都加上 `worker=false`。

```bash
export PYTHONPATH="$PWD/algorithms/fastsac${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=rlinf_fastsac OMP_NUM_THREADS=1 RAY_ADDRESS=local
mkdir -p outputs
out=$(mktemp -d "$PWD/outputs/fastsac.XXXXXXXX")
python -m rlinf_fastsac.train checkpoint="$out/hopper.pt"
python -m rlinf_fastsac.train resume="$out/hopper.pt" steps=3 checkpoint="$out/resumed.pt"
```

首次运行收集 24 条经验，更新 5 次。第二次运行恢复网络、优化器、熵温度、经验回放缓冲区和随机数生成器状态。Hopper 重置后，4 个环境各再运行 3 步，共新增 12 条经验，累计收集 36 条经验、更新 8 次。checkpoint 不保存未结束回合的物理状态。

## 训练配置

默认设置 `steps=6`。扩展通过 RLinf 的 `loss_type=fastsac` 注册 actor loss。在 [train.yaml](configs/train.yaml) 中，`training.worlds=4` 表示并行运行 4 个环境，每步各存一条经验。收集到 `training.warmup=8` 条经验后，每步采样 8 条，更新 actor、两个 critic 和熵温度。每个 critic 将各自的 soft target 投影到 33 个支撑点上。超时时用重置前的最后观测估计后续回报，真正终止时后续回报为零。

## CPU 验证

沿用上述环境变量，先跑离线测试，再启用模拟器测试。

```bash
unset FASTSAC_LIVE FASTSAC_CUDA
python -m pytest -q algorithms/fastsac/tests
FASTSAC_LIVE=1 python -m pytest -q algorithms/fastsac/tests
```

在 Intel Xeon Platinum 8570 上，离线测试通过 30 项，跳过 CPU 和 CUDA 模拟器测试。启用 `FASTSAC_LIVE` 后通过 31 项，仅跳过 CUDA 测试。固定随机种子为 917 时，主进程与 worker 在两次运行后保存的 checkpoint 逐项一致。第 5 次和第 8 次更新后的熵温度分别为 0.099499 和 0.099195。

## CUDA 训练与恢复

沿用上面的 `../RLinf-fastsac`，另建 CUDA 环境。以下命令使用实测的 `cu130` 构建，请根据系统选择兼容的 CUDA 构建。

```bash
uv venv --python 3.11 .venv-fastsac-cuda
source .venv-fastsac-cuda/bin/activate
uv pip install --torch-backend cu130 -e ../RLinf-fastsac torch==2.11.0 numpy==2.4.6 ray==2.59.0 hydra-core==1.3.7 pytest==9.1.1 -r algorithms/fastsac/requirements.txt
```

沿用调度器分配的 `CUDA_VISIBLE_DEVICES`。如果尚未设置或有多块可见设备，请先将 `GPU_ID` 设为分配给你的设备 UUID，并取消原来的多设备设置。

激活环境后运行以下命令。恢复时请沿用原来的后端和训练配置。

```bash
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID:?Set GPU_ID to your assigned GPU UUID}}"
export PYTHONPATH="$PWD/algorithms/fastsac${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=rlinf_fastsac OMP_NUM_THREADS=1
mkdir -p outputs
out=$(mktemp -d "$PWD/outputs/fastsac-cuda.XXXXXXXX")
python -m rlinf_fastsac.train backend=cuda worker=false checkpoint="$out/hopper.pt"
python -m rlinf_fastsac.train backend=cuda worker=false resume="$out/hopper.pt" steps=3 checkpoint="$out/resumed.pt"
FASTSAC_CUDA=1 python -m pytest -q algorithms/fastsac/tests -k cuda_restore
```

在 NVIDIA RTX PRO 6000 Blackwell Server Edition 上，CUDA 恢复测试通过。两次运行分别累计更新 5 次和 8 次。CUDA 测试会先核对网络权重、优化器状态、回放数据和采样随机数生成器状态，再从新回合继续训练。

## Hopper 对照实验

在 Hub 根目录激活 CUDA 环境并按上文选择设备。可选对照脚本还需要同一份 Hub 源码中的 [FastTD3](../fasttd3/README.zh-CN.md)。每次运行都会新建输出目录，保存各组的 JSONL 记录和最终 checkpoint。

```bash
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID:?Set GPU_ID to your assigned GPU UUID}}"
export RLINF_EXT_MODULE=rlinf_fastsac OMP_NUM_THREADS=1
mkdir -p outputs
comparison=$(mktemp -d "$PWD/outputs/fastsac-comparison.XXXXXXXX")
PYTHONPATH="$PWD/algorithms/fastsac:$PWD/algorithms/fasttd3${PYTHONPATH:+:$PYTHONPATH}" python algorithms/fastsac/scripts/compare_hopper.py "$comparison"
```

两种算法均使用种子 917、918 和 919，并行运行 32 个环境，每批采样 256 条经验。每个种子收集 100,000 条经验用于训练。训练开始时及此后每隔 20,000 条经验，两种 policy 都从同样的 16 个固定初始状态开始确定性评估，每回合最多 1,000 步。FastSAC 对高斯均值应用 tanh，FastTD3 关闭探索噪声。

吞吐量计入环境交互、经验回放和参数更新，排除初始化、评估及 checkpoint 写入时间。每组实验更新 critic 3,094 次。FastSAC 每次更新 critic 时都更新 actor，FastTD3 每两次更新一次 actor。结果只适用于这两套 Hub 配置和当前训练预算，无法据此判断是否收敛。

以下六组实验均使用 NVIDIA RTX PRO 6000 Blackwell Server Edition。共享环境中的并发任务可能影响计时。吞吐量仅描述本次运行，不适合跨机器比较。前三列数字是各训练种子收集到 100,000 条经验后的平均回报。均值和样本标准差按三个种子计算。吞吐量取三个独立运行速率的算术平均值。

| 算法 | 917 | 918 | 919 | 均值 ± 标准差 | Transitions/s | Critic updates/s | Actor updates/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FastSAC | 206.1 | 257.3 | 244.4 | 235.9 ± 26.6 | 413.6 | 12.80 | 12.80 |
| FastTD3 | 124.1 | 126.3 | 166.5 | 138.9 ± 23.9 | 427.7 | 13.23 | 6.62 |

图中细线和散点表示单次运行，粗线和柱形表示均值。

![Hopper 评估回报与训练吞吐量](figures/hopper.png)
