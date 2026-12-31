# DexRetargetBench 长方体评测

[English](README.md) | [简体中文](README.zh-CN.md)

用 RLinf worker 运行 [LeanRetarget](https://github.com/lean-retarget/lean-retarget) 附带的 [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench) 长方体任务。worker 通过 Unix socket 发送关节目标；DexRetargetBench 负责物理仿真和评分。

配方在本地进程和一个 RLinf worker 中各跑一次同样的 30 Hz 手指动作，两次共用 CPU MuJoCo 任务和种子。测试核对悬浮腕目标、实际手指运动、逐步状态、终止和官方逐局评分。固定动作不尝试操控长方体，预期不会完成任务。此配方不包含 LeanRetarget 策略、FlashSAC 训练或 GPU 后端。

## 安装

在 Linux 上用 Python 3.11 和 `uv`。实测使用 RLinf `f75a329e` 和 MuJoCo 4.0.1。从 RLinf-Hub 根目录执行：

```bash
git clone https://github.com/DexRetargetBench/h2r-bench.git ../h2r-bench
git -C ../h2r-bench checkout --detach 3793625abe3feb899710dcf5956d4fd34e878660
git clone --branch v1.1.0 --depth 1 https://github.com/lean-retarget/lean-retarget.git ../lean-retarget
uv venv --python 3.11
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
uv pip install 'rlinf @ git+https://github.com/RLinf/RLinf.git@f75a329e13c585dfe6669ee4bd4fef38480cf0df'
uv pip install -e ../h2r-bench/packages/h2r-io -e ../h2r-bench -r envs/dexretargetbench/requirements.txt
```

请保留完整的长方体任务目录，`h2r_io` 会校验任务 ID 和文件哈希。任务数据和机器人资产沿用[上游许可](https://github.com/lean-retarget/lean-retarget/blob/96126a8/examples/README.md#sources-and-licenses)。

## 运行

先运行离线测试，再用新的输出目录跑 CPU 仿真：

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/envs/dexretargetbench${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ADDRESS=local OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=disable
python -m pytest -q envs/dexretargetbench/tests &&
  python -m dexretargetbench_hub.recipe \
  task="$(realpath ../lean-retarget/examples/dexterhand_cuboid)" \
  output="$PWD/outputs/dexretargetbench-cuboid"
```

## 验证

40 项离线测试通过后才会启动仿真。

每次运行使用新的输出目录。`parity.json` 记录最大状态绝对误差（应 ≤ 1e-10）、手指移动（应 ≥ 0.01 rad）、终止原因及官方指标。两次运行的原始证据分别在 `native/` 与 `worker/`。

Linux CPU 实测 seed 0：两路各收到 599 条状态消息和 1 条终止消息，状态差为 0，手指移动 0.5 rad，两局均以 `target_end` 结束。评分器依据 600 帧记录给出一致的官方指标，物体跟踪成功率为 0%，符合固定动作探针的预期。
