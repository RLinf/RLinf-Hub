# DexRetargetBench 长方体评测

[English](README.md) | [简体中文](README.zh-CN.md)

用 RLinf worker 运行 [LeanRetarget](https://github.com/lean-retarget/lean-retarget) 附带的 [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench) 长方体任务。worker 通过 Unix socket 发送关节目标；benchmark 持有仿真与评分。

配方在本地进程和一个 RLinf worker 中各跑一次同样的 30 Hz 手指动作，两次共用 CPU MuJoCo 任务和种子。测试核对悬浮腕目标、实际手指运动、逐步状态、终止和官方逐局评分。固定动作不尝试操控长方体，预期不会完成任务。此配方不包含 LeanRetarget 策略、FlashSAC 训练或 GPU 后端。

## 安装

在 Linux 上用 Python 3.11 和 `uv`，按 [安装步骤](README.md#setup) 从 RLinf-Hub 根目录设置环境。不要修改任务数据，其 ID、文件哈希和[原始许可](https://github.com/lean-retarget/lean-retarget/blob/96126a8/examples/README.md#sources-and-licenses)均保留。

## 运行

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/envs/dexretargetbench${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ADDRESS=local OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=disable
python -m pytest -q envs/dexretargetbench/tests
python -m dexretargetbench_hub.recipe \
  task="$(realpath ../lean-retarget/examples/dexterhand_cuboid)" \
  output="$PWD/outputs/dexretargetbench-cuboid"
```

## 验证

每次运行使用新的输出目录。`parity.json` 记录最大状态绝对误差（应 ≤ 1e-10）、手指移动（应 ≥ 0.01 rad）、终止原因及官方指标。两次运行的原始证据分别在 `native/` 与 `worker/`。

Linux CPU 实测 seed 0：两路均返回 600 帧状态，状态差为 0，手指移动 0.5 rad，官方指标一致。两局均以 `target_end` 结束，物体跟踪成功率为 0%，符合固定动作探针的预期。
