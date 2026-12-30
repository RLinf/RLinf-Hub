# DexMimicGen 双臂穿孔任务

[English](README.md) | [简体中文](README.zh-CN.md)

[DexMimicGen](https://github.com/NVlabs/dexmimicgen) 的 `TwoArmThreading` 示范使用两台 Panda 机械臂。回放程序在原生 robosuite 1.5.1 和 RLinf 0.3.0 worker 中执行相同的 14 维动作，逐步核对仿真状态、奖励、结束标志和任务成功标志。本示例仅在 Linux CPU 上验证动作回放，渲染、策略推理、强化学习训练、GPU 仿真、其他任务及其他平台均未验证。

## 安装

先安装 Git、curl、uv 和 EGL 库（Debian 或 Ubuntu 上的 `libegl1`）。请在同一终端中从 RLinf-Hub 根目录执行命令。回放关闭了渲染，但 MuJoCo 在导入时仍会加载图形后端。无显示器时可用 `MUJOCO_GL=egl`。本示例未验证 OSMesa。

虚拟环境的路径中应避开名为 `dexmimicgen` 或 `dexmimicgen_environments` 的目录。上游回放程序会重写这两类路径，导致 robosuite 找不到机器人网格文件。

创建虚拟环境并安装依赖。临时目录可能位于容量有限的 `/tmp`，重启后文件可能丢失。若要保留环境、源码和数据集，请在第一行将 `DEXMIMICGEN_HOME` 设为持久目录的绝对路径，建议至少预留 5 GB。若目录创建失败，请先解决路径或空间问题再继续。

```bash
DEXMIMICGEN_HOME="$(mktemp -d)" && export DEXMIMICGEN_HOME
uv venv --seed --python 3.12 "$DEXMIMICGEN_HOME/venv"
source "$DEXMIMICGEN_HOME/venv/bin/activate"
uv pip install --torch-backend cpu rlinf==0.3.0 -r envs/dexmimicgen/requirements.txt pytest
```

回放需要上游仿真器源码和 3.91 GB 的 [TwoArmThreading 数据集](https://huggingface.co/datasets/MimicGen/dexmimicgen_datasets)。源码包含任务注册、模型网格和恢复示范初始状态的函数。

```bash
git clone https://github.com/NVlabs/dexmimicgen.git "$DEXMIMICGEN_HOME/source"
git -C "$DEXMIMICGEN_HOME/source" checkout 940e8a1b3ad70eb1925ada6b364b197de6bb2af9
export DEXMIMICGEN_DATASET="$DEXMIMICGEN_HOME/threading.hdf5"
curl -fL --retry 2 https://huggingface.co/datasets/MimicGen/dexmimicgen_datasets/resolve/181967e10c6277a653e7c9761f3978312af3646a/generated/two_arm_threading.hdf5 -o "$DEXMIMICGEN_DATASET"
```

## 运行

[Hydra 配置](configs/threading.yaml)默认选择 `demo_0`，并设置 `check_recording=false`。要回放同一文件中的其他示范，可在命令末尾添加 `demo=demo_1`。

```bash
export PYTHONPATH="$PWD/envs/dexmimicgen:$DEXMIMICGEN_HOME/source"
export RAY_ADDRESS=local MUJOCO_GL=egl OMP_NUM_THREADS=1
python -m dexmimicgen_hub.replay dataset="$DEXMIMICGEN_DATASET"
```

以下是默认设置下 `demo_0` 输出的 JSON 摘要。动作编号从 1 开始。`native_worker_max_abs` 应为 `0.0`，`native_recorded_max_abs` 可能随 OpenBLAS 内核变化。

```json
{
  "steps": 196,
  "first_success_action": 192,
  "final_success": true,
  "final_reward": 1.0,
  "native_recorded_max_abs": 0.1414321039228179,
  "native_recorded_peak": {
    "actions_completed": 98,
    "state_index": 61
  },
  "native_worker_max_abs": 0.0
}
```

### 逐步核对示范记录（可选）

`native_recorded_max_abs` 表示原生仿真与示范记录在各动作执行前的状态分量最大绝对差。OpenBLAS 选择的计算内核会影响回放结果。使用默认内核时，`demo_0` 的 `native_recorded_peak` 出现在第 99 个动作执行前（已完成 98 个动作）。状态索引 61 对应三脚架绕 Y 轴的角速度，偏差为 0.141432 rad/s。

回放程序始终检查 worker 和原生仿真的状态是否完全一致。开启 `check_recording=true` 后，回放程序会在首次发现原生仿真状态与示范记录不一致时报错退出。如果 CPU 和 OpenBLAS 支持 `Haswell` 内核，可用以下命令逐步核对示范记录。

```bash
OPENBLAS_CORETYPE=Haswell python -m dexmimicgen_hub.replay dataset="$DEXMIMICGEN_DATASET" check_recording=true
```

在命令末尾加上 `demo=demo_1` 可核对第二段示范。开启 `OPENBLAS_CORETYPE=Haswell` 后，`demo_0` 和 `demo_1` 的 377 个动作执行前的状态均与记录完全一致。

## 验证与结果

保持安装时的虚拟环境处于激活状态。离线测试覆盖输入校验、回放结果比对和 worker 资源清理。以下命令用 `env -u` 临时移除 `DEXMIMICGEN_DATASET`，即使已下载数据集也会跳过公开示范回放。

```bash
PYTHONPATH="$PWD/envs/dexmimicgen" env -u DEXMIMICGEN_DATASET python -m pytest -q envs/dexmimicgen/tests
```

完成安装并下载数据集后，可直接运行以下命令验证 CPU worker。

```bash
export DEXMIMICGEN_DATASET="$DEXMIMICGEN_HOME/threading.hdf5"
export PYTHONPATH="$PWD/envs/dexmimicgen:$DEXMIMICGEN_HOME/source"
export RAY_ADDRESS=local MUJOCO_GL=egl OMP_NUM_THREADS=1
python -m pytest -q envs/dexmimicgen/tests
```

离线测试通过 29 项，跳过公开示范回放。提供数据集后，30 项测试全部通过。
